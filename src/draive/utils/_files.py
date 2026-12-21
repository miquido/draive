import asyncio
import fcntl
import os
import shutil
import stat
import tempfile
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Final

from draive.utils._tasks import completed, threaded

__all__ = (
    "fsync_directory",
    "grant_owner_access",
    "locked",
    "private_directory",
    "remove_tree",
    "removed",
    "write_atomic",
)

_LOCK_POLL: Final[float] = 0.05


def private_directory(
    path: Path,
    /,
) -> None:
    # every level created here is owned by the user only, `mkdir(parents=True)` would apply
    # the mode to the last one - the levels which exist already are left as they are
    try:
        path.mkdir(mode=0o700, exist_ok=True)

    except FileNotFoundError:  # its parent is missing
        private_directory(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)


def remove_tree(
    root: Path,
    /,
) -> bool:
    # a tree which tools could leave without permissions, a missing one is removed already
    try:
        try:
            shutil.rmtree(root)

        except FileNotFoundError:
            pass  # nothing is left

        except OSError:
            _grant_access(root)  # read-only or unreadable directories, i.e. module caches
            shutil.rmtree(root)

    except Exception:
        return False

    return True


async def removed(
    path: Path,
    /,
) -> bool:
    # the removal is finished however the caller was cancelled
    return await completed(asyncio.create_task(asyncio.to_thread(remove_tree, path)))


def _grant_access(
    root: Path,
    /,
) -> None:
    pending: list[str] = [str(root)]
    while pending:
        path: str = pending.pop()
        try:
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                continue  # files are removed with their directory, links are never followed

            os.chmod(path, 0o700)
            with os.scandir(path) as entries:
                pending.extend(entry.path for entry in entries)

        except OSError:
            continue  # the removal reports what is left


def fsync_directory(
    directory: Path,
    /,
) -> None:
    # the entries of a directory are durable once it is, i.e. after a rename
    descriptor: int = os.open(directory, os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)

    finally:
        os.close(descriptor)


def _replace(
    source: str,
    destination: Path,
    /,
) -> bool:
    os.replace(source, destination)
    return True


def write_atomic(
    destination: Path,
    content: str,
    /,
    *,
    prefix: str,
    durable: bool,
    replace: Callable[[str, Path], bool] = _replace,
) -> bool:
    # the content is complete before it replaces the destination, which keeps its old one
    # when the write fails; False when ``replace`` declines, the destination is left alone then
    descriptor, temporary = tempfile.mkstemp(prefix=prefix, dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(content)
            if durable:
                file.flush()
                os.fsync(file.fileno())
        replaced: bool = replace(temporary, destination)
        if replaced and durable:
            fsync_directory(destination.parent)

        return replaced

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def grant_owner_access(
    root: Path,
    /,
) -> None:
    # what the owner can not read or enter is made accessible to copy it, links are never
    # followed - the failure to copy reports what is left
    pending: list[str] = [str(root)]
    while pending:
        path: str = pending.pop()
        try:
            mode: int = os.lstat(path).st_mode
            if stat.S_ISDIR(mode):
                os.chmod(path, stat.S_IMODE(mode) | 0o700)
                with os.scandir(path) as entries:
                    pending.extend(entry.path for entry in entries)

            elif stat.S_ISREG(mode):
                os.chmod(path, stat.S_IMODE(mode) | 0o600)

        except OSError:
            continue


def _open_lock(
    path: Path,
    /,
) -> int:
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)


def _is_current(
    descriptor: int,
    path: Path,
    /,
) -> bool:
    try:
        held: os.stat_result = os.fstat(descriptor)
        current: os.stat_result = os.stat(path, follow_symlinks=False)

    except FileNotFoundError:
        return False

    return held.st_ino == current.st_ino and held.st_dev == current.st_dev


async def _flock(
    descriptor: int,
    limit: float | None,
    /,
) -> bool:
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True

        except BlockingIOError:
            pass

        if limit is not None and loop.time() >= limit:
            return False

        await asyncio.sleep(
            _LOCK_POLL if limit is None else min(_LOCK_POLL, max(limit - loop.time(), 0))
        )


@asynccontextmanager
async def locked(
    path: Path,
    /,
    *,
    unavailable: Callable[[OSError], Exception],
    timeout: float | None = None,
) -> AsyncGenerator[None]:
    # ``flock`` conflicts also between descriptors of one process, so tasks of the same process
    # wait for each other as well as processes sharing the file. The wait is bounded by the
    # timeout, if any, and by cancellation - the descriptor is closed then. The lock is always
    # attempted once, also with a timeout of zero or one already spent - the wait ends with
    # one last attempt at the deadline, a lock free by then is taken.
    # Every failure of the storage is translated by ``unavailable``, the body is not touched.
    if timeout is not None and timeout < 0:
        raise ValueError("The timeout of a lock can not be negative")

    limit: float | None = None if timeout is None else asyncio.get_running_loop().time() + timeout
    descriptor: int
    while True:
        # opening is bounded by the timeout as well, unless it is zero - a lock which is free
        # is taken then, nothing else is waited for
        async with asyncio.timeout_at(limit if timeout else None):
            try:
                descriptor = await threaded(partial(_open_lock, path), cleanup=os.close)

            except OSError as exc:
                raise unavailable(exc) from None

        acquired: bool = False
        try:
            acquired = await _flock(descriptor, limit)
            # a holder may have unlinked the file while this one waited, the lock of
            # a file which is not at the path any more excludes nobody
            if acquired and _is_current(descriptor, path):
                break

        except OSError as exc:
            os.close(descriptor)
            raise unavailable(exc) from None

        except BaseException:
            os.close(descriptor)
            raise

        os.close(descriptor)
        if not acquired:
            raise TimeoutError("The lock is held by another")

    try:
        yield

    finally:
        os.close(descriptor)
