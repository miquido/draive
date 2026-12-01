import asyncio
import fcntl
import os
import shutil
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

__all__ = (
    "private_directory",
    "remove_tree",
    "session_lock",
)

_LOCK_POLL: float = 0.05


def private_directory(
    path: Path,
    /,
) -> None:
    # every level created here is owned by the user only, `mkdir(parents=True)` would apply
    # the mode to the last one
    missing: list[Path] = [level for level in (path, *path.parents) if not level.exists()]
    for level in reversed(missing):
        level.mkdir(mode=0o700, exist_ok=True)


def remove_tree(
    root: Path,
    /,
) -> bool:
    def writable(
        function: Callable[[str], object],
        path: str,
        error: BaseException,
        /,
    ) -> None:
        # tools leave read-only directories behind, i.e. module caches - the owner is granted
        # access and the removal is retried
        if not isinstance(error, PermissionError) or Path(path) == root:
            raise error

        target: Path = Path(path)
        target.parent.chmod(0o700)
        if target.is_dir() and not target.is_symlink():
            target.chmod(0o700)

        function(path)

    try:
        shutil.rmtree(root, onexc=writable)

    except OSError:
        return False

    return True


def _open_lock(
    path: Path,
    /,
) -> int:
    private_directory(path.parent)
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)


def _close_opened(
    opening: asyncio.Task[int],
    /,
) -> None:
    # the descriptor of an opening nobody waits for anymore is not to leak
    if not opening.cancelled() and opening.exception() is None:
        os.close(opening.result())


@asynccontextmanager
async def session_lock(
    state_directory: Path,
    key: str,
    /,
) -> AsyncGenerator[None]:
    """Hold the exclusive lock of a session until the context exits.

    ``flock`` conflicts also between descriptors of one process, so threads of the same
    process wait for each other as well as processes sharing the state directory. The wait is
    not bounded here - cancel it, the descriptor is closed then.
    """
    UUID(key)  # a key is never a part of a path otherwise
    opening: asyncio.Task[int] = asyncio.create_task(
        asyncio.to_thread(_open_lock, state_directory / "runs" / f"{key}.lock")
    )
    try:
        descriptor: int = await asyncio.shield(opening)

    except BaseException:
        opening.add_done_callback(_close_opened)
        raise

    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break

            except BlockingIOError:
                await asyncio.sleep(_LOCK_POLL)

        yield

    finally:
        os.close(descriptor)
