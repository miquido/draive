import asyncio
import fcntl
import os
import shutil
import stat
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final, final
from uuid import UUID

from haiway import ctx

from draive.claude.exceptions import ClaudeCodeUnavailable

__all__ = (
    "ClaudeCodeSessionRoot",
    "parent_path",
    "prepare_session_root",
    "private_directory",
    "private_parent",
    "remove_tree",
    "session_lock",
)

_LOCK_POLL: Final[float] = 0.05
_reported: Final[set[str]] = set()  # state directories reported by this process


@final
class ClaudeCodeSessionRoot:
    """Place of a session within the state directory, the only owner of its layout.

    The directory of the state is resolved once, as the process changes its working directory.
    """

    __slots__ = ("identifier", "state_directory")

    def __init__(
        self,
        state_directory: str,
        identifier: str,
        /,
    ) -> None:
        UUID(identifier)  # an identifier is never a part of a path otherwise
        self.identifier: Final[str] = identifier
        self.state_directory: Final[Path] = Path(state_directory).resolve()

    @property
    def runs(self) -> Path:
        """Directory holding the roots of all sessions."""
        return self.state_directory / "runs"

    @property
    def directory(self) -> Path:
        """Root of the home, configuration, temporary and working directories of the session."""
        return self.runs / self.identifier

    @property
    def lock(self) -> Path:
        """File of the lock held by the calls of the session."""
        return self.runs / f"{self.identifier}.lock"

    def prepare(self) -> None:
        """Create the directories shared by sessions, owned by the user only."""
        private_directory(self.state_directory)
        private_directory(self.runs)
        self.runs.chmod(0o700)  # also when it exists, it is ours

    def open_to_others(self) -> bool:
        """Check if the state directory is accessible by its group or everybody, once a process."""
        key: str = f"open:{self.state_directory}"
        if key in _reported or not stat.S_IMODE(self.state_directory.stat().st_mode) & 0o077:
            return False

        _reported.add(key)
        return True


def private_directory(
    path: Path,
    /,
) -> None:
    # every level created here is owned by the user only, `mkdir(parents=True)` would apply
    # the mode to the last one
    missing: list[Path] = [level for level in (path, *path.parents) if not level.exists()]
    for level in reversed(missing):
        level.mkdir(mode=0o700, exist_ok=True)


def parent_path() -> Path:
    """Directory shared by the private directories of all runs of the user."""
    return _parent_path()


def _parent_path() -> Path:
    return Path(f"/tmp/drv-{os.getuid()}")  # nosec: B108


def private_parent() -> Path:
    """Directory of the user holding the roots, short temporary and tool directories of the runs.

    It is short - socket paths and the temporary directory of the sandbox are limited in
    length - and the sandbox of a run denies reading it except for the directories of the run,
    as its owner is the same for all of them.

    Raises
    ------
    ClaudeCodeUnavailable
        When the directory is not owned by the current user.
    """
    uid: int = os.getuid()
    parent: Path = _parent_path()
    try:
        parent.mkdir(mode=0o700)

    except FileExistsError:
        pass

    # /tmp is writable by everybody, the directory could have been created by someone else
    info: os.stat_result = parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid:
        raise ClaudeCodeUnavailable(
            "the shared temporary directory of draive runs is not owned by the current user"
        )

    if stat.S_IMODE(info.st_mode) & 0o077:
        parent.chmod(0o700)

    return parent


def remove_tree(
    root: Path,
    /,
) -> bool:
    """Remove a tree which tools could leave without permissions, never raises."""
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


def _open_lock(
    path: Path,
    /,
) -> int:
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)


def _close_opened(
    opening: asyncio.Task[int],
    /,
) -> None:
    # the descriptor of an opening nobody waits for anymore is not to leak
    if not opening.cancelled() and opening.exception() is None:
        os.close(opening.result())


@asynccontextmanager
async def session_lock(
    root: ClaudeCodeSessionRoot,
    /,
) -> AsyncGenerator[None]:
    """Hold the exclusive lock of a session until the context exits.

    ``flock`` conflicts also between descriptors of one process, so tasks of the same
    process wait for each other as well as processes sharing the state directory. The wait is
    not bounded here - cancel it, the descriptor is closed then.
    """
    opening: asyncio.Task[int] = asyncio.create_task(asyncio.to_thread(_open_lock, root.lock))
    try:
        descriptor: int = await asyncio.shield(opening)

    except OSError as exc:
        raise ClaudeCodeUnavailable(
            f"Claude Code could not open the lock of its session: {exc.strerror}"
        ) from None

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


async def prepare_session_root(
    root: ClaudeCodeSessionRoot,
    /,
) -> None:
    """Create the shared directories of a session root, warns about what needs attention."""
    try:
        await asyncio.to_thread(root.prepare)
        if await asyncio.to_thread(root.open_to_others):
            ctx.log_warning(
                f"The Claude Code state directory {root.state_directory} is accessible by its"
                " group or others, sessions of its runs are only isolated by their own"
                " directories"
            )

    except OSError as exc:
        raise ClaudeCodeUnavailable(
            f"Claude Code could not prepare its session state: {exc.strerror}"
        ) from None
