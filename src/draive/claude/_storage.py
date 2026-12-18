import asyncio
import os
import stat
from collections.abc import AsyncGenerator, Generator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from typing import Final, final
from uuid import UUID

from haiway import FileException, TemporaryDirectory, ctx

from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.utils._files import locked
from draive.utils._sessions import SessionPlace

__all__ = (
    "ClaudeCodeSessionRoot",
    "parent_path",
    "prepare_session_root",
    "private_directory",
    "private_parent",
    "private_temporary",
    "session_lock",
    "unavailable_on_os_error",
)

_reported: Final[set[str]] = set()  # state directories reported by this process


@contextmanager
def unavailable_on_os_error(
    message: str,
    /,
) -> Generator[None]:
    # only the reason of the failure is kept, its details can carry paths and content
    try:
        yield

    except OSError as exc:
        raise ClaudeCodeUnavailable(f"{message}: {exc.strerror or type(exc).__name__}") from None

    except FileException as exc:  # of the temporary directories, its message names the path
        match exc.__cause__:
            case OSError(strerror=str() as reason):
                raise ClaudeCodeUnavailable(f"{message}: {reason}") from None

            case _:
                raise ClaudeCodeUnavailable(f"{message}: {type(exc).__name__}") from None


@final
class ClaudeCodeSessionRoot:
    """Place of a session within the state directory, the only owner of its layout.

    The directory of the state is resolved once, as the process changes its working directory.
    Use ``ClaudeCodeSessions.opened`` to prepare the root and hold its lock.

    Parameters
    ----------
    state_directory
        Directory holding the sessions.
    identifier
        UUID of the session.

    Attributes
    ----------
    identifier
        UUID of the session.
    state_directory
        Resolved directory holding the sessions.

    Raises
    ------
    ValueError
        When the identifier is not a UUID.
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

    @staticmethod
    def runs_of(
        state_directory: str,
        /,
    ) -> Path:
        """Directory holding the roots, records and locks of all sessions of a state directory.

        Parameters
        ----------
        state_directory
            Directory holding the sessions.

        Returns
        -------
        Path
            The ``runs`` directory within the resolved state directory.
        """
        return Path(state_directory).resolve() / "runs"

    @property
    def runs(self) -> Path:
        """Directory holding the roots of all sessions."""
        return ClaudeCodeSessionRoot.runs_of(str(self.state_directory))

    @property
    def directory(self) -> Path:
        """Root of the home, configuration, temporary and working directories of the session."""
        return self.runs / self.identifier

    @property
    def lock(self) -> Path:
        """File of the lock held by the calls of the session."""
        return self.runs / f"{self.identifier}.lock"

    @property
    def record(self) -> Path:
        """File of the record of the session, beside its root - never within it."""
        return self.runs / f"{self.identifier}.json"

    @property
    def place(self) -> SessionPlace:
        """Root, record and lock of the session."""
        return SessionPlace(self.identifier, self.directory, self.record, self.lock)

    def prepare(self) -> None:
        """Create the directories shared by sessions, owned by the user only.

        Raises
        ------
        OSError
            When the directories can not be created.
        """
        private_directory(self.state_directory)
        private_directory(self.runs)
        self.runs.chmod(0o700)  # also when it exists, it is ours

    def open_to_others(self) -> bool:
        """Check if the state directory is accessible by its group or everybody, once a process.

        Returns
        -------
        bool
            Whether it is accessible by others and was not reported by this process yet.
        """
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
    """Directory of the user holding the roots, launch and short temporary directories of the runs.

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


@asynccontextmanager
async def session_lock(
    root: ClaudeCodeSessionRoot,
    /,
    *,
    timeout: float | None = None,
) -> AsyncGenerator[None]:
    """Hold the exclusive lock of a session until the context exits.

    ``flock`` conflicts also between descriptors of one process, so tasks of the same
    process wait for each other as well as processes sharing the state directory. The wait is
    bounded by the timeout, if any - ``TimeoutError`` is raised then, by entering the context
    only - and by cancellation, the descriptor is closed then.
    """
    async with locked(
        root.lock,
        timeout=timeout,
        unavailable=lambda exc: ClaudeCodeUnavailable(
            f"Claude Code could not lock its session: {exc.strerror or type(exc).__name__}"
        ),
    ):
        yield


async def prepare_session_root(
    root: ClaudeCodeSessionRoot,
    /,
) -> None:
    """Create the shared directories of a session root, warns about what needs attention."""
    with unavailable_on_os_error("Claude Code could not prepare its session state"):
        await asyncio.to_thread(root.prepare)
        if await asyncio.to_thread(root.open_to_others):
            ctx.log_warning(
                f"The Claude Code state directory {root.state_directory} is accessible by its"
                " group or others, sessions of its runs are only isolated by their own"
                " directories"
            )


@asynccontextmanager
async def private_temporary(
    prefix: str,
    failure: str,
    /,
) -> AsyncGenerator[TemporaryDirectory]:
    # a directory of its own within the one the sandbox hides, removed by its scope only - its
    # path is canonical, which avoids hidden symlink traversal under the read denial of the parent
    async with AsyncExitStack() as stack:
        with unavailable_on_os_error(failure):
            parent: Path = await asyncio.to_thread(private_parent)
            directory: TemporaryDirectory = await stack.enter_async_context(
                TemporaryDirectory.prepared(prefix=prefix, parent=parent)
            )

        yield directory
