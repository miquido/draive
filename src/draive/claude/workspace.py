import asyncio
import os
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Final, final

from haiway import Missing, State, TemporaryDirectory

from draive.claude._storage import (
    ClaudeCodeSessionRoot,
    parent_path,
    private_temporary,
    unavailable_on_os_error,
)
from draive.claude.config import ClaudeCodeConfig
from draive.claude.credentials import ClaudeCodeLocalLogin
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.claude.login import ClaudeCodeLoginStore, login_links, login_protected, login_store
from draive.utils._files import private_directory
from draive.utils._tasks import completed

__all__ = (
    "CREDENTIALS_FILE",
    "LAUNCH_PREFIX",
    "ClaudeCodeWorkspace",
)

# the file Claude Code keeps a login in within its configuration directory when nothing points
# it elsewhere - never one of the run, a local login is reached in its own store
CREDENTIALS_FILE: Final[str] = ".credentials.json"
# name prefix of the launch directories, all of them within the private directory of the user
LAUNCH_PREFIX: Final[str] = "launch-"

_CLAUDE_TEMPORARY: Final[str] = "/claude-"
_TEMPORARY_LIMIT: Final[int] = 44  # of Claude Code, longer paths are not used
_PREPARATION_FAILED: Final[str] = "Claude Code could not prepare its directories"


@final
class ClaudeCodeRunDirectories(State):
    """Directories of a session run, outside of its root.

    Attributes
    ----------
    temporary
        Directory of the temporary files of the process.
    """

    temporary: str


@final
class ClaudeCodeWorkspace(State):
    """Directories of a Claude Code run.

    Attributes
    ----------
    root
        Directory holding the private ones.
    directory
        Working directory of the process.
    launch
        Directory of the files handed to the process and their only owner, removed with the scope of
        ``prepare``. It is private to the run, within the private directory of the user which
        the sandbox hides and never allows, outside of the root.
    runs
        Directory holding the roots of all runs - the sessions or the private directory of the
        user, which the sandbox of ``Bash`` hides except for the root of this run.
    sandbox_temporary
        Short directory of the temporary files of sandboxed ``Bash``, when it is sandboxed.
    run_directories
        The temporary directory of a session run, within the private directory of the user which
        the sandbox hides - short, as the sockets of the sandbox are created within it. The
        ``tmp`` directory of the root when not set.
    login
        Store of the local login of the run, its home links what Claude Code needs of it while
        the scope of ``prepare`` lasts, see ``ClaudeCodeLocalLogin``.
    """

    @classmethod
    @asynccontextmanager
    async def prepare(
        cls,
        config: ClaudeCodeConfig,
        session: ClaudeCodeSessionRoot | None,
        /,
        *,
        login: ClaudeCodeLocalLogin | None = None,
    ) -> AsyncGenerator[ClaudeCodeWorkspace]:
        """Prepare the directories of a run.

        Runs without a session get private directories removed after the run, within a directory
        of the user shared by all of them, runs with a session live within its root in the state
        directory of the sessions and are kept. Every run gets a launch directory of its own,
        removed after it - a workspace is meant for one run. Every session gets
        directories of its own, nothing is shared with other threads or agents. The home of the
        run gets the links of the login, removed on exit while they point where they were put -
        a home without a login keeps none, also none an earlier run of the session left.

        Parameters
        ----------
        config
            Configuration of the run.
        session
            Place of the session of the run within the state directory, when it is a part of
            sessions.
        login
            Local login of the run, its store is resolved once - see ``ClaudeCodeLocalLogin``.

        Yields
        ------
        ClaudeCodeWorkspace
            Prepared directories.

        Raises
        ------
        ClaudeCodeUnavailable
            When the directories or the links of the login can not be created, or the store of
            the login is not an absolute path - ``CLAUDE_CONFIG_DIR`` of the environment.
        ValueError
            When the configured working directory does not exist.
        """
        store: ClaudeCodeLoginStore | None = None if login is None else login_store(login)
        if session is not None:
            async with private_temporary(LAUNCH_PREFIX, _PREPARATION_FAILED) as launch:
                prepared_session: ClaudeCodeWorkspace = await _prepared(
                    session.directory, config.directory, runs=session.runs, launch=launch
                )
                async with (
                    private_temporary("tmp-", _PREPARATION_FAILED) as temporary,
                    _sandbox_temporary(config) as short,
                    login_links(store, prepared_session.home),
                ):
                    yield prepared_session.updating(
                        login=store,
                        sandbox_temporary=short,
                        run_directories=ClaudeCodeRunDirectories(temporary=str(temporary.path)),
                    )

            return

        async with (
            private_temporary("run-", _PREPARATION_FAILED) as root,
            private_temporary(LAUNCH_PREFIX, _PREPARATION_FAILED) as launch,
        ):
            with unavailable_on_os_error(_PREPARATION_FAILED):
                # waited for also when cancelled - a thread still creating within the root would
                # recreate it once the scope removed it
                prepared: ClaudeCodeWorkspace = await completed(
                    asyncio.create_task(
                        asyncio.to_thread(
                            partial(
                                _prepare_run_directories,
                                root.path,
                                config.directory,
                                parent_path(),
                                launch,
                            )
                        )
                    )
                )

            async with (
                _sandbox_temporary(config) as short,
                login_links(store, prepared.home),
            ):
                yield prepared.updating(login=store, sandbox_temporary=short)

    root: str
    directory: str
    launch: TemporaryDirectory
    runs: str
    sandbox_temporary: str | Missing = Missing
    run_directories: ClaudeCodeRunDirectories | Missing = Missing
    login: ClaudeCodeLoginStore | None = None

    @property
    def protected(self) -> Sequence[str]:
        """Directories of the user the run never reads, the ones of its login - denied to the
        sandbox of ``Bash`` and to the file tools."""
        return () if self.login is None else login_protected(self.login)

    @property
    def home(self) -> str:
        """Private home of the process."""
        return str(ClaudeCodeWorkspace.home_of(Path(self.root)))

    @staticmethod
    def home_of(
        root: Path,
        /,
    ) -> Path:
        """Private home of the process within the root of a run.

        Parameters
        ----------
        root
            Directory holding the private ones.

        Returns
        -------
        Path
            Home of the process, the links of a local login are within it.
        """
        return root / "home"

    @property
    def shell_home(self) -> str:
        """Private home of the sandboxed commands, the only home they can write."""
        return str(Path(self.root) / "shell-home")

    @property
    def config_directory(self) -> str:
        """Configuration directory of Claude Code, it holds the sessions."""
        return str(ClaudeCodeWorkspace.configuration_of(Path(self.root)))

    @staticmethod
    def configuration_of(
        root: Path,
        /,
    ) -> Path:
        """Configuration directory of Claude Code within the root of a run.

        Parameters
        ----------
        root
            Directory holding the private ones.

        Returns
        -------
        Path
            Directory holding the sessions of Claude Code.
        """
        return root / "claude"

    @staticmethod
    def has_transcript(
        config_directory: Path,
        session_id: str,
        /,
    ) -> bool:
        """Check synchronously if a configuration directory holds the transcript of a session.

        Parameters
        ----------
        config_directory
            Configuration directory of Claude Code.
        session_id
            Identifier of the session.

        Returns
        -------
        bool
            Whether the session has a stored transcript.
        """
        # sessions are stored by Claude Code as `projects/<project>/<session id>.jsonl`
        return any((config_directory / "projects").glob(f"*/{session_id}.jsonl"))

    @property
    def temporary_directory(self) -> str:
        """Directory of temporary files."""
        if self.run_directories is Missing:
            return str(Path(self.root) / "tmp")

        return self.run_directories.temporary

    @property
    def launch_directory(self) -> str:
        """Directory of the files handed to the process, the sandbox never reads it."""
        return str(self.launch.path)

    async def has_session(
        self,
        session_id: str,
        /,
    ) -> bool:
        """Check if Claude Code stored a session, whether it finished or not.

        The transcript of a session is written while it runs, so also a run which was interrupted
        or failed leaves a session which has to be resumed - it can not be started again.

        Parameters
        ----------
        session_id
            Identifier of the session.

        Returns
        -------
        bool
            Whether the session has a stored transcript.
        """
        return await asyncio.to_thread(
            ClaudeCodeWorkspace.has_transcript, Path(self.config_directory), session_id
        )

    async def reaches_user_agents(self) -> bool:
        """Check if project settings of the run would load the subagents of the user.

        Claude Code loads the subagents of the ``.claude`` directory of every parent of the
        working directory up to its git repository, which reaches ``~/.claude/agents`` of the
        user when the working directory is within the home and outside of a repository below it.

        Returns
        -------
        bool
            Whether the user has subagents which the run would load.
        """
        return await asyncio.to_thread(_reaches_user_agents, self.directory)


@asynccontextmanager
async def _sandbox_temporary(
    config: ClaudeCodeConfig,
    /,
) -> AsyncGenerator[str | Missing]:
    # sandboxed `Bash` uses its temporary directory of `CLAUDE_CODE_TMPDIR` only when the joined
    # path is short, and silently falls back to a `/tmp` one shared with everyone otherwise
    if not config.sandboxes_bash:
        yield Missing
        return

    # all of them within a directory of the user, which the sandbox hides - their owner is the
    # same, so only the sandbox keeps the runs apart
    async with private_temporary(
        "", "Claude Code could not prepare temporary files of its sandbox"
    ) as directory:
        path: str = str(directory.path)
        if len(path) + len(_CLAUDE_TEMPORARY) + len(str(os.getuid())) > _TEMPORARY_LIMIT:
            raise ClaudeCodeUnavailable(
                "the temporary directory of the sandbox is too long for Claude Code,"
                " it would use a directory shared with other runs"
            )

        yield path


def _reaches_user_agents(
    directory: str,
    /,
) -> bool:
    home: Path = Path(os.path.realpath(os.path.expanduser("~")))
    if not (home / ".claude" / "agents").is_dir():
        return False

    working: Path = Path(os.path.realpath(directory))
    if not working.is_relative_to(home):
        return False

    # a repository below the home ends the walk before it
    below_home: list[Path] = [
        parent
        for parent in (working, *working.parents)
        if parent != home and parent.is_relative_to(home)
    ]
    return not any((parent / ".git").exists() for parent in below_home)


async def _prepared(
    root: Path,
    directory: str | Missing,
    /,
    *,
    runs: Path,
    launch: TemporaryDirectory,
) -> ClaudeCodeWorkspace:
    with unavailable_on_os_error(_PREPARATION_FAILED):
        return await asyncio.to_thread(
            partial(_prepare_session_directories, root, directory, runs, launch)
        )


def _prepare_run_directories(
    root: Path,
    directory: str | Missing,
    runs: Path,
    launch: TemporaryDirectory,
    /,
) -> ClaudeCodeWorkspace:
    workspace: ClaudeCodeWorkspace = _prepare_session_directories(root, directory, runs, launch)
    private_directory(Path(workspace.temporary_directory))
    return workspace


def _prepare_session_directories(
    root: Path,
    directory: str | Missing,
    runs: Path,
    launch: TemporaryDirectory,
    /,
) -> ClaudeCodeWorkspace:
    working: Path
    if directory is Missing:
        working = root / "workspace"

    else:
        working = Path(directory).resolve()
        if not working.is_dir():
            raise ValueError(f"Claude Code directory '{directory}' has to be an existing directory")

    workspace: ClaudeCodeWorkspace = ClaudeCodeWorkspace(
        root=str(root),
        directory=str(working),
        launch=launch,
        runs=str(runs),
    )
    for path in (
        workspace.root,
        workspace.home,
        workspace.shell_home,
        workspace.config_directory,
    ):
        private_directory(Path(path))

    private_directory(working)
    return workspace
