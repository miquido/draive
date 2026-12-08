import asyncio
import os
import tempfile
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Final, final

from haiway import Missing, State, ctx

from draive.claude._storage import (
    ClaudeCodeSessionRoot,
    private_directory,
    private_parent,
    unavailable_on_os_error,
)
from draive.claude.config import ClaudeCodeConfig
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.utils._files import remove_tree, removed
from draive.utils._tasks import threaded

__all__ = ("ClaudeCodeWorkspace",)

_CLAUDE_TEMPORARY: Final[str] = "/claude-"
_TEMPORARY_LIMIT: Final[int] = 44  # of Claude Code, longer paths are not used


@final
class ClaudeCodeRunDirectories(State):
    """Directories of a session run, outside of its root.

    Attributes
    ----------
    launch
        Directory of the files handed to the process.
    temporary
        Directory of the temporary files of the process.
    """

    launch: str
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
    runs
        Directory holding the roots of all runs - the sessions or the private directory of the
        user, which the sandbox of ``Bash`` hides except for the root of this run.
    sandbox_temporary
        Short directory of the temporary files of sandboxed ``Bash``, when it is sandboxed.
    run_directories
        The launch and the temporary directories of a session run, within the private directory
        of the user which the sandbox hides - the temporary one short, as the sockets of the
        sandbox are created within it. The ``launch`` and ``tmp`` directories of the root when
        not set.
    protected
        Directories of the user the run never reads, i.e. the configuration directory of a
        local login - denied to the sandbox of ``Bash`` and to the file tools.
    """

    @classmethod
    @asynccontextmanager
    async def prepare(
        cls,
        config: ClaudeCodeConfig,
        session: ClaudeCodeSessionRoot | None,
        /,
        *,
        protected: Sequence[str] = (),
    ) -> AsyncGenerator[ClaudeCodeWorkspace]:
        """Prepare the directories of a run.

        Runs without a session get private directories removed after the run, within a directory
        of the user shared by all of them, runs with a session live within its root in the state
        directory of the sessions and are kept. Every session gets directories of its own,
        nothing is shared with other threads or agents.

        Parameters
        ----------
        config
            Configuration of the run.
        session
            Place of the session of the run within the state directory, when it is a part of
            sessions.
        protected
            Directories of the user the run never reads, see ``ClaudeCodeWorkspace``.

        Yields
        ------
        ClaudeCodeWorkspace
            Prepared directories.

        Raises
        ------
        ClaudeCodeUnavailable
            When the directories can not be created.
        ValueError
            When the configured working directory does not exist.
        """
        if session is not None:
            prepared_session: ClaudeCodeWorkspace = await _prepared(
                session.directory, config.directory, runs=session.runs
            )
            async with (
                _private_directory("launch-") as launch,
                _private_directory("tmp-") as temporary,
                _sandbox_temporary(config) as short,
            ):
                yield prepared_session.updating(
                    protected=protected,
                    sandbox_temporary=short,
                    run_directories=ClaudeCodeRunDirectories(launch=launch, temporary=temporary),
                )

            return

        with unavailable_on_os_error("Claude Code could not prepare its directories"):
            prepared: ClaudeCodeWorkspace = await threaded(
                partial(_create_run, config.directory),
                cleanup=_remove_run,
            )

        try:
            async with _sandbox_temporary(config) as short:
                yield prepared.updating(protected=protected, sandbox_temporary=short)

        finally:
            if not await removed(Path(prepared.root)):
                ctx.log_warning(
                    f"Claude Code could not remove its temporary directory {prepared.root}"
                )

    root: str
    directory: str
    runs: str
    sandbox_temporary: str | Missing = Missing
    run_directories: ClaudeCodeRunDirectories | Missing = Missing
    protected: Sequence[str] = ()

    @property
    def home(self) -> str:
        """Private home of the process."""
        return str(Path(self.root) / "home")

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
        if self.run_directories is Missing:
            return str(Path(self.root) / "launch")

        return self.run_directories.launch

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
async def _private_directory(
    prefix: str,
    /,
) -> AsyncGenerator[str]:
    with unavailable_on_os_error("Claude Code could not prepare its directories"):
        path: str = await threaded(partial(_make_private_directory, prefix), cleanup=_remove_path)

    try:
        yield path

    finally:
        if not await removed(Path(path)):
            ctx.log_warning(f"Claude Code could not remove its temporary directory {path}")


def _make_private_directory(
    prefix: str,
    /,
) -> str:
    # a directory of its own within the one the sandbox hides, never allowed to it unless the
    # run owns it - short, Claude Code creates the sockets of its Linux sandbox within the
    # temporary directory of its process and the path of a unix socket is limited to ~100 bytes
    return os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=private_parent()))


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

    with unavailable_on_os_error("Claude Code could not prepare temporary files of its sandbox"):
        # Canonical paths avoid hidden symlink traversal under the root read denial.
        path: str = await threaded(_short_temporary, cleanup=_remove_path)

    try:
        if len(path) + len(_CLAUDE_TEMPORARY) + len(str(os.getuid())) > _TEMPORARY_LIMIT:
            raise ClaudeCodeUnavailable(
                "the temporary directory of the sandbox is too long for Claude Code,"
                " it would use a directory shared with other runs"
            )

        yield path

    finally:
        if not await removed(Path(path)):
            ctx.log_warning(f"Claude Code could not remove its temporary directory {path}")


def _short_temporary() -> str:
    # all of them within a directory of the user, which the sandbox hides - their owner is the
    # same, so only the sandbox keeps the runs apart
    return os.path.realpath(tempfile.mkdtemp(prefix="", dir=private_parent()))


def _remove_path(
    path: str,
    /,
) -> None:
    remove_tree(Path(path))


def _create_run(
    directory: str | Missing,
    /,
) -> ClaudeCodeWorkspace:
    parent: Path = private_parent()
    root: Path = Path(tempfile.mkdtemp(prefix="run-", dir=parent)).resolve()  # owned from here on
    try:
        return _prepare_run_directories(root, directory, parent)

    except BaseException:
        remove_tree(root)
        raise


def _remove_run(
    workspace: ClaudeCodeWorkspace,
    /,
) -> None:
    remove_tree(Path(workspace.root))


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
) -> ClaudeCodeWorkspace:
    with unavailable_on_os_error("Claude Code could not prepare its directories"):
        return await asyncio.to_thread(partial(_prepare_session_directories, root, directory, runs))


def _prepare_run_directories(
    root: Path,
    directory: str | Missing,
    runs: Path,
    /,
) -> ClaudeCodeWorkspace:
    workspace: ClaudeCodeWorkspace = _prepare_session_directories(root, directory, runs)
    private_directory(Path(workspace.temporary_directory))
    return workspace


def _prepare_session_directories(
    root: Path,
    directory: str | Missing,
    runs: Path,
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
