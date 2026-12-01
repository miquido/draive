import asyncio
import os
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import final

from haiway import Missing, State, ctx

from draive.claude._completion import completed
from draive.claude._storage import ClaudeCodeSessionRoot, private_directory, remove_tree
from draive.claude.config import ClaudeCodeConfig
from draive.claude.exceptions import ClaudeCodeUnavailable

__all__ = ("ClaudeCodeWorkspace",)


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
        Directory holding the roots of all sessions, when the run is a part of them.
    """

    @classmethod
    @asynccontextmanager
    async def prepare(
        cls,
        config: ClaudeCodeConfig,
        session: ClaudeCodeSessionRoot | None,
        /,
    ) -> AsyncGenerator[ClaudeCodeWorkspace]:
        """Prepare the directories of a run.

        Runs without a session get private temporary directories removed after the run, runs
        with one live within its root in the state directory of the sessions and are kept.
        Every session gets directories of its own, nothing is shared with other threads or
        agents.

        Parameters
        ----------
        config
            Configuration of the run.
        session
            Place of the session of the run within the state directory, when it is a part of
            sessions.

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
            yield await _prepared(session.directory, config.directory, runs=session.runs)
            return

        root: str = tempfile.mkdtemp(prefix="draive-claude-")  # owned from here on
        try:
            prepared: ClaudeCodeWorkspace = await _prepared(Path(root), config.directory)

        except BaseException:
            await completed(asyncio.create_task(asyncio.to_thread(remove_tree, Path(root))))
            raise

        try:
            yield prepared

        finally:
            if not await completed(asyncio.create_task(asyncio.to_thread(remove_tree, Path(root)))):
                ctx.log_warning(f"Claude Code could not remove its temporary directory {root}")

    root: str
    directory: str
    runs: str | Missing = Missing

    @property
    def home(self) -> str:
        """Private home of the process."""
        return str(Path(self.root) / "home")

    @property
    def config_directory(self) -> str:
        """Configuration directory of Claude Code, it holds the sessions."""
        return str(Path(self.root) / "claude")

    @property
    def temporary_directory(self) -> str:
        """Directory of temporary files."""
        return str(Path(self.root) / "tmp")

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
        return await asyncio.to_thread(_transcript_exists, self.config_directory, session_id)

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


def _transcript_exists(
    config_directory: str,
    session_id: str,
    /,
) -> bool:
    # sessions are stored by Claude Code as `projects/<project>/<session id>.jsonl`
    return any(Path(config_directory, "projects").glob(f"*/{session_id}.jsonl"))


async def _prepared(
    root: Path,
    directory: str | Missing,
    /,
    *,
    runs: Path | None = None,
) -> ClaudeCodeWorkspace:
    try:
        return await asyncio.to_thread(_prepare_directories, root, directory, runs)

    except OSError as exc:
        raise ClaudeCodeUnavailable(
            f"Claude Code could not prepare its directories: {exc.strerror}"
        ) from None


def _prepare_directories(
    root: Path,
    directory: str | Missing,
    runs: Path | None,
    /,
) -> ClaudeCodeWorkspace:
    working: Path
    if directory is Missing:
        working = root / "workspace"

    else:
        working = Path(directory)
        if not working.is_dir():
            raise ValueError(f"Claude Code directory '{directory}' has to be an existing directory")

    workspace: ClaudeCodeWorkspace = ClaudeCodeWorkspace(
        root=str(root),
        directory=str(working),
        runs=Missing if runs is None else str(runs),
    )
    for path in (
        workspace.root,
        workspace.home,
        workspace.config_directory,
        workspace.temporary_directory,
    ):
        private_directory(Path(path))

    private_directory(working)
    return workspace
