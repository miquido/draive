import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, final
from uuid import UUID, uuid4

from haiway import State, Verifier, ctx

from draive.claude._storage import ClaudeCodeSessionRoot, unavailable_on_os_error
from draive.claude.exceptions import (
    ClaudeCodeSessionBusy,
    ClaudeCodeSessionExists,
    ClaudeCodeSessionMissing,
    ClaudeCodeUnavailable,
)
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.utils._files import write_atomic
from draive.utils._sessions import (
    SessionFailures,
    SessionPlace,
    SessionStamp,
    delete_session,
    fork_session,
    listed_sessions,
    read_record,
    rebased,
    session_identifier,
    temporary_prefix,
)
from draive.utils._tasks import completed

__all__ = (
    "ClaudeCodeNewSession",
    "ClaudeCodeNoSession",
    "ClaudeCodeResumedSession",
    "ClaudeCodeSession",
    "ClaudeCodeSessionInfo",
    "ClaudeCodeSessions",
)


def _uuid(
    value: str,
) -> str:
    UUID(value)  # Claude Code accepts nothing else as a session identifier
    return value


def _directory(
    value: str,
) -> str:
    if not value.strip():
        raise ValueError("A state directory can not be empty")

    return value


@final
class ClaudeCodeNoSession(State):
    """The run leaves no session behind."""


@final
class ClaudeCodeNewSession(State):
    """The run starts the session of the given identifier.

    Attributes
    ----------
    identifier
        UUID of the session, Claude Code refuses to start a session which exists.
    """

    identifier: Annotated[str, Verifier(_uuid)]


@final
class ClaudeCodeResumedSession(State):
    """The run continues the stored session of the given identifier.

    Attributes
    ----------
    identifier
        UUID of the stored session.
    """

    identifier: Annotated[str, Verifier(_uuid)]


type ClaudeCodeSession = ClaudeCodeNoSession | ClaudeCodeNewSession | ClaudeCodeResumedSession


@final
class ClaudeCodeSessionInfo(State):
    """Record of a stored session.

    Attributes
    ----------
    agent_uri
        URI of the agent the session belongs to.
    thread
        Identifier of the thread of the agent.
    created
        When the first run of the session started, UTC.
    updated
        When the latest run of the session started, UTC.
    """

    agent_uri: str
    thread: UUID
    created: datetime
    updated: datetime


_FAILURES = SessionFailures(
    missing=ClaudeCodeSessionMissing,
    exists=ClaudeCodeSessionExists,
    busy=ClaudeCodeSessionBusy,
    unavailable=ClaudeCodeUnavailable,
)


def _info(
    stamp: SessionStamp,
    /,
) -> ClaudeCodeSessionInfo:
    return ClaudeCodeSessionInfo(
        agent_uri=stamp.agent_uri,
        thread=stamp.thread,
        created=stamp.created,
        updated=stamp.updated,
    )


async def record_session(
    root: ClaudeCodeSessionRoot,
    agent_uri: str,
    thread: UUID,
    /,
) -> None:
    """Write the record of a session, the lock of the session has to be held.

    The time of creation is kept when the session has a record already, the time of the update
    is the current one.
    """
    with unavailable_on_os_error("Claude Code could not record its session"):
        await completed(asyncio.create_task(asyncio.to_thread(_record, root, agent_uri, thread)))


def _record(
    root: ClaudeCodeSessionRoot,
    agent_uri: str,
    thread: UUID,
    /,
) -> None:
    content: Mapping[str, Any] | None = read_record(root.record)
    previous: SessionStamp | None = (
        None if content is None else SessionStamp.of(content, root.identifier)
    )
    write_atomic(
        root.record,
        json.dumps(SessionStamp.started(agent_uri, thread, previous).fields()),
        prefix=temporary_prefix("record"),
        durable=True,
    )


def _rebase(
    source: SessionPlace,
    destination: SessionPlace,
    temporary: Path,
    /,
) -> None:
    # the identifier of the session is a part of the names Claude Code derives from the paths
    # of the root - the project directory of its working directory, among others, which it
    # shortens when they are long - and of the paths and identifiers it stores. The identifiers
    # are UUIDs, which are replaced as a whole. Claude Code finds a transcript by its identifier
    # within any project directory
    config: Path = ClaudeCodeWorkspace.configuration_of(temporary)
    for link in (config, config / "projects"):
        if link.is_symlink():
            raise ClaudeCodeUnavailable("the configuration of the session is a link, not copied")

    rebased(
        config,
        source.identifier,
        destination.identifier,
        rewritten=lambda path: (
            (path.name == ".claude.json" and path.parent == config)
            or (path.suffix == ".jsonl" and path.is_relative_to(config / "projects"))
        ),
    )
    if not ClaudeCodeWorkspace.has_transcript(config, destination.identifier):
        raise ClaudeCodeUnavailable("the transcript of the session could not be moved to the fork")


@final
class ClaudeCodeSessions(State):
    """Memory of an agent kept by Claude Code, as the sessions of the threads of the agent.

    A thread continues the session it has with the whole context Claude Code had - tool use,
    compaction and prompt caching included.

    Attributes
    ----------
    state_directory
        Directory holding the sessions, their home and by default the working directory.
    """

    state_directory: Annotated[str, Verifier(_directory)]

    @staticmethod
    def identifier(
        agent_uri: str,
        thread: UUID,
        /,
    ) -> str:
        """Identifier of the Claude Code session of an agent thread.

        Sessions of different agents never share an identifier, even within the same thread,
        sessions of the same agent and thread always do.

        Parameters
        ----------
        agent_uri
            URI of the agent.
        thread
            Identifier of the thread.

        Returns
        -------
        str
            Session identifier, a UUID as Claude Code requires.
        """
        return session_identifier(agent_uri, thread)

    def root(
        self,
        agent_uri: str,
        thread: UUID,
        /,
    ) -> ClaudeCodeSessionRoot:
        """Place of the session of an agent thread within the state directory.

        Parameters
        ----------
        agent_uri
            URI of the agent.
        thread
            Identifier of the thread.

        Returns
        -------
        ClaudeCodeSessionRoot
            Directories and the lock of the session, the state directory is resolved once.
        """
        return ClaudeCodeSessionRoot(
            self.state_directory,
            ClaudeCodeSessions.identifier(agent_uri, thread),
        )

    async def threads(
        self,
        agent_uri: str | None = None,
        /,
    ) -> Sequence[ClaudeCodeSessionInfo]:
        """List the stored sessions, the most recently updated first.

        Records are read without taking the locks of the sessions, a record is only listed when
        it belongs to its own file - a copied or edited one is skipped with a warning.

        Parameters
        ----------
        agent_uri
            URI of the agent to list the sessions of, all agents when not given.

        Returns
        -------
        Sequence[ClaudeCodeSessionInfo]
            Records of the sessions.
        """
        stamps, rejected = await listed_sessions(
            ClaudeCodeSessionRoot.runs_of(self.state_directory),
            agent_uri,
            _FAILURES,
        )
        for name in rejected:
            ctx.log_warning(f"Skipped the invalid Claude Code session record {name}")

        return tuple(_info(stamp) for stamp in stamps)

    async def delete(
        self,
        agent_uri: str,
        thread: UUID,
        /,
        *,
        timeout: float = 30.0,
    ) -> None:
        """Delete the session of an agent thread, nothing happens when there is none.

        The root of the session is removed with the workspace and the transcripts in it, then
        its record. A configured working directory is never touched.

        Parameters
        ----------
        agent_uri
            URI of the agent.
        thread
            Identifier of the thread.
        timeout
            Seconds to wait for the lock of the session, which a running call holds.

        Raises
        ------
        ClaudeCodeSessionBusy
            When the lock is not released within the timeout.
        ClaudeCodeUnavailable
            When the storage fails.
        """
        await delete_session(
            self.root(agent_uri, thread).place,
            timeout=timeout,
            failures=_FAILURES,
        )

    async def fork(
        self,
        agent_uri: str,
        thread: UUID,
        /,
        *,
        into: UUID | None = None,
        timeout: float = 30.0,
    ) -> ClaudeCodeSessionInfo:
        """Continue the session of a thread as the session of another one of the same agent.

        The root of the session - its workspace, its transcript and its configuration - is
        copied, and the copy is renamed to belong to the new thread. The threads share what
        happened until now and diverge from there. A configured working directory is shared, it
        is never copied. The copy relies on the layout Claude Code stores its sessions in.
        A call cancelled after the fork was committed still raises ``CancelledError``, pass
        ``into`` to know the thread of the copy then.

        Parameters
        ----------
        agent_uri
            URI of the agent.
        thread
            Identifier of the thread to fork.
        into
            Identifier of the new thread, a random one when not given.
        timeout
            Seconds to wait for the locks of both sessions.

        Returns
        -------
        ClaudeCodeSessionInfo
            Record of the new session.

        Raises
        ------
        ClaudeCodeSessionMissing
            When the thread has no record or no transcript.
        ClaudeCodeSessionExists
            When the new thread has a session already.
        ClaudeCodeSessionBusy
            When a lock is not released within the timeout.
        ClaudeCodeUnavailable
            When the storage fails.
        """
        return _info(
            await fork_session(
                lambda identifier: ClaudeCodeSessionRoot(self.state_directory, identifier).place,
                agent_uri,
                thread,
                uuid4() if into is None else into,
                timeout=timeout,
                failures=_FAILURES,
                usable=lambda place, _: ClaudeCodeWorkspace.has_transcript(
                    ClaudeCodeWorkspace.configuration_of(place.root), place.identifier
                ),
                skipped=lambda place, path: False,
                adapt=_rebase,
            )
        )
