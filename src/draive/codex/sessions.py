import asyncio
import fnmatch
import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, NamedTuple, final
from uuid import UUID, uuid4

from haiway import State, Verifier, ctx

from draive.codex._commit import Commit, discard_outcome
from draive.codex._wire import SessionThread, parsed
from draive.codex.exceptions import (
    CodexSessionBusy,
    CodexSessionExists,
    CodexSessionMissing,
    CodexUnavailable,
)
from draive.utils._deadline import Deadline
from draive.utils._files import locked, private_directory, write_atomic
from draive.utils._sessions import (
    SessionFailures,
    SessionPlace,
    SessionStamp,
    delete_session,
    fork_session,
    listed_sessions,
    read_record_strict,
    rebased,
    session_identifier,
    temporary_prefix,
)
from draive.utils._tasks import completed, unwound
from draive.utils._validation import nonempty

__all__ = ("CodexSession", "CodexSessionInfo", "CodexSessions")


@final
class CodexSession(State):
    """Persistence location and verified identity of one Draive conversation.

    Attributes
    ----------
    state_directory : str
        Dedicated directory holding the adapter's persistent state.
    agent_uri : str
        Identity URI of the agent.
    thread : UUID
        Draive conversation identifier. Normally prepared by ``codex_agent``.

    Raises
    ------
    ValidationError
        When the state directory or the agent URI is empty.
    """

    state_directory: Annotated[str, Verifier(nonempty)]
    agent_uri: Annotated[str, Verifier(nonempty)]
    thread: UUID

    @property
    def identifier(self) -> UUID:
        """Stable UUID of the agent and thread pair, the mapping key and not Codex's thread ID."""
        return UUID(CodexSessions.identifier(self.agent_uri, self.thread))


@final
class CodexSessionInfo(State):
    """Record of a stored session.

    Attributes
    ----------
    agent_uri : str
        Identity URI of the agent the session belongs to.
    thread : UUID
        Draive conversation identifier.
    created : datetime
        When the first run of the session started, UTC.
    updated : datetime
        When the latest run of the session started, UTC.
    """

    agent_uri: str
    thread: UUID
    created: datetime
    updated: datetime


_FAILURES = SessionFailures(
    missing=CodexSessionMissing,
    exists=CodexSessionExists,
    busy=CodexSessionBusy,
    unavailable=CodexUnavailable,
)

_SKIPPED_ROOT_DIRECTORIES = frozenset(("tmp", "shell-tmp"))


def _rebase(source: SessionPlace, destination: SessionPlace, temporary: Path) -> None:
    # the native home holds the paths of the root - rollouts record the working directory, among
    # others - and the root of a session contains its identifier: the text of the copy is
    # rewritten to belong to the destination
    home = temporary / "codex"
    if home.is_symlink():
        raise CodexUnavailable("the native home of the session is a link, not copied")
    if home.is_dir():
        rebased(home, source.identifier, destination.identifier, rewritten=lambda path: True)


def _info(stamp: SessionStamp) -> CodexSessionInfo:
    return CodexSessionInfo(
        agent_uri=stamp.agent_uri,
        thread=stamp.thread,
        created=stamp.created,
        updated=stamp.updated,
    )


def _forkable(content: Mapping[str, Any]) -> bool:
    # a thread which started and is not waiting for its first turn context
    thread = parsed(SessionThread, content)
    return thread is not None and bool(thread.thread_id) and not thread.pending


def _skipped(root: Path, path: Path) -> bool:
    # temporary directories of the root only, the workspace may have its own; the local
    # database of the native home holds the absolute path of its rollout - it is rebuilt from
    # the rollout files by the thread which finds none
    if path.parent == root:
        return path.name in _SKIPPED_ROOT_DIRECTORIES
    return path.parent == root / "codex" and fnmatch.fnmatch(path.name, "*.sqlite*")


@final
class CodexSessions(State):
    """Persistent native Codex threads, serialized per agent and Draive thread.

    Attributes
    ----------
    state_directory : str
        Dedicated persistent directory holding native state, per-thread private
        workspaces and thread mappings. Replicas resuming the same thread must share
        this directory and support its filesystem locks. Calls for the same agent and
        Draive thread are serialized; unrelated threads have separate workspaces.

    Raises
    ------
    ValidationError
        When the directory is empty or contains only whitespace.
    """

    state_directory: Annotated[str, Verifier(nonempty)]

    @staticmethod
    def identifier(agent_uri: str, thread: UUID, /) -> str:
        """Derive a stable mapping key for an agent thread.

        Parameters
        ----------
        agent_uri : str
            Agent identity URI.
        thread : UUID
            Draive conversation identifier.

        Returns
        -------
        str
            Filesystem-safe mapping key, distinct from Codex's assigned thread ID.
        """
        return session_identifier(agent_uri, thread)

    async def threads(self, agent_uri: str | None = None, /) -> Sequence[CodexSessionInfo]:
        """List the stored sessions, the most recently updated first.

        Records are read without taking the locks of the sessions, a record is only listed when
        it belongs to its own file - a copied or edited one is skipped with a warning.

        Parameters
        ----------
        agent_uri : str | None, default=None
            Identity URI of the agent to list the sessions of, all agents when not given.

        Returns
        -------
        Sequence[CodexSessionInfo]
            Records of the sessions.
        """
        stamps, rejected = await listed_sessions(
            threads_directory(Path(self.state_directory).expanduser().resolve()),
            agent_uri,
            _FAILURES,
        )
        for name in rejected:
            ctx.log_warning(f"Skipped the invalid Codex session record {name}")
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

        The root of the session is removed with its native home and managed workspace, then its
        record. A configured working directory is never touched.

        Parameters
        ----------
        agent_uri : str
            Identity URI of the agent.
        thread : UUID
            Draive conversation identifier.
        timeout : float, default=30.0
            Seconds to wait for the lock of the session, which a running call holds.

        Raises
        ------
        ValueError
            When the timeout is negative or not finite.
        CodexSessionBusy
            When the lock is not released within the timeout.
        CodexUnavailable
            When the storage fails.
        """
        if not isfinite(timeout) or timeout < 0:
            raise ValueError("Timeout has to be finite and not negative")

        await delete_session(
            session_place(
                Path(self.state_directory).expanduser().resolve(),
                CodexSessions.identifier(agent_uri, thread),
            ),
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
    ) -> CodexSessionInfo:
        """Continue the session of a thread as the session of another one of the same agent.

        The root of the session is copied - its native home with the rollout files and its
        managed workspace - and the new thread continues the same native Codex thread. The local
        database and the temporary directories are not copied, Codex rebuilds the database from
        the rollout, and the text of the copied home is rewritten to point at the root of the
        new thread. A configured working directory is shared, it is never copied. A call
        cancelled after the fork was committed still raises ``CancelledError``, pass ``into``
        to know the thread of the copy then.

        Parameters
        ----------
        agent_uri : str
            Identity URI of the agent.
        thread : UUID
            Draive conversation identifier to fork.
        into : UUID | None, default=None
            Identifier of the new thread, a random one when not given.
        timeout : float, default=30.0
            Seconds to wait for the locks of both sessions.

        Returns
        -------
        CodexSessionInfo
            Record of the new session.

        Raises
        ------
        CodexSessionMissing
            When the thread has no record or its native thread did not start.
        ValueError
            When the timeout is negative or not finite.
        CodexSessionExists
            When the new thread has a session already.
        CodexSessionBusy
            When a lock is not released within the timeout.
        CodexUnavailable
            When the storage fails.
        """
        if not isfinite(timeout) or timeout < 0:
            raise ValueError("Timeout has to be finite and not negative")

        base = Path(self.state_directory).expanduser().resolve()
        return _info(
            await fork_session(
                lambda identifier: session_place(base, identifier),
                agent_uri,
                thread,
                uuid4() if into is None else into,
                timeout=timeout,
                failures=_FAILURES,
                usable=lambda place, content: _forkable(content),
                skipped=lambda place, path: _skipped(place.root, path),
                adapt=_rebase,
            )
        )


@asynccontextmanager
async def session_lock(root: Path, key: str, *, deadline: Deadline) -> AsyncGenerator[Path]:
    place = session_place(root, key)
    await bounded_private_directory(place.record.parent, deadline=deadline)
    timeout = _remaining(deadline)  # before opening, so an expired deadline owns no descriptor
    async with locked(
        place.lock,
        unavailable=lambda exc: exc,  # unchanged, the callers translate it
        timeout=timeout,
    ):
        yield place.record


def threads_directory(base: Path) -> Path:
    return base / "threads"


def session_place(base: Path, key: str) -> SessionPlace:
    UUID(key)  # mapping keys cannot contain path components
    record = threads_directory(base) / f"{key}.json"
    return SessionPlace(key, base / "runs" / key, record, record.with_suffix(".lock"))


def _remaining(deadline: Deadline) -> float:
    if deadline.expired():
        raise TimeoutError("Codex session deadline expired")
    return deadline.remaining()


async def bounded_private_directory(directory: Path, *, deadline: Deadline) -> None:
    # directories owned by Draive stay private even when they already existed
    await _bounded(partial(_private_leaf, directory), deadline=deadline)


async def bounded_missing_private_levels(directory: Path, *, deadline: Deadline) -> None:
    await _bounded(partial(private_directory, directory), deadline=deadline)


def _private_leaf(directory: Path) -> None:
    private_directory(directory)
    directory.chmod(0o700)


async def _bounded(work: Callable[[], None], *, deadline: Deadline) -> None:
    # worker threads cannot be interrupted and nothing guards a late write, the work is
    # waited for past the deadline and when cancelled too, the timeout is reported after it
    timeout = _remaining(deadline)
    working: asyncio.Task[None] = asyncio.create_task(asyncio.to_thread(work))
    # what fails past the deadline is of no concern, the timeout is reported
    working.add_done_callback(discard_outcome)
    try:
        await asyncio.wait_for(asyncio.shield(working), timeout=timeout)
    finally:
        await unwound(working)


@final
class SessionRecord(NamedTuple):
    identifier: str
    pending: bool
    stamp: SessionStamp | None


async def read_session(
    path: Path,
    *,
    tools_hash: str,
    instructions_hash: str,
    deadline: Deadline,
) -> SessionRecord | None:
    record = await _read_record(path, deadline=deadline)
    if record is None:
        return None
    thread = parsed(SessionThread, record)
    if thread is None or not thread.thread_id:
        raise ValueError("The stored Codex thread mapping is invalid")
    if thread.tools_hash != tools_hash:
        raise ValueError("Codex session tools changed; start a new Draive thread")
    if thread.instructions_hash != instructions_hash:
        raise ValueError("Codex session instructions changed; start a new Draive thread")
    return SessionRecord(
        thread.thread_id,
        thread.pending,
        SessionStamp.of(record, path.stem),
    )


async def _read_record(path: Path, *, deadline: Deadline) -> Mapping[str, Any] | None:
    timeout = _remaining(deadline)  # before the worker exists, an expired deadline starts nothing
    try:
        return await asyncio.wait_for(asyncio.to_thread(read_record_strict, path), timeout=timeout)
    except ValueError:
        raise ValueError("The stored Codex thread mapping is invalid") from None


async def save_session(
    path: Path,
    identifier: str,
    *,
    tools_hash: str,
    instructions_hash: str,
    stamp: SessionStamp,
    pending: bool = False,
    deadline: Deadline,
) -> None:
    timeout = _remaining(deadline)  # before the worker exists, an expired deadline starts nothing
    commit = Commit()
    writing = asyncio.create_task(
        asyncio.to_thread(
            _save_session, path, identifier, tools_hash, instructions_hash, pending, stamp, commit
        )
    )
    try:
        done, _ = await asyncio.wait((writing,), timeout=timeout)
    except asyncio.CancelledError:
        # a cancelled caller still gets a consistent record, waited for by the caller itself:
        # a child task could be cancelled before it starts, releasing the session too early
        with suppress(Exception):
            await completed(writing)
        raise
    if not done:
        if commit.abandon():
            # the worker can no longer replace the record, which belongs to the next
            # holder of the session lock once this one is released
            writing.add_done_callback(discard_outcome)
            raise TimeoutError("Codex session deadline expired while saving the thread mapping")
        with suppress(Exception):  # replacing right now, the result is read below
            await completed(writing)
    writing.result()


def _save_session(
    path: Path,
    identifier: str,
    tools_hash: str,
    instructions_hash: str,
    pending: bool,
    stamp: SessionStamp,
    commit: Commit,
) -> None:
    # an abandoned write replaces nothing, its caller has given up on it already
    write_atomic(
        path,
        json.dumps(
            {
                "thread_id": identifier,
                "tools_hash": tools_hash,
                "instructions_hash": instructions_hash,
                "pending": pending,
                **stamp.fields(),
            }
        ),
        prefix=temporary_prefix("thread"),
        durable=True,
        replace=commit.replace,
    )
