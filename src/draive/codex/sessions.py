import asyncio
import fcntl
import json
import os
import tempfile
import threading
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, cast, final
from uuid import NAMESPACE_URL, UUID, uuid5

from haiway import State, Verifier

from draive.codex._completion import completed

__all__ = ("CodexSession", "CodexSessions")


def _directory(value: str) -> str:
    if not value.strip():
        raise ValueError("A session directory cannot be empty")
    return value


@final
class CodexSession(State):
    """Persistence location and verified identity of one Draive conversation.

    Attributes
    ----------
    state_directory : str
        Dedicated directory holding the adapter's persistent state.
    identifier : UUID
        Stable UUID identifying one agent and Draive thread pair. This is the mapping
        key, not Codex's assigned thread ID. Normally prepared by ``codex_agent``.

    Raises
    ------
    ValidationError
        When the state directory is empty or the identifier is not a UUID.
    """

    state_directory: Annotated[str, Verifier(_directory)]
    identifier: UUID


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

    state_directory: Annotated[str, Verifier(_directory)]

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
        return str(uuid5(NAMESPACE_URL, f"{agent_uri}#{thread}"))


@asynccontextmanager
async def session_lock(
    root: Path, key: str, *, deadline: float | None = None
) -> AsyncGenerator[Path]:
    UUID(key)  # mapping keys cannot contain path components
    mapping = root / "threads" / f"{key}.json"
    await bounded_mkdir(mapping.parent, deadline=deadline)
    timeout = _remaining(deadline)  # before opening, so an expired deadline owns no descriptor
    opening = asyncio.create_task(
        asyncio.to_thread(
            os.open,
            mapping.with_suffix(".lock"),
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
    )
    try:
        done, _ = await asyncio.wait((opening,), timeout=timeout)
    except asyncio.CancelledError:
        opening.add_done_callback(_close_opened)
        raise
    if not done:
        opening.add_done_callback(_close_opened)
        raise TimeoutError("Codex session deadline expired during lock setup")
    descriptor = opening.result()
    try:
        await asyncio.wait_for(_acquire(descriptor), timeout=_remaining(deadline))
        yield mapping
    finally:
        os.close(descriptor)


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError("Codex session deadline expired")
    return remaining


async def bounded_mkdir(directory: Path, *, deadline: float | None, private: bool = True) -> None:
    # worker threads cannot be interrupted; an abandoned mkdir finishes on its own
    timeout = _remaining(deadline)
    await asyncio.wait_for(asyncio.to_thread(_mkdir, directory, private), timeout=timeout)


def _mkdir(directory: Path, private: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if private:  # directories owned by Draive stay private even when they already existed
        directory.chmod(0o700)


def _close_opened(opening: asyncio.Task[int]) -> None:
    if not opening.cancelled() and opening.exception() is None:
        os.close(opening.result())


async def _acquire(descriptor: int) -> None:
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            await asyncio.sleep(0.05)


async def read_session(
    path: Path,
    *,
    tools_hash: str,
    instructions_hash: str,
    deadline: float | None = None,
) -> str | None:
    record = await _read_record(path, deadline=deadline)
    if record is None:
        return None
    identifier = record.get("thread_id")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("The stored Codex thread mapping is invalid")
    if record.get("tools_hash") != tools_hash:
        raise ValueError("Codex session tools changed; start a new Draive thread")
    if record.get("instructions_hash") != instructions_hash:
        raise ValueError("Codex session instructions changed; start a new Draive thread")
    return identifier


async def pending_session(path: Path, *, deadline: float | None = None) -> bool:
    record = await _read_record(path, deadline=deadline)
    return record is not None and record.get("pending") is True


async def _read_record(path: Path, *, deadline: float | None) -> Mapping[str, Any] | None:
    timeout = _remaining(deadline)  # before the worker exists, an expired deadline starts nothing
    try:
        text = await asyncio.wait_for(
            asyncio.to_thread(path.read_text, encoding="utf-8"), timeout=timeout
        )
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        raise ValueError("The stored Codex thread mapping is invalid") from None
    try:
        value: Any = json.loads(text)
    except ValueError:
        raise ValueError("The stored Codex thread mapping is invalid") from None
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    raise ValueError("The stored Codex thread mapping is invalid")


async def save_session(
    path: Path,
    identifier: str,
    *,
    tools_hash: str,
    instructions_hash: str,
    pending: bool = False,
    deadline: float | None = None,
) -> None:
    timeout = _remaining(deadline)  # before the worker exists, an expired deadline starts nothing
    commit = Commit()
    writing = asyncio.create_task(
        asyncio.to_thread(
            _save_session, path, identifier, tools_hash, instructions_hash, pending, commit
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
            writing.add_done_callback(_discard_result)
            raise TimeoutError("Codex session deadline expired while saving the thread mapping")
        with suppress(Exception):  # replacing right now, the result is read below
            await completed(writing)
    writing.result()


@final
class Commit:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False

    def abandon(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False  # the record is being replaced

        try:
            self._abandoned = True
            return True

        finally:
            self._lock.release()

    def replace(self, source: str, destination: Path) -> bool:
        with self._lock:
            if self._abandoned:
                return False

            os.replace(source, destination)
            return True


def _discard_result(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()


def _save_session(
    path: Path,
    identifier: str,
    tools_hash: str,
    instructions_hash: str,
    pending: bool,
    commit: Commit,
) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".thread-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "thread_id": identifier,
                    "tools_hash": tools_hash,
                    "instructions_hash": instructions_hash,
                    "pending": pending,
                },
                file,
            )
            file.flush()
            os.fsync(file.fileno())
        commit.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
