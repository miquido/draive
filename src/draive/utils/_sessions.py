import asyncio
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast, final
from uuid import NAMESPACE_URL, UUID, uuid5

from draive.utils._files import (
    fsync_directory,
    grant_owner_access,
    locked,
    remove_tree,
    removed,
    write_atomic,
)
from draive.utils._tasks import completed

__all__ = (
    "SessionFailures",
    "SessionPlace",
    "SessionStamp",
    "delete_session",
    "fork_session",
    "listed_sessions",
    "read_record",
    "read_record_strict",
    "rebased",
    "session_identifier",
    "temporary_prefix",
)


def session_identifier(
    agent_uri: str,
    thread: UUID,
    /,
) -> str:
    # the key of the session of an agent thread, also its file names - a UUID
    return str(uuid5(NAMESPACE_URL, f"{agent_uri}#{thread}"))


def temporary_prefix(
    kind: str,
    /,
) -> str:
    # the process owning a temporary is a part of its name, the ones of dead processes are swept
    return f".{kind}-{os.getpid()}-"


@final
class SessionPlace(NamedTuple):
    # where a session lives: its root directory, the record and the lock of its identifier
    identifier: str
    root: Path
    record: Path
    lock: Path


@final
class SessionFailures(NamedTuple):
    # the exceptions of the package using the sessions
    missing: Callable[[], Exception]
    exists: Callable[[], Exception]
    busy: Callable[[], Exception]
    unavailable: Callable[[str], Exception]


@final
class SessionStamp(NamedTuple):
    # fields every session record carries, the thread of an agent it belongs to and its times
    agent_uri: str
    thread: UUID
    created: datetime
    updated: datetime

    @staticmethod
    def of(
        content: Mapping[str, Any],
        identifier: str,
        /,
    ) -> SessionStamp | None:
        # a record is trusted only when it is the one of its own file - the identifier of its
        # agent and thread is the stem of the file
        agent_uri: Any = content.get("agent_uri")
        if not isinstance(agent_uri, str) or not agent_uri:
            return None

        try:
            thread: UUID = UUID(str(content.get("thread")))
            created: datetime = _timestamp(content.get("created"))
            updated: datetime = _timestamp(content.get("updated"))

        except ValueError:
            return None

        if session_identifier(agent_uri, thread) != identifier:
            return None

        return SessionStamp(agent_uri, thread, created, updated)

    @staticmethod
    def started(
        agent_uri: str,
        thread: UUID,
        previous: SessionStamp | None,
        /,
    ) -> SessionStamp:
        now: datetime = datetime.now(UTC)
        return SessionStamp(
            agent_uri,
            thread,
            now if previous is None else previous.created,
            now,
        )

    def fields(self) -> Mapping[str, str]:
        return {
            "agent_uri": self.agent_uri,
            "thread": str(self.thread),
            "created": self.created.isoformat(),
            "updated": self.updated.isoformat(),
        }


def _timestamp(
    value: Any,
    /,
) -> datetime:
    if not isinstance(value, str):
        raise ValueError("A timestamp has to be a string")

    parsed: datetime = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("A timestamp has to carry its time zone")

    return parsed.astimezone(UTC)


def read_record_strict(
    path: Path,
    /,
) -> Mapping[str, Any] | None:
    """Read a record, None when there is none, ValueError when it is malformed.

    Any other failure of the storage is raised as it is.
    """
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))

    except FileNotFoundError:
        return None  # a record which is replaced right now is complete or absent

    if isinstance(value, dict):
        return cast(dict[str, Any], value)

    raise ValueError("A record has to be an object")


def read_record(
    path: Path,
    /,
) -> Mapping[str, Any] | None:
    # None for a missing or malformed record, any other failure of the storage is raised
    try:
        return read_record_strict(path)

    except ValueError:
        return None


def _exists(
    path: Path,
    /,
) -> bool:
    # only a missing path does not exist, other failures of the storage are raised
    try:
        os.stat(path)

    except FileNotFoundError, NotADirectoryError:
        return False

    return True


def _listed(
    directory: Path,
    agent_uri: str | None,
    /,
) -> tuple[Sequence[SessionStamp], Sequence[str]]:
    try:
        with os.scandir(directory) as entries:
            paths: list[Path] = sorted(
                Path(entry.path)
                for entry in entries
                if entry.name.endswith(".json") and entry.is_file()
            )

    except FileNotFoundError:
        return ((), ())

    stamps: list[SessionStamp] = []
    rejected: list[str] = []
    for path in paths:
        content: Mapping[str, Any] | None = read_record(path)
        if content is None:
            if os.path.lexists(path):  # not removed meanwhile
                rejected.append(path.name)

            continue

        stamp: SessionStamp | None = SessionStamp.of(content, path.stem)
        if stamp is None:
            rejected.append(path.name)

        elif agent_uri is None or stamp.agent_uri == agent_uri:
            stamps.append(stamp)

    return (sorted(stamps, key=lambda stamp: stamp.updated, reverse=True), rejected)


async def listed_sessions(
    directory: Path,
    agent_uri: str | None,
    failures: SessionFailures,
    /,
) -> tuple[Sequence[SessionStamp], Sequence[str]]:
    """Read the records of a directory without locking them.

    Returns the stamps of the genuine ones, the newest first, and the names of the files which
    are not. A missing directory has none, any other failure of the storage is raised.
    """
    return await _worker(partial(_listed, directory, agent_uri), failures)


def _reason(
    exc: OSError,
    /,
) -> str:
    # not every failure of the storage has a description, `shutil.Error` has none
    return exc.strerror or type(exc).__name__


async def _acquire(
    stack: AsyncExitStack,
    place: SessionPlace,
    deadline: float,
    failures: SessionFailures,
    /,
) -> None:
    try:
        await stack.enter_async_context(
            locked(
                place.lock,
                unavailable=lambda exc: failures.unavailable(
                    f"the lock of the session failed: {_reason(exc)}"
                ),
                timeout=max(deadline - asyncio.get_running_loop().time(), 0.0),
            )
        )

    except TimeoutError:  # only the wait for the lock, the body is not within this call
        raise failures.busy() from None


async def _worker[Result](
    call: Callable[[], Result],
    failures: SessionFailures,
    /,
) -> Result:
    # a thread can not be interrupted, the holder of the locks waits for it however it is cancelled
    try:
        return await completed(asyncio.create_task(asyncio.to_thread(call)))

    except OSError as exc:
        raise failures.unavailable(f"the session storage failed: {_reason(exc)}") from None


_TEMPORARY = re.compile(r"^\.(?:fork|record|thread)-(\d+)-")


def _alive(
    pid: int,
    /,
) -> bool:
    try:
        os.kill(pid, 0)

    except ProcessLookupError:
        return False

    except OSError:
        return True  # not ours to signal, but there

    return True


def _swept(
    *directories: Path,
) -> None:
    # temporaries of processes which were killed, none of the live ones is touched
    for directory in directories:
        try:
            with os.scandir(directory) as entries:
                names: list[str] = [entry.name for entry in entries]

        except OSError:
            continue

        for name in names:
            match: re.Match[str] | None = _TEMPORARY.match(name)
            if match is None or _alive(int(match.group(1))):
                continue

            path: Path = directory / name
            if path.is_dir() and not path.is_symlink():
                remove_tree(path)

            else:
                with suppress(OSError):
                    path.unlink()


async def delete_session(
    place: SessionPlace,
    /,
    *,
    timeout: float,
    failures: SessionFailures,
) -> None:
    """Remove a session - its root, then its record and last its lock file, held until then."""
    # nothing was ever stored when there is no directory of the lock, none is created
    if not await _worker(partial(_exists, place.lock.parent), failures):
        return

    deadline: float = asyncio.get_running_loop().time() + timeout
    async with AsyncExitStack() as stack:
        await _acquire(stack, place, deadline, failures)
        await _worker(partial(_delete, place, failures), failures)


def _delete(
    place: SessionPlace,
    failures: SessionFailures,
    /,
) -> None:
    _swept(place.root.parent, place.record.parent)
    if not remove_tree(place.root):
        # the record stays, so the session is still listed and the deletion can be repeated
        raise failures.unavailable("the root of the session could not be removed")

    place.record.unlink(missing_ok=True)
    place.lock.unlink(missing_ok=True)  # unlinked while held - the next holder opens a new one


async def fork_session(
    place_of: Callable[[str], SessionPlace],
    agent_uri: str,
    thread: UUID,
    target: UUID,
    /,
    *,
    timeout: float,
    failures: SessionFailures,
    usable: Callable[[SessionPlace, Mapping[str, Any]], bool],
    skipped: Callable[[SessionPlace, Path], bool],
    adapt: Callable[[SessionPlace, SessionPlace, Path], None],
) -> SessionStamp:
    """Copy the root of a session to the one of another thread, the record is written last.

    Parameters
    ----------
    place_of
        Place of the session of an identifier.
    agent_uri
        Agent of both threads.
    thread
        Thread to copy, it has to have a genuine record accepted by ``usable``.
    target
        Thread to create, nothing of it may exist.
    timeout
        Seconds to wait for both locks.
    failures
        Exceptions of the package.
    usable
        Whether the record of the source can be continued.
    skipped
        Whether a path of the source root is left out of the copy.
    adapt
        Rewrites the copy, in a worker thread, to be the root of the destination.

    Returns
    -------
    SessionStamp
        The stamp of the record written.
    """
    source: SessionPlace = place_of(session_identifier(agent_uri, thread))
    destination: SessionPlace = place_of(session_identifier(agent_uri, target))
    if destination.identifier == source.identifier:
        raise failures.exists()

    # nothing was ever stored when there are no directories of the locks, none are created
    if not await _worker(partial(_stored, source), failures):
        raise failures.missing()

    stamp: SessionStamp = SessionStamp.started(agent_uri, target, None)
    deadline: float = asyncio.get_running_loop().time() + timeout
    ordered: list[SessionPlace] = sorted((source, destination), key=lambda place: place.identifier)
    created: list[SessionPlace] = [place for place in ordered if not os.path.lexists(place.lock)]
    held: list[SessionPlace] = []
    committed: bool = False
    async with AsyncExitStack() as stack:
        try:
            for place in ordered:
                await _acquire(stack, place, deadline, failures)
                held.append(place)

            content: Mapping[str, Any] = await _worker(
                partial(_inspected, source, destination, usable, failures), failures
            )
            await _copied(
                source,
                destination,
                {**content, **stamp.fields()},
                skipped=skipped,
                adapt=adapt,
                failures=failures,
            )
            committed = True

        finally:
            if not committed:
                # lock files this call made for sessions which do not exist, unlinked while held
                for place in held:
                    if place in created:
                        place.lock.unlink(missing_ok=True)

    return stamp


async def _copied(
    source: SessionPlace,
    destination: SessionPlace,
    content: Mapping[str, Any],
    /,
    *,
    skipped: Callable[[SessionPlace, Path], bool],
    adapt: Callable[[SessionPlace, SessionPlace, Path], None],
    failures: SessionFailures,
) -> None:
    task: asyncio.Task[Path] = asyncio.create_task(
        asyncio.to_thread(partial(_copy, source, destination, skipped, adapt))
    )
    try:
        temporary: Path = await completed(task)

    except asyncio.CancelledError:
        if not task.cancelled() and task.exception() is None:
            await removed(task.result())  # copied while it was cancelled

        raise

    except OSError as exc:
        raise failures.unavailable(f"the session storage failed: {_reason(exc)}") from None

    try:
        await _worker(partial(_committed, temporary, destination, content), failures)

    except BaseException:
        await removed(temporary)  # whatever is left of it
        raise


def _stored(
    place: SessionPlace,
    /,
) -> bool:
    return _exists(place.lock.parent) and _exists(place.record.parent)


def _inspected(
    source: SessionPlace,
    destination: SessionPlace,
    usable: Callable[[SessionPlace, Mapping[str, Any]], bool],
    failures: SessionFailures,
    /,
) -> Mapping[str, Any]:
    _swept(source.root.parent, source.record.parent)
    content: Mapping[str, Any] | None = read_record(source.record)
    if (
        content is None
        or SessionStamp.of(content, source.identifier) is None
        or not usable(source, content)
    ):
        raise failures.missing()

    for path in (destination.record, destination.root):
        if os.path.lexists(path):
            raise failures.exists()

    return content


def _copy(
    source: SessionPlace,
    destination: SessionPlace,
    skipped: Callable[[SessionPlace, Path], bool],
    adapt: Callable[[SessionPlace, SessionPlace, Path], None],
    /,
) -> Path:
    # a sibling of the roots, named as no session is - it is never found as one
    temporary: Path = Path(
        tempfile.mkdtemp(prefix=temporary_prefix("fork"), dir=source.root.parent)
    )
    try:
        # the session is held, what its agent left unreadable is made accessible to its owner
        grant_owner_access(source.root)
        shutil.copytree(
            source.root,
            temporary,
            symlinks=True,
            dirs_exist_ok=True,
            ignore=partial(_ignored, partial(skipped, source)),
        )
        adapt(source, destination, temporary)
        return temporary

    except BaseException:
        remove_tree(temporary)
        raise


def _ignored(
    skipped: Callable[[Path], bool],
    directory: str,
    names: Iterable[str],
    /,
) -> set[str]:
    # sockets and pipes of the tools can not be copied, nothing of them is kept by a session
    ignored: set[str] = set()
    for name in names:
        path: Path = Path(directory, name)
        mode: int = os.lstat(path).st_mode
        if stat.S_ISSOCK(mode) or stat.S_ISFIFO(mode) or skipped(path):
            ignored.add(name)

    return ignored


def _committed(
    temporary: Path,
    destination: SessionPlace,
    content: Mapping[str, Any],
    /,
) -> None:
    os.rename(temporary, destination.root)
    try:
        fsync_directory(destination.root.parent)
        write_atomic(
            destination.record,
            json.dumps(content),
            prefix=temporary_prefix("record"),
            durable=True,
        )

    except BaseException:
        # the record too - one which was replaced before the directory was synced would
        # make a retry fail as existing, the record was absent when the fork began
        destination.record.unlink(missing_ok=True)
        remove_tree(destination.root)
        raise


def rebased(
    directory: Path,
    previous: str,
    replacement: str,
    /,
    *,
    rewritten: Callable[[Path], bool],
) -> None:
    """Move a copied tree from the identifier of its source to the one of its destination.

    Names containing the identifier are renamed, the text of the files accepted by
    ``rewritten`` is rewritten. Links are never followed.
    """
    for parent, directories, files in os.walk(directory, topdown=False, followlinks=False):
        for name in (*files, *directories):
            if previous in name:
                os.rename(Path(parent, name), Path(parent, name.replace(previous, replacement)))

    old: bytes = previous.encode()
    new: bytes = replacement.encode()
    for parent, _, files in os.walk(directory, followlinks=False):
        for name in files:
            path: Path = Path(parent, name)
            if path.is_symlink() or not rewritten(path):
                continue

            content: bytes = path.read_bytes()
            if old in content:
                path.write_bytes(content.replace(old, new))
