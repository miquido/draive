import asyncio
import ctypes
import os
import signal
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, final

__all__ = (
    "ProcessIdentity",
    "ProcessReaper",
    "descendant_processes",
    "marked_processes",
    "signal_group",
)


@final
class ProcessIdentity(NamedTuple):
    """Process snapshot which stays valid for the lifetime of that process only.

    Attributes
    ----------
    pid : int
        Process identifier.
    pgid : int
        Process group identifier at the time of the snapshot.
    started : int
        Platform specific start stamp, distinguishes a process from a later one which
        reuses its identifier.
    """

    pid: int
    pgid: int
    started: int


class _ProcBsdInfo(ctypes.Structure):
    # struct proc_bsdinfo of <sys/proc_info.h>, PROC_PIDTBSDINFO
    _fields_ = (
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    )


_PROC_PIDTBSDINFO = 3


class _Entry(NamedTuple):
    ppid: int
    identity: ProcessIdentity


def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("libSystem.dylib", use_errno=True)


def _darwin_entry(library: ctypes.CDLL, pid: int) -> _Entry | None:
    info = _ProcBsdInfo()
    size = library.proc_pidinfo(
        pid,
        _PROC_PIDTBSDINFO,
        0,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if size != ctypes.sizeof(info) or info.pbi_pid != pid:
        return None  # gone or not inspectable

    return _Entry(
        ppid=info.pbi_ppid,
        identity=ProcessIdentity(
            pid=pid,
            pgid=info.pbi_pgid,
            started=info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec,
        ),
    )


def _darwin_pids(library: ctypes.CDLL) -> Sequence[int]:
    count = library.proc_listallpids(None, 0)
    if count <= 0:
        return ()

    capacity = count + 64  # processes can appear between both calls
    buffer = (ctypes.c_int * capacity)()
    count = library.proc_listallpids(buffer, ctypes.sizeof(buffer))
    return tuple(buffer[index] for index in range(max(0, min(count, capacity))) if buffer[index])


def _linux_entry(pid: int) -> _Entry | None:
    try:
        content = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        # the command name can contain anything, including spaces and parentheses
        fields = content[content.rindex(")") + 2 :].split()
        return _Entry(
            ppid=int(fields[1]),
            identity=ProcessIdentity(pid=pid, pgid=int(fields[2]), started=int(fields[19])),
        )

    except OSError, ValueError, IndexError:
        return None  # gone or not inspectable


def _table() -> Mapping[int, _Entry]:
    if sys.platform == "darwin":
        library = _libproc()
        entries = (_darwin_entry(library, pid) for pid in _darwin_pids(library))

    else:
        try:
            names = os.listdir("/proc")

        except OSError:
            return {}

        entries = (_linux_entry(int(name)) for name in names if name.isdigit())

    return {entry.identity.pid: entry for entry in entries if entry is not None}


def _identity(pid: int) -> ProcessIdentity | None:
    if sys.platform == "darwin":
        entry = _darwin_entry(_libproc(), pid)

    else:
        entry = _linux_entry(pid)

    return None if entry is None else entry.identity


def descendant_processes(root: int, /) -> Sequence[ProcessIdentity]:
    """Snapshot the transitive descendants of a process, found through parent identifiers.

    Descendants of a process which exited are re-parented and cannot be found anymore,
    take the snapshot while the root is alive. Processes which vanish or cannot be
    inspected are skipped. Requires ``/proc`` on Linux and libproc on macOS, nothing is
    found elsewhere.

    Parameters
    ----------
    root : int
        Identifier of the process whose descendants are collected, not included.

    Returns
    -------
    Sequence[ProcessIdentity]
        Descendants with their process groups.
    """
    table = _table()
    children: dict[int, list[int]] = {}
    for pid, entry in table.items():
        children.setdefault(entry.ppid, []).append(pid)

    found: list[ProcessIdentity] = []
    pending: list[int] = [root]
    seen: set[int] = {root}
    while pending:
        for child in children.get(pending.pop(), ()):
            if child in seen:
                continue

            seen.add(child)
            found.append(table[child].identity)
            pending.append(child)

    return found


def marked_processes(variable: str, value: str, /) -> Sequence[ProcessIdentity]:
    """Find processes carrying ``variable=value`` within their environment.

    Reads ``/proc``, where the environment of a process is exact, so it is available on
    Linux only. On macOS platform binaries (``sh``, ``sleep``, ``ls``...) hide their
    environment from every other process, which would make the result silently
    incomplete, so nothing is reported there; use ``descendant_processes`` instead.

    Parameters
    ----------
    variable : str
        Name of the marker variable.
    value : str
        Value identifying the run.

    Returns
    -------
    Sequence[ProcessIdentity]
        Identities of the matching processes, the current one excluded.
    """
    proc = Path("/proc")
    if sys.platform == "darwin" or not (proc / "self" / "environ").exists():
        return ()

    needle = f"{variable}={value}".encode()
    found: list[ProcessIdentity] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue

        if (inspected := _linux_entry(int(entry.name))) is None:
            continue  # gone or not inspectable

        try:
            if needle in (entry / "environ").read_bytes().split(b"\0"):
                found.append(inspected.identity)

        except OSError:
            continue  # gone or not ours

    return found


def _fresh(identity: ProcessIdentity) -> ProcessIdentity | None:
    # the identifier could have been reused since the snapshot
    current = _identity(identity.pid)
    if current is None or current.started != identity.started:
        return None

    return current


def _kill(identities: Iterable[ProcessIdentity], marked: Iterable[ProcessIdentity]) -> None:
    own_group = os.getpgrp()
    for identity in identities:
        if (current := _fresh(identity)) is None:
            continue

        try:
            if identity.pgid == identity.pid == current.pgid and identity.pgid != own_group:
                os.killpg(current.pgid, signal.SIGKILL)

            else:
                os.kill(current.pid, signal.SIGKILL)

        except ProcessLookupError, PermissionError:
            continue

    for identity in marked:
        if (current := _fresh(identity)) is None:
            continue

        try:
            os.kill(current.pid, signal.SIGKILL)

        except ProcessLookupError, PermissionError:
            continue


@final
class ProcessReaper:
    """Collects the descendants of a process while it lives and kills them afterwards.

    Commands started by a supervised process can run in their own sessions or groups,
    which a signal sent to the supervised group never reaches, and are orphaned when it
    dies. Snapshot before each escalation, while the root is still their parent, then
    kill once the root is gone. A descendant which detaches after the last snapshot, or
    one orphaned before any snapshot (a crash of the root nobody observed) can survive
    on macOS, where the environment of platform binaries cannot be used to find them.
    On Linux processes carrying the run marker are killed as well.

    Parameters
    ----------
    root : int
        Identifier of the supervised process.
    marker : tuple[str, str] | None, default=None
        Environment variable name and value inherited by everything the run started.
    """

    def __init__(self, root: int, *, marker: tuple[str, str] | None = None) -> None:
        self._root = _identity(root)  # pinned, an identifier can be reused after the exit
        self._marker = marker
        self._known: dict[int, ProcessIdentity] = {}

    def _descendants(self) -> Sequence[ProcessIdentity]:
        if self._root is None or _fresh(self._root) is None:
            return ()  # the root is gone, whatever has its identifier now is not ours

        return descendant_processes(self._root.pid)

    async def snapshot(self) -> None:
        """Remember the current descendants of the root, while it is still the same process."""
        for identity in await asyncio.to_thread(self._descendants):
            self._known[identity.pid] = identity  # the latest, an identifier can be reused

    async def kill(self) -> None:
        """SIGKILL remembered descendants, their own groups and marked processes.

        Call after the root exited. Every identifier is verified again right before
        the signal, our own process group is never signalled.
        """
        await asyncio.to_thread(self._kill_all)

    def _kill_all(self) -> None:
        marked = () if self._marker is None else marked_processes(*self._marker)
        _kill(tuple(self._known.values()), marked)
        self._known.clear()


def signal_group(
    process: asyncio.subprocess.Process,
    signum: int,
    /,
) -> None:
    """Send a signal to the process group led by a process, a group which is gone is ignored.

    Parameters
    ----------
    process : asyncio.subprocess.Process
        Process started in its own session, its identifier is the group identifier.
    signum : int
        Signal to send.
    """
    try:
        os.killpg(process.pid, signum)

    except ProcessLookupError, PermissionError:
        pass  # the group is gone already
