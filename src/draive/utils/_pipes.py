import asyncio
import os
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import BinaryIO, Final, final

from draive.utils._tasks import supervised

__all__ = (
    "OutputPipe",
    "StderrTail",
    "discarding",
    "output_pipe",
)

_CHUNK: Final[int] = 4096
_DISCARDED_CHUNK: Final[int] = 64 * 1024
_REDACTED: Final[bytes] = b"***"


@final
class OutputPipe:
    """Read end of an output pipe of a process, closing it ends the reader."""

    __slots__ = ("_transport", "reader")

    def __init__(
        self,
        reader: asyncio.StreamReader,
        transport: asyncio.ReadTransport,
        /,
    ) -> None:
        self.reader: asyncio.StreamReader = reader
        self._transport: asyncio.ReadTransport = transport

    def close(self) -> None:
        # whatever is written to the pipe later reaches nobody
        self._transport.close()


async def output_pipe(
    limit: int,
    /,
) -> tuple[OutputPipe, int]:
    """Create a pipe owned by the caller, for the output of a process.

    The pipe is not owned by the process object, so it can be closed whoever else holds its
    write end - the reader ends with its transport.

    Parameters
    ----------
    limit
        Limit of the size of a line the reader accepts.

    Returns
    -------
    tuple[OutputPipe, int]
        The read end and the descriptor of the write end, which the caller closes once the
        process has its own copy or when starting it failed.
    """
    read_fd, write_fd = os.pipe()
    source: BinaryIO | None = None
    try:
        source = os.fdopen(read_fd, "rb", 0)
        reader: asyncio.StreamReader = asyncio.StreamReader(limit=limit)
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader),
            source,
        )
        return OutputPipe(reader, transport), write_fd

    except BaseException:
        os.close(write_fd)
        if source is None:
            os.close(read_fd)

        else:
            source.close()

        raise


@final
class StderrTail:
    """The last bytes of an error output with known secrets redacted."""

    __slots__ = ("_limit", "_secrets", "_tail")

    def __init__(
        self,
        secrets: Sequence[str] = (),
        /,
        *,
        limit: int = 8 * 1024,
    ) -> None:
        self._limit: int = limit
        self._secrets: list[bytes] = [secret.encode() for secret in secrets if secret]
        self._tail: bytearray = bytearray()

    def hide(
        self,
        secret: str,
        /,
    ) -> None:
        """Redact a secret which appeared while the process runs from now on."""
        if secret:
            self._secrets.append(secret.encode())
            self._redact(self._tail)

    def _redact(
        self,
        tail: bytearray,
        /,
    ) -> None:
        for secret in self._secrets:
            if secret in tail:
                tail[:] = bytes(tail).replace(secret, _REDACTED)

    async def drain(
        self,
        reader: asyncio.StreamReader,
        /,
    ) -> None:
        """Read the error output until its end, an unread one would block the process."""
        tail: bytearray = self._tail
        while chunk := await reader.read(_CHUNK):
            tail.extend(chunk)
            # redacted before the tail is cut, which could leave a part of a secret behind
            self._redact(tail)

            # a tail shorter than a secret could never match it, so the secrets are kept whole
            retained: int = self._retained()
            if len(tail) > retained:
                del tail[: len(tail) - retained]

    def _retained(self) -> int:
        # enough of the beginning of a secret which is not complete yet to finish it later
        return max(self._limit, *(len(secret) - 1 for secret in self._secrets), 0)

    @property
    def text(self) -> str:
        """The tail, its end redacted when it could be the beginning of a secret."""
        tail: bytes = bytes(self._tail)
        for secret in self._secrets:
            tail = tail.replace(secret, _REDACTED)

        # a secret split between reads is not complete yet, its beginning is not shown
        longest: int = 0
        for secret in self._secrets:
            for size in range(min(len(secret) - 1, len(tail)), longest, -1):
                if tail.endswith(secret[:size]):
                    longest = size
                    break

        if longest:
            tail = tail[:-longest] + _REDACTED

        return tail[-self._limit :].decode(errors="replace").strip()


async def _discarded(
    stream: asyncio.StreamReader,
    /,
) -> None:
    # read so that the process never blocks on a full pipe, its output is not used
    while await stream.read(_DISCARDED_CHUNK):
        pass


@contextmanager
def discarding(
    *,
    failure: str,
) -> Generator[Callable[[asyncio.StreamReader], None]]:
    # streams handed to the yielded function are read to their end in the background until
    # this context exits - enclose the scope of their process with it, so that its output is
    # still read while the process is being stopped
    tasks: list[asyncio.Task[None]] = []
    try:
        yield lambda stream: tasks.append(asyncio.create_task(_discarded(stream)))

    finally:
        for task in tasks:
            task.cancel()
            supervised(task, failure=failure)
