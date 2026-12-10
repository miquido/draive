import asyncio
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Final, Literal, final

from draive.utils._tasks import supervised

__all__ = (
    "Lines",
    "OutputOverLimit",
    "StderrTail",
    "discarding",
)

_CHUNK: Final[int] = 4096
_LINE_CHUNK: Final[int] = 64 * 1024
_DISCARDED_CHUNK: Final[int] = 64 * 1024
_REDACTED: Final[bytes] = b"***"


@final
class OutputOverLimit(Exception):
    """The lines read exceed the limit of the output."""


@final
class Lines:
    """Lines of an output read in chunks, which is limited as a whole.

    The reader is not owned: it is read only by a pending `next` and, once ended, not at all -
    another reader can take it over at once. One `next` at a time.
    """

    __slots__ = (
        "_buffer",
        "_limit",
        "_read",
        "_reader",
        "_reading",
        "_scanned",
        "_waited",
        "_waiting",
    )

    def __init__(
        self,
        reader: asyncio.StreamReader,
        /,
        *,
        limit: int,
    ) -> None:
        self._reader: asyncio.StreamReader = reader
        self._limit: int = limit
        self._read: int = 0  # bytes of the lines returned so far
        self._buffer: bytearray = bytearray()
        self._scanned: int = 0  # the beginning of the buffer known to hold no line end
        # a read kept for the next call when a call is cancelled, a second one would be refused
        self._reading: asyncio.Task[bytes] | Literal["ended"] | None = None
        # the time calls may wait for more of the output in total once set, which also wakes a
        # waiting call - and the time they waited since
        self._waiting: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        self._waited: float = 0.0

    async def next(self) -> bytes:
        """Read the next line.

        Returns
        -------
        bytes
            The line with its line end, the last line without one when the output ends
            within it, and empty bytes at the end of the output or once ended.

        Raises
        ------
        OutputOverLimit
            When the lines read, together with the next one, exceed the limit; again on
            every later call.
        """
        buffer: bytearray = self._buffer
        while True:
            if self._reading == "ended":
                return b""

            size: int = buffer.find(b"\n", self._scanned) + 1
            if size:
                if self._read + size > self._limit:
                    raise OutputOverLimit()

                with memoryview(buffer) as view:
                    line: bytes = bytes(view[:size])

                del buffer[:size]
                self._scanned = 0
                self._read += size
                return line

            # a line which can not fit is not buffered further
            if self._read + len(buffer) > self._limit:
                raise OutputOverLimit()

            self._scanned = len(buffer)
            reading: asyncio.Task[bytes] = self._reading or asyncio.create_task(
                self._reader.read(_LINE_CHUNK)
            )
            self._reading = reading
            chunk: bytes | None = await self._chunk(reading)
            if chunk is None:  # ended meanwhile
                return b""

            if not chunk:  # the end of the output, within the last line or after it
                line = bytes(buffer)
                buffer.clear()
                self._scanned = 0
                self._read += len(line)
                return line

            buffer += chunk

    async def _chunk(
        self,
        reading: asyncio.Task[bytes],
        /,
    ) -> bytes | None:
        # the chunk read - empty at the end of the output or once waited for too long - and
        # none when ended meanwhile. A cancelled read is the end, not a cancelled call
        waiting: asyncio.Future[float] = self._waiting
        if not waiting.done():
            await asyncio.wait((reading, waiting), return_when=asyncio.FIRST_COMPLETED)

        if waiting.done() and self._reading is reading:
            loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
            began: float = loop.time()
            try:
                await asyncio.wait((reading,), timeout=max(waiting.result() - self._waited, 0.0))

            finally:
                self._waited += loop.time() - began

        if self._reading is not reading:
            return None

        if reading.done():
            self._reading = None
            return reading.result()

        # waited for too long, what the read did not take is left in the reader
        reading.cancel()
        self._reading = "ended"
        return b""

    def end_after_waiting(
        self,
        total: float,
        /,
    ) -> None:
        """End once calls waited `total` seconds for more of the output from now on.

        For an output a writer can hold open forever. What was written so far is still
        returned, also to a call made much later - reading it takes no waiting. The call which
        would wait longer returns the end of the output instead, the last line without its
        line end first; a pending call is bound by it at once.
        """
        if not self._waiting.done():
            self._waiting.set_result(total)

    def end(self) -> None:
        """Stop reading: a pending and every later call return the end of the output."""
        reading: asyncio.Task[bytes] | Literal["ended"] | None = self._reading
        self._reading = "ended"
        self._buffer.clear()
        if isinstance(reading, asyncio.Task) and not reading.cancel() and not reading.cancelled():
            reading.exception()  # finished before it could be cancelled, nobody reads it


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
