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

    The reader is read only by a pending `next` and, once kept, in the background until its end.
    Ended after waiting and not kept, it is not read at all - another reader can take it over
    then. One `next` at a time.
    """

    __slots__ = (
        "_buffer",
        "_ended",
        "_kept",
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
        self._reading: asyncio.Task[bytes] | None = None
        self._ended: bool = False  # calls waited for too long, they return the end from now on
        # once kept: resolved when the buffer grew and replaced then, complete at the end
        self._kept: asyncio.Future[None] | Literal["complete"] | None = None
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
            chunk: bytes | None = b"" if self._ended else await self._chunk()
            if chunk is None:  # kept meanwhile or grown, looked at again
                continue

            if not chunk:  # the end of the output, within the last line or after it
                line = bytes(buffer)
                buffer.clear()
                self._scanned = 0
                self._read += len(line)
                return line

            buffer += chunk

    async def _chunk(self) -> bytes | None:
        # the chunk read - empty at the end of the output or once waited for too long - and none
        # when the output was kept meanwhile, which takes the chunk, or what it kept grew
        match self._kept:
            case None:
                reading: asyncio.Task[bytes] = self._reading or asyncio.create_task(
                    self._reader.read(_LINE_CHUNK)
                )
                self._reading = reading
                if await self._within(reading):
                    if self._reading is not reading:
                        return None

                    self._reading = None
                    return reading.result()

                # waited for too long, what the read did not take is left in the reader - free
                # for another one once the read unwound, also when this call is cancelled meanwhile
                reading.cancel()
                self._ended = True
                try:
                    await _unwound(reading)

                finally:
                    if self._reading is reading:
                        self._reading = None

                return b""

            case "complete":
                return b""

            case kept:
                if await self._within(kept):
                    return None

                self._ended = True
                return b""

    async def _within(
        self,
        source: asyncio.Future[bytes] | asyncio.Future[None],
        /,
    ) -> bool:
        # whether the source completed before calls waited for too long
        waiting: asyncio.Future[float] = self._waiting
        if not waiting.done():
            await asyncio.wait((source, waiting), return_when=asyncio.FIRST_COMPLETED)

        if waiting.done() and not source.done():
            loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
            began: float = loop.time()
            try:
                await asyncio.wait((source,), timeout=max(waiting.result() - self._waited, 0.0))

            finally:
                self._waited += loop.time() - began

        return source.done()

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

    async def keep(self) -> None:
        """Read the rest of the output in the background, also while no call is pending.

        What fits the limit is kept for the calls, the rest is dropped - the writer never blocks
        on a full pipe. Returns at the end of the output, which calls return also once it was
        cancelled. Once only.
        """
        loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        # the read of a call is taken over, its chunk is kept here
        reading: asyncio.Task[bytes] | None = self._reading
        self._reading = None
        kept: asyncio.Future[None] = loop.create_future()
        self._kept = kept
        try:
            if reading is not None:
                try:
                    await asyncio.wait((reading,))

                except BaseException:
                    # still pending, or done meanwhile with a failure nobody would retrieve
                    reading.cancel()
                    supervised(reading, failure="Reading the output failed")
                    raise

            # none when there was no read, or it was cancelled after waiting for too long
            chunk: bytes | None = (
                None if reading is None or reading.cancelled() else reading.result()
            )
            while chunk is None or chunk:
                if chunk and not self._ended and self._read + len(self._buffer) <= self._limit:
                    self._buffer += chunk
                    kept.set_result(None)
                    kept = loop.create_future()
                    self._kept = kept

                chunk = await self._reader.read(_LINE_CHUNK)

        finally:
            self._kept = "complete"
            kept.set_result(None)


async def _unwound(
    task: asyncio.Task[bytes],
    /,
) -> None:
    # a cancellation of the caller is propagated once the task is done
    cancelled: bool = False
    while not task.done():
        try:
            await asyncio.wait((task,))

        except asyncio.CancelledError:
            cancelled = True

    if cancelled:
        raise asyncio.CancelledError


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
        # as the process sees them, an undecodable byte of the environment included
        self._secrets: list[bytes] = [
            secret.encode("utf-8", "surrogateescape") for secret in secrets if secret
        ]
        self._tail: bytearray = bytearray()

    def hide(
        self,
        secret: str,
        /,
    ) -> None:
        """Redact a secret which appeared while the process runs from now on."""
        if secret:
            self._secrets.append(secret.encode("utf-8", "surrogateescape"))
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
