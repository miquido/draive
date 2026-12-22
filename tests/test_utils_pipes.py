import asyncio
import gc
import logging
import os
import signal
import sys
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager, suppress
from random import Random
from typing import Any

import pytest
from haiway import Subprocess, ctx

from draive.utils._pipes import Lines, OutputOverLimit, StderrTail

_MARK = "draive-lines-test"  # every test process carries it, to find survivors


def _running(code: str) -> AbstractAsyncContextManager[Subprocess]:
    return Subprocess.running(
        sys.executable,
        "-c",
        f"# {_MARK}\n{code}",
        environment={},
        directory=os.getcwd(),
        grace=0.5,
    )


def _fed(*chunks: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    for chunk in chunks:
        reader.feed_data(chunk)

    reader.feed_eof()
    return reader


async def _all(lines: Lines) -> Sequence[bytes]:
    read: list[bytes] = []
    while line := await lines.next():
        read.append(line)

    return read


async def _drained(
    tail: StderrTail,
    *chunks: bytes,
) -> None:
    reader = asyncio.StreamReader()
    task = asyncio.create_task(tail.drain(reader))
    for chunk in chunks:
        reader.feed_data(chunk)
        await asyncio.sleep(0.01)  # each chunk is read on its own

    reader.feed_eof()
    await asyncio.wait_for(task, 5)


@pytest.mark.asyncio
async def test_tail_keeps_only_the_last_bytes() -> None:
    tail = StderrTail(limit=16)

    await _drained(tail, b"x" * 100, b"-end-of-output")

    assert tail.text == ("x" * 2) + "-end-of-output"


@pytest.mark.asyncio
async def test_tail_redacts_known_secrets() -> None:
    tail = StderrTail(("SECRET-VALUE",))
    tail.hide("late-secret")

    await _drained(tail, b"a SECRET-VALUE b late-secret c")

    assert tail.text == "a *** b *** c"


@pytest.mark.asyncio
async def test_tail_redacts_a_secret_hidden_after_it_was_read() -> None:
    tail = StderrTail()

    await _drained(tail, b"token late-secret done")
    assert "late-secret" in tail.text

    tail.hide("late-secret")

    assert tail.text == "token *** done"


@pytest.mark.asyncio
async def test_tail_redacts_the_end_of_a_secret_hidden_after_its_beginning_was_dropped() -> None:
    tail = StderrTail(limit=16)

    await _drained(tail, b"x" * 10 + b"LATE-SECRET" + b" and the rest")
    tail.hide("LATE-SECRET")

    assert tail.text == "*** and the rest"


@pytest.mark.asyncio
async def test_tail_shows_an_output_which_begins_like_the_end_of_a_secret() -> None:
    tail = StderrTail(limit=32)

    await _drained(tail, b"SECRET and the rest")
    tail.hide("LATE-SECRET")

    assert tail.text == "SECRET and the rest"


@pytest.mark.asyncio
async def test_tail_redacts_a_secret_split_between_reads() -> None:
    tail = StderrTail(("SECRET-VALUE",))

    await _drained(tail, b"token SECRET-", b"VALUE done")

    assert tail.text == "token *** done"


@pytest.mark.asyncio
async def test_tail_withholds_a_beginning_of_a_secret_at_its_end() -> None:
    tail = StderrTail(("SECRET-VALUE",))

    await _drained(tail, b"token SECRET-VAL")

    assert tail.text == "token ***"
    assert "SECRET" not in tail.text


@pytest.mark.asyncio
async def test_tail_shows_a_part_of_a_secret_which_is_not_its_end() -> None:
    tail = StderrTail(("SECRET-VALUE",))

    await _drained(tail, b"SECRET-VALUE-extra EXIT")

    assert tail.text == "***-extra EXIT"


@pytest.mark.asyncio
async def test_tail_redacts_a_secret_with_an_undecodable_byte_as_written() -> None:
    tail = StderrTail(("token-\udcff",))  # as the environment holds a byte which is not UTF-8
    tail.hide("late-\udcfe")

    await _drained(tail, b"a token-\xff b late-\xfe c")

    assert tail.text == "a *** b *** c"
    assert tail.secrets == ("token-\udcff", "late-\udcfe")  # as they were given


@pytest.mark.asyncio
async def test_tail_ignores_empty_secrets() -> None:
    tail = StderrTail(("",))
    tail.hide("")

    await _drained(tail, b"plain text")

    assert tail.text == "plain text"


@pytest.mark.asyncio
async def test_tail_redacts_a_secret_longer_than_its_limit() -> None:
    tail = StderrTail(("SECRET-VALUE-LONGER-THAN-LIMIT",), limit=8)

    await _drained(tail, b"token SECRET-VALUE-", b"LONGER-THAN-LIMIT done")

    assert tail.text == "*** done"
    assert "LIMIT" not in tail.text
    assert "SECRET" not in tail.text


@pytest.mark.asyncio
async def test_tail_redacts_a_secret_containing_another_one() -> None:
    tail = StderrTail(("sk-123", "Authorization=Bearer sk-123,x-team=secret"))

    await _drained(tail, b"failed: Authorization=Bearer sk-123,x-team=secret done")

    assert tail.text == "failed: *** done"


@pytest.mark.asyncio
async def test_tail_redacts_a_split_secret_containing_one_complete_before_the_split() -> None:
    tail = StderrTail(("sk-123", "Authorization=Bearer sk-123,x-team=secret"))

    await _drained(tail, b"failed: Authorization=Bearer sk-123,x-te", b"am=secret done")

    assert tail.text == "failed: *** done"


def _expected_tail(stream: bytes, secrets: Sequence[bytes], limit: int) -> str:
    # the last bytes of the whole output, every byte of a secret or of a beginning of one at
    # the end covered, each run of covered bytes shown as one mask
    covered: list[bool] = [False] * len(stream)
    for secret in secrets:
        for start in range(len(stream) - len(secret) + 1):
            if stream.startswith(secret, start):
                covered[start : start + len(secret)] = [True] * len(secret)

    beginning: int = max(
        (
            size
            for secret in secrets
            for size in range(1, len(secret))
            if stream.endswith(secret[:size])
        ),
        default=0,
    )
    covered[len(stream) - beginning :] = [True] * beginning

    shown: bytearray = bytearray()
    for position in range(max(0, len(stream) - limit), len(stream)):
        if not covered[position]:
            shown.append(stream[position])

        elif position == max(0, len(stream) - limit) or not covered[position - 1]:
            shown.extend(b"***")

    return shown.decode(errors="replace").strip()


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(12))
async def test_tail_of_chunks_equals_the_redacted_tail_of_the_whole_output(seed: int) -> None:
    random = Random(seed)
    for _ in range(40):
        # secrets cut from one text overlap and contain one another
        base: str = "".join(random.choices("abc-", k=random.randint(3, 24)))
        secrets: list[str] = []
        for _ in range(random.randint(1, 4)):
            start: int = random.randrange(len(base))
            secrets.append(base[start : random.randint(start + 1, len(base))])

        pieces: list[str] = []
        for _ in range(random.randint(1, 8)):
            match random.randrange(3):
                case 0:
                    pieces.append(random.choice(secrets))

                case 1:
                    start = random.randrange(len(base))
                    pieces.append(base[start : random.randint(start + 1, len(base))])

                case _:
                    pieces.append("".join(random.choices("abc- ", k=random.randint(0, 6))))

        stream: bytes = "".join(pieces).encode()
        cuts: list[int] = sorted(
            random.sample(range(1, len(stream) + 1), random.randint(0, min(5, len(stream))))
        )
        chunks: list[bytes] = [
            stream[start:end]
            for start, end in zip([0, *cuts], [*cuts, len(stream)], strict=True)
            if end > start
        ]
        limit: int = random.choice((4, 5, 8, 11, 16, 40))

        hidden: int = random.randint(0, len(secrets))
        tail = StderrTail(secrets[:hidden], limit=limit)
        for secret in secrets[hidden:]:
            tail.hide(secret)

        reader = asyncio.StreamReader()
        draining = asyncio.create_task(tail.drain(reader))
        for chunk in chunks:
            reader.feed_data(chunk)
            await asyncio.sleep(0)  # each chunk is read on its own
            await asyncio.sleep(0)

        reader.feed_eof()
        await asyncio.wait_for(draining, 5)

        case = f"{secrets=} {chunks=} {limit=}"
        assert tail.text == _expected_tail(stream, [s.encode() for s in secrets], limit), case
        for secret in secrets:
            assert secret not in tail.text, case


@pytest.mark.asyncio
async def test_lines_reads_a_line_above_the_limit_of_the_reader() -> None:
    async with (
        ctx.scope("test"),
        _running(
            "import sys\nsys.stdout.write('x' * (5 * 1024 * 1024) + '\\nshort\\n')"
        ) as process,
    ):
        lines = Lines(process.stdout, limit=8 * 1024 * 1024)

        assert await asyncio.wait_for(lines.next(), 10) == b"x" * (5 * 1024 * 1024) + b"\n"
        assert await asyncio.wait_for(lines.next(), 5) == b"short\n"
        assert await asyncio.wait_for(lines.next(), 5) == b""


@pytest.mark.asyncio
async def test_lines_refuse_a_line_above_the_limit_before_its_end() -> None:
    async with (
        ctx.scope("test"),
        _running(
            "import sys\nsys.stdout.write('x' * (1024 * 1024))\nsys.stdout.flush()\n"
            "sys.stdin.read()"
        ) as process,
    ):
        lines = Lines(process.stdout, limit=256 * 1024)

        with pytest.raises(OutputOverLimit):
            await asyncio.wait_for(lines.next(), 5)  # the line never ends

        with pytest.raises(OutputOverLimit):
            await lines.next()

        keeping = asyncio.create_task(lines.keep())  # the writer is not blocked by the limit

    await asyncio.wait_for(keeping, 5)
    with pytest.raises(OutputOverLimit):
        await lines.next()


@pytest.mark.asyncio
async def test_lines_limit_the_output_as_a_whole() -> None:
    lines = Lines(_fed(b"12345\n", b"1234\n", b"x\n"), limit=11)

    assert await lines.next() == b"12345\n"
    assert await lines.next() == b"1234\n"  # exactly the limit
    with pytest.raises(OutputOverLimit):
        await lines.next()


@pytest.mark.asyncio
async def test_lines_return_many_lines_of_one_chunk() -> None:
    assert await _all(Lines(_fed(b"a\nbb\n\nccc\n"), limit=1024)) == [
        b"a\n",
        b"bb\n",
        b"\n",
        b"ccc\n",
    ]


@pytest.mark.asyncio
async def test_lines_join_a_line_split_between_chunks() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    reading = asyncio.create_task(lines.next())
    for chunk in (b"first ", b"part", b" end\nnext"):
        reader.feed_data(chunk)
        await asyncio.sleep(0.01)  # each chunk is read on its own

    assert await asyncio.wait_for(reading, 5) == b"first part end\n"
    reader.feed_data(b" line\n")
    reader.feed_eof()
    assert await _all(lines) == [b"next line\n"]


@pytest.mark.asyncio
async def test_lines_return_a_partial_last_line_without_its_end() -> None:
    lines = Lines(_fed(b"complete\n", b"partial"), limit=1024)

    assert await lines.next() == b"complete\n"
    assert await lines.next() == b"partial"
    assert await lines.next() == b""
    assert await lines.next() == b""


@pytest.mark.asyncio
async def test_lines_keep_the_read_of_a_cancelled_call() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    reading = asyncio.create_task(lines.next())
    await asyncio.sleep(0.01)
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    reader.feed_data(b"line\n")
    reader.feed_eof()

    assert await asyncio.wait_for(lines.next(), 5) == b"line\n"
    assert await lines.next() == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [True, False], ids=("pending", "paused"))
async def test_kept_lines_return_what_is_written_later(pending: bool) -> None:
    async with (
        ctx.scope("test"),
        _running(
            "import sys\nprint('first', flush=True)\nsys.stdin.readline()\n"
            "print('second', flush=True)\nsys.stdin.read()"
        ) as process,
    ):
        lines = Lines(process.stdout, limit=1024)
        assert await asyncio.wait_for(lines.next(), 5) == b"first\n"
        call = asyncio.create_task(lines.next()) if pending else None
        await asyncio.sleep(0.05)
        keeping = asyncio.create_task(lines.keep())
        process.stdin.write(b"go\n")
        await process.stdin.drain()
        await asyncio.sleep(0.2)  # written meanwhile, read in the background

        assert await asyncio.wait_for(call or lines.next(), 5) == b"second\n"

    await asyncio.wait_for(keeping, 5)  # at the end of the output
    assert await lines.next() == b""


@pytest.mark.asyncio
async def test_keeping_takes_over_the_woken_read_of_a_call_with_its_data() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    pending = asyncio.create_task(lines.next())
    await asyncio.sleep(0.01)
    reader.feed_data(b"line\n")  # the read is woken, but kept before the call takes the data
    keeping = asyncio.create_task(lines.keep())
    reader.feed_data(b"more\n")
    reader.feed_eof()

    assert await asyncio.wait_for(pending, 5) == b"line\n"
    await asyncio.wait_for(keeping, 5)
    assert await _all(lines) == [b"more\n"]


@pytest.mark.asyncio
async def test_keeping_after_a_read_completed_keeps_its_chunk_once() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    pending = asyncio.create_task(lines.next())
    await asyncio.sleep(0.01)
    reader.feed_data(b"line\n")
    await asyncio.sleep(0)  # the read completes, the call is not resumed yet
    keeping = asyncio.create_task(lines.keep())
    reader.feed_data(b"more\n")
    reader.feed_eof()

    assert await asyncio.wait_for(pending, 5) == b"line\n"
    await asyncio.wait_for(keeping, 5)
    assert await _all(lines) == [b"more\n"]


@pytest.mark.asyncio
async def test_kept_lines_drop_what_exceeds_the_limit() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=10)
    keeping = asyncio.create_task(lines.keep())
    for chunk in (b"12345\n", b"x" * 100, b"\nlate\n"):
        reader.feed_data(chunk)
        await asyncio.sleep(0.01)  # each chunk is read on its own

    reader.feed_eof()
    await asyncio.wait_for(keeping, 5)  # read to the end, never blocked by the limit

    assert await lines.next() == b"12345\n"
    with pytest.raises(OutputOverLimit):
        await lines.next()


@pytest.mark.asyncio
async def test_cancelled_keeping_ends_the_lines_after_what_it_kept() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    keeping = asyncio.create_task(lines.keep())
    reader.feed_data(b"line\npartial")
    await asyncio.sleep(0.01)
    pending = asyncio.create_task(lines.next())
    await asyncio.sleep(0.01)
    keeping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await keeping

    assert await asyncio.wait_for(pending, 5) == b"line\n"
    assert await lines.next() == b"partial"
    assert await lines.next() == b""


@pytest.mark.asyncio
async def test_lines_ending_after_waiting_return_what_was_written_before_a_pause() -> None:
    # more than the reader buffers before it pauses, the rest waits in the pipe - written before
    # the process closed its output, which its grandchild holds open
    written = [f"{index:05d}".encode() * 20 + b"\n" for index in range(2000)]
    grandchild: int | None = None
    try:
        async with (
            ctx.scope("test"),
            _running(
                "import os, subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                f"'# {_MARK}\\nimport time; time.sleep(60)'])\n"
                "sys.stdout.write(f'{child.pid}\\n')\n"
                "for index in range(2000):\n"
                "    sys.stdout.write(f'{index:05d}' * 20 + '\\n')\n"
                "sys.stdout.flush()\n"
                "os.close(1)\n"
                "sys.stdin.read()"
            ) as process,
        ):
            lines = Lines(process.stdout, limit=1024 * 1024)
            grandchild = int(await asyncio.wait_for(lines.next(), 5))
            await asyncio.sleep(1.5)  # a consumer pausing after the output was written
            lines.end_after_waiting(0.5)

            assert await asyncio.wait_for(_all(lines), 5) == written
            assert await lines.next() == b""

    finally:
        if grandchild is not None:
            with suppress(ProcessLookupError):
                os.kill(grandchild, signal.SIGKILL)


@pytest.mark.asyncio
async def test_lines_ending_after_waiting_end_a_pending_call_with_the_partial_last_line() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    pending = asyncio.create_task(lines.next())
    reader.feed_data(b"partial")
    await asyncio.sleep(0.05)
    assert not pending.done()  # the output is held open

    lines.end_after_waiting(0.1)

    assert await asyncio.wait_for(pending, 5) == b"partial"
    assert await asyncio.wait_for(lines.next(), 5) == b""
    reader.feed_data(b"late\n")  # left to the next reader
    reader.feed_eof()
    assert await reader.read() == b"late\n"


@pytest.mark.asyncio
async def test_lines_ending_after_waiting_return_what_arrives_within_the_time() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    lines.end_after_waiting(1.0)
    pending = asyncio.create_task(lines.next())
    await asyncio.sleep(0.2)
    reader.feed_data(b"line\n")

    assert await asyncio.wait_for(pending, 5) == b"line\n"


@pytest.mark.asyncio
async def test_lines_ending_after_waiting_leave_the_reader_free_when_they_return() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    lines.end_after_waiting(0.05)

    assert await asyncio.wait_for(lines.next(), 5) == b""
    # read at once, a read of the lines which was still unwinding would refuse it
    asyncio.get_running_loop().call_soon(reader.feed_data, b"x")
    assert await asyncio.wait_for(reader.read(1), 5) == b"x"


@pytest.mark.asyncio
async def test_kept_lines_ending_after_waiting_still_read_the_output() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024)
    keeping = asyncio.create_task(lines.keep())
    lines.end_after_waiting(0.1)
    pending = asyncio.create_task(lines.next())
    reader.feed_data(b"partial")

    assert await asyncio.wait_for(pending, 5) == b"partial"
    assert await lines.next() == b""
    reader.feed_data(b"late\n")  # read, never returned
    reader.feed_eof()
    await asyncio.wait_for(keeping, 5)
    assert await lines.next() == b""


@pytest.mark.asyncio
async def test_lines_ending_after_waiting_count_every_wait_of_a_writer_which_never_stops() -> None:
    reader = asyncio.StreamReader()
    lines = Lines(reader, limit=1024 * 1024)

    async def writing() -> None:
        while True:
            reader.feed_data(b"noise\n")
            await asyncio.sleep(0.1)

    writer = asyncio.create_task(writing())
    try:
        lines.end_after_waiting(0.5)
        # each wait is shorter than the time, together they exceed it
        assert b"noise\n" in await asyncio.wait_for(_all(lines), 5)

    finally:
        writer.cancel()


class _SlowlyUnwinding(asyncio.StreamReader):
    # a cancelled read unwinds only once let to, a call may be cancelled meanwhile
    def __init__(self) -> None:
        super().__init__()
        self.unwind = asyncio.Event()

    async def read(self, n: int = -1) -> bytes:
        try:
            return await super().read(n)

        except asyncio.CancelledError:
            await self.unwind.wait()
            raise


async def _cancelled_while_unwinding(reader: _SlowlyUnwinding, lines: Lines) -> asyncio.Task[bytes]:
    pending = asyncio.create_task(lines.next())
    reader.feed_data(b"partial")
    lines.end_after_waiting(0.05)
    await asyncio.sleep(0.2)  # waited for too long, the read is unwinding
    pending.cancel()
    await asyncio.sleep(0.05)
    return pending


@pytest.mark.asyncio
async def test_lines_cancelled_while_ending_after_waiting_keep_the_partial_last_line() -> None:
    reader = _SlowlyUnwinding()
    lines = Lines(reader, limit=1024)
    pending = await _cancelled_while_unwinding(reader, lines)
    reader.unwind.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, 5)

    assert await asyncio.wait_for(lines.next(), 5) == b"partial"
    assert await lines.next() == b""


@pytest.mark.asyncio
async def test_lines_cancelled_while_ending_after_waiting_leave_the_reader_free() -> None:
    reader = _SlowlyUnwinding()
    lines = Lines(reader, limit=1024)
    pending = await _cancelled_while_unwinding(reader, lines)
    try:
        assert not pending.done()  # the cancellation waits for the read to unwind

    finally:
        reader.unwind.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, 5)

    # read at once, a read of the lines which was still unwinding would refuse it
    asyncio.get_running_loop().call_soon(reader.feed_data, b"x")
    assert await asyncio.wait_for(reader.read(1), 5) == b"x"


@pytest.mark.asyncio
async def test_cancelled_keeping_reports_a_failure_of_the_read_it_took_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unretrieved: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _, context: unretrieved.append(context))
    try:
        async with ctx.scope("test"):
            with caplog.at_level(logging.ERROR):
                reader = asyncio.StreamReader()
                lines = Lines(reader, limit=1024)
                pending = asyncio.create_task(lines.next())
                await asyncio.sleep(0.01)
                keeping = asyncio.create_task(lines.keep())
                await asyncio.sleep(0.01)  # waiting for the read it took over
                # the read fails in the same iteration as keeping is cancelled
                reader.set_exception(OSError("secret message"))
                keeping.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await keeping

                assert await asyncio.wait_for(pending, 5) == b""
                del pending, keeping
                gc.collect()
                await asyncio.sleep(0)
                gc.collect()

    finally:
        loop.set_exception_handler(None)

    assert unretrieved == []
    assert "OSError" in caplog.text
    assert "secret message" not in caplog.text
