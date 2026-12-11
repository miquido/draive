import asyncio
import os
import signal
import sys
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager, suppress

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
