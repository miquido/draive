import asyncio
import os

import pytest

from draive.utils._pipes import StderrTail, output_pipe


async def _drained(
    tail: StderrTail,
    *chunks: bytes,
) -> None:
    pipe, writer = await output_pipe(1024)
    try:
        task = asyncio.create_task(tail.drain(pipe.reader))
        for chunk in chunks:
            os.write(writer, chunk)
            await asyncio.sleep(0.01)  # each chunk is read on its own

        os.close(writer)
        writer = -1
        await asyncio.wait_for(task, 5)

    finally:
        if writer >= 0:
            os.close(writer)

        pipe.close()


@pytest.mark.asyncio
async def test_pipe_ends_when_the_write_end_closes() -> None:
    pipe, writer = await output_pipe(1024)
    os.write(writer, b"line\n")
    os.close(writer)

    assert await pipe.reader.readline() == b"line\n"
    assert await pipe.reader.readline() == b""
    pipe.close()


@pytest.mark.asyncio
async def test_closing_the_pipe_ends_the_reader_while_the_write_end_is_open() -> None:
    pipe, writer = await output_pipe(1024)
    try:
        reading = asyncio.create_task(pipe.reader.read(10))
        await asyncio.sleep(0.01)
        pipe.close()

        assert await asyncio.wait_for(reading, 5) == b""

    finally:
        os.close(writer)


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
