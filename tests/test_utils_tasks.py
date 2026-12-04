import asyncio
import gc
import logging
import threading
from typing import Any

import pytest
from haiway import ctx

from draive.utils._tasks import abandon, completed, reap, threaded


@pytest.mark.asyncio
async def test_cleanup_of_cancelled_call_runs_off_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    started = threading.Event()
    release = threading.Event()
    cleaning = threading.Event()
    finish = threading.Event()
    cleaned_in: list[int] = []

    def call() -> str:
        started.set()
        release.wait(5)
        return "made"

    def cleanup(value: str) -> None:
        assert value == "made"
        cleaned_in.append(threading.get_ident())
        cleaning.set()
        finish.wait(5)  # a slow cleanup must not stall the event loop

    task = asyncio.create_task(threaded(call, cleanup=cleanup))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)  # the caller is not made to wait for the thread
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(cleaning.wait, 2), 3)
        await asyncio.sleep(0)  # the loop stays responsive while the cleanup is blocked
        assert len(cleaned_in) == 1
        assert cleaned_in[0] != loop_thread
    finally:
        release.set()
        finish.set()


@pytest.mark.asyncio
async def test_completed_returns_the_result_and_raises_the_failure() -> None:
    async def result() -> str:
        return "done"

    async def failing() -> str:
        raise ValueError("failed")

    assert await completed(asyncio.create_task(result())) == "done"
    with pytest.raises(ValueError, match="failed"):
        await completed(asyncio.create_task(failing()))


@pytest.mark.asyncio
async def test_completed_lets_the_task_finish_when_the_caller_is_cancelled() -> None:
    finished = asyncio.Event()

    async def working() -> None:
        await asyncio.sleep(0.1)
        finished.set()

    waiting = asyncio.create_task(completed(asyncio.create_task(working())))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert finished.is_set()


@pytest.mark.asyncio
async def test_completed_prefers_the_cancellation_to_a_failure_of_the_task(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unretrieved: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _, context: unretrieved.append(context))
    seen: list[BaseException] = []

    async def failing() -> None:
        await asyncio.sleep(0.1)
        raise ValueError("secret message")

    async def caller(task: asyncio.Task[None]) -> None:
        try:
            await completed(task)

        except Exception as exc:  # a failure of the task must not be seen here
            seen.append(exc)

    try:
        async with ctx.scope("test"):
            with caplog.at_level(logging.ERROR):
                task = asyncio.create_task(failing())
                waiting = asyncio.create_task(caller(task))
                await asyncio.sleep(0)
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting

                del task, waiting
                gc.collect()
                await asyncio.sleep(0)
                gc.collect()

    finally:
        loop.set_exception_handler(None)

    assert seen == []
    assert unretrieved == []
    assert "ValueError" in caplog.text
    assert "secret message" not in caplog.text


@pytest.mark.asyncio
async def test_abandon_cancels_the_tasks_and_hands_slow_ones_to_the_background() -> None:
    cleaned = asyncio.Event()

    async def quick() -> None:
        await asyncio.Event().wait()

    async def slow() -> None:
        try:
            await asyncio.Event().wait()

        finally:
            await asyncio.sleep(0.2)
            cleaned.set()

    async with ctx.scope("test"):
        tasks = (asyncio.create_task(quick()), asyncio.create_task(slow()))
        await asyncio.sleep(0)
        await abandon(tasks, grace=0.05)
        assert tasks[0].cancelled()
        assert not tasks[1].done()  # still cleaning up, supervised in the background
        await asyncio.wait_for(cleaned.wait(), 2)


@pytest.mark.asyncio
async def test_reap_reports_the_type_of_a_failure_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failing() -> None:
        raise RuntimeError("sk-secret-token")

    async with ctx.scope("test"):
        task = asyncio.create_task(failing())
        with caplog.at_level("ERROR"):
            await reap(task)

    assert "RuntimeError" in caplog.text
    assert "sk-secret-token" not in caplog.text
