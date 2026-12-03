import asyncio
import threading

import pytest

from draive.claude._completion import threaded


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
