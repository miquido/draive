import asyncio
import logging

import pytest
from haiway import State, ctx

from draive.codex._callbacks import CallbackExpired, CallbackFailed, callback_result


class CallbackState(State):
    value: str


@pytest.mark.asyncio
async def test_callback_result_preserves_context_and_local_timeout() -> None:
    async def read() -> str:
        return ctx.state(CallbackState).value

    async def fail() -> str:
        raise TimeoutError("callback timeout")

    async with ctx.scope("test", CallbackState(value="scoped")):
        deadline = asyncio.get_running_loop().time() + 2
        assert await callback_result(read, deadline=deadline, grace=0.05) == "scoped"
        with pytest.raises(CallbackFailed) as failure:
            await callback_result(fail, deadline=deadline, grace=0.05)
        assert failure.value.error == "TimeoutError"
        assert "callback timeout" not in str(failure.value)
        assert failure.value.__cause__ is None
        assert failure.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_callback_cleanup_does_not_delay_caller(cancel: bool) -> None:
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def callback() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()

    async with ctx.scope("test"):
        deadline = asyncio.get_running_loop().time() + (10 if cancel else 0.1)
        task = asyncio.create_task(callback_result(callback, deadline=deadline, grace=0.05))
        try:
            await asyncio.wait_for(started.wait(), 2)
            if cancel:
                task.cancel()
            done, _ = await asyncio.wait((task,), timeout=2)
            assert task in done
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    task.result()
            else:
                with pytest.raises(CallbackExpired):
                    task.result()
            await asyncio.wait_for(cleaning.wait(), 2)
            assert not finished.is_set()
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if started.is_set():
                await asyncio.wait_for(finished.wait(), 2)


@pytest.mark.asyncio
async def test_scoped_child_cleanup_does_not_block_caller_scope() -> None:
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def child() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()

    async def callback() -> None:
        ctx.spawn(child)
        await started.wait()
        await asyncio.Event().wait()

    async def caller() -> None:
        async with ctx.scope("test"):
            with pytest.raises(CallbackExpired):
                await callback_result(
                    callback, deadline=asyncio.get_running_loop().time() + 0.1, grace=0.05
                )

    task = asyncio.create_task(caller())
    try:
        await asyncio.wait_for(started.wait(), 2)
        done, _ = await asyncio.wait((task,), timeout=2)
        assert task in done
        task.result()
        await asyncio.wait_for(cleaning.wait(), 2)
        assert not finished.is_set()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_short_cleanup_finishes_within_grace(cancel: bool) -> None:
    started = asyncio.Event()
    finished = asyncio.Event()

    async def callback() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.05)
            finished.set()

    async with ctx.scope("test"):
        deadline = asyncio.get_running_loop().time() + (10 if cancel else 0.1)
        task = asyncio.create_task(callback_result(callback, deadline=deadline, grace=2))
        await asyncio.wait_for(started.wait(), 2)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else CallbackExpired):
            await task
        assert finished.is_set()


@pytest.mark.asyncio
async def test_callback_failures_are_redacted_from_logs(caplog: pytest.LogCaptureFixture) -> None:
    secret = "secret-token-value"
    cleaned = asyncio.Event()

    async def failing() -> None:
        raise ValueError(secret)

    async def slow_failing_cleanup() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.1)
            cleaned.set()
            raise ValueError(secret)

    caplog.set_level(logging.DEBUG)
    async with ctx.scope("test"):
        deadline = asyncio.get_running_loop().time() + 2
        with pytest.raises(CallbackFailed):
            await callback_result(failing, deadline=deadline, grace=0.01)
        with pytest.raises(CallbackExpired):
            await callback_result(
                slow_failing_cleanup,
                deadline=asyncio.get_running_loop().time() + 0.05,
                grace=0.01,
            )
        await asyncio.wait_for(cleaned.wait(), 2)
        await asyncio.sleep(0.05)
    assert "ValueError" in caplog.text
    assert secret not in caplog.text
