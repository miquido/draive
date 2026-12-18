import asyncio

import pytest

from draive.mcp.client import _concurrently  # pyright: ignore[reportPrivateUsage]


async def _failing_soon() -> int:
    await asyncio.sleep(0.01)
    raise ValueError("failed")


async def _released_slowly() -> int:
    try:
        await asyncio.sleep(10)

    finally:
        # a response release that takes a while after the cancellation
        await asyncio.shield(asyncio.sleep(0.05))

    return 0


@pytest.mark.asyncio
async def test_failure_of_one_propagates_once_the_others_ended() -> None:
    with pytest.raises(ValueError, match="failed"):
        await _concurrently((_failing_soon(), _released_slowly()))


@pytest.mark.asyncio
async def test_caller_cancelled_while_the_others_are_cancelled_is_cancelled() -> None:
    task = asyncio.create_task(_concurrently((_failing_soon(), _released_slowly())))
    await asyncio.sleep(0.03)  # the failure happened, the other one is being released
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
