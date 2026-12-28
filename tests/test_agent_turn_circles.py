from asyncio import create_task, gather, sleep, timeout
from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from random import Random
from uuid import UUID, uuid4

import pytest
from haiway import ctx

from draive.agents import AgentMemory, AgentReentrant, AgentThread
from tests._agent_turns import assert_mutual_delegation_ends

type _Key = tuple[str, UUID]


def _call(name: str, thread: UUID, *within: AgentThread) -> AgentThread:
    """A call of the agent made within the innermost of the given ones, outermost first."""
    return AgentThread(
        identifier=thread,
        agent_uri=f"agent://{name}",
        enclosing=tuple(call.execution for call in within),
    )


@pytest.mark.parametrize("length", [2, 3, 5])
@pytest.mark.asyncio
async def test_call_closing_a_circle_is_refused_at_once(length: int) -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    outer = _call("outer", thread)
    owners = [_call(str(index), thread, outer) for index in range(length)]
    for call in (outer, *owners):
        await memory.begin(call, None)

    inner = [
        _call(str((index + 1) % length), thread, outer, owner) for index, owner in enumerate(owners)
    ]
    waiting = [create_task(memory.begin(call, None)) for call in inner[:-1]]
    await sleep(0)
    async with timeout(1):
        with pytest.raises(AgentReentrant):
            await memory.begin(inner[-1], None)

        with pytest.raises(AgentReentrant):
            await memory.discard(inner[-1])

        assert not any(task.done() for task in waiting)
        # the owner whose call was refused ends, each of the others gets its turn after it
        for index in reversed(range(length)):
            memory.release(owners[index])
            if index:
                await waiting[index - 1]
                memory.release(inner[index - 1])


# the circle is there only after the turn went to the call waiting behind its first owner
@pytest.mark.asyncio
async def test_circle_through_a_turn_handed_over_is_refused() -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    unrelated, first, second = _call("b", thread), _call("a", thread), _call("c", thread)
    for call in (unrelated, first, second):
        await memory.begin(call, None)

    ahead, behind = _call("b", thread, second), _call("b", thread, first)
    waiting = [create_task(memory.begin(call, None)) for call in (ahead, behind)]
    await sleep(0)
    memory.release(unrelated)
    async with timeout(1):
        await waiting[0]
        with pytest.raises(AgentReentrant):  # it waits for `first`, which waits behind it
            await memory.begin(_call("a", thread, second, ahead), None)

        memory.release(ahead)
        await waiting[1]


# `preparing=` of a memory can start calls before the turn of the call is granted
@pytest.mark.asyncio
async def test_circle_through_a_call_still_in_line_is_refused() -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    owner, call = _call("a", thread), _call("a", thread)
    await memory.begin(owner, None)
    waiting = create_task(memory.begin(call, None))
    await sleep(0)
    async with timeout(1):
        with pytest.raises(AgentReentrant):
            await memory.begin(_call("a", thread, call), None)

        memory.release(owner)
        await waiting


@pytest.mark.asyncio
async def test_longer_circle_through_a_call_still_in_line_is_refused() -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    owner, other, call = _call("a", thread), _call("b", thread), _call("a", thread)
    for item in (owner, other):
        await memory.begin(item, None)

    # `other` waits for its own call, which is in line behind `call`
    waiting = []
    for item in (call, _call("a", thread, other)):
        waiting.append(create_task(memory.begin(item, None)))
        await sleep(0)

    async with timeout(1):
        with pytest.raises(AgentReentrant):
            await memory.begin(_call("b", thread, call), None)

        memory.release(owner)
        await waiting[0]
        memory.release(call)
        await waiting[1]


@pytest.mark.parametrize("ended", ["cancelled", "released"])
@pytest.mark.asyncio
async def test_ended_wait_closes_no_circle(ended: str) -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    first, second = _call("a", thread), _call("b", thread)
    for call in (first, second):
        await memory.begin(call, None)

    inner = _call("b", thread, first)
    waiting = create_task(memory.begin(inner, None))
    await sleep(0)
    # started first, it runs before the other call can leave
    allowed = create_task(memory.begin(_call("a", thread, second), None))
    if ended == "cancelled":
        waiting.cancel()

    else:
        memory.release(second)  # granted, but the call did not run yet
        memory.release(inner)

    await sleep(0)
    assert not allowed.done()
    memory.release(first)
    async with timeout(1):
        await allowed

    await gather(waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_parallel_calls_of_a_shared_agent_wait() -> None:
    # a diamond is not a circle, neither are waits of unrelated calls
    memory, thread, other = AgentMemory.volatile(turn_timeout=None), uuid4(), uuid4()
    outer = _call("outer", thread)
    first, second = _call("a", thread, outer), _call("b", thread, outer)
    another = _call("outer", other)
    for call in (outer, first, second, another):
        await memory.begin(call, None)

    calls = [
        _call("shared", thread, outer, first),
        _call("shared", thread, outer, second),
        _call("a", thread, another),
        _call("outer", other, outer, second),
    ]
    waiting = [create_task(memory.begin(call, None)) for call in calls]
    await sleep(0)
    assert [task.done() for task in waiting] == [True, False, False, False]
    for call in (calls[0], first, another, calls[1], calls[2], calls[3]):
        memory.release(call)
        await sleep(0)

    async with timeout(1):
        await gather(*waiting)


def _granted(
    call: AgentThread,
    lines: Mapping[_Key, Sequence[AgentThread]],
) -> bool:
    """Tells if the call waiting at the end of its line would ever get the turn.

    Plays the rest of the run, each owner ends as soon as no call within it waits.
    """
    remaining = {key: [*line] for key, line in lines.items()}
    ending = True
    while ending:
        ending = False
        for line in remaining.values():
            if line and line[0] is call:
                return True

            waiting = [item for other in remaining.values() for item in other[1:]]
            if line and not any(line[0].execution in item.enclosing for item in waiting):
                del line[0]
                ending = True

    return False


# calls nested at random, nothing limits the waits - any circle left would never end
@pytest.mark.parametrize("seed", range(150))
@pytest.mark.asyncio
async def test_random_calls_end_and_only_circles_are_refused(seed: int) -> None:
    random, memory = Random(seed), AgentMemory.volatile(turn_timeout=None)
    threads = (uuid4(), uuid4())
    # the owner of each turn followed by its line, kept apart from the memory
    lines: MutableMapping[_Key, MutableSequence[AgentThread]] = {}

    async def run(*within: AgentThread) -> None:
        thread = threads[random.random() < 0.2]
        call = _call(random.choice("abcd"), thread, *within)
        for _ in range(random.randint(0, 3)):
            await sleep(0)

        # some calls start others before they wait, and await them within the turn
        early = [create_task(run(*within, call)) for _ in range(len(within) < 4)]
        if early and random.random() < 0.7:
            await early.pop()

        else:
            await sleep(0)

        line = lines.setdefault((call.agent_uri, call.identifier), [])
        line.append(call)
        try:
            await memory.begin(call, None)

        except AgentReentrant:
            assert not _granted(call, lines)
            line.remove(call)
            await gather(*early)
            return

        assert line[0] is call
        try:
            await gather(*early)
            for _ in range(random.randint(0, 2)):  # rounds of parallel calls
                if len(within) < 4:
                    await gather(*(run(*within, call) for _ in range(random.randint(0, 2))))

        finally:
            line.remove(call)
            memory.release(call)

    async with timeout(5):
        await gather(*(run() for _ in range(4)))

    assert not any(lines.values())


@pytest.mark.asyncio
async def test_agents_delegating_to_each_other_end() -> None:
    async with ctx.scope("test"):
        await assert_mutual_delegation_ends(AgentMemory.volatile(turn_timeout=None))
