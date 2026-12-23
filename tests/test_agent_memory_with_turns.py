"""Turns added to a memory which only recalls and remembers, interrupted turns included."""

import logging
from asyncio import Event, create_task, timeout
from typing import Any
from uuid import uuid4

import pytest
from haiway import State, ctx

from draive.agents import (
    AgentMemory,
    AgentMessageHandled,
    AgentThread,
)
from draive.agents._turns import REJECTED_REQUEST
from draive.models import ModelContext, ModelInput, ModelInputInvalid
from draive.multimodal import MultimodalContent
from tests._agent_turns import (
    BLOCK,
    Appending,
    Interruption,
    ScriptedModel,
    agent_with,
    answer,
    assert_mutual_delegation_ends,
    closed,
    collected,
    element,
    message,
    probe,
    rejection,
    text,
)
from tests.test_agent_interruptions import no_corrections

# runs here for the tests below as well
__all__ = ("no_corrections",)


@pytest.mark.asyncio
async def test_agents_delegating_to_each_other_end() -> None:
    async with ctx.scope("test"):
        await assert_mutual_delegation_ends(Appending().memory())


# the block and the shortened history do not get in the way of continuing
@pytest.mark.asyncio
async def test_transformed_history() -> None:
    history, thread, model = Appending(recalled=1), uuid4(), ScriptedModel((text("first"),))
    memory = history.memory()
    agent = agent_with(memory)
    first, second, third = (message(name, thread) for name in ("first", "second", "third"))
    async with ctx.scope("test", model.state):
        await collected(agent.respond(first))
        assert await collected(agent.resume(thread=thread)) == ""  # not even for the block

        model.extend((Interruption(),), (text("second"),))
        with pytest.raises(Interruption):
            await collected(agent.respond(second))

        assert await collected(agent.resume(thread=thread)) == "second"
        assert model.contexts[1:] == [(BLOCK, answer("first"), element(second))] * 2
        assert history.elements[thread] == [
            *(element(first), answer("first")),
            *(element(second), answer("second")),
        ]

        # the first message is not recalled anymore, so it is a new one
        model.extend((text("again"),), (Interruption(),))
        assert await collected(agent.respond(first)) == "again"
        with pytest.raises(Interruption):
            await collected(agent.respond(second))

        # closed work is remembered with what is recalled for it
        model.extend((text("third"),))
        assert await collected(agent.respond(third)) == "third"
        assert history.elements[thread][6:] == [*closed(second), element(third), answer("third")]
        assert history.recalls[-2:] == [closed(second), (element(third),)]


# messages answered at the end of a turn are a part of the same turn
@pytest.mark.asyncio
async def test_turn_is_remembered_once() -> None:
    history, thread = Appending(), uuid4()
    start, sent, late = (message(name, thread) for name in ("start", "sent", "late"))
    remembering, unblocked = Event(), Event()

    async def remember(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        remembering.set()
        await unblocked.wait()
        await history.remembering(thread, context)

    agent = agent_with(AgentMemory(recalling=history.recalling, remembering=remember).with_turns())

    async def send() -> None:
        await agent.send(sent)

    model = ScriptedModel((send, text("first")), (text("second"),), (text("third"),))
    async with ctx.scope("test", model.state), timeout(5):
        task = create_task(collected(agent.respond(start)))
        await remembering.wait()
        assert history.elements == {}
        await agent.send(late)  # the turn has already ended, it waits for the next one
        unblocked.set()
        assert await task == "firstsecond"
        turn = [element(start), answer("first"), element(sent), answer("second")]
        assert history.elements[thread] == turn
        assert await collected(agent.resume(thread=thread)) == "third"
        assert history.elements[thread] == [*turn, element(late), answer("third")]
        with pytest.raises(AgentMessageHandled):
            await collected(agent.respond(late))


@pytest.mark.asyncio
async def test_failed_remember_is_repeated() -> None:
    history, thread, model = Appending(), uuid4(), ScriptedModel((text("first"),))
    agent = agent_with(history.memory())
    start, sent = message("start", thread), message("sent", thread)
    async with ctx.scope("test", model.state):
        history.failing = True
        with pytest.raises(Interruption):
            await collected(agent.respond(start))

        await agent.send(sent)
        with pytest.raises(Interruption):  # nothing is lost when it fails again
            await collected(agent.respond(message("other", thread)))

        history.failing = False
        with pytest.raises(AgentMessageHandled):
            await collected(agent.respond(start))

        assert history.elements[thread] == [element(start), answer("first")]
        model.extend((text("second"),))
        assert await collected(agent.resume(thread=thread)) == "second"
        assert model.contexts[-1] == (element(start), answer("first"), element(sent))


# a dropped message needs neither of them
@pytest.mark.asyncio
async def test_failed_recall_after_a_rejection_loses_nothing() -> None:
    storage, thread, model = Appending(), uuid4(), ScriptedModel((rejection(),))
    agent = agent_with(storage.memory())
    sent, late, new = (message(name, thread) for name in ("sent", "late", "new"))
    async with ctx.scope("test", model.state):
        await agent.send(sent)
        with pytest.raises(ModelInputInvalid):
            await collected(agent.respond(message("rejected", thread)))

        await agent.send(late)
        storage.recalls.clear()
        storage.unavailable = storage.failing = True
        for _ in range(2):
            with pytest.raises(Interruption):
                await collected(agent.respond(new))

        storage.unavailable = storage.failing = False
        model.extend((text("done"),))
        assert await collected(agent.respond(new)) == "done"

    begun = (element(late), element(new))
    assert storage.recalls == [begun] * 3
    assert storage.elements[thread] == [*begun, answer("done")]


# the drop is stored along with remembering the answer before it, the recall behind it can fail
@pytest.mark.asyncio
async def test_drop_is_logged_when_the_turn_does_not_begin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    history, execution = Appending(), probe(uuid4())

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        await history.remembering(thread, context)
        history.unavailable = True

    memory = AgentMemory(recalling=history.recalling, remembering=remembering).with_turns()
    first, rejected, new = (
        element(message(name, execution.identifier)) for name in ("first", "rejected", "new")
    )
    async with ctx.scope("test"):
        await memory.begin(execution, first)
        await memory.record(execution, answer("done"))
        await memory.enqueue(execution, rejected)
        await memory.receive(execution)
        await memory.record(execution, REJECTED_REQUEST)
        memory.release(execution)
        with pytest.raises(Interruption):
            await memory.begin(execution, new)

        assert len([r for r in caplog.records if "Dropped 1 rejected" in r.getMessage()]) == 1
        history.unavailable = False
        assert await memory.begin(execution, new) == (first, answer("done"), new)
        assert len([r for r in caplog.records if "Dropped" in r.getMessage()]) == 1


# messages sent while the memory recalls or remembers at the beginning of a turn stay queued
@pytest.mark.parametrize("operation", ["recalling", "remembering"])
@pytest.mark.asyncio
async def test_message_sent_while_a_turn_begins(operation: str) -> None:
    history, execution, late = Appending(), probe(uuid4()), []

    async def send_late() -> None:
        if len(late) < 2:
            late.append(ModelInput.of(MultimodalContent.of(f"late {len(late)}")))
            await memory.enqueue(execution, late[-1])

    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        if operation == "recalling":
            await send_late()

        return await history.recalling(thread, context)

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        if operation == "remembering":
            await send_late()

        await history.remembering(thread, context)

    memory = AgentMemory(recalling=recalling, remembering=remembering).with_turns()
    taken, new = (ModelInput.of(MultimodalContent.of(name)) for name in ("taken", "new"))
    await memory.enqueue(execution, taken)
    late.extend((taken, taken))  # not yet
    await memory.begin(execution, element(message("closed", execution.identifier)))
    memory.release(execution)
    late.clear()
    context = await memory.begin(execution, new)
    assert context[-2:] == (taken, new)
    assert late
    assert await memory.receive(execution) == tuple(late)


class _Marker(State):
    pass


@pytest.mark.parametrize("bound_first", [False, True])
@pytest.mark.asyncio
async def test_context_of_the_memory(bound_first: bool) -> None:
    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        assert ctx.contains_state(_Marker)
        return context

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        assert ctx.contains_state(_Marker)

    memory = AgentMemory(recalling=recalling, remembering=remembering)
    assert not memory.supports_turns
    memory = (
        memory.with_ctx(_Marker()).with_turns()
        if bound_first
        else memory.with_turns().with_ctx(_Marker())
    )
    assert memory.supports_turns
    model = ScriptedModel((text("done"),))
    async with ctx.scope("test", model.state):
        assert await collected(agent_with(memory).respond(message("start", uuid4()))) == "done"


@pytest.mark.parametrize("limit", ["queue_limit", "turn_timeout"])
def test_limits_are_positive(limit: str) -> None:
    with pytest.raises(ValueError, match=limit):
        AgentMemory.disabled.with_turns(**{limit: 0})


# nothing pending, nothing kept
@pytest.mark.asyncio
async def test_ended_turns_take_no_space() -> None:
    memory, model = Appending().memory(), ScriptedModel(*((text("done"),) for _ in range(5)))
    async with ctx.scope("test", model.state):
        for _ in range(5):
            await collected(agent_with(memory).respond(message("start", uuid4())))

    assert memory._turns is not None
    assert not memory._turns.receiving.__self__._threads


@pytest.mark.asyncio
async def test_message_sent_while_a_turn_begins_with_it_is_stored_once() -> None:
    storage, thread, model = Appending(), uuid4(), ScriptedModel((text("one"),))
    beginning, sent = Event(), Event()

    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        beginning.set()
        await sent.wait()
        return await storage.recalling(thread, context)

    memory = AgentMemory(recalling=recalling, remembering=storage.remembering).with_turns()
    agent, given = agent_with(memory), message("given", thread)
    async with timeout(5), ctx.scope("test", model.state):
        responding = create_task(collected(agent.respond(given)))
        await beginning.wait()
        await agent.send(given)
        sent.set()
        assert await responding == "one"

    assert storage.elements[thread] == [element(given), answer("one")]
