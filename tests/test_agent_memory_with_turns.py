"""Turns added to a memory which only recalls and remembers, interrupted turns included."""

import logging
from asyncio import CancelledError, Event, create_task, timeout
from collections.abc import Awaitable, Callable, MutableSequence, Sequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import State, ctx

from draive.agents import (
    AgentMemory,
    AgentMessageHandled,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
)
from draive.models import ModelContext, ModelInput, ModelInputInvalid
from draive.multimodal import MultimodalContent
from tests._agent_memory import direct_output, requesting
from tests._agent_memory import response as tool_response
from tests._agent_turns import (
    BLOCK,
    REFUSED_ANSWER,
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
    refused,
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
        await memory.record(execution, AgentRequestRejected())
        memory.release(execution)
        with pytest.raises(Interruption):
            await memory.begin(execution, new)

        assert len([r for r in caplog.records if "Dropped 1 rejected" in r.getMessage()]) == 1
        history.unavailable = False
        assert await memory.begin(execution, new) == (first, answer("done"), new)
        assert len([r for r in caplog.records if "Dropped" in r.getMessage()]) == 1


class _Refused:
    """A remembered answer made of tool output and a message refused right after it."""

    def __init__(self) -> None:
        self.storage = Appending()
        self.remembered: MutableSequence[ModelContext] = []
        self.remembering: Callable[[], Awaitable[None]] = self._nothing
        self.execution = probe(uuid4())
        self.memory = AgentMemory(
            recalling=self.storage.recalling, remembering=self._remember
        ).with_turns()
        self.first, self.rejected, self.new, self.late = (
            element(message(name, self.execution.identifier))
            for name in ("first", "rejected", "new", "late")
        )
        self.kept: ModelContext = (self.first, requesting("a"))
        self.unseen: ModelContext = (
            *self.kept,
            ModelInput.of(tool_response("a")),
            direct_output("a"),
        )
        self.withheld: ModelContext = (
            *self.kept,
            ModelInput.of(refused(*requesting("a").tool_requests)),
            REFUSED_ANSWER,
        )

    async def _nothing(self) -> None:
        pass

    async def _remember(self, thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        await self.remembering()
        await self.storage.remembering(thread, context)
        self.remembered.append(context)

    async def refuse(self) -> None:
        await self.answer()
        await self.memory.begin(self.execution, self.rejected)
        await self.memory.record(self.execution, AgentRequestRejected())
        self.memory.release(self.execution)

    async def answer(self) -> None:
        await self.memory.begin(self.execution, self.first)
        await self.memory.record(self.execution, requesting("a"), tool_response("a"))
        await self.memory.record(self.execution, direct_output("a"))
        assert await self.memory.finish(self.execution, self.unseen) == ()
        assert self.remembered == [self.unseen]
        self.remembered.clear()


# the edited history is remembered once and alone, the turn remembers the rest when it ends
@pytest.mark.asyncio
async def test_withheld_answer_is_remembered_before_the_turn() -> None:
    refusal = _Refused()
    await refusal.refuse()
    refusal.storage.recalls.clear()
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (*refusal.withheld, refusal.new)
    assert refusal.remembered == [refusal.withheld]
    assert refusal.storage.recalls == [(refusal.new,)]
    await refusal.memory.record(refusal.execution, answer("done"))
    await refusal.memory.finish(refusal.execution, (*context, answer("done")))
    assert refusal.remembered == [refusal.withheld, (*context, answer("done"))]
    assert refusal.storage.elements[refusal.execution.identifier] == [*context, answer("done")]


# the rejected message and its rejection stay, so the next attempt does the same
@pytest.mark.parametrize("failing", ["recall", "remember"])
@pytest.mark.parametrize("following", ["new", "rejected"])
@pytest.mark.asyncio
async def test_failure_to_withhold_an_answer_is_repeated(
    failing: str,
    following: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    refusal = _Refused()
    async with ctx.scope("test"):
        await refusal.refuse()
        refusal.storage.unavailable = failing == "recall"
        refusal.storage.failing = failing == "remember"
        with pytest.raises(Interruption):
            await refusal.memory.begin(refusal.execution, refusal.new)

        with pytest.raises(Interruption):
            await refusal.memory.begin(refusal.execution, refusal.new)

        assert refusal.storage.elements[refusal.execution.identifier] == [*refusal.unseen]
        assert not [r for r in caplog.records if "Withheld" in r.getMessage()]
        refusal.storage.unavailable = refusal.storage.failing = False
        if following == "rejected":  # repeated unchanged, the failed turns left it in place
            context = await refusal.memory.begin(refusal.execution, refusal.rejected)
            assert context == (*refusal.unseen, refusal.rejected)
            assert refusal.remembered == []
            return

        context = await refusal.memory.begin(refusal.execution, refusal.new)
        assert context == (*refusal.withheld, refusal.new)
        assert refusal.remembered == [refusal.withheld]
        assert len([r for r in caplog.records if "Withheld" in r.getMessage()]) == 1


@pytest.mark.asyncio
async def test_message_sent_while_an_answer_is_withheld_stays_queued() -> None:
    refusal = _Refused()
    await refusal.refuse()

    async def send() -> None:
        await refusal.memory.enqueue(refusal.execution, refusal.late)

    refusal.remembering = send
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (*refusal.withheld, refusal.new)
    assert await refusal.memory.receive(refusal.execution) == (refusal.late,)


# the history is recalled alone, there is no message to recall it for
@pytest.mark.asyncio
async def test_discarding_remembers_the_withheld_answer() -> None:
    refusal = _Refused()
    await refusal.refuse()
    refusal.storage.recalls.clear()

    async def send() -> None:
        await refusal.memory.enqueue(refusal.execution, refusal.late)

    refusal.remembering = send
    await refusal.memory.discard(refusal.execution)
    assert refusal.storage.recalls == [()]
    assert refusal.remembered == [refusal.withheld]
    await refusal.memory.discard(refusal.execution)
    assert refusal.storage.recalls == [()]
    assert refusal.remembered == [refusal.withheld]
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (*refusal.withheld, refusal.late, refusal.new)
    assert refusal.remembered == [refusal.withheld]


# neither recalled nor remembered unless the refused output can only be in the remembered history
@pytest.mark.parametrize(
    ("items", "recalls"),
    [
        ((), []),
        ((AgentRequestAccepted(), AgentRequestRejected()), []),
        ((requesting("b"), tool_response("b"), AgentRequestRejected()), []),
        # the answer is not remembered yet, it is changed where it is
        ((requesting("b"), tool_response("b"), direct_output("b"), AgentRequestRejected()), []),
        ((answer("seen"), AgentRequestRejected()), []),
        ((AgentRequestRejected(),), [()]),
    ],
    ids=["not refused", "accepted", "output", "pending direct output", "pending answer", "refused"],
)
@pytest.mark.asyncio
async def test_discarding_uses_the_history_only_when_needed(
    items: Sequence[Any],
    recalls: Sequence[ModelContext],
) -> None:
    refusal = _Refused()
    refusal.unseen = (*refusal.unseen[:-1], answer("seen"))
    await refusal.memory.remember(refusal.execution, await _recalled(refusal))
    await refusal.memory.begin(refusal.execution, refusal.rejected)
    await refusal.memory.record(refusal.execution, *items)
    refusal.memory.release(refusal.execution)
    refusal.remembered.clear()
    refusal.storage.recalls.clear()
    await refusal.memory.discard(refusal.execution)
    assert refusal.storage.recalls == recalls
    assert refusal.remembered == []  # an answer of the model is not edited


# the work and its rejection stay, so it can be repeated or the request can be sent again
@pytest.mark.parametrize("failing", ["recall", "remember", "cancelled"])
@pytest.mark.parametrize("following", ["discard", "rejected"])
@pytest.mark.asyncio
async def test_failure_to_withhold_an_answer_by_discarding(
    failing: str,
    following: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    refusal = _Refused()
    remembering = Event()

    async def block() -> None:
        remembering.set()
        await Event().wait()

    async with ctx.scope("test"), timeout(10):
        await refusal.refuse()
        refusal.storage.unavailable = failing == "recall"
        refusal.storage.failing = failing == "remember"
        if failing == "cancelled":
            refusal.remembering = block
            discarding = create_task(refusal.memory.discard(refusal.execution))
            await remembering.wait()
            await refusal.memory.enqueue(refusal.execution, refusal.late)
            discarding.cancel()
            with pytest.raises(CancelledError):
                await discarding

        else:
            await refusal.memory.enqueue(refusal.execution, refusal.late)
            with pytest.raises(Interruption):
                await refusal.memory.discard(refusal.execution)

        assert refusal.storage.elements[refusal.execution.identifier] == [*refusal.unseen]
        assert not [r for r in caplog.records if "iscarded" in r.getMessage()]
        assert not [r for r in caplog.records if "Withheld" in r.getMessage()]
        refusal.storage.unavailable = refusal.storage.failing = False
        refusal.remembering = refusal._nothing
        if following == "rejected":
            context = await refusal.memory.begin(refusal.execution, refusal.rejected)
            assert context == (*refusal.unseen, refusal.rejected)
            assert await refusal.memory.receive(refusal.execution) == (refusal.late,)
            assert refusal.remembered == []
            return

        await refusal.memory.discard(refusal.execution)
        assert refusal.remembered == [refusal.withheld]
        assert len([r for r in caplog.records if "Discarded 1 items" in r.getMessage()]) == 1
        assert len([r for r in caplog.records if "Withheld" in r.getMessage()]) == 1
        context = await refusal.memory.begin(refusal.execution, refusal.new)
        assert context == (*refusal.withheld, refusal.late, refusal.new)


# kept within the process for a thread without anything else, until its next answer
@pytest.mark.asyncio
async def test_acceptance_takes_space_until_the_next_answer() -> None:
    refusal = _Refused()
    execution, memory = refusal.execution, refusal.memory
    await refusal.answer()
    await memory.begin(execution, refusal.rejected)
    await memory.record(execution, AgentRequestAccepted())
    memory.release(execution)
    await memory.discard(execution)
    refusal.storage.recalls.clear()
    assert await memory.begin(execution, None) == ()  # it is nothing to continue
    assert await memory.finish(execution, ()) == ()
    assert refusal.storage.recalls == refusal.remembered == []
    assert memory._turns is not None
    threads = memory._turns.receiving.__self__._threads
    assert [stored.accepted for stored in threads.values()] == [True]

    context = await memory.begin(execution, refusal.new)
    assert context == (*refusal.unseen, refusal.new)
    await memory.record(execution, answer("done"))
    assert await memory.finish(execution, (*context, answer("done"))) == ()
    assert not threads


# also when it was queued again, as the queue does not know the history
@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("remembered", [False, True])
@pytest.mark.asyncio
async def test_answered_message_does_not_edit_the_history(queued: bool, remembered: bool) -> None:
    refusal = _Refused()
    old = element(message("old", refusal.execution.identifier))
    refusal.kept, refusal.unseen = (
        (old, answer("old"), *context) for context in (refusal.kept, refusal.unseen)
    )
    execution, memory = refusal.execution, refusal.memory
    known = refusal.unseen if remembered else refusal.unseen[:2]
    await memory.recall(execution, ())
    await memory.remember(execution, known)
    if not remembered:  # the answer is only in the work, the message answered before it is not
        await memory.begin(execution, refusal.first)
        await memory.record(execution, requesting("a"), tool_response("a"), direct_output("a"))
        await memory.enqueue(execution, refusal.rejected)
        await memory.receive(execution)

    else:
        await memory.begin(execution, refusal.rejected)

    await memory.record(execution, AgentRequestRejected())
    memory.release(execution)
    if queued:
        await memory.enqueue(execution, old)

    refusal.remembered.clear()
    with pytest.raises(AgentMessageHandled):
        await memory.begin(execution, old)

    assert refusal.remembered == []
    assert await memory.begin(execution, None) == (
        *refusal.unseen,
        refusal.rejected,
        *((old,) if queued else ()),
    )


# an answer of the model is not edited, so there is nothing to remember ahead of the turn
@pytest.mark.asyncio
async def test_history_without_refused_output_is_not_remembered() -> None:
    refusal = _Refused()
    refusal.unseen = (*refusal.unseen[:-1], answer("seen"))
    await refusal.memory.remember(refusal.execution, await _recalled(refusal))
    refusal.remembered.clear()
    await refusal.memory.begin(refusal.execution, refusal.rejected)
    await refusal.memory.record(refusal.execution, AgentRequestRejected())
    refusal.memory.release(refusal.execution)
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (*refusal.unseen, refusal.new)
    assert refusal.remembered == []


async def _recalled(refusal: _Refused) -> ModelContext:
    return await refusal.memory.recall(refusal.execution, refusal.unseen)


# requested in the history only the application knows, answered in work which is not remembered
@pytest.mark.asyncio
async def test_output_of_a_request_stored_by_the_application_is_withheld() -> None:
    refusal = _Refused()
    await refusal.memory.remember(
        refusal.execution, await refusal.memory.recall(refusal.execution, (requesting("a"),))
    )
    await refusal.memory.begin(refusal.execution, refusal.first)
    await refusal.memory.record(refusal.execution, tool_response("a"), direct_output("a"))
    await refusal.memory.enqueue(refusal.execution, refusal.rejected)
    await refusal.memory.receive(refusal.execution)
    await refusal.memory.record(refusal.execution, AgentRequestRejected())
    refusal.memory.release(refusal.execution)
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (requesting("a"), refusal.first, REFUSED_ANSWER, refusal.new)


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
async def test_discarded_threads_take_no_space() -> None:
    memory = Appending().memory()
    model = ScriptedModel(*((Interruption(),) for _ in range(5)))
    async with ctx.scope("test", model.state):
        for _ in range(5):
            started = message("start", uuid4())
            with pytest.raises(Interruption):
                await collected(agent_with(memory).respond(started))

            await agent_with(memory).discard(thread=started.thread)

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


# a shortened history can keep the answer without the round it comes from
@pytest.mark.parametrize("kept", [1, 2, 3])
@pytest.mark.asyncio
async def test_refused_output_of_a_shortened_history_is_withheld(kept: int) -> None:
    refusal = _Refused()
    refusal.storage = Appending(recalled=kept)
    refusal.memory = AgentMemory(
        recalling=refusal.storage.recalling, remembering=refusal.storage.remembering
    ).with_turns()
    await refusal.memory.begin(refusal.execution, refusal.first)
    await refusal.memory.record(refusal.execution, requesting("a"), tool_response("a"))
    await refusal.memory.record(refusal.execution, direct_output("a"))
    await refusal.memory.finish(refusal.execution, (BLOCK, *refusal.unseen))
    await refusal.memory.begin(refusal.execution, refusal.rejected)
    await refusal.memory.record(refusal.execution, AgentRequestRejected())
    refusal.memory.release(refusal.execution)
    context = await refusal.memory.begin(refusal.execution, refusal.new)
    assert context == (BLOCK, *refusal.withheld[-kept:], refusal.new)


# the answer before is remembered already when beginning fails, the refused work still waits
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.asyncio
async def test_failure_to_continue_keeps_the_rejection(repeated: bool) -> None:
    refusal = _Refused()
    execution, memory = refusal.execution, refusal.memory
    await memory.begin(execution, refusal.first)
    await memory.record(execution, answer("done"))
    await memory.enqueue(execution, refusal.rejected)
    await memory.receive(execution)
    await memory.record(execution, requesting("a"), tool_response("a"), AgentRequestRejected())
    memory.release(execution)

    async def fail_next() -> None:
        refusal.storage.unavailable = True

    refusal.remembering = fail_next
    with pytest.raises(Interruption):
        await memory.begin(execution, refusal.rejected if repeated else None)

    assert refusal.remembered == [(refusal.first, answer("done"))]
    refusal.storage.unavailable, refusal.remembering = False, refusal._nothing
    context = await memory.begin(execution, refusal.new)
    assert tool_response("a") not in [
        block for item in context if isinstance(item, ModelInput) for block in item.input
    ]
    assert refused(*requesting("a").tool_requests) in [
        block for item in context if isinstance(item, ModelInput) for block in item.input
    ]
