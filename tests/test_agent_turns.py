import gc
import logging
from asyncio import CancelledError, Event, Task, create_task, gather, sleep, timeout
from collections.abc import MutableSequence, Sequence
from types import TracebackType
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import Meta, State, ctx

from draive.agents import (
    Agent,
    AgentException,
    AgentIdentity,
    AgentMailboxFull,
    AgentMemory,
    AgentMessage,
    AgentMessageHandled,
    AgentsGroup,
    AgentThread,
    AgentThreadBusy,
)
from draive.models import (
    ModelContext,
    ModelInput,
    ModelInputInvalid,
    ModelOutput,
    ModelToolResponse,
)
from draive.models._context import context_merged, interruption_response
from draive.multimodal import MultimodalContent, TextContent
from draive.tools import Tool, tool
from draive.utils import ProcessingEvent
from tests._agent_turns import (
    IDENTITY,
    Interruption,
    ScriptedModel,
    agent_with,
    answer,
    closed,
    collected,
    direct_output,
    element,
    history,
    hooked,
    is_final,
    is_requesting,
    is_response_of,
    message,
    probe,
    raising_on,
    rejection,
    request,
    response,
    stored,
    text,
)


async def _settled() -> None:
    for _ in range(20):
        await sleep(0)


async def _waiting(stream: Any) -> Task[str]:
    """Start the call and let it wait for the turn."""
    task = create_task(collected(stream))
    await _settled()
    assert not task.done()
    return task


async def _gated(*, of: ScriptedModel, answering: str) -> tuple[Event, Event]:
    started, unblocked = Event(), Event()

    async def start() -> None:
        started.set()

    of.extend((start, unblocked, text(answering)))
    return started, unblocked


@tool
async def lookup(key: str) -> str:
    return f"result of {key}"


@tool(handling="output")
async def handover(key: str) -> str:
    return f"output of {key}"


REQUEST_A = request("a", "lookup", key="a")
REQUEST_B = request("b", "lookup", key="b")
REQUEST_OUTPUT = request("o", "handover", key="o")
RESPONSE_A = response(REQUEST_A, "result of a")
RESPONSE_B = response(REQUEST_B, "result of b")
RESPONSE_OUTPUT = response(REQUEST_OUTPUT, "output of o")


@pytest.mark.asyncio
async def test_turns_of_a_thread_run_one_at_a_time() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    first, second, sent = (message(name, thread) for name in ("first", "second", "sent"))
    started, unblocked = await _gated(of=model, answering="to first")
    model.extend((text(", to sent"),), (text("to second"),))
    async with ctx.scope("test", model.state):
        owner = create_task(collected(agent.respond(first)))
        await started.wait()
        waiter = await _waiting(agent.respond(second))
        await agent.send(sent)
        assert len(model.contexts) == 1

        unblocked.set()
        assert await owner == "to first, to sent"
        assert await waiter == "to second"

        assert await history(memory, thread) == (
            element(first),
            answer("to first"),
            element(sent),
            answer(", to sent"),
            element(second),
            answer("to second"),
        )


@pytest.mark.asyncio
async def test_turns_of_different_threads_run_together() -> None:
    model = ScriptedModel()
    agent = agent_with(AgentMemory.volatile())
    first_started, first_unblocked = await _gated(of=model, answering="done")
    second_started, second_unblocked = await _gated(of=model, answering="done")
    async with ctx.scope("test", model.state):
        tasks = [create_task(collected(agent.respond(message("hello", uuid4())))) for _ in range(2)]
        async with timeout(1):
            await first_started.wait()
            await second_started.wait()

        first_unblocked.set()
        second_unblocked.set()
        assert await gather(*tasks) == ["done", "done"]


@pytest.mark.asyncio
async def test_parallel_calls_of_an_agent_take_turns() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    inner_identity = AgentIdentity.of(uri="agent://inner", name="inner")
    inner = agent_with(memory, identity=inner_identity)
    calls = (
        request("1", "agent_inner_send", message="one"),
        request("2", "agent_inner_send", message="two"),
    )
    model.extend(calls, (text("first"),), (text("second"),), (text("done"),))
    async with ctx.scope("test", model.state):
        outer = agent_with(memory, inner.as_tool())
        assert await collected(outer.respond(message("both", thread))) == "done"
        exchanges = await history(memory, thread, uri=inner_identity.uri)

    responses = model.contexts[-1][-1]
    assert isinstance(responses, ModelInput)
    assert [(item.status, item.content.to_str()) for item in responses.tool_responses] == [
        ("success", "first"),
        ("success", "second"),
    ]
    assert [item.content.to_str() for item in exchanges] == ["one", "first", "two", "second"]


@pytest.mark.asyncio
async def test_calls_are_granted_the_turn_in_order() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    ended: MutableSequence[str] = []

    async def track(name: str, operation: Any) -> None:
        await operation
        ended.append(name)

    started, unblocked = await _gated(of=model, answering="owner")
    model.extend((text("responded"),))
    async with ctx.scope("test", model.state):
        owner = create_task(track("owner", collected(agent.respond(message("0", thread)))))
        await started.wait()
        waiters: MutableSequence[Task[None]] = []
        for name, operation in (
            ("respond", collected(agent.respond(message("1", thread)))),
            ("resume", collected(agent.resume(thread=thread))),
            ("discard", agent.discard(thread=thread)),
        ):
            waiters.append(create_task(track(name, operation)))
            await _settled()

        assert ended == []
        unblocked.set()
        await gather(owner, *waiters)

    assert ended == ["owner", "respond", "resume", "discard"]


# the consumer is not a part of the turn it consumes
@pytest.mark.asyncio
async def test_consumer_starting_another_turn_waits() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    model.extend((text("first "), text("answer")), (text("second answer"),))
    async with ctx.scope("test", model.state):
        stream = agent.respond(message("first", thread))
        assert (await anext(stream)).to_str() == "first "
        waiter = await _waiting(agent.respond(message("second", thread)))
        assert await collected(stream) == "answer"
        assert await waiter == "second answer"


@pytest.mark.asyncio
async def test_waiting_for_a_turn_is_limited() -> None:
    memory, thread, model = AgentMemory.volatile(turn_timeout=0.05), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    started, unblocked = await _gated(of=model, answering="done")
    async with ctx.scope("test", model.state):
        owner = create_task(collected(agent.respond(message("0", thread))))
        await started.wait()
        for operation in (
            collected(agent.respond(message("1", thread))),
            collected(agent.resume(thread=thread)),
            agent.discard(thread=thread),
        ):
            with pytest.raises(AgentThreadBusy):
                await operation

        unblocked.set()
        assert await owner == "done"


@pytest.mark.asyncio
async def test_parallel_call_waiting_too_long_gets_an_error() -> None:
    thread, model, timed_out = uuid4(), ScriptedModel(), Event()
    inner = agent_with(
        AgentMemory.volatile(turn_timeout=0.02),
        identity=AgentIdentity.of(name="inner"),
    )

    async def notify(item: Any) -> None:
        if isinstance(item, ModelToolResponse):
            timed_out.set()

    model.extend(
        (
            request("1", "agent_inner_send", message="one"),
            request("2", "agent_inner_send", message="two"),
        ),
        (timed_out, text("slow")),
        (text("done"),),
    )
    async with ctx.scope("test", model.state):
        outer = agent_with(hooked(AgentMemory.volatile(), recorded=notify), inner.as_tool())
        assert await collected(outer.respond(message("both", thread))) == "done"

    responses = model.contexts[-1][-1]
    assert isinstance(responses, ModelInput)
    first, second = responses.tool_responses
    assert (first.status, first.content.to_str()) == ("success", "slow")
    assert second.status == "error"
    assert second.content.to_str() == (
        "<error>The agent is busy with other work of this conversation and did not take the message"
        " in time. Try again later or go on without it.</error>"
    )


@pytest.mark.asyncio
async def test_agent_calling_itself_gets_an_error() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    sent = message("sent", thread)
    in_tool, proceed = Event(), Event()

    @tool
    async def itself() -> str:
        await agent.send(sent)
        try:
            return await collected(agent.call(input="again"))

        finally:
            in_tool.set()
            await proceed.wait()

    agent = agent_with(memory, itself)
    model.extend((request("1", "itself"),), (text("done"),), (text("next"),))
    async with ctx.scope("test", model.state):
        outer = create_task(collected(agent.respond(message("start", thread))))
        await in_tool.wait()  # the inner call was refused already
        waiter = await _waiting(agent.respond(message("next", thread)))
        proceed.set()
        assert await outer == "done"
        assert await waiter == "next"

    failed = model.contexts[1]
    assert failed[-1] == element(sent)
    assert isinstance(failed[-2], ModelInput)
    (refused,) = failed[-2].tool_responses
    assert refused.status == "error"
    assert "AgentReentrant" in refused.content.to_str()


@pytest.mark.parametrize("another_thread", [False, True])
@pytest.mark.asyncio
async def test_agent_reaching_itself_through_another(another_thread: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()

    @tool
    async def back() -> str:
        return await collected(
            outer.call(thread=uuid4() if another_thread else None, input="again")
        )

    middle = agent_with(memory, back, identity=AgentIdentity.of(name="middle"))
    outer = agent_with(memory, middle.as_tool())
    model.extend((request("1", "agent_middle_send", message="go"),), (request("2", "back"),))
    if another_thread:
        model.extend((text("inner"),))

    model.extend((text("middle"),), (text("outer"),))
    async with ctx.scope("test", model.state):
        assert await collected(outer.respond(message("start", thread))) == "outer"

    returned = model.contexts[-2][-1]
    assert isinstance(returned, ModelInput)
    (inner,) = returned.tool_responses
    if another_thread:
        assert (inner.status, inner.content.to_str()) == ("success", "inner")

    else:
        assert inner.status == "error"
        assert "AgentReentrant" in inner.content.to_str()


@pytest.mark.asyncio
async def test_agent_tool_reaching_its_caller_tells_the_model() -> None:
    memory, model = AgentMemory.volatile(), ScriptedModel()
    group = AgentsGroup.of(IDENTITY)
    middle = agent_with(memory, group.as_tool(), identity=AgentIdentity.of(name="middle"))
    outer = agent_with(memory, middle.as_tool())
    group.bind(outer)
    model.extend(
        (request("1", "agent_middle_send", message="go"),),
        (request("2", "agent_send", agent=IDENTITY.name, message="again"),),
        (text("middle"),),
        (text("outer"),),
    )
    async with ctx.scope("test", model.state):
        assert await collected(outer.respond(message("start", uuid4()))) == "outer"

    returned = model.contexts[-2][-1]
    assert isinstance(returned, ModelInput)
    (refused,) = returned.tool_responses
    assert (refused.status, refused.content.to_str()) == (
        "error",
        "<error>The agent can't answer, its current work waits for you to finish."
        " Send the message again with `answer` set to false or go on without it.</error>",
    )


@pytest.mark.parametrize("ending", ["failed", "cancelled", "closed", "begin", "leaving"])
@pytest.mark.asyncio
async def test_turn_is_released_however_it_ends(ending: str) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    started = Event()

    async def hang() -> None:
        started.set()
        await Event().wait()

    agent = agent_with(memory)
    async with ctx.scope("test", model.state):
        match ending:
            case "failed":
                model.extend((Interruption(),))
                with pytest.raises(Interruption):
                    await collected(agent.respond(message("1", thread)))

            case "cancelled":
                model.extend((hang,))
                task = create_task(collected(agent.respond(message("1", thread))))
                await started.wait()
                task.cancel()
                with pytest.raises(CancelledError):
                    await task

            case "closed":
                model.extend((text("1"), text("2")))
                stream = agent.respond(message("1", thread))
                await anext(stream)
                await stream.aclose()

            case "begin":
                failing = memory.with_ctx(disposables=(_Failing(entering=True),))
                with pytest.raises(Interruption):
                    await failing.begin(probe(thread), None)

            case _:
                # the last operation of the turn stores everything and fails afterwards
                model.extend((text("1"),))
                failing = memory.with_ctx(disposables=(_Failing(entering=False),))
                with pytest.raises(Interruption):
                    await failing.begin(probe(thread), None)

                assert await collected(agent.respond(message("1", thread))) == "1"

        model.extend((text("next"),))
        async with timeout(1):
            assert await collected(agent.respond(message("2", thread))) == "next"


class _Failing:
    def __init__(self, *, entering: bool) -> None:
        self._entering: bool = entering

    async def __aenter__(self) -> Sequence[State]:
        if self._entering:
            raise Interruption

        return ()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        raise Interruption


# one completion with everything sent during the previous round
@pytest.mark.asyncio
async def test_message_sent_during_a_round_joins_the_next_one() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    start, sent, sent_later = (message(name, thread) for name in ("start", "sent", "later"))

    @tool(name="lookup")
    async def sending(key: str) -> str:
        await agent.send(sent)
        await agent.send(sent_later)
        return f"result of {key}"

    agent = agent_with(memory, sending)
    model.extend((REQUEST_A,), (text("done"),))
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(start)) == "done"

    assert model.contexts[1:] == [
        (
            element(start),
            ModelOutput.of(REQUEST_A),
            ModelInput.of(RESPONSE_A),
            element(sent),
            element(sent_later),
        )
    ]


@pytest.mark.asyncio
async def test_message_sent_before_finish_is_answered_in_the_same_stream() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    start, sent = message("start", thread), message("sent", thread)
    remaining = [sent]

    async def send(context: ModelContext) -> None:
        if remaining:
            await agent_with(memory).send(remaining.pop())

    model.extend((text("first"),), (text(" second"),))
    async with ctx.scope("test", model.state):
        stream = agent_with(hooked(memory, finishing=send)).respond(start)
        assert await collected(stream) == "first second"

        completed = (element(start), answer("first"), element(sent), answer(" second"))
        assert await history(memory, thread) == completed
        assert await stored(memory, thread) == completed


@pytest.mark.asyncio
async def test_handed_over_messages_do_not_reset_the_limit() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory, max_iterations=3)
    sent = [message(str(index), thread) for index in range(1, 4)]

    def answering(of: AgentMessage) -> Any:
        async def send() -> None:
            await agent.send(of)

        return (text("."), send)

    model.extend(*(answering(of) for of in sent))
    async with ctx.scope("test", model.state):
        with pytest.raises(AgentException, match="exceeded the limit of 3"):
            await collected(agent.respond(message("0", thread)))

        assert len(model.contexts) == 3
        model.extend((text("to 3"),))
        assert await collected(agent.resume(thread=thread)) == "to 3"

    assert model.contexts[-1][-1] == element(sent[-1])


@pytest.mark.parametrize("failing", [None, "failed", "cancelled"])
@pytest.mark.asyncio
async def test_output_is_recorded_before_its_tools(failing: str | None) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    events: MutableSequence[str] = []
    recording = Event()

    @tool(name="lookup")
    async def tracked(key: str) -> str:
        events.append("started")
        return f"result of {key}"

    async def before(item: Any) -> None:
        if failing is not None:
            recording.set()
            if failing == "failed":
                raise Interruption

            await Event().wait()

        await _settled()  # a tool started too early gets its chance

    async def after(item: Any) -> None:
        events.append("requested" if is_requesting(item) else "recorded")

    start = message("start", thread)
    model.extend((REQUEST_A,), (text("done"),))
    async with ctx.scope("test", model.state):
        task = create_task(
            collected(
                agent_with(hooked(memory, recording=before, recorded=after), tracked).respond(start)
            )
        )
        if failing is None:
            assert await task == "done"
            assert events == ["requested", "started", "recorded", "recorded"]
            return

        await recording.wait()
        if failing == "cancelled":
            task.cancel()

        with pytest.raises((Interruption, CancelledError)):
            await task

        assert events == []
        assert await stored(memory, thread) == (element(start),)


# a turn continuing an interrupted one, with parallel tools ending out of
# order, messages sent during the rounds, a direct output and a hand-over
@pytest.mark.asyncio
async def test_working_context_equals_what_is_stored() -> None:
    initial: ModelContext = (ModelInput.of(MultimodalContent.of("old")), answer("older"))
    memory, thread, model = AgentMemory.volatile(initial), uuid4(), ScriptedModel()
    merged: MutableSequence[ModelContext] = []
    b_recorded = Event()

    async def store() -> None:
        assert memory._turns is not None
        state = memory._turns.releasing.__self__._threads[(IDENTITY.uri, thread)]
        merged.append(context_merged(state.snapshot, state.journal))

    async def recorded(item: Any) -> None:
        if is_response_of("b")(item):
            b_recorded.set()

    @tool(name="lookup")
    async def out_of_order(key: str) -> str:
        await agent.send(message(f"sent by {key}", thread))
        if key == "a":
            await b_recorded.wait()

        return f"result of {key}"

    agent = agent_with(hooked(memory, recorded=recorded), out_of_order, handover)
    model.extend(
        (request("0", "lookup", key="0"),),
        (store, REQUEST_A, REQUEST_B),
        (store, text("part"), REQUEST_OUTPUT, request("c", "lookup", key="c")),
        (store, text("done")),
    )
    async with ctx.scope("test", model.state):
        interrupted = hooked(memory, recorded=raising_on(is_requesting))
        with pytest.raises(Interruption):
            await collected(agent_with(interrupted).respond(message("interrupted", thread)))

        await agent.send(message("queued", thread))
        await collected(agent.respond(message("start", thread)))

    assert model.contexts[1:] == merged
    assert [len(context) for context in merged] == [8, 12, 16]


# neither the consumer nor another tool delays it
@pytest.mark.asyncio
async def test_response_is_recorded_when_its_tool_ends() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    b_recorded = Event()

    async def notify(item: Any) -> None:
        if is_response_of("b")(item):
            b_recorded.set()

    @tool(name="lookup")
    async def reporting(key: str):
        if key == "a":
            yield ProcessingEvent.of("progress")
            await Event().wait()

        yield f"result of {key}"

    model.extend((REQUEST_A, REQUEST_B))
    async with ctx.scope("test", model.state):
        stream = agent_with(hooked(memory, recorded=notify), reporting).respond(
            message("start", thread)
        )
        assert isinstance(await anext(stream), ProcessingEvent)
        async with timeout(1):
            await b_recorded.wait()  # nothing reads the stream meanwhile

        await stream.aclose()
        assert (await stored(memory, thread))[-1] == ModelInput.of(RESPONSE_B)


@pytest.mark.asyncio
async def test_failing_record_ends_the_round() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    a_started, released = Event(), Event()

    @tool(name="lookup")
    async def tracked(key: str) -> str:
        if key == "b":
            await a_started.wait()
            return "result of b"

        a_started.set()
        try:
            await Event().wait()

        finally:
            released.set()

        return "never"

    start = message("start", thread)
    model.extend((REQUEST_A, REQUEST_B))
    async with ctx.scope("test", model.state):
        failing = hooked(memory, recording=raising_on(is_response_of("b")))
        with pytest.raises(Interruption):
            await collected(agent_with(failing, tracked).respond(start))

        assert released.is_set()
        assert await stored(memory, thread) == (
            element(start),
            ModelOutput.of(REQUEST_A, REQUEST_B),
        )


# a cancellation coming from the memory itself is not an end of the tool or the answer
@pytest.mark.parametrize(
    "output", [(REQUEST_A,), (REQUEST_A, REQUEST_B), (TextContent.of("done"),)]
)
@pytest.mark.asyncio
async def test_record_cancelled_from_within_fails_the_turn(output: Sequence[Any]) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel(output)

    async def cancelled(item: Any) -> None:
        if is_response_of("a")(item) or (isinstance(item, ModelOutput) and not item.tool_requests):
            raise CancelledError

    async with ctx.scope("test", model.state):
        with pytest.raises(AgentException, match="cancelled from within"):
            await collected(
                agent_with(hooked(memory, recording=cancelled), lookup).respond(
                    message("start", thread)
                )
            )

    assert len(model.contexts) == 1


@pytest.mark.parametrize("raising", ["prepare", "begin", "receive", "finish", "model"])
@pytest.mark.asyncio
async def test_cancellation_from_within_is_not_one_of_the_caller(raising: str) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    turns = memory._turns
    assert turns is not None

    async def cancelled(*args: Any, **extra: Any) -> Any:
        raise CancelledError

    failing = {
        "prepare": memory.updating(_preparing=cancelled),
        "begin": memory.updating(_turns=turns.updating(beginning=cancelled)),
        "receive": memory.updating(_turns=turns.updating(receiving=cancelled)),
        "finish": memory.updating(_turns=turns.updating(finishing=cancelled)),
        "model": memory,
    }[raising]
    model = ScriptedModel((cancelled if raising == "model" else text("done"),))
    async with ctx.scope("test", model.state):
        with pytest.raises(AgentException, match="cancelled from within") as raised:
            await collected(agent_with(failing).respond(message("start", thread)))

        assert isinstance(raised.value.__cause__, CancelledError)
        await stored(memory, thread)  # the turn is free


# the same places, but it is the caller who is cancelled
@pytest.mark.parametrize("waiting", ["prepare", "begin", "receive", "finish", "model"])
@pytest.mark.asyncio
async def test_cancellation_of_the_caller_stays_one(waiting: str) -> None:
    memory, thread, reached = AgentMemory.volatile(), uuid4(), Event()
    turns = memory._turns
    assert turns is not None

    async def endless(*args: Any, **extra: Any) -> Any:
        reached.set()
        await Event().wait()

    held = {
        "prepare": memory.updating(_preparing=endless),
        "begin": memory.updating(_turns=turns.updating(beginning=endless)),
        "receive": memory.updating(_turns=turns.updating(receiving=endless)),
        "finish": memory.updating(_turns=turns.updating(finishing=endless)),
        "model": memory,
    }[waiting]
    model = ScriptedModel((endless if waiting == "model" else text("done"),))
    async with ctx.scope("test", model.state):
        task = create_task(collected(agent_with(held).respond(message("start", thread))))
        await reached.wait()
        task.cancel()
        with pytest.raises(CancelledError):
            await task

        await stored(memory, thread)


@pytest.mark.parametrize("sending", [False, True])
@pytest.mark.asyncio
async def test_direct_output_ends_the_round(sending: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    start, sent = message("start", thread), message("sent", thread)

    @tool(name="handover", handling="output")
    async def sending_handover(key: str) -> str:
        if sending:
            await agent.send(sent)

        return f"output of {key}"

    agent = agent_with(memory, sending_handover)
    model.extend((REQUEST_OUTPUT,))
    completed: ModelContext = (
        element(start),
        ModelOutput.of(REQUEST_OUTPUT),
        ModelInput.of(RESPONSE_OUTPUT),
        direct_output(REQUEST_OUTPUT, "output of o"),
    )
    if sending:
        model.extend((text(", to sent"),))
        completed = (*completed, element(sent), answer(", to sent"))

    async with ctx.scope("test", model.state):
        streamed = await collected(agent.respond(start))
        assert await history(memory, thread) == completed

    assert streamed == ("output of o, to sent" if sending else "output of o")
    assert len(model.contexts) == (2 if sending else 1)


@pytest.mark.asyncio
async def test_failed_turn_keeps_its_finished_rounds() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    calls: MutableSequence[str] = []

    @tool(name="lookup")
    async def tracked(key: str) -> str:
        calls.append(key)
        return f"result of {key}"

    agent = agent_with(memory, tracked)
    start, sent = message("start", thread), message("sent", thread)
    rounds: ModelContext = (
        element(start),
        ModelOutput.of(REQUEST_A),
        ModelInput.of(RESPONSE_A),
        ModelOutput.of(REQUEST_B),
        ModelInput.of(RESPONSE_B),
    )
    model.extend((REQUEST_A,), (REQUEST_B,), (Interruption(),))
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent.respond(start))

        await agent.send(sent)
        model.extend((text("done"),))
        assert await collected(agent.resume(thread=thread)) == "done"
        assert await history(memory, thread) == (*rounds, element(sent), answer("done"))

    assert model.contexts[-1] == (*rounds, element(sent))
    assert calls == ["a", "b"]


@pytest.mark.parametrize("discarded", [False, True])
@pytest.mark.asyncio
async def test_failing_work_is_closed_or_discarded(discarded: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    messages = [message(str(index), thread) for index in range(11)]
    model.extend(*((Interruption(),) for _ in messages))
    async with ctx.scope("test", model.state):
        for item in messages:
            with pytest.raises(Interruption):
                await collected(agent.respond(item))

        model.extend((text("done"),))
        if discarded:
            await agent.discard(thread=thread)
            new = message("new", thread)
            assert await collected(agent.respond(new)) == "done"

        else:
            assert await collected(agent.resume(thread=thread)) == "done"

        *before, last = messages
        history = tuple(item for each in before for item in closed(each))
        assert model.contexts[-1] == (*history, element(new if discarded else last))


@pytest.mark.asyncio
async def test_interrupted_calls_are_reported_or_rerun(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    arguments: MutableSequence[str] = []

    @tool(interruption="rerun")
    async def repeatable(key: str) -> str:
        arguments.append(key)
        return "repeated"

    inner = Agent.noop("inner")
    requests = (
        REQUEST_A,
        request("r", "repeatable", key="secret-argument"),
        request("m", "removed"),
        request("i", "agent_inner_send", message="go"),
    )
    start = message("secret-message", thread)
    model.extend(requests)
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(
                agent_with(hooked(memory, recorded=raising_on(is_requesting))).respond(start)
            )

        model.extend((text("done"),))
        agent = agent_with(memory, lookup, repeatable, inner.as_tool())
        assert await collected(agent.resume(thread=thread)) == "done"

    assert arguments == ["secret-argument"]
    assert model.contexts[-1] == (
        element(start),
        ModelOutput.of(*requests),
        ModelInput.of(
            interruption_response(requests[0]),
            response(requests[1], "repeated"),
            interruption_response(requests[2]),
            interruption_response(requests[3]),
        ),
    )
    (record,) = [item for item in caplog.records if "Interrupted" in item.getMessage()]
    assert record.levelno == logging.INFO
    assert IDENTITY.uri in record.getMessage()
    assert str(thread) in record.getMessage()
    assert "reported: 3, rerun: 1" in record.getMessage()
    assert not [item for item in caplog.records if "secret" in item.getMessage()]


# nothing tells the loop about it, the context equals the one of a new message
@pytest.mark.parametrize("repeated", [True, False])
@pytest.mark.asyncio
async def test_turn_after_a_failed_completion_logs_the_continuation(
    repeated: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((Interruption(),), (text("done"),))
    start = message("secret-message", thread)
    async with ctx.scope("test", model.state):
        agent = agent_with(memory)
        with pytest.raises(Interruption):
            await collected(agent.respond(start))

        assert not [item for item in caplog.records if "unfinished work" in item.getMessage()]
        await collected(agent.respond(start if repeated else message("following", thread)))

    (record,) = [item for item in caplog.records if "unfinished work" in item.getMessage()]
    assert record.levelno == logging.INFO
    assert IDENTITY.uri in record.getMessage()
    assert str(thread) in record.getMessage()
    assert not [item for item in caplog.records if "secret" in item.getMessage()]


@pytest.mark.asyncio
async def test_dropping_a_rejected_message_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((rejection(),), (text("done"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memory)
        with pytest.raises(ModelInputInvalid):
            await collected(agent.respond(message("secret-message", thread)))

        caplog.clear()
        await collected(agent.respond(message("following", thread)))

    (record,) = [item for item in caplog.records if "rejected messages" in item.getMessage()]
    assert record.levelno == logging.INFO
    assert "Dropped 1 rejected messages" in record.getMessage()
    assert IDENTITY.uri in record.getMessage()
    assert str(thread) in record.getMessage()
    assert not [item for item in caplog.records if "secret" in item.getMessage()]


# the caller gets the rejection, the work is closed as any other
@pytest.mark.parametrize("failure", [Interruption("secret-failure"), CancelledError()])
@pytest.mark.asyncio
async def test_rejection_which_is_not_recorded(
    failure: BaseException,
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((rejection(),), (text("done"),))
    first, second = message("secret-message", thread), message("second", thread)

    async def failing(item: Any) -> None:
        raise failure

    async with ctx.scope("test", model.state):
        with pytest.raises(ModelInputInvalid):
            await collected(agent_with(hooked(memory, recording=failing)).respond(first))

        (record,) = [item for item in caplog.records if "rejected request" in item.getMessage()]
        assert record.levelno == logging.WARNING
        assert not record.exc_info
        assert "secret" not in record.getMessage()
        assert await collected(agent_with(memory).respond(second)) == "done"
        assert model.contexts[-1] == (*closed(first), element(second))


@pytest.mark.asyncio
async def test_cancellation_while_a_rejection_is_recorded() -> None:
    memory, thread, reached = AgentMemory.volatile(), uuid4(), Event()

    async def endless(item: Any) -> None:
        reached.set()
        await Event().wait()

    async with ctx.scope("test", ScriptedModel((rejection(),)).state), timeout(5):
        agent = agent_with(hooked(memory, recording=endless))
        task = create_task(collected(agent.respond(message("start", thread))))
        await reached.wait()
        task.cancel()
        with pytest.raises(CancelledError):
            await task

        await stored(memory, thread)  # the turn is free


@pytest.mark.asyncio
async def test_finished_calls_are_not_logged_as_interrupted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((REQUEST_A,), (Interruption(),), (text("done"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memory, lookup)
        with pytest.raises(Interruption):
            await collected(agent.respond(message("start", thread)))

        assert await collected(agent.resume(thread=thread)) == "done"

    messages = [item.getMessage() for item in caplog.records]
    assert [item for item in messages if "Continuing 3 items of unfinished work" in item]
    assert not [item for item in messages if "Interrupted" in item]


# neither a new message nor queued ones continue anything
@pytest.mark.asyncio
async def test_new_turn_logs_no_continuation(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((REQUEST_A,), (text("done"),), (text("done"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memory, lookup)
        await collected(agent.respond(message("1", thread)))
        await agent.send(message("sent", thread))
        await collected(agent.respond(message("2", thread)))

    messages = [item.getMessage() for item in caplog.records]
    assert not [item for item in messages if "unfinished work" in item or "Interrupted" in item]


@pytest.mark.asyncio
async def test_interrupted_rerun_is_run_again() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_A,))
    started = Event()
    calls: MutableSequence[str] = []

    @tool(name="lookup", interruption="rerun")
    async def hanging(key: str) -> str:
        calls.append(key)
        if len(calls) < 3:
            started.set()
            await Event().wait()

        return f"result of {key}"

    agent = agent_with(memory, hanging)
    async with ctx.scope("test", model.state):
        for stream in (agent.respond(message("start", thread)), agent.resume(thread=thread)):
            started.clear()
            task = create_task(collected(stream))
            await started.wait()
            task.cancel()
            with pytest.raises(CancelledError):
                await task

        model.extend((text("done"),))
        assert await collected(agent.resume(thread=thread)) == "done"

    assert calls == ["a", "a", "a"]
    assert model.contexts[-1][-1] == ModelInput.of(RESPONSE_A)


def _rerun_handover(*, failing: bool = False, emitting: bool = True) -> Tool:
    @tool(name="repeatable", handling="output", interruption="rerun")
    async def repeatable(key: str):
        if emitting:
            yield TextContent.of(f"output of {key}")

        if failing:
            raise ValueError("failure")

    return repeatable


REQUEST_RERUN = request("r", "repeatable", key="r")


async def _interrupted(memory: AgentMemory, model: ScriptedModel, of: AgentMessage) -> None:
    """Interrupt the turn before its tools start."""
    with pytest.raises(Interruption):
        await collected(
            agent_with(hooked(memory, recorded=raising_on(is_requesting))).respond(of),
        )


# a failing one keeps its partial output
@pytest.mark.parametrize("failing", [False, True])
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.asyncio
async def test_rerun_output_ends_the_turn(failing: bool, repeated: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_RERUN,))
    start = message("start", thread)
    agent = agent_with(memory, _rerun_handover(failing=failing))
    async with ctx.scope("test", model.state):
        await _interrupted(memory, model, start)
        stream = agent.respond(start) if repeated else agent.resume(thread=thread)
        assert await collected(stream) == "output of r"
        context = await history(memory, thread)

    assert len(model.contexts) == 1
    assert context[-1] == direct_output(REQUEST_RERUN, "output of r")
    returned = context[-2]
    assert isinstance(returned, ModelInput)
    assert returned.tool_responses[0].status == ("error" if failing else "success")


# nothing is due from a rerun without any output, the error goes to the model
@pytest.mark.asyncio
async def test_failing_rerun_without_output_goes_to_the_model() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_RERUN,))
    agent = agent_with(memory, _rerun_handover(failing=True, emitting=False))
    async with ctx.scope("test", model.state):
        await _interrupted(memory, model, message("start", thread))
        model.extend((text("done"),))
        assert await collected(agent.resume(thread=thread)) == "done"


# a recorded error with partial output goes to the model as well
@pytest.mark.asyncio
async def test_recorded_error_with_partial_output_is_not_due() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_RERUN,))
    agent = agent_with(
        hooked(memory, recording=raising_on(is_final)),
        _rerun_handover(failing=True),
    )
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent.respond(message("start", thread)))

        model.extend((text("done"),))
        resumed = agent_with(memory, _rerun_handover()).resume(thread=thread)
        assert await collected(resumed) == "done"


# recorded output first, then that of a rerun which alone is emitted
@pytest.mark.parametrize("interrupted_request", [REQUEST_A, REQUEST_RERUN])
@pytest.mark.asyncio
async def test_recorded_output_with_an_interrupted_call(interrupted_request: Any) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    execution = probe(thread)
    start, following = message("start", thread), message("following", thread)
    requesting = ModelOutput.of(interrupted_request, REQUEST_OUTPUT)
    agent = agent_with(memory, lookup, handover, _rerun_handover())
    is_rerun = interrupted_request is REQUEST_RERUN
    async with ctx.scope("test", model.state):
        await memory.begin(execution, element(start))
        await memory.record(execution, requesting, RESPONSE_OUTPUT)
        memory.release(execution)

        emitted = await collected(agent.resume(thread=thread))
        assert emitted == ("output of r" if is_rerun else "")
        assert model.contexts == []
        completed: ModelContext = (
            element(start),
            requesting,
            ModelInput.of(
                response(REQUEST_RERUN, "output of r")
                if is_rerun
                else interruption_response(REQUEST_A),
                RESPONSE_OUTPUT,
            ),
            ModelOutput.of(
                MultimodalContent.of(
                    direct_output(REQUEST_OUTPUT, "output of o").content,
                    *([direct_output(REQUEST_RERUN, "output of r").content] if is_rerun else []),
                )
            ),
        )
        assert await history(memory, thread) == completed

        model.extend((text("done"),))
        await collected(agent.respond(following))
        assert model.contexts == [(*completed, element(following))]


# the handling of the request has precedence, a removed tool counts as "response"
@pytest.mark.parametrize(
    ("handling", "tools", "due"),
    [
        ("output", (lookup,), True),
        ("response", (handover,), False),
        (None, (handover,), True),
        (None, (), False),
    ],
)
@pytest.mark.asyncio
async def test_handling_of_recorded_responses(
    handling: Any, tools: Sequence[Tool], due: bool
) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    execution = probe(thread)
    requested = request("o", "lookup" if tools == (lookup,) else "handover", key="o")
    requested = requested.updating(handling=handling)
    async with ctx.scope("test", model.state):
        await memory.begin(execution, element(message("start", thread)))
        await memory.record(execution, ModelOutput.of(requested), response(requested, "content"))
        memory.release(execution)
        if not due:
            model.extend((text("done"),))

        resumed = agent_with(memory, *tools).resume(thread=thread)
        assert await collected(resumed) == ("" if due else "done")


# a finished output tool without any content gives no direct output
@pytest.mark.asyncio
async def test_recorded_response_without_content_is_not_due() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("done"),))
    execution = probe(thread)
    async with ctx.scope("test", model.state):
        await memory.begin(execution, element(message("start", thread)))
        await memory.record(
            execution,
            ModelOutput.of(REQUEST_OUTPUT),
            ModelToolResponse.of("o", tool="handover", content=MultimodalContent.empty),
        )
        memory.release(execution)
        assert await collected(agent_with(memory, handover).resume(thread=thread)) == "done"


@pytest.mark.asyncio
async def test_answered_message_after_a_failed_hand_over() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    start, sent = message("start", thread), message("sent", thread)

    async def send() -> None:
        await agent.send(sent)

    model.extend((text("answer"), send), (Interruption(),))
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent.respond(start))

        with pytest.raises(AgentMessageHandled):
            await collected(agent.respond(start))

        model.extend((text("to sent"),))
        assert await collected(agent.resume(thread=thread)) == "to sent"
        assert await history(memory, thread) == (
            element(start),
            answer("answer"),
            element(sent),
            answer("to sent"),
        )


@pytest.mark.asyncio
async def test_failed_message_is_closed_by_a_waiting_turn() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    first, second = message("first", thread), message("second", thread)
    started, unblocked = Event(), Event()

    async def start() -> None:
        started.set()

    model.extend((start, unblocked, Interruption()), (text("second"),), (text("first"),))
    async with ctx.scope("test", model.state):
        failing = create_task(collected(agent.respond(first)))
        await started.wait()
        waiter = await _waiting(agent.respond(second))
        unblocked.set()
        with pytest.raises(Interruption):
            await failing

        assert await waiter == "second"
        assert await collected(agent.respond(first)) == "first"
        assert await history(memory, thread) == (
            *closed(first),
            element(second),
            answer("second"),
            element(first),
            answer("first"),
        )


# messages behind the due output stay for the next run
@pytest.mark.parametrize("following", ["discard", "resume"])
@pytest.mark.asyncio
async def test_repeating_a_message_with_recorded_direct_output_due(following: str) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_OUTPUT,))
    start, sent = message("start", thread), message("sent", thread)
    calls: MutableSequence[str] = []

    @tool(name="handover", handling="output")
    async def tracked(key: str) -> str:
        calls.append(key)
        return f"output of {key}"

    agent = agent_with(memory, tracked)
    completed: ModelContext = (
        element(start),
        ModelOutput.of(REQUEST_OUTPUT),
        ModelInput.of(RESPONSE_OUTPUT),
        direct_output(REQUEST_OUTPUT, "output of o"),
    )
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(
                agent_with(hooked(memory, recording=raising_on(is_final)), tracked).respond(start)
            )

        await agent.send(sent)
        emitted: MutableSequence[Any] = []
        with pytest.raises(AgentMessageHandled):
            async for chunk in agent.respond(start):
                emitted.append(chunk)

        assert not emitted
        assert calls == ["o"]
        assert len(model.contexts) == 1
        if following == "discard":
            await agent.discard(thread=thread)
            assert await history(memory, thread) == completed

        model.extend((text("to sent"),))
        assert await collected(agent.resume(thread=thread)) == "to sent"
        assert await history(memory, thread) == (*completed, element(sent), answer("to sent"))


@pytest.mark.parametrize("kept", [False, True])
@pytest.mark.asyncio
async def test_repeating_a_message_after_compaction(kept: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    start = message("start", thread)
    model.extend((text("first"),), (text("second"),))
    async with ctx.scope("test", model.state):
        await collected(agent.respond(start))
        await memory.remember(probe(thread), (element(start),) if kept else (answer("summary"),))
        assert await collected(agent.respond(start)) == "second"
        assert await history(memory, thread) == (
            *(() if kept else (answer("summary"),)),
            element(start),
            answer("second"),
        )


@pytest.mark.asyncio
async def test_discard_after_refusing_an_answered_message_keeps_the_answer() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("answer"),))
    agent = agent_with(memory)
    start, sent = message("start", thread), message("sent", thread)
    completed = (element(start), answer("answer"))
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(
                agent_with(hooked(memory, finishing=raising_on(lambda _: True))).respond(start)
            )

        await agent.send(sent)
        with pytest.raises(AgentMessageHandled):
            await collected(agent.respond(start))

        assert await history(memory, thread) == completed
        model.extend((Interruption(),))
        with pytest.raises(Interruption):
            await collected(agent.resume(thread=thread))

        assert model.contexts[-1] == (*completed, element(sent))
        await agent.discard(thread=thread)
        assert await stored(memory, thread) == completed


class _Exclusive:
    """Rejects a second entry at once, as a connection pool does."""

    def __init__(self) -> None:
        self.entered: bool = False
        self.entries: int = 0

    async def __aenter__(self) -> Sequence[State]:
        assert not self.entered
        self.entered = True
        self.entries += 1
        await sleep(0)
        return ()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await sleep(0)
        self.entered = False


@pytest.mark.asyncio
async def test_records_run_one_at_a_time() -> None:
    resource, thread, model = _Exclusive(), uuid4(), ScriptedModel()
    memory = AgentMemory.volatile()
    running: MutableSequence[str] = []
    together = Event()

    @tool(name="lookup")
    async def together_ending(key: str) -> str:
        running.append(key)
        if len(running) == 3:
            together.set()

        await together.wait()
        return f"result of {key}"

    requests = tuple(request(key, "lookup", key=key) for key in ("a", "b", "c"))
    model.extend(requests, (text("done"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memory.with_ctx(disposables=(resource,)), together_ending)
        assert await collected(agent.respond(message("start", thread))) == "done"
        context = await history(memory, thread)

    assert context[2] == ModelInput.of(
        *(response(item, f"result of {item.identifier}") for item in requests)
    )
    assert resource.entries >= 6  # each of the records entered it


# also when tools of the dropped stream are still running
@pytest.mark.parametrize("dropped_during", ["completion", "tools"])
@pytest.mark.asyncio
async def test_dropped_stream_releases_the_turn(dropped_during: str) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()

    @tool(name="lookup")
    async def streaming(key: str):
        yield ProcessingEvent.of("progress")
        await Event().wait()

    async def drop() -> None:
        async with ctx.scope("consumer"):
            stream = agent.respond(message("dropped", thread))
            await anext(stream)
            del stream

    agent = agent_with(memory, streaming)
    if dropped_during == "completion":
        model.extend((text("1"), text("2")))

    else:
        model.extend((REQUEST_A, REQUEST_B))

    async with ctx.scope("test", model.state):
        await create_task(drop())
        gc.collect()
        await _settled()
        model.extend((text("next"),))
        async with timeout(1):
            assert await collected(agent.respond(message("next", thread))) == "next"


@pytest.mark.asyncio
async def test_messages_over_the_limit_are_rejected() -> None:
    memory, thread, model = AgentMemory.volatile(queue_limit=2), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    sent = [message(str(index), thread) for index in range(4)]
    async with ctx.scope("test", model.state):
        await agent.send(sent[0])
        await agent.send(sent[1])
        with pytest.raises(AgentMailboxFull):
            await agent.send(sent[2])

        model.extend((text("both"),))
        assert await collected(agent.resume(thread=thread)) == "both"
        await agent.send(sent[3])

    assert model.contexts == [(element(sent[0]), element(sent[1]))]


@pytest.mark.asyncio
async def test_history_with_other_identifiers() -> None:
    initial: ModelContext = tuple(
        ModelInput.of(MultimodalContent.of("old"), meta=meta)
        for meta in (Meta.of({"identifier": "order-17"}), Meta.of({"identifier": 17}), Meta.empty)
    )
    initial = (*initial, answer("old answer"))
    memory, thread, model = AgentMemory.volatile(initial), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    start, sent = message("start", thread), message("sent", thread)
    model.extend((text("1"),), (text("2"),))
    async with ctx.scope("test", model.state):
        await collected(agent.respond(start))
        await agent.send(sent)
        await collected(agent.resume(thread=thread))
        await agent.discard(thread=thread)
        assert await history(memory, thread) == (
            *initial,
            element(start),
            answer("1"),
            element(sent),
            answer("2"),
        )


class _Enclosing:
    """Agent executor reporting the executions it runs inside of."""

    def __init__(self) -> None:
        self.seen: MutableSequence[Sequence[UUID]] = []
        self.agent: Agent = Agent(AgentIdentity.of(name="reporting"), executing=self._executing)

    async def _executing(self, message: AgentMessage):
        self.seen.append(ctx.state(AgentThread).enclosing)
        return
        yield

    async def check(self) -> Sequence[UUID]:
        await collected(self.agent.call(thread=uuid4(), input="check"))
        return self.seen[-1]


@pytest.mark.asyncio
async def test_consumer_is_not_inside_of_the_turn() -> None:
    reporting = _Enclosing()
    model = ScriptedModel((text("1"), text("2"), text("3")))
    async with ctx.scope("test", model.state):
        stream = agent_with(AgentMemory.volatile()).respond(message("start", uuid4()))
        async for _ in stream:
            assert await reporting.check() == ()
            assert await create_task(reporting.check()) == ()
            assert await ctx.spawn(reporting.check) == ()
            if len(reporting.seen) == 6:
                break

        await stream.aclose()
        assert await reporting.check() == ()


@pytest.mark.parametrize("requests", [(REQUEST_A,), (REQUEST_A, REQUEST_B)])
@pytest.mark.asyncio
async def test_tools_are_inside_of_the_turn(requests: Sequence[Any]) -> None:
    reporting, executions = _Enclosing(), []

    @tool(name="lookup")
    async def checking(key: str):
        executions.append(ctx.state(AgentThread).execution)
        await reporting.check()
        yield ProcessingEvent.of("progress")
        await reporting.check()
        await ctx.spawn(reporting.check)
        yield "checked"

    model = ScriptedModel(requests, (text("done"),))
    async with ctx.scope("test", model.state):
        await collected(
            agent_with(AgentMemory.volatile(), checking).respond(message("start", uuid4()))
        )

    assert len(reporting.seen) == 3 * len(requests)
    assert set(reporting.seen) == {(executions[0],)}


# closing the stream runs the code of the turn as well
@pytest.mark.asyncio
async def test_closing_is_inside_of_the_turn() -> None:
    reporting, executions = _Enclosing(), []

    async def executing(message: AgentMessage):
        executions.append(ctx.state(AgentThread).execution)
        try:
            yield text("1")
            yield text("2")

        finally:
            await reporting.check()

    async with ctx.scope("test"):
        stream = Agent(AgentIdentity.of(name="outer"), executing=executing).call(input="start")
        await anext(stream)
        await stream.aclose()
        assert reporting.seen == [(executions[0],)]
        assert await reporting.check() == ()


# outermost first, the consuming turn stays listed between the chunks
@pytest.mark.asyncio
async def test_consumer_inside_of_a_tool_keeps_its_own_turn() -> None:
    reporting = _Enclosing()
    executions: dict[str, UUID] = {}

    @tool(name="lookup")
    async def consuming(key: str) -> str:
        executions["outer"] = ctx.state(AgentThread).execution
        async for _ in inner.call(input="inner"):
            await reporting.check()

        await reporting.check()
        return "done"

    @tool(name="check")
    async def checking() -> str:
        executions["inner"] = ctx.state(AgentThread).execution
        await reporting.check()
        return "checked"

    memory = AgentMemory.volatile()
    inner = agent_with(memory, checking, identity=AgentIdentity.of(name="inner"))
    model = ScriptedModel(
        (REQUEST_A,),
        (request("c", "check"),),
        (text("chunk"),),
        (text("done"),),
    )
    async with ctx.scope("test", model.state):
        await collected(agent_with(memory, consuming).respond(message("start", uuid4())))

    assert reporting.seen == [
        (executions["outer"], executions["inner"]),
        (executions["outer"],),
        (executions["outer"],),
    ]
