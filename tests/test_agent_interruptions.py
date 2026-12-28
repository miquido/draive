"""Turns interrupted at each point and continued, one test per point.

The tests take the memory from the ``memories`` fixture and observe threads only through the
``AgentMemory`` methods. They run on the volatile memory and on turns added to one which only
recalls and remembers. A module testing another memory imports them, together with the
``no_corrections`` fixture, and defines its own ``memories``.
"""

from asyncio import CancelledError, Event, Task, create_task, gather, sleep, timeout
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    MutableSequence,
    Sequence,
)
from logging import INFO, WARNING
from random import Random
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import ctx

from draive.agents import (
    Agent,
    AgentException,
    AgentGuardrails,
    AgentIdentity,
    AgentMemory,
    AgentMessage,
    AgentMessageHandled,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThreadBusy,
)
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelInputInvalid,
    ModelOutput,
    ModelOutputChunk,
    ModelReasoning,
    ModelReasoningChunk,
    ModelToolResponse,
    ModelTools,
    ModelToolsSelection,
)
from draive.models._context import interruption_response
from draive.multimodal import MultimodalContent, TextContent
from draive.tools import Tool, Toolbox, tool
from tests._agent_guardrails import Checks, guarded
from tests._agent_turns import (
    IDENTITY,
    REFUSED_ANSWER,
    Appending,
    Interruption,
    MemoryFactory,
    Script,
    ScriptedModel,
    agent_with,
    answer,
    background,
    cancel_and_wait,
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
    refused,
    rejection,
    request,
    response,
    stored,
    text,
)


@pytest.fixture(params=["volatile", "with_turns"])
def memories(request: pytest.FixtureRequest) -> MemoryFactory:
    if (
        request.param == "with_turns"
        and request.function is test_queued_messages_stay_queued
        and request.getfixturevalue("point") == "finishing"
    ):
        pytest.skip("answered work is remembered only when the next turn begins")

    memory: AgentMemory = (
        AgentMemory.volatile(turn_timeout=60)
        if request.param == "volatile"
        else Appending().memory()
    )
    return lambda: memory


@pytest.fixture(autouse=True)
def no_corrections(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    # the pairing check has nothing to do in the default loop
    yield
    assert not [
        record
        for when in ("setup", "call")
        for record in caplog.get_records(when)
        if "unpaired" in record.getMessage()
    ]


REQUEST_A = request("a", "lookup", key="a")
REQUEST_B = request("b", "lookup", key="b")
REQUEST_RERUN = request("r", "repeatable", key="r")
REQUEST_OUTPUT = request("o", "handover", key="o")
REQUEST_OUTPUTS = request("p", "handover", key="p")


def _tools(calls: MutableSequence[str], *, blocked: str | None = None) -> Sequence[Tool]:
    """Tools recording their calls, the call with the blocked key never ends."""

    async def run(key: str) -> str:
        calls.append(key)
        if key == blocked:
            await Event().wait()

        return f"result of {key}"

    @tool
    async def lookup(key: str) -> str:
        return await run(key)

    @tool(interruption="rerun")
    async def repeatable(key: str) -> str:
        return await run(key)

    @tool(handling="output")
    async def handover(key: str) -> str:
        return await run(key)

    return (lookup, repeatable, handover)


@pytest.mark.asyncio
async def test_interrupted_while_waiting_for_the_turn(memories: MemoryFactory) -> None:
    started, unblocked, thread = Event(), Event(), uuid4()

    async def start() -> None:
        started.set()

    question, late = message("question", thread), message("late", thread)
    model = ScriptedModel((start, unblocked, text("answer")))
    async with ctx.scope("test", model.state):
        owner = create_task(collected(agent_with(memories()).respond(question)))
        await started.wait()
        waiter = create_task(collected(agent_with(memories()).respond(late)))
        await _waits_for(waiter)
        await cancel_and_wait(waiter)
        unblocked.set()

        assert await owner == "answer"
        assert await stored(memories(), thread) == (element(question), answer("answer"))


async def _waits_for(task: Task[Any]) -> None:
    for _ in range(20):
        await sleep(0)

    assert not task.done()


# the limit is a setting of the memory
@pytest.mark.asyncio
async def test_timed_out_while_waiting_for_the_turn() -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=0.02), uuid4()
    started, unblocked = Event(), Event()

    async def start() -> None:
        started.set()

    question = message("question", thread)
    model = ScriptedModel((start, unblocked, text("answer")))
    async with ctx.scope("test", model.state):
        owner = create_task(collected(agent_with(memory).respond(question)))
        await started.wait()
        with pytest.raises(AgentThreadBusy):
            await collected(agent_with(memory).respond(message("late", thread)))

        unblocked.set()
        assert await owner == "answer"
        assert await stored(memory, thread) == (element(question), answer("answer"))


@pytest.mark.parametrize("interruption", ["failed", "cancelled", "closed"])
@pytest.mark.asyncio
async def test_interrupted_while_the_model_streams(
    memories: MemoryFactory,
    interruption: str,
) -> None:
    calls: MutableSequence[str] = []
    streaming, thread = Event(), uuid4()

    async def hang() -> None:
        streaming.set()
        await Event().wait()

    question = message("question", thread)
    round_1: ModelContext = (
        element(question),
        ModelOutput.of(REQUEST_A),
        ModelInput.of(response(REQUEST_A, "result of a")),
    )
    model = ScriptedModel(
        (REQUEST_A,),
        (text("part"), Interruption() if interruption == "failed" else hang, text("ial")),
    )
    async with ctx.scope("test", model.state):
        stream = agent_with(memories(), *_tools(calls)).respond(question)
        match interruption:
            case "failed":
                with pytest.raises(Interruption):
                    await collected(stream)

            case "cancelled":
                task = create_task(collected(stream))
                await streaming.wait()
                await cancel_and_wait(task)

            case _:
                assert await anext(stream) == text("part")
                await stream.aclose()

        assert await history(memories(), thread) == ()
        assert await stored(memories(), thread) == round_1

        model.extend((text("answer"),))
        resumed = agent_with(memories(), *_tools(calls)).resume(thread=thread)
        assert await collected(resumed) == "answer"
        assert await history(memories(), thread) == (*round_1, answer("answer"))

    assert calls == ["a"]
    assert model.contexts == [round_1[:1], round_1, round_1]


@pytest.mark.asyncio
async def test_interrupted_before_the_tools_start(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    question = message("question", thread)
    requesting = ModelOutput.of(REQUEST_A, REQUEST_RERUN)
    model = ScriptedModel((REQUEST_A, REQUEST_RERUN))
    async with ctx.scope("test", model.state):
        interrupted = hooked(memories(), recorded=raising_on(is_requesting))
        with pytest.raises(Interruption):
            await collected(agent_with(interrupted, *_tools(calls)).respond(question))

        assert calls == []
        assert await history(memories(), thread) == ()
        assert await stored(memories(), thread) == (element(question), requesting)

        model.extend((text("answer"),))
        resumed = agent_with(memories(), *_tools(calls)).resume(thread=thread)
        assert await collected(resumed) == "answer"

    assert calls == ["r"]  # only the call declared safe to repeat
    assert model.contexts[-1] == (
        element(question),
        requesting,
        ModelInput.of(
            interruption_response(REQUEST_A),
            response(REQUEST_RERUN, "result of r"),
        ),
    )


@pytest.mark.asyncio
async def test_interrupted_while_tools_run(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    recorded, thread = Event(), uuid4()

    async def notify(item: Any) -> None:
        if is_response_of("b")(item):
            recorded.set()

    question, following = message("question", thread), message("following", thread)
    requesting = ModelOutput.of(REQUEST_A, REQUEST_B)
    model = ScriptedModel((REQUEST_A, REQUEST_B))
    async with ctx.scope("test", model.state):
        observed = hooked(memories(), recorded=notify)
        task = create_task(
            collected(agent_with(observed, *_tools(calls, blocked="a")).respond(question))
        )
        await recorded.wait()
        await cancel_and_wait(task)

        assert sorted(calls) == ["a", "b"]
        assert await history(memories(), thread) == ()
        assert await stored(memories(), thread) == (
            element(question),
            requesting,
            ModelInput.of(response(REQUEST_B, "result of b")),
        )

        model.extend((text("answer"),))
        responding = agent_with(memories(), *_tools(calls)).respond(following)
        assert await collected(responding) == "answer"

    assert sorted(calls) == ["a", "b"]
    assert model.contexts[-1] == (
        *closed(
            question,
            requesting,
            ModelInput.of(interruption_response(REQUEST_A), response(REQUEST_B, "result of b")),
        ),
        element(following),
    )


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.asyncio
async def test_interrupted_while_a_response_is_recorded(
    memories: MemoryFactory,
    cancelled: bool,
) -> None:
    calls: MutableSequence[str] = []
    recording, thread = Event(), uuid4()

    async def interrupt(item: Any) -> None:
        if is_response_of("r")(item):
            recording.set()
            if not cancelled:
                raise Interruption

            await Event().wait()

    question = message("question", thread)
    model = ScriptedModel((REQUEST_RERUN,))
    async with ctx.scope("test", model.state):
        interrupted = hooked(memories(), recording=interrupt)
        task = create_task(collected(agent_with(interrupted, *_tools(calls)).respond(question)))
        await recording.wait()
        if cancelled:
            await cancel_and_wait(task)

        else:
            with pytest.raises(Interruption):
                await task

        # the tool has ended, but nothing tells that anymore
        assert await stored(memories(), thread) == (
            element(question),
            ModelOutput.of(REQUEST_RERUN),
        )

        model.extend((text("answer"),))
        resumed = agent_with(memories(), *_tools(calls)).resume(thread=thread)
        assert await collected(resumed) == "answer"

    assert calls == ["r", "r"]


@pytest.mark.parametrize("continued_by", ["resume", "respond"])
@pytest.mark.asyncio
async def test_interrupted_before_the_direct_output(
    memories: MemoryFactory,
    continued_by: str,
) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    question, following = message("question", thread), message("following", thread)
    completed: ModelContext = (
        element(question),
        ModelOutput.of(REQUEST_OUTPUT),
        ModelInput.of(response(REQUEST_OUTPUT, "result of o")),
        direct_output(REQUEST_OUTPUT, "result of o"),
    )
    model = ScriptedModel((REQUEST_OUTPUT,))
    async with ctx.scope("test", model.state):
        # an uninterrupted turn gives the expected history
        reference = message("question", uuid4())
        assert await collected(agent_with(memories(), *_tools([])).respond(reference)) == (
            "result of o"
        )
        assert await history(memories(), reference.thread) == (element(reference), *completed[1:])

        model.extend((REQUEST_OUTPUT,))
        interrupted = hooked(memories(), recording=raising_on(is_final))
        with pytest.raises(Interruption):
            await collected(agent_with(interrupted, *_tools(calls)).respond(question))

        assert await history(memories(), thread) == ()
        assert await stored(memories(), thread) == completed[:-1]

        agent = agent_with(memories(), *_tools(calls))
        if continued_by == "resume":
            assert await collected(agent.resume(thread=thread)) == ""
            assert len(model.contexts) == 2
            assert await history(memories(), thread) == completed

        else:
            model.extend((text("answer"),))
            assert await collected(agent.respond(following)) == "answer"
            before = closed(question, *completed[1:-1])
            assert model.contexts[2:] == [(*before, element(following))]
            assert await history(memories(), thread) == (
                *before,
                element(following),
                answer("answer"),
            )

    assert calls == ["o"]


# the iteration count is a new one
@pytest.mark.asyncio
async def test_interrupted_between_rounds(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    question = message("question", thread)
    rounds: ModelContext = (
        element(question),
        ModelOutput.of(REQUEST_A),
        ModelInput.of(response(REQUEST_A, "result of a")),
        ModelOutput.of(REQUEST_B),
        ModelInput.of(response(REQUEST_B, "result of b")),
    )
    model = ScriptedModel((REQUEST_A,), (REQUEST_B,))
    async with ctx.scope("test", model.state):
        with pytest.raises(AgentException, match="exceeded the limit of 2"):
            await collected(
                agent_with(memories(), *_tools(calls), max_iterations=2).respond(question)
            )

        assert await history(memories(), thread) == ()
        assert await stored(memories(), thread) == rounds

        model.extend((REQUEST_A,), (text("answer"),))
        resumed = agent_with(memories(), *_tools(calls), max_iterations=2).resume(thread=thread)
        assert await collected(resumed) == "answer"

    assert model.contexts[2] == rounds
    assert calls == ["a", "b", "a"]


@pytest.mark.parametrize("continued_by", ["resume", "respond"])
@pytest.mark.asyncio
async def test_interrupted_before_finish(memories: MemoryFactory, continued_by: str) -> None:
    thread = uuid4()
    question = message("question", thread)
    model = ScriptedModel((text("answer"),))
    async with ctx.scope("test", model.state):
        interrupted = hooked(memories(), finishing=raising_on(lambda _: True))
        with pytest.raises(Interruption):
            await collected(agent_with(interrupted).respond(question))

        assert await history(memories(), thread) == ()

        if continued_by == "resume":
            assert await collected(agent_with(memories()).resume(thread=thread)) == ""

        else:
            with pytest.raises(AgentMessageHandled):
                await collected(agent_with(memories()).respond(question))

        assert await history(memories(), thread) == (element(question), answer("answer"))
        assert await stored(memories(), thread) == (element(question), answer("answer"))

    assert len(model.contexts) == 1


# closed while the consumer holds a chunk of a tool
@pytest.mark.asyncio
async def test_closed_while_a_tool_streams(memories: MemoryFactory) -> None:
    released: MutableSequence[str] = []

    @tool(handling="output")
    async def handover(key: str):
        try:
            yield TextContent.of("first ")
            yield TextContent.of("second")

        finally:
            released.append(key)

    thread = uuid4()
    question = message("question", thread)
    model = ScriptedModel((REQUEST_OUTPUT,))
    async with ctx.scope("test", model.state):
        stream = agent_with(memories(), handover).respond(question)
        assert (await anext(stream)).to_str() == "first "
        await stream.aclose()

        assert released == ["o"]
        assert await stored(memories(), thread) == (
            element(question),
            ModelOutput.of(REQUEST_OUTPUT),
        )

        # reported to the model, a completion follows
        model.extend((text("answer"),))
        assert await collected(agent_with(memories(), handover).resume(thread=thread)) == "answer"

    assert model.contexts[-1][-1] == ModelInput.of(interruption_response(REQUEST_OUTPUT))


# closed while the consumer holds output delivered after the last response
@pytest.mark.asyncio
async def test_closed_after_the_last_response(memories: MemoryFactory) -> None:
    held, thread = Event(), uuid4()
    request_x, request_y = request("x", "handover", key="x"), request("y", "handover", key="y")

    @tool(handling="output")
    async def handover(key: str):
        yield TextContent.of(key)
        if key == "x":
            await held.wait()

    async def release(item: Any) -> None:
        if is_response_of("y")(item):
            held.set()

    question = message("question", thread)
    completed: ModelContext = (
        element(question),
        ModelOutput.of(request_x, request_y),
        ModelInput.of(response(request_x, "x"), response(request_y, "y")),
    )
    model = ScriptedModel((request_x, request_y))
    async with ctx.scope("test", model.state):
        stream = agent_with(hooked(memories(), recorded=release), handover).respond(question)
        assert [(await anext(stream)).to_str(), (await anext(stream)).to_str()] == ["x", "y"]
        await stream.aclose()  # the output of y was held back until x ended

        assert await stored(memories(), thread) == completed
        assert await collected(agent_with(memories(), handover).resume(thread=thread)) == ""
        assert await history(memories(), thread) == (
            *completed,
            ModelOutput.of(
                direct_output(request_x, "x").content.appending(
                    *direct_output(request_y, "y").content.parts
                )
            ),
        )

    assert len(model.contexts) == 1


# at every point queued messages stay queued: the ones after an interruption are out of the reach
# of discard
@pytest.mark.parametrize(
    "point",
    [
        "completion",
        "requests stored",
        "storing a response",
        "storing direct output",
        "iteration limit",
        "finishing",
    ],
)
@pytest.mark.asyncio
async def test_queued_messages_stay_queued(memories: MemoryFactory, point: str) -> None:
    thread: UUID = uuid4()
    question, sent = message("question", thread), message("sent", thread)

    async def send(item: Any = None) -> None:
        await agent_with(memories()).send(sent)

    def sending_on(matching: Callable[[Any], bool]) -> Callable[[Any], Awaitable[None]]:
        async def raising(item: Any) -> None:
            if matching(item):
                await send()
                raise Interruption

        return raising

    model: ScriptedModel
    memory: AgentMemory = memories()
    max_iterations: int = 32
    answered: ModelContext = ()
    match point:
        case "completion":
            model = ScriptedModel((send, Interruption()))

        case "requests stored":
            model = ScriptedModel((REQUEST_A,))
            memory = hooked(memory, recorded=sending_on(is_requesting))

        case "storing a response":
            model = ScriptedModel((REQUEST_A,))
            memory = hooked(memory, recording=sending_on(is_response_of("a")))

        case "storing direct output":
            model = ScriptedModel((REQUEST_OUTPUT,))
            memory = hooked(memory, recording=sending_on(is_final))

        case "iteration limit":
            model = ScriptedModel((send, REQUEST_A))
            max_iterations = 1

        case _:
            model = ScriptedModel((text("answer"),))
            memory = hooked(memory, finishing=sending_on(lambda _: True))
            answered = (element(question), answer("answer"))

    async with ctx.scope("test", model.state):
        with pytest.raises((Interruption, AgentException)):
            await collected(
                agent_with(memory, *_tools([]), max_iterations=max_iterations).respond(question)
            )

        agent = agent_with(memories(), *_tools([]))
        await agent.discard(thread=thread)
        assert await history(memories(), thread) == answered

        model.extend((text("to sent"),))
        assert await collected(agent.resume(thread=thread)) == "to sent"

    assert model.contexts[-1] == (*answered, element(sent))


def _question(of: ModelInput) -> str:
    return of.content.to_str()


def _answered(context: ModelContext) -> Counter[str]:
    """How many times each message was answered, closed ones are not."""
    counts: Counter[str] = Counter()
    waiting: MutableSequence[str] = []
    for item in context:
        if isinstance(item, ModelInput):
            if item.content.parts and "closed" not in item.meta:
                waiting.append(_question(item))

        elif not item.tool_requests:
            if "closed" not in item.meta:
                counts.update(waiting)

            waiting = []

    return counts


@pytest.mark.asyncio
async def test_another_message_closes_unfinished_work(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    early, first, late, second, third = (
        message(name, thread) for name in ("early", "first", "late", "second", "third")
    )
    model = ScriptedModel((REQUEST_A,), (Interruption(),))
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(early)

        async def send_late(item: Any) -> None:
            if is_requesting(item):
                await agent_with(memories()).send(late)

        failing = agent_with(hooked(memories(), recorded=send_late), *_tools(calls))
        with pytest.raises(Interruption):
            await collected(failing.respond(first))

        # what was sent is answered with the new message, the first request is not
        model.extend((Interruption(),))
        with pytest.raises(Interruption):
            await collected(agent_with(memories(), *_tools(calls)).respond(second))

        before = closed(
            first,
            ModelOutput.of(REQUEST_A),
            ModelInput.of(response(REQUEST_A, "result of a")),
        )
        assert model.contexts[-1] == (*before, element(early), element(late), element(second))

        # closed once more, a closed message is not an answered one
        model.extend((text("again"),), (text("nothing"),))
        assert await collected(agent_with(memories()).respond(first)) == "again"
        expected = (
            *before,
            *closed(second),
            element(early),
            element(late),
            element(first),
            answer("again"),
        )
        assert await history(memories(), thread) == expected
        for answered in (first, early, late):
            with pytest.raises(AgentMessageHandled):
                await collected(agent_with(memories()).respond(answered))

        # so it can be sent as well
        await agent_with(memories()).send(second)
        await collected(agent_with(memories()).respond(third))
        assert model.contexts[-1] == (*expected, element(second), element(third))

    assert calls == ["a"]


# no message of the closed work is left then, only what was done for them
@pytest.mark.asyncio
async def test_closing_work_on_sent_messages_only(memories: MemoryFactory) -> None:
    thread = uuid4()
    sent, following = message("sent", thread), message("following", thread)
    model = ScriptedModel((REQUEST_A,), (Interruption(),), (text("both"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memories(), *_tools([]))
        await agent.send(sent)
        with pytest.raises(Interruption):
            await collected(agent.resume(thread=thread))

        assert await collected(agent.respond(following)) == "both"

    repeated, *done, stopped, again, last = model.contexts[-1]
    assert repeated.meta == stopped.meta == {"closed": True}
    assert isinstance(repeated, ModelInput)
    assert done == [
        ModelOutput.of(REQUEST_A),
        ModelInput.of(response(REQUEST_A, "result of a")),
    ]
    assert (again, last) == (element(sent), element(following))


async def _rejected(stream: AsyncGenerator[Any]) -> None:
    with pytest.raises(ModelInputInvalid):
        await collected(stream)


# the provider would reject the message in every later request as well
@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.asyncio
async def test_rejected_message_is_dropped_by_another(memories: MemoryFactory, prior: bool) -> None:
    thread = uuid4()
    start, first, second = (message(name, thread) for name in ("start", "first", "second"))
    before: ModelContext = (element(start), answer("started")) if prior else ()
    model = ScriptedModel((text("started"),))
    async with ctx.scope("test", model.state):
        if prior:
            await collected(agent_with(memories()).respond(start))

        model.replace((rejection(),), (text("done"),), (text("again"),))
        await _rejected(agent_with(memories()).respond(first))
        assert await collected(agent_with(memories()).respond(second)) == "done"
        assert model.contexts[-2:] == [(*before, element(first)), (*before, element(second))]
        after = (*before, element(second), answer("done"))
        assert await history(memories(), thread) == after

        # it is not stored anymore, so it is a new one
        assert await collected(agent_with(memories()).respond(first)) == "again"
        assert await history(memories(), thread) == (*after, element(first), answer("again"))


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.asyncio
async def test_rejected_message_is_retried(memories: MemoryFactory, resumed: bool) -> None:
    thread = uuid4()
    first, second = message("first", thread), message("second", thread)

    def retry() -> AsyncGenerator[Any]:
        agent = agent_with(memories())
        return agent.resume(thread=thread) if resumed else agent.respond(first)

    model = ScriptedModel((rejection(),), (rejection(),), (Interruption(),))
    async with ctx.scope("test", model.state):
        await _rejected(agent_with(memories()).respond(first))
        await _rejected(retry())
        with pytest.raises(Interruption):
            await collected(retry())

        model.extend((text("accepted"),), (text("done"),))
        assert await collected(retry()) == "accepted"
        assert model.contexts == [(element(first),)] * 4
        assert await history(memories(), thread) == (element(first), answer("accepted"))

        assert await collected(agent_with(memories()).respond(second)) == "done"
        assert await history(memories(), thread) == (
            *(element(first), answer("accepted")),
            *(element(second), answer("done")),
        )


# a retry which was accepted, or failed otherwise, is not a rejected one anymore
@pytest.mark.parametrize("failure", [(Interruption(),), (text("partial"), Interruption())])
@pytest.mark.parametrize(("own", "resumed"), [(False, True), (True, True), (True, False)])
@pytest.mark.asyncio
async def test_rejected_message_failing_otherwise_is_not_dropped(
    memories: MemoryFactory,
    own: bool,
    resumed: bool,
    failure: Script,
) -> None:
    thread = uuid4()
    first, second = message("first", thread), message("second", thread)
    model = ScriptedModel((rejection(),), failure, (text("done"),))
    async with ctx.scope("test", model.state):
        if not own:
            await agent_with(memories()).send(first)

        agent = agent_with(memories())
        await _rejected(agent.respond(first) if own else agent.resume(thread=thread))
        agent = agent_with(memories())
        with pytest.raises(Interruption):
            await collected(agent.resume(thread=thread) if resumed else agent.respond(first))

        assert await collected(agent_with(memories()).respond(second)) == "done"
        kept = closed(first) if own else (element(first),)
        assert model.contexts[-1] == (*kept, element(second))


@pytest.mark.parametrize(
    "case", ["streamed", "held", "tools", "tools after a rejection", "another failure"]
)
@pytest.mark.asyncio
async def test_rejected_work_with_anything_done_is_closed(
    memories: MemoryFactory,
    case: str,
) -> None:
    thread = uuid4()
    first, second = message("first", thread), message("second", thread)
    guardrails = AgentGuardrails(output=(Checks().safety(),)) if case == "held" else None

    def agent() -> Agent:
        return guarded(memories(), guardrails, *_tools([]))

    done: ModelContext = ()
    model = ScriptedModel()
    async with ctx.scope("test", model.state):
        match case:
            case "streamed" | "held":
                model.extend((text("partial"), rejection()))

            case "another failure":
                model.extend((Interruption(),))

            case _:
                done = (
                    ModelOutput.of(REQUEST_A),
                    ModelInput.of(refused(REQUEST_A)),
                )
                if case == "tools after a rejection":
                    model.extend((rejection(),))
                    await _rejected(agent().respond(first))

                model.extend((REQUEST_A,), (rejection(),))

        with pytest.raises((ModelInputInvalid, Interruption)):
            await collected(agent().respond(first))

        model.extend((text("done"),))
        assert await collected(agent().respond(second)) == "done"
        assert model.contexts[-1] == (*closed(first, *done), element(second))
        assert await history(memories(), thread) == (*model.contexts[-1], answer("done"))


# nothing tells which of them was the cause, those which were not in the request stay
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.asyncio
async def test_all_messages_of_a_rejected_request_are_dropped(
    memories: MemoryFactory,
    own: bool,
) -> None:
    thread = uuid4()
    question, one, two, during, late, new = (
        message(name, thread) for name in ("question", "one", "two", "during", "late", "new")
    )

    async def send() -> None:
        await agent_with(memories()).send(during)

    model = ScriptedModel((send, rejection()), (text("all"),), (text("again"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(memories())
        await agent.send(one)
        await agent.send(two)
        await _rejected(agent.respond(question) if own else agent.resume(thread=thread))
        assert model.contexts[-1] == tuple(
            element(item) for item in ((one, two, question) if own else (one, two))
        )
        await agent_with(memories()).send(late)
        assert await collected(agent_with(memories()).respond(new)) == "all"
        assert model.contexts[-1] == tuple(element(item) for item in (during, late, new))
        after = (*model.contexts[-1], answer("all"))
        assert await history(memories(), thread) == after

        # it is not stored anymore, so it can be sent again
        await agent_with(memories()).send(one)
        assert await collected(agent_with(memories()).resume(thread=thread)) == "again"
        assert model.contexts[-1] == (*after, element(one))


# a suggested tool is forced by providers, it must not run again for the same request
@pytest.mark.parametrize("continued_by", ["respond", "resume"])
@pytest.mark.parametrize("suggested", [1, 3])
@pytest.mark.asyncio
async def test_tools_are_not_suggested_again(
    memories: MemoryFactory,
    continued_by: str,
    suggested: int,
) -> None:
    question = message("question", uuid4())
    calls: MutableSequence[str] = []
    selections: MutableSequence[ModelToolsSelection] = []

    async def generating(
        *,
        tools: ModelTools,
        context: ModelContext,
        **extra: Any,
    ) -> AsyncGenerator[ModelOutputChunk]:
        selections.append(tools.selection)
        if tools.selection == "required":
            yield request(str(len(calls)), "lookup", key=str(len(calls)))

        elif len(selections) == suggested + 1:
            raise Interruption

        else:
            yield text("done")

    def agent() -> Agent:
        return Agent.generative(
            IDENTITY,
            instructions="",
            tools=Toolbox.of(_tools(calls), suggesting=suggested),
            memory=memories(),
        )

    async with ctx.scope("test", GenerativeModel(generating=generating)):
        with pytest.raises(Interruption):
            await collected(agent().respond(question))

        continuing = (
            agent().respond(question)
            if continued_by == "respond"
            else agent().resume(thread=question.thread)
        )
        assert await collected(continuing) == "done"
        assert calls == [str(number) for number in range(suggested)]
        assert selections == [*("required",) * suggested, "auto", "auto"]

        # the next request gets its own suggestion
        assert await collected(agent().respond(message("next", question.thread))) == "done"
        assert selections[suggested + 2 :] == [*("required",) * suggested, "auto"]


def _assert_nothing_failed(caplog: pytest.LogCaptureFixture) -> None:
    # scopes log what passes through them with a traceback
    assert not [record for record in caplog.records if record.levelno > INFO or record.exc_info]


async def _queued(memory: AgentMemory, thread: UUID) -> ModelContext:
    """The history and the queue without the unfinished work, which is dropped."""
    await memory.discard(probe(thread))
    return await stored(memory, thread)


# only a new message gives the rejected ones up, a start for one of those is late
@pytest.mark.parametrize("started", ["by a new message", "by a rejected message", "explicitly"])
@pytest.mark.asyncio
async def test_background_start_after_a_rejection(memories: MemoryFactory, started: str) -> None:
    thread = uuid4()
    one, two, new = (message(name, thread) for name in ("one", "two", "new"))
    model = ScriptedModel((rejection(),))
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(one)
        await agent_with(memories()).send(two)
        await _rejected(agent_with(memories()).resume(thread=thread))
        await agent_with(memories()).send(new)
        if started == "by a rejected message":
            await background(agent_with(memories()), two)
            assert len(model.contexts) == 1
            assert await _queued(memories(), thread) == (element(new),)
            return

        model.extend((text("done"),))
        if started == "explicitly":
            assert await collected(agent_with(memories()).resume(thread=thread)) == "done"

        else:
            await background(agent_with(memories()), new)

        answered = (new,) if started == "by a new message" else (one, two, new)
        assert model.contexts[-1] == tuple(element(item) for item in answered)
        assert await history(memories(), thread) == (*model.contexts[-1], answer("done"))


# the same as another message given to respond
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("unfinished", ["failed", "rejected messages", "rejected result"])
@pytest.mark.asyncio
async def test_new_message_closes_other_work(
    memories: MemoryFactory,
    unfinished: str,
    started: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = uuid4()
    sent, first, new, next_one = (
        message(name, thread) for name in ("sent", "first", "new", "next")
    )
    calls: MutableSequence[str] = []
    done: ModelContext = (
        ModelOutput.of(REQUEST_A),
        ModelInput.of(response(REQUEST_A, "result of a")),
    )
    before: ModelContext
    model = ScriptedModel()
    match unfinished:
        case "failed":
            model.extend((REQUEST_A,), (Interruption(),))
            before = (*closed(first, *done), element(sent))

        case "rejected messages":
            model.extend((rejection(),))
            before = ()

        case _:
            model.extend((REQUEST_A,), (rejection(),))
            withheld = ModelInput.of(refused(REQUEST_A))
            before = (*closed(first, ModelOutput.of(REQUEST_A), withheld), element(sent))

    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(sent)
        with pytest.raises((ModelInputInvalid, Interruption)):
            await collected(agent_with(memories(), *_tools(calls)).respond(first))

        called = tuple(calls)
        model.extend((text("done"),), (text("again"),))
        agent = agent_with(memories(), *_tools(calls))
        if started:
            caplog.clear()
            await agent.send(new)
            await background(agent, new)
            _assert_nothing_failed(caplog)

        else:
            assert await collected(agent.respond(new)) == "done"

        assert model.contexts[-1] == (*before, element(new))
        after = (*model.contexts[-1], answer("done"))
        assert await history(memories(), thread) == after
        assert await collected(agent_with(memories()).respond(next_one)) == "again"
        assert model.contexts[-1] == (*after, element(next_one))
        assert tuple(calls) == called


# only the first of the started turns works, whatever its end is
@pytest.mark.parametrize("ending", ["answered", "failed", "rejected"])
@pytest.mark.asyncio
async def test_background_messages_queued_together_take_one_turn(
    memories: MemoryFactory,
    ending: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = uuid4()
    first, *sent = (message(name, thread) for name in ("first", *"abcde"))
    memory, model = memories(), ScriptedModel((Interruption(),))
    model.extend(
        {
            "answered": (text("done"),),
            "failed": (Interruption(),),
            "rejected": (rejection(),),
        }[ending]
    )
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent_with(memory).respond(first))

        for item in sent:
            await agent_with(memory).send(item)

        caplog.clear()
        async with timeout(10):
            await gather(*(background(agent_with(memory), item) for item in sent))

        taken = (*closed(first), *(element(item) for item in sent))
        assert model.contexts[1:] == [taken]
        failures = [r for r in caplog.records if "Background turn" in r.getMessage()]
        assert len(failures) == (0 if ending == "answered" else 1)
        if ending == "answered":
            _assert_nothing_failed(caplog)
            assert await history(memories(), thread) == (*taken, answer("done"))
            return

        # it waits for the next turn
        model.extend((text("resumed"),))
        assert await collected(agent_with(memories()).resume(thread=thread)) == "resumed"
        assert model.contexts[-1] == taken


# the start waits for the turn which has taken its message, all it stored stays as it is
@pytest.mark.parametrize("ending", ["answered", "unfinished", "failed", "rejected"])
@pytest.mark.asyncio
async def test_background_start_waiting_for_the_turn_with_its_message(
    memories: MemoryFactory,
    ending: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread, working, ended = uuid4(), Event(), Event()
    first, sent, waiting = (message(name, thread) for name in ("first", "sent", "waiting"))
    memory = memories()  # the running turn is exclusive within one instance only

    async def work() -> None:
        working.set()
        await ended.wait()

    async def finishing(_: Any) -> None:
        if ending == "unfinished":
            raise Interruption

    failures: Mapping[str, Exception] = {"failed": Interruption(), "rejected": rejection()}
    model = ScriptedModel((work, failures.get(ending, text("done"))))
    agent = agent_with(hooked(memory, finishing=finishing))
    async with ctx.scope("test", model.state), timeout(10):
        await agent.send(sent)
        running = create_task(collected(agent.respond(first)))
        await working.wait()
        starting = create_task(background(agent, sent))
        await sleep(0.01)
        assert not starting.done()
        if ending != "answered":  # it would be answered as well
            await agent.send(waiting)

        ended.set()
        (result,) = await gather(running, return_exceptions=True)
        assert (result == "done") == (ending == "answered")
        await starting
        taken = (element(sent), element(first))
        assert model.contexts == [taken]
        assert not [r for r in caplog.records if "Background turn" in r.getMessage()]
        if ending == "answered":
            _assert_nothing_failed(caplog)
            assert await stored(memory, thread) == (*taken, answer("done"))

        elif ending == "unfinished":
            assert await _queued(memory, thread) == (*taken, answer("done"), element(waiting))

        else:  # everything can still be answered
            model.extend((text("retried"),))
            assert await collected(agent.respond(first)) == "retried"
            assert model.contexts[-1] == (*taken, element(waiting))


@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.asyncio
async def test_background_start_ends_quietly_when_the_turn_lasts_too_long(
    taken: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(INFO)
    thread, working, ended = uuid4(), Event(), Event()
    first, sent = message("first", thread), message("sent", thread)

    async def work() -> None:
        working.set()
        await ended.wait()

    model = ScriptedModel((work, text("done")), (text("both"),))
    agent = agent_with(AgentMemory.volatile(turn_timeout=0.05))
    async with ctx.scope("test", model.state), timeout(10):
        if taken:
            await agent.send(sent)

        running = create_task(collected(agent.respond(first)))
        await working.wait()
        if not taken:
            await agent.send(sent)

        await background(agent, sent)
        (warning,) = [r for r in caplog.records if r.levelno >= WARNING or r.exc_info]
        assert (warning.levelno, warning.exc_info) == (WARNING, None)
        assert "timed out after" in warning.getMessage()
        assert [r for r in caplog.records if "did not start in time" in r.getMessage()]
        with pytest.raises(AgentThreadBusy):  # an explicit call is told
            await collected(agent.resume(thread=thread))

        ended.set()
        assert await running == ("done" if taken else "doneboth")
        assert len(model.contexts) == (1 if taken else 2)


@pytest.mark.parametrize("ending", ["failed", "rejected", "dropped"])
@pytest.mark.asyncio
async def test_background_start_doing_nothing_leaves_the_queue(
    memories: MemoryFactory,
    ending: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = uuid4()
    taken, other, *waiting = (message(name, thread) for name in ("taken", "other", "one", "two"))
    model = ScriptedModel((Interruption() if ending == "failed" else rejection(),))
    before: ModelContext = ()
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(taken)
        with pytest.raises((ModelInputInvalid, Interruption)):
            await collected(agent_with(memories()).resume(thread=thread))

        if ending == "dropped":
            model.extend((text("done"),))
            assert await collected(agent_with(memories()).respond(other)) == "done"
            before = (element(other), answer("done"))

        for item in waiting:
            await agent_with(memories()).send(item)

        completions = len(model.contexts)
        caplog.clear()
        await background(agent_with(memories()), taken)
        _assert_nothing_failed(caplog)
        assert len(model.contexts) == completions
        assert await _queued(memories(), thread) == (
            *before,
            *(element(item) for item in waiting),
        )


# as when the process ends between storing the messages of a turn and its completion
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.asyncio
async def test_background_start_after_a_turn_ended_ahead_of_its_completion(
    memories: MemoryFactory,
    own: bool,
) -> None:
    thread = uuid4()
    first, sent, new = (message(name, thread) for name in ("first", "sent", "new"))
    model = ScriptedModel((text("done"),))
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(sent)
        memory, execution = memories(), probe(thread)
        await memory.begin(execution, element(first) if own else None)
        memory.release(execution)

        await agent_with(memories()).send(new)
        await background(agent_with(memories()), new)
        before = closed(first) if own else ()
        assert model.contexts == [(*before, element(sent), element(new))]
        assert await history(memories(), thread) == (*model.contexts[-1], answer("done"))


# what runs within a started turn inherits its context, but was not started for the message
@pytest.mark.asyncio
async def test_calls_within_a_background_turn_are_not_started_ones(memories: MemoryFactory) -> None:
    thread, elsewhere = uuid4(), uuid4()
    other = AgentIdentity.of(uri="agent://other", name="other")
    outputs: MutableSequence[str] = []

    @tool
    async def nested() -> str:
        outputs.append(
            await collected(agent_with(memories(), identity=other).resume(thread=thread))
        )
        outputs.append(await collected(agent_with(memories()).resume(thread=elsewhere)))
        with pytest.raises(AgentMessageHandled):
            await collected(agent_with(memories(), identity=other).respond(answered))

        return "called"

    answered, new = message("answered", thread), message("new", thread)
    model = ScriptedModel(
        (Interruption(),),
        (Interruption(),),
        (request("n", "nested"),),
        (text("other"),),
        (text("elsewhere"),),
        (text("done"),),
    )
    async with ctx.scope("test", model.state), timeout(10):
        for failing in (
            agent_with(memories(), identity=other).respond(answered),
            agent_with(memories()).respond(message("elsewhere", elsewhere)),
        ):
            with pytest.raises(Interruption):
                await collected(failing)

        await agent_with(memories()).send(new)
        await background(agent_with(memories(), nested), new)
        assert outputs == ["other", "elsewhere"]
        assert (await history(memories(), thread))[-1] == answer("done")


# also on the same thread, by a task outliving the started turn
@pytest.mark.asyncio
async def test_resuming_after_a_background_turn_from_within_it(memories: MemoryFactory) -> None:
    thread, ended = uuid4(), Event()
    new, later = message("new", thread), message("later", thread)
    tasks: MutableSequence[Task[str]] = []

    async def resume() -> str:
        await ended.wait()
        return await collected(agent_with(memories()).resume(thread=thread))

    @tool
    async def outliving() -> str:
        tasks.append(create_task(resume()))
        return "started"

    model = ScriptedModel((request("o", "outliving"),), (text("done"),), (text("resumed"),))
    async with ctx.scope("test", model.state), timeout(10):
        await agent_with(memories()).send(new)
        await background(agent_with(memories(), outliving), new)
        await agent_with(memories()).send(later)
        ended.set()
        assert await tasks[0] == "resumed"
        assert (await history(memories(), thread))[-2:] == (element(later), answer("resumed"))


def _parallel_rounds(sending: Callable[[], Awaitable[None]]) -> Sequence[Script]:
    return ((REQUEST_RERUN,), (REQUEST_A, REQUEST_B, sending), (rejection(),))


@pytest.mark.asyncio
async def test_rejected_results_are_withheld(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    early, first, late, second, third = (
        message(name, thread) for name in ("early", "first", "late", "second", "third")
    )

    async def send_late() -> None:
        await agent_with(memories()).send(late)

    model = ScriptedModel(*_parallel_rounds(send_late))
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(early)
        await _rejected(agent_with(memories(), *_tools(calls)).respond(first))
        accepted = (
            ModelOutput.of(REQUEST_RERUN),
            ModelInput.of(response(REQUEST_RERUN, "result of r")),
            ModelOutput.of(REQUEST_A, REQUEST_B),
        )
        assert model.contexts[-1][-2:] == (
            ModelInput.of(response(REQUEST_A, "result of a"), response(REQUEST_B, "result of b")),
            element(late),
        )

        # only the last round was refused, the message sent before it waits again
        model.extend((text("done"),), (text("next"),), (text("again"),))
        assert await collected(agent_with(memories()).respond(second)) == "done"
        assert model.contexts[-1] == (
            *closed(first, *accepted, ModelInput.of(refused(REQUEST_A), refused(REQUEST_B))),
            element(early),
            element(second),
        )
        after = (*model.contexts[-1], answer("done"))
        assert await history(memories(), thread) == after
        assert await collected(agent_with(memories()).respond(third)) == "next"
        assert model.contexts[-1] == (*after, element(third))

        # it is not stored anymore, so it is a new one
        await agent_with(memories()).send(late)
        assert await collected(agent_with(memories()).resume(thread=thread)) == "again"
        assert model.contexts[-1] == (*after, element(third), answer("next"), element(late))

    assert calls == ["r", "a", "b"]


@pytest.mark.parametrize("retried_by", ["respond", "resume"])
@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.asyncio
async def test_rejected_results_are_retried_unchanged(
    memories: MemoryFactory,
    retried_by: str,
    accepted: bool,
) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    first, late, second = (message(name, thread) for name in ("first", "late", "second"))

    async def send_late() -> None:
        await agent_with(memories()).send(late)

    def retry() -> AsyncGenerator[Any]:
        agent = agent_with(memories(), *_tools(calls))
        return agent.resume(thread=thread) if retried_by == "resume" else agent.respond(first)

    model = ScriptedModel(*_parallel_rounds(send_late), (rejection(),))
    async with ctx.scope("test", model.state):
        await _rejected(agent_with(memories(), *_tools(calls)).respond(first))
        await _rejected(retry())
        rejected = model.contexts[-1]
        if accepted:
            model.extend((text("accepted"),))
            assert await collected(retry()) == "accepted"
            assert await history(memories(), thread) == (*rejected, answer("accepted"))

        else:  # the last attempt was not rejected, so nothing is withheld
            model.extend((Interruption(),), (text("done"),))
            with pytest.raises(Interruption):
                await collected(retry())

            assert await collected(agent_with(memories()).respond(second)) == "done"
            assert model.contexts[-1] == (
                *closed(first, *rejected[1:-1]),
                element(late),
                element(second),
            )

    assert model.contexts[2] == model.contexts[3] == model.contexts[4] == rejected
    assert calls == ["r", "a", "b"]


@pytest.mark.asyncio
async def test_rejected_results_are_discarded(memories: MemoryFactory) -> None:
    thread = uuid4()
    first, waiting = message("first", thread), message("waiting", thread)
    model = ScriptedModel((REQUEST_A,), (rejection(),))
    async with ctx.scope("test", model.state):
        await _rejected(agent_with(memories(), *_tools([])).respond(first))
        await agent_with(memories()).send(waiting)
        await agent_with(memories()).discard(thread=thread)
        assert await stored(memories(), thread) == (element(waiting),)


# there was no result to withhold, the model has to know that the call could have run in part
@pytest.mark.asyncio
async def test_interrupted_call_is_not_reported_as_finished(memories: MemoryFactory) -> None:
    calls: MutableSequence[str] = []
    thread = uuid4()
    first, second = message("first", thread), message("second", thread)
    responded = Event()

    async def recorded(item: Any) -> None:
        if is_response_of("b")(item):
            responded.set()

    model = ScriptedModel((REQUEST_A, REQUEST_B), (rejection(),), (text("done"),))
    async with ctx.scope("test", model.state), timeout(10):
        failing = agent_with(hooked(memories(), recorded=recorded), *_tools(calls, blocked="a"))
        running = create_task(collected(failing.respond(first)))
        await responded.wait()
        await cancel_and_wait(running)

        await _rejected(agent_with(memories(), *_tools(calls)).resume(thread=thread))
        assert await collected(agent_with(memories()).respond(second)) == "done"
        assert model.contexts[-1] == (
            *closed(
                first,
                ModelOutput.of(REQUEST_A, REQUEST_B),
                ModelInput.of(interruption_response(REQUEST_A), refused(REQUEST_B)),
            ),
            element(second),
        )


@pytest.mark.asyncio
async def test_sent_message_rejected_after_an_answer(memories: MemoryFactory) -> None:
    thread = uuid4()
    start, sent, new = (message(name, thread) for name in ("start", "sent", "new"))

    async def send() -> None:
        await agent_with(memories()).send(sent)

    model = ScriptedModel((send, text("started")), (rejection(),), (text("done"),))
    async with ctx.scope("test", model.state):
        await _rejected(agent_with(memories()).respond(start))
        assert await collected(agent_with(memories()).respond(new)) == "done"
        answered = (element(start), answer("started"))
        assert model.contexts == [
            (element(start),),
            (*answered, element(sent)),
            (*answered, element(new)),
        ]
        assert await history(memories(), thread) == (*model.contexts[-1], answer("done"))
        with pytest.raises(AgentMessageHandled):
            await collected(agent_with(memories()).respond(start))


# refusing an answered message is no attempt at the rejected one
@pytest.mark.asyncio
async def test_rejection_outlasts_a_refused_message(memories: MemoryFactory) -> None:
    thread = uuid4()
    start, first, second = (message(name, thread) for name in ("start", "first", "second"))
    model = ScriptedModel((text("started"),), (rejection(),), (text("done"),))
    async with ctx.scope("test", model.state):
        await collected(agent_with(memories()).respond(start))
        await _rejected(agent_with(memories()).respond(first))
        with pytest.raises(AgentMessageHandled):
            await collected(agent_with(memories()).respond(start))

        assert await collected(agent_with(memories()).respond(second)) == "done"
        assert model.contexts[-1] == (element(start), answer("started"), element(second))


# what no provider has seen: a mixed round with several direct outputs
_UNSEEN_ROUND: ModelContext = (
    ModelOutput.of(REQUEST_A, REQUEST_OUTPUT, REQUEST_OUTPUTS),
    ModelInput.of(
        response(REQUEST_A, "result of a"),
        response(REQUEST_OUTPUT, "result of o"),
        response(REQUEST_OUTPUTS, "result of p"),
    ),
    ModelOutput.of(
        MultimodalContent.of(
            *direct_output(REQUEST_OUTPUT, "result of o").content.parts,
            *direct_output(REQUEST_OUTPUTS, "result of p").content.parts,
        )
    ),
)
_WITHHELD_ROUND: ModelContext = (
    ModelOutput.of(REQUEST_A, REQUEST_OUTPUT, REQUEST_OUTPUTS),
    ModelInput.of(refused(REQUEST_A), refused(REQUEST_OUTPUT), refused(REQUEST_OUTPUTS)),
    REFUSED_ANSWER,
)


class _RefusedOutput:
    """A thread with a model answer, then one made of tool output with the request after refused."""

    def __init__(self, memories: MemoryFactory, *, answered: str = "remembered") -> None:
        self.model = ScriptedModel()
        self.calls: MutableSequence[str] = []
        self._memories = memories
        self._answered = answered
        self._thread = uuid4()
        self.start, self.first, self.second, self.third, self.fourth = (
            message(name, self._thread) for name in ("start", "first", "second", "third", "fourth")
        )
        self.before: ModelContext = (element(self.start), answer("started"), element(self.first))

    def respond(self, given: AgentMessage) -> AsyncGenerator[Any]:
        return agent_with(self._memories(), *_tools(self.calls)).respond(given)

    def resume(self) -> AsyncGenerator[Any]:
        return agent_with(self._memories(), *_tools(self.calls)).resume(thread=self._thread)

    async def stored(self) -> ModelContext:
        return await history(self._memories(), self._thread)

    async def answer(self) -> None:
        """The answers ahead of the first refused request."""
        self.model.extend((text("started"),), (REQUEST_A, REQUEST_OUTPUT, REQUEST_OUTPUTS))
        await collected(self.respond(self.start))
        await collected(self.respond(self.first))

    async def fail(self, stream: AsyncGenerator[Any], *scripts: Script) -> None:
        self.model.extend(*scripts)
        with pytest.raises((Interruption, ModelInputInvalid)):
            await collected(stream)

    async def discard(self) -> None:
        await agent_with(self._memories()).discard(thread=self._thread)

    async def _send_second(self) -> None:
        await agent_with(self._memories()).send(self.second)

    async def refuse(self, *, attempts: Sequence[str] = ()) -> None:
        round_script: Script = (REQUEST_A, REQUEST_OUTPUT, REQUEST_OUTPUTS)
        if self._answered == "remembered":
            await self.answer()

        else:
            self.model.extend((text("started"),))
            await collected(self.respond(self.start))

        match self._answered:
            case "remembered":
                self.model.extend((rejection(),))
                await _rejected(self.respond(self.second))

            case "not finished":
                self.model.extend(round_script, (rejection(),))
                failing = hooked(self._memories(), finishing=raising_on(lambda _: True))
                with pytest.raises(Interruption):
                    await collected(agent_with(failing, *_tools(self.calls)).respond(self.first))

                await _rejected(self.respond(self.second))

            case _:  # the turn goes on after the answer
                self.model.extend((*round_script, self._send_second), (rejection(),))
                await _rejected(self.respond(self.first))

        for attempt in attempts:
            self.model.extend((rejection(),))
            await _rejected(self.resume() if attempt == "resume" else self.respond(self.second))

        self.assert_unseen(self.model.contexts[-1])

    def assert_unseen(self, context: ModelContext, *following: ModelInput | ModelOutput) -> None:
        assert context == (*self.before, *_UNSEEN_ROUND, element(self.second), *following)

    async def close(self, *, started: bool = False) -> None:
        self.model.extend((text("done"),))
        if started:
            await agent_with(self._memories()).send(self.third)
            await background(agent_with(self._memories()), self.third)

        else:
            assert await collected(self.respond(self.third)) == "done"


# the content of tools was in the history, so every later request would be refused
@pytest.mark.parametrize("answered", ["remembered", "not finished", "within the turn"])
@pytest.mark.parametrize("attempts", [(), ("resume", "respond", "resume")])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.asyncio
async def test_refused_direct_output_is_withheld(
    memories: MemoryFactory,
    answered: str,
    attempts: Sequence[str],
    started: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(INFO)
    turns = _RefusedOutput(memories, answered=answered)
    withheld = (*turns.before, *_WITHHELD_ROUND)
    async with ctx.scope("test", turns.model.state):
        await turns.refuse(attempts=attempts)
        assert not [record for record in caplog.records if "Withheld" in record.getMessage()]
        await turns.close(started=started)
        assert turns.model.contexts[-1] == (*withheld, element(turns.third))
        after = (*turns.model.contexts[-1], answer("done"))
        assert await turns.stored() == after
        assert len([r for r in caplog.records if "Withheld" in r.getMessage()]) == 1

        # the message of the round is still answered, the dropped one is not stored
        with pytest.raises(AgentMessageHandled):
            await collected(turns.respond(turns.first))

        turns.model.extend((text("again"),))
        assert await collected(turns.respond(turns.second)) == "again"
        assert turns.model.contexts[-1] == (*after, element(turns.second))

    assert sorted(turns.calls) == ["a", "o", "p"]


@pytest.mark.asyncio
async def test_withheld_direct_output_is_not_edited_again(memories: MemoryFactory) -> None:
    turns = _RefusedOutput(memories)
    async with ctx.scope("test", turns.model.state):
        await turns.refuse()
        turns.model.extend((rejection(),), (text("done"),))
        await _rejected(turns.respond(turns.third))
        assert await collected(turns.respond(turns.fourth)) == "done"
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_WITHHELD_ROUND,
            element(turns.fourth),
        )
        assert await turns.stored() == (*turns.model.contexts[-1], answer("done"))


@pytest.mark.parametrize("answered", ["remembered", "within the turn"])
@pytest.mark.parametrize("retried_by", ["respond", "resume"])
@pytest.mark.asyncio
async def test_refused_direct_output_is_retried_unchanged(
    memories: MemoryFactory,
    answered: str,
    retried_by: str,
) -> None:
    turns = _RefusedOutput(memories, answered=answered)
    async with ctx.scope("test", turns.model.state):
        await turns.refuse(attempts=(retried_by,))
        turns.model.extend((text("accepted"),))
        retried = turns.resume() if retried_by == "resume" else turns.respond(turns.second)
        assert await collected(retried) == "accepted"
        turns.assert_unseen(turns.model.contexts[-1])
        accepted = await turns.stored()
        turns.assert_unseen(accepted, answer("accepted"))

        # a request with that output was accepted, so it is not what gets the next one refused
        turns.model.extend((rejection(),))
        await _rejected(turns.respond(turns.fourth))
        await turns.close()
        assert turns.model.contexts[-1] == (*accepted, element(turns.third))


# the provider has accepted the output in a request, or the last one has failed otherwise
@pytest.mark.parametrize("case", ["output in the work", "another failure"])
@pytest.mark.asyncio
async def test_direct_output_is_not_withheld_after(memories: MemoryFactory, case: str) -> None:
    turns = _RefusedOutput(memories)
    done: ModelContext = ()
    async with ctx.scope("test", turns.model.state):
        await turns.refuse()
        if case == "another failure":
            turns.model.extend((Interruption(),))
            with pytest.raises(Interruption):
                await collected(turns.resume())

        else:
            done = (ModelOutput.of(REQUEST_B), ModelInput.of(refused(REQUEST_B)))
            turns.model.extend((REQUEST_B,), (rejection(),))
            await _rejected(turns.resume())

        await turns.close()
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_UNSEEN_ROUND,
            *closed(turns.second, *done),
            element(turns.third),
        )


def _withheld_logs(caplog: pytest.LogCaptureFixture) -> int:
    return len([record for record in caplog.records if "Withheld" in record.getMessage()])


# The next message is refused, so the answer would be replaced if the acceptance was lost with the
# work. A reply which broke off tells the same as a complete one.
@pytest.mark.parametrize("ending", ["closed", "dropped", "discarded", "discarded and resumed"])
@pytest.mark.parametrize(
    "replies",
    [
        ((text("partial"), Interruption()),),
        ((ModelReasoningChunk.of(text("thinking")), Interruption()),),
        ((REQUEST_B, Interruption()),),
        ((REQUEST_B,), (Interruption(),)),
        # refused later than it began, that is no refusal of the request
        ((text("partial"), rejection()),),
    ],
    ids=["text", "reasoning", "request", "tool round", "refused late"],
)
@pytest.mark.asyncio
async def test_accepted_direct_output_is_never_withheld(
    memories: MemoryFactory,
    replies: Sequence[Script],
    ending: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(INFO)
    turns = _RefusedOutput(memories)
    done: ModelContext = (ModelOutput.of(REQUEST_B),) if len(replies) > 1 else ()
    kept: ModelContext = ()
    async with ctx.scope("test", turns.model.state):
        await turns.answer()
        await turns.fail(turns.respond(turns.second), *replies)
        match ending:
            case "closed":
                results = (ModelInput.of(response(REQUEST_B, "result of b")),) if done else ()
                kept = closed(turns.second, *done, *results)

            case "dropped":  # the next request of the same work is refused
                await turns.fail(turns.resume(), (rejection(),))
                results = (ModelInput.of(refused(REQUEST_B)),) if done else ()
                kept = closed(turns.second, *done, *results) if done else ()

            case _:
                await turns.discard()
                if ending == "discarded and resumed":  # there is no work left
                    assert await collected(turns.resume()) == ""

        await turns.fail(turns.respond(turns.third), (rejection(),))
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_UNSEEN_ROUND,
            *kept,
            element(turns.third),
        )
        turns.model.extend((text("done"),))
        assert await collected(turns.respond(turns.fourth)) == "done"
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_UNSEEN_ROUND,
            *kept,
            element(turns.fourth),
        )
        assert await turns.stored() == (*turns.model.contexts[-1], answer("done"))
        assert _withheld_logs(caplog) == 0


# the answer and its acceptance come from one turn which has not finished
@pytest.mark.asyncio
async def test_direct_output_accepted_in_its_turn_is_not_withheld(memories: MemoryFactory) -> None:
    turns = _RefusedOutput(memories)

    async def send_second() -> None:
        await agent_with(memories()).send(turns.second)

    async with ctx.scope("test", turns.model.state):
        turns.model.extend((text("started"),))
        await collected(turns.respond(turns.start))
        await turns.fail(
            turns.respond(turns.first),
            (REQUEST_A, REQUEST_OUTPUT, REQUEST_OUTPUTS, send_second),
            (text("partial"), Interruption()),
        )
        turns.assert_unseen(turns.model.contexts[-1])
        await turns.discard()
        assert await collected(turns.resume()) == ""
        await turns.fail(turns.respond(turns.third), (rejection(),))
        turns.model.extend((text("done"),))
        assert await collected(turns.respond(turns.fourth)) == "done"
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_UNSEEN_ROUND,
            element(turns.fourth),
        )


# nothing tells whether the provider has seen it, closed requests after it change nothing
@pytest.mark.parametrize("discarded", [False, True])
@pytest.mark.asyncio
async def test_direct_output_is_withheld_after_another_failure(
    memories: MemoryFactory,
    discarded: bool,
) -> None:
    turns = _RefusedOutput(memories)
    async with ctx.scope("test", turns.model.state):
        await turns.answer()
        await turns.fail(turns.respond(turns.second), (Interruption(),))
        await turns.fail(turns.respond(turns.third), (rejection(),))
        if discarded:
            await turns.discard()

        turns.model.extend((text("done"),))
        assert await collected(turns.respond(turns.fourth)) == "done"
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_WITHHELD_ROUND,
            *closed(turns.second),
            element(turns.fourth),
        )
        assert await turns.stored() == (*turns.model.contexts[-1], answer("done"))


# an acceptance is about one answer, the next one made of tool output has none
@pytest.mark.asyncio
async def test_acceptance_ends_with_the_next_answer(memories: MemoryFactory) -> None:
    turns = _RefusedOutput(memories)
    async with ctx.scope("test", turns.model.state):
        await turns.answer()
        await turns.fail(turns.respond(turns.second), (text("partial"), Interruption()))
        turns.model.extend((REQUEST_OUTPUT,))
        assert await collected(turns.respond(turns.third)) == "result of o"
        accepted = (*turns.before, *_UNSEEN_ROUND, *closed(turns.second), element(turns.third))
        await turns.fail(turns.respond(turns.fourth), (rejection(),))
        turns.model.extend((text("done"),))
        assert await collected(turns.respond(turns.second)) == "done"
        assert turns.model.contexts[-1] == (
            *accepted,
            ModelOutput.of(REQUEST_OUTPUT),
            ModelInput.of(refused(REQUEST_OUTPUT)),
            REFUSED_ANSWER,
            element(turns.second),
        )


# an app can discard after each failure, the refused output must not stay with nothing telling it
@pytest.mark.parametrize("answered", ["remembered", "not finished", "within the turn"])
@pytest.mark.asyncio
async def test_refused_direct_output_is_withheld_by_discarding(
    memories: MemoryFactory,
    answered: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(INFO)
    turns = _RefusedOutput(memories, answered=answered)
    withheld = (*turns.before, *_WITHHELD_ROUND)
    async with ctx.scope("test", turns.model.state):
        await turns.refuse()
        await agent_with(memories()).send(turns.fourth)
        assert _withheld_logs(caplog) == 0
        await turns.discard()
        assert _withheld_logs(caplog) == 1
        await turns.discard()  # there is nothing left to do
        await turns.close()
        assert turns.model.contexts[-1] == (
            *withheld,
            element(turns.fourth),
            element(turns.third),
        )
        assert await turns.stored() == (*turns.model.contexts[-1], answer("done"))
        assert _withheld_logs(caplog) == 1


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ((text("one"), text(" two")), [AgentRequestAccepted(), answer("one two")]),
        (
            (ModelReasoningChunk.of(text("thinking")), text("one")),
            [
                AgentRequestAccepted(),
                ModelOutput.of(ModelReasoning.of("thinking"), MultimodalContent.of("one")),
            ],
        ),
        ((), [ModelOutput.of()]),  # the whole output comes first, it tells the same
        ((Interruption(),), []),
        ((rejection(),), [AgentRequestRejected()]),
    ],
    ids=["text", "reasoning", "empty", "failure", "rejection"],
)
@pytest.mark.asyncio
async def test_acceptance_is_recorded_ahead_of_the_reply(
    memories: MemoryFactory,
    reply: Script,
    expected: Sequence[Any],
) -> None:
    turns = _RefusedOutput(memories)
    recorded: MutableSequence[Any] = []

    async def recording(item: Any) -> None:
        recorded.append(item)

    async with ctx.scope("test", turns.model.state):
        await turns.answer()
        turns.model.extend(reply)
        stream = agent_with(hooked(memories(), recording=recording)).respond(turns.second)
        if reply and isinstance(reply[0], Exception):
            with pytest.raises((Interruption, ModelInputInvalid)):
                await collected(stream)

        else:
            await collected(stream)

    assert recorded == expected


# one for the only request behind an answer made of tool output, whatever number of requests
@pytest.mark.asyncio
async def test_acceptance_is_recorded_once_and_only_when_needed(memories: MemoryFactory) -> None:
    turns = _RefusedOutput(memories)
    recorded: MutableSequence[Any] = []

    async def recording(item: Any) -> None:
        recorded.append(type(item))

    agent = agent_with(hooked(memories(), recording=recording), *_tools([]))
    ordinary = [ModelOutput, ModelToolResponse, ModelOutput]
    async with ctx.scope("test", turns.model.state):
        turns.model.extend((text("started"),), (REQUEST_OUTPUT,))
        await collected(agent.respond(turns.start))
        await collected(agent.respond(turns.first))
        assert recorded == [ModelOutput, *ordinary]
        recorded.clear()
        turns.model.extend((REQUEST_B,), (text("done"),), (REQUEST_A,), (text("done"),))
        await collected(agent.respond(turns.second))
        assert recorded == [AgentRequestAccepted, *ordinary]
        recorded.clear()
        await collected(agent.respond(turns.third))
        assert recorded == ordinary


# the reply is worth more than its record, and it is no rejection either
@pytest.mark.parametrize(
    "failure",
    [Interruption("secret-failure"), rejection(), CancelledError()],
    ids=["failure", "rejection", "cancelled from within"],
)
@pytest.mark.asyncio
async def test_acceptance_which_is_not_recorded(
    memories: MemoryFactory,
    failure: BaseException,
    caplog: pytest.LogCaptureFixture,
) -> None:
    turns = _RefusedOutput(memories)
    recorded: MutableSequence[Any] = []

    async def failing(item: Any) -> None:
        if isinstance(item, AgentRequestAccepted):
            raise failure

        recorded.append(item)

    async with ctx.scope("test", turns.model.state):
        await turns.answer()
        turns.model.extend((text("one"), text(" two")))
        stream = agent_with(hooked(memories(), recording=failing)).respond(turns.second)
        assert await collected(stream) == "one two"
        assert recorded == [answer("one two")]
        (record,) = [r for r in caplog.records if "accepted request" in r.getMessage()]
        assert record.levelno == WARNING
        assert not record.exc_info
        assert "secret" not in record.getMessage()
        turns.assert_unseen(await turns.stored(), answer("one two"))


# the turn ends as at any other point, a request which was not refused is not recorded as such
@pytest.mark.asyncio
async def test_cancelled_while_an_acceptance_is_recorded(memories: MemoryFactory) -> None:
    turns = _RefusedOutput(memories)
    recorded: MutableSequence[Any] = []
    recording = Event()

    async def blocking(item: Any) -> None:
        recorded.append(item)
        recording.set()
        await Event().wait()

    async with ctx.scope("test", turns.model.state), timeout(10):
        await turns.answer()
        turns.model.extend((text("partial"),))
        agent = agent_with(hooked(memories(), recording=blocking))
        running = create_task(collected(agent.respond(turns.second)))
        await recording.wait()
        await cancel_and_wait(running)
        assert recorded == [AgentRequestAccepted()]

        turns.model.extend((text("again"),))
        assert await collected(turns.resume()) == "again"
        turns.assert_unseen(await turns.stored(), answer("again"))


# refusing it is no attempt at the rejected one either
@pytest.mark.parametrize("answered", ["remembered", "within the turn"])
@pytest.mark.parametrize("repeated", ["start", "first"])
@pytest.mark.asyncio
async def test_repeating_an_answered_message_withholds_nothing(
    memories: MemoryFactory,
    answered: str,
    repeated: str,
) -> None:
    turns = _RefusedOutput(memories, answered=answered)
    async with ctx.scope("test", turns.model.state):
        await turns.refuse()
        with pytest.raises(AgentMessageHandled):
            await collected(turns.respond(turns.start if repeated == "start" else turns.first))

        kept = await turns.stored()  # some of it can be not remembered yet
        assert kept == (*turns.before, *_UNSEEN_ROUND)[: len(kept)]
        await turns.close()
        assert turns.model.contexts[-1] == (
            *turns.before,
            *_WITHHELD_ROUND,
            element(turns.third),
        )


class _RandomTurns:
    """Asks, repeats, sends and resumes at random over failures at any point."""

    def __init__(self, memories: MemoryFactory, seed: int) -> None:
        self.model = ScriptedModel()
        self.thread = uuid4()
        self.reported: Counter[str] = Counter()
        self.to_answer: MutableSequence[str] = []  # sent, or asked with an answer received
        self._memories = memories
        self._random = Random(seed)
        self._failed: MutableSequence[AgentMessage] = []

        @tool
        async def report(key: str) -> str:
            self.reported[key] += 1
            return key

        self._tool: Tool = report

    async def _failing(self, *_: Any) -> None:
        if self._random.random() < 0.15:
            raise Interruption

    async def _sending(self) -> None:
        if self._random.random() < 0.3:
            sent = message(f"sent {len(self.to_answer)}", self.thread)
            await agent_with(self._memories()).send(sent)
            self.to_answer.append(sent.content.to_str())

    async def step(self, index: int) -> None:
        completion = (self._failing, self._sending)
        self.model.replace(
            (*completion, *(request(f"{index}.{i}", "report", key=f"{index}.{i}") for i in "ab")),
            (*completion, request(f"{index}.c", "report", key=f"{index}.c")),
            *((*completion, text(f"answer {index}")),) * 9,
        )
        asked: AgentMessage | None = self._random.choice(
            (
                *(message(f"asked {index}", self.thread),) * 2,
                self._random.choice(self._failed) if self._failed else None,
                None,
            )
        )
        agent = agent_with(
            hooked(self._memories(), recording=self._failing, recorded=self._failing),
            self._tool,
        )
        if asked is None and self._random.random() < 0.5:
            sent = message(f"started {index}", self.thread)
            await agent_with(self._memories()).send(sent)
            self.to_answer.append(sent.content.to_str())
            async with timeout(10):
                await background(agent, sent)  # its failure is only logged

            return

        try:
            async with timeout(10):
                await collected(agent.respond(asked) if asked else agent.resume(thread=self.thread))

        except Interruption:
            self._failed.extend((asked,) if asked else ())
            return

        except AgentMessageHandled:
            pass  # only its call has failed, the answer is stored

        self.to_answer.extend((asked.content.to_str(),) if asked else ())

    async def end(self) -> ModelContext:
        self.model.replace(*((text("last"),),) * 9)
        await collected(agent_with(self._memories(), self._tool).resume(thread=self.thread))
        return await history(self._memories(), self.thread)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.asyncio
async def test_random_turns_lose_and_repeat_nothing(memories: MemoryFactory, seed: int) -> None:
    turns = _RandomTurns(memories, seed)
    async with ctx.scope("test", turns.model.state):
        for index in range(40):
            await turns.step(index)

        result = await turns.end()

    counts = _answered(result)
    assert set(counts.values()) == {1}
    assert counts.keys() >= set(turns.to_answer)
    assert any("closed" in item.meta for item in result)
    assert set(turns.reported.values()) == {1}
    # what was done is known also after its work was closed
    assert turns.reported.keys() <= {
        called.identifier
        for item in result
        if isinstance(item, ModelOutput)
        for called in item.tool_requests
    }
