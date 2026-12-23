"""Turns interrupted at each point and continued, one test per point.

The tests take the memory from the ``memories`` fixture and observe threads only through the
``AgentMemory`` methods. They run on the volatile memory and on turns added to one which only
recalls and remembers. A module testing another memory imports them, together with the
``no_corrections`` fixture, and defines its own ``memories``.
"""

from asyncio import Event, Task, create_task, sleep, timeout
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterator,
    MutableSequence,
    Sequence,
)
from random import Random
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import ctx

from draive.agents import (
    Agent,
    AgentException,
    AgentGuardrails,
    AgentMemory,
    AgentMessage,
    AgentMessageHandled,
    AgentThreadBusy,
)
from draive.agents._turns import BackgroundStart
from draive.models import ModelContext, ModelInput, ModelInputInvalid, ModelOutput
from draive.models._context import interruption_response
from draive.multimodal import TextContent
from draive.tools import Tool, tool
from tests._agent_guardrails import Checks, guarded
from tests._agent_turns import (
    Appending,
    Interruption,
    MemoryFactory,
    Script,
    ScriptedModel,
    agent_with,
    answer,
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
    raising_on,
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
                    ModelInput.of(response(REQUEST_A, "result of a")),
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


# only a turn started by a message which was not in the request gives the rejected ones up
@pytest.mark.parametrize("started", ["by a new message", "by a rejected message", "explicitly"])
@pytest.mark.asyncio
async def test_background_start_after_a_rejection(memories: MemoryFactory, started: str) -> None:
    thread = uuid4()
    one, two, new = (message(name, thread) for name in ("one", "two", "new"))
    model = ScriptedModel((rejection(),), (text("done"),))
    async with ctx.scope("test", model.state):
        await agent_with(memories()).send(one)
        await agent_with(memories()).send(two)
        await _rejected(agent_with(memories()).resume(thread=thread))
        await agent_with(memories()).send(new)
        resumed: AsyncGenerator[Any] = agent_with(memories()).resume(thread=thread)
        if started == "explicitly":
            assert await collected(resumed) == "done"

        else:
            starting = new if started == "by a new message" else two
            with ctx.updating(BackgroundStart(message=starting.identifier)):
                assert await collected(resumed) == "done"

        answered = (new,) if started == "by a new message" else (one, two, new)
        assert model.contexts[-1] == tuple(element(item) for item in answered)
        assert await history(memories(), thread) == (*model.contexts[-1], answer("done"))


# work which was not rejected, or not before anything was done, goes on
@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.asyncio
async def test_background_start_continues_other_work(
    memories: MemoryFactory,
    rejected: bool,
) -> None:
    thread = uuid4()
    first, new = message("first", thread), message("new", thread)
    model = ScriptedModel((REQUEST_A,), (rejection() if rejected else Interruption(),))
    model.extend((text("done"),))
    async with ctx.scope("test", model.state):
        with pytest.raises((ModelInputInvalid, Interruption)):
            await collected(agent_with(memories(), *_tools([])).respond(first))

        await agent_with(memories()).send(new)
        with ctx.updating(BackgroundStart(message=new.identifier)):
            await collected(agent_with(memories(), *_tools([])).resume(thread=thread))

        assert model.contexts[-1] == (
            element(first),
            ModelOutput.of(REQUEST_A),
            ModelInput.of(response(REQUEST_A, "result of a")),
            element(new),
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
