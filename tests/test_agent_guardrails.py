import logging
from asyncio import CancelledError, Event, Task, create_task, gather, sleep, timeout
from collections.abc import MutableSequence, Sequence
from typing import Any, Literal
from uuid import uuid4

import pytest
from haiway import LoggerObservability, State, ctx

from draive.agents import (
    Agent,
    AgentGuardrails,
    AgentIdentity,
    AgentMemory,
    AgentMessage,
    AgentThread,
    AgentUnsupported,
)
from draive.guardrails import (
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsOutputModerationException,
    GuardrailsSafetyException,
)
from draive.models import ModelContext, ModelInput, ModelOutput
from draive.models.types import ModelReasoningChunk
from draive.multimodal import MultimodalContent, TextContent
from draive.skills import Skill
from draive.steps import Step, StepState, StepStream
from draive.tools import tool
from tests._agent_guardrails import (
    REDACTED,
    SECRET,
    Checks,
    dumped,
    failing,
    guarded,
    moderation,
    records_holding,
)
from tests._agent_turns import (
    Interruption,
    ScriptedModel,
    agent_with,
    answer,
    collected,
    direct_output,
    element,
    history,
    hooked,
    message,
    request,
    response,
    stored,
    text,
)

REQUEST = request("a", "lookup", key="a")
REQUEST_OUTPUT = request("o", "handover", key="o")


@tool
async def lookup(key: str) -> str:
    return f"{SECRET} result of {key}"


@tool(handling="output")
async def handover(key: str) -> str:
    return f"{SECRET} output of {key}"


@tool(name="handover", handling="output")
async def failing_handover(key: str) -> Any:
    yield TextContent.of("partial")
    raise Interruption


async def _cancelled(task: Task[Any]) -> None:
    task.cancel()
    with pytest.raises(CancelledError):
        await task


def _bound(checks: Checks) -> Sequence[State]:
    return (
        checks.safety(),
        checks.privacy("blocking"),
        checks.quality(),
        moderation(checks, checks),
        AgentGuardrails(input=(checks.safety(),), tools=(checks.safety(),)),
    )


# --- argument ---


@pytest.mark.parametrize("guardrails", [None, AgentGuardrails()])
@pytest.mark.asyncio
async def test_nothing_is_checked_without_guardrails(
    guardrails: AgentGuardrails | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    checks, memory, thread = Checks(), AgentMemory.volatile(), uuid4()
    first, second, sent = (message(f"{SECRET} {n}", thread) for n in ("first", "second", "sent"))
    model = ScriptedModel(
        (REQUEST,),
        (ModelReasoningChunk.of(text("thought")), text(f"{SECRET} answer")),
        (REQUEST_OUTPUT,),
    )
    agent = guarded(memory, guardrails, lookup, handover)
    async with ctx.scope("test", model.state, *_bound(checks)):
        assert await collected(agent.respond(first)) == f"{SECRET} answer"
        await agent.send(sent)
        assert await collected(agent.respond(second)) == f"{SECRET} output of o"
        context = await history(memory, thread)

    assert (context[0], *context[4:]) == (
        element(first),
        element(sent),
        element(second),
        ModelOutput.of(REQUEST_OUTPUT),
        ModelInput.of(response(REQUEST_OUTPUT, f"{SECRET} output of o")),
        direct_output(REQUEST_OUTPUT, f"{SECRET} output of o"),
    )
    assert context[2] == ModelInput.of(response(REQUEST, f"{SECRET} result of a"))
    assert "thought" in dumped((context,))
    assert checks.calls == []
    assert not records_holding("guardrails.", caplog)


@pytest.mark.parametrize("guardrails", [None, AgentGuardrails()])
@pytest.mark.asyncio
async def test_failed_direct_output_still_ends_the_turn_without_guardrails(
    guardrails: AgentGuardrails | None,
) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((REQUEST_OUTPUT,))
    async with ctx.scope("test", model.state):
        agent = guarded(memory, guardrails, failing_handover)
        assert await collected(agent.respond(message("start", thread))) == "partial"
        assert (await history(memory, thread))[-1] == direct_output(REQUEST_OUTPUT, "partial")


@pytest.mark.parametrize("point", ["input", "tools", "output"])
@pytest.mark.parametrize("skilled", [False, True])
@pytest.mark.asyncio
async def test_only_the_listed_point_is_checked(
    point: Literal["input", "tools", "output"],
    skilled: bool,
) -> None:
    checks, memory, thread = Checks(), AgentMemory.volatile(), uuid4()
    guardrails = AgentGuardrails.from_mapping({point: (checks.safety("recording"),)})
    agent = (
        Agent.from_skill(
            Skill.of("skill", description="tested", instructions="do it"),
            tools=(lookup,),
            memory=memory,
            guardrails=guardrails,
        )
        if skilled
        else guarded(memory, guardrails, lookup)
    )
    model = ScriptedModel((REQUEST,), (text("answer"),))
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(message("start", thread))) == "answer"

    assert checks.calls == [
        {"input": "start", "tools": f"{SECRET} result of a", "output": "answer"}[point]
    ]


@pytest.mark.asyncio
async def test_pipeline_agents_run_no_guardrails() -> None:
    checks = Checks()

    async def echo(state: StepState) -> StepStream:
        yield text(SECRET)

    async with ctx.scope("test", *_bound(checks)):
        agent = Agent.steps(Step(echo), agent="steps")
        assert await collected(agent.respond(message(SECRET, uuid4()))) == SECRET

    assert checks.calls == []


# --- running a point ---


@pytest.mark.asyncio
async def test_each_guardrail_gets_what_the_previous_one_returned() -> None:
    redacting, incoming, outgoing = Checks(), Checks(), Checks()
    guardrails = (redacting.privacy(), moderation(incoming, outgoing), incoming.quality())
    model, thread = ScriptedModel((REQUEST,), (text(f"{SECRET} answer"),)), uuid4()
    async with ctx.scope("test", model.state):
        agent = guarded(
            AgentMemory.volatile(),
            AgentGuardrails(input=guardrails, tools=guardrails, output=guardrails),
            lookup,
        )
        await collected(agent.respond(message(f"{SECRET} start", thread)))

    assert redacting.calls == [f"{SECRET} start", f"{SECRET} result of a", f"{SECRET} answer"]
    # moderation of a tool result is that of an input
    assert outgoing.calls == [f"{REDACTED} answer"]
    assert incoming.calls == [
        *(f"{REDACTED} start",) * 2,
        *(f"{REDACTED} result of a",) * 2,
        f"{REDACTED} answer",
    ]


@pytest.mark.asyncio
async def test_guardrails_after_a_blocking_one_do_not_run() -> None:
    blocking, following = Checks(), Checks()
    agent = guarded(
        AgentMemory.volatile(),
        AgentGuardrails(input=(blocking.safety(), moderation(following, following))),
    )
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsSafetyException):
            await collected(agent.respond(message(SECRET, uuid4())))

    assert (blocking.calls, following.calls) == ([SECRET], [])


@pytest.mark.asyncio
async def test_recording_guardrails_change_nothing() -> None:
    checks, memory, thread = Checks(), AgentMemory.volatile(), uuid4()
    guardrails = (
        checks.safety("recording"),
        checks.privacy("recording"),
        checks.quality("recording"),
        moderation(checks, checks, "recording"),
    )
    start = message(f"{SECRET} start", thread)
    model = ScriptedModel((REQUEST,), (text(f"{SECRET} answer"),))
    async with ctx.scope("test", model.state):
        agent = guarded(
            memory,
            AgentGuardrails(input=guardrails, tools=guardrails, output=guardrails),
            lookup,
        )
        assert await collected(agent.respond(start)) == f"{SECRET} answer"
        assert await history(memory, thread) == (
            element(start),
            ModelOutput.of(REQUEST),
            ModelInput.of(response(REQUEST, f"{SECRET} result of a")),
            answer(f"{SECRET} answer"),
        )

    assert len(checks.calls) == 12


@pytest.mark.asyncio
async def test_content_without_parts_is_not_checked() -> None:
    checks, thread = failing(Interruption()), uuid4()

    @tool(name="lookup")
    async def silent(key: str) -> Any:
        return
        yield

    guardrails = (checks.safety(), moderation(checks, checks), checks.quality())
    model = ScriptedModel((REQUEST,), (ModelReasoningChunk.of(text("thought")),))
    async with ctx.scope("test", model.state):
        agent = guarded(
            AgentMemory.volatile(),
            AgentGuardrails(input=guardrails, tools=guardrails, output=guardrails),
            silent,
        )
        empty = AgentMessage.of(MultimodalContent.empty, thread=thread)
        assert await collected(agent.respond(empty)) == ""

    assert checks.calls == []


# --- messages ---


@pytest.mark.asyncio
async def test_checking_a_message_does_not_hold_the_turn() -> None:
    checking, unblocked = Event(), Event()

    async def hold(content: str) -> None:
        if content == "slow":
            checking.set()
            await unblocked.wait()

    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((text("to quick"),), (text("to slow"),))
    agent = guarded(memory, AgentGuardrails(input=(Checks(hold).safety(),)))
    slow, quick = message("slow", thread), message("quick", thread)
    async with ctx.scope("test", model.state), timeout(5):
        task = create_task(collected(agent.respond(slow)))
        await checking.wait()
        assert await collected(agent.respond(quick)) == "to quick"
        unblocked.set()
        assert await task == "to slow"
        assert await history(memory, thread) == (
            element(quick),
            answer("to quick"),
            element(slow),
            answer("to slow"),
        )


@pytest.mark.asyncio
async def test_sent_message_is_checked_once() -> None:
    checks, memory, thread = Checks(), AgentMemory.volatile(), uuid4()

    async def send() -> None:
        await agent.send(message("sent", thread))

    model = ScriptedModel((send, text("first")), (text(", second"),))
    agent = guarded(memory, AgentGuardrails(input=(checks.safety(),)))
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(message("start", thread))) == "first, second"

    assert checks.calls == ["start", "sent"]


# the content must not reach a backend for a message that can't be stored
@pytest.mark.asyncio
async def test_message_of_an_unsupported_send_is_not_checked() -> None:
    checks = Checks()
    agent = guarded(AgentMemory.disabled, AgentGuardrails(input=(checks.safety(),)))
    async with ctx.scope("test"):
        with pytest.raises(AgentUnsupported):
            await agent.send(message("sent", uuid4()))

    assert checks.calls == []


@pytest.mark.asyncio
async def test_repeated_message_is_checked_again() -> None:
    memory, thread, blocked = AgentMemory.volatile(), uuid4(), False

    async def block(content: str) -> None:
        if blocked:
            raise Interruption

    checks = Checks(block)
    agent = guarded(memory, AgentGuardrails(input=(checks.safety(),)))
    start = message("start", thread)
    changed = AgentMessage(
        identifier=start.identifier,
        thread=thread,
        content=MultimodalContent.of("changed"),
    )
    model = ScriptedModel((Interruption(),))
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent.respond(start))

        blocked = True
        with pytest.raises(GuardrailsFailure):
            await collected(agent.respond(start))

        assert await stored(memory, thread) == (element(start),)
        blocked = False
        model.extend((text("done"),))
        assert await collected(agent.respond(changed)) == "done"
        assert await history(memory, thread) == (element(start), answer("done"))

    assert checks.calls == ["start", "start", "changed"]


@pytest.mark.asyncio
async def test_redacted_message_replaces_the_original() -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    first, second, sent = (message(f"{SECRET} {n}", thread) for n in ("first", "second", "sent"))
    model = ScriptedModel((text("to first"),), (text("to others"),))
    agent = guarded(memory, AgentGuardrails(input=(Checks().privacy(),)))
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(first)) == "to first"
        await agent.send(sent)
        queued = await stored(memory, thread)
        assert await collected(agent.respond(second)) == "to others"
        context = await history(memory, thread)

    assert context == (
        ModelInput.of(
            MultimodalContent.of(f"{REDACTED} first"),
            meta=element(first).meta,
        ),
        answer("to first"),
        ModelInput.of(MultimodalContent.of(f"{REDACTED} sent"), meta=element(sent).meta),
        ModelInput.of(MultimodalContent.of(f"{REDACTED} second"), meta=element(second).meta),
        answer("to others"),
    )
    assert SECRET not in dumped((queued, context, *model.contexts))


@pytest.mark.parametrize("operation", ["respond", "send"])
@pytest.mark.parametrize("state", ["idle", "running", "interrupted"])
@pytest.mark.parametrize(
    ("checks", "mode", "expected"),
    [
        (Checks(), "blocking", GuardrailsSafetyException),
        (failing(Interruption()), "blocking", GuardrailsFailure),
        (failing(Interruption()), "recording", GuardrailsFailure),
        (failing(CancelledError()), "recording", GuardrailsFailure),
    ],
)
@pytest.mark.asyncio
async def test_message_not_passing_is_not_stored(
    operation: str,
    state: str,
    checks: Checks,
    mode: Any,
    expected: type[Exception],
) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    unchecked = agent_with(memory)
    checked = guarded(memory, AgentGuardrails(input=(checks.safety(mode),)))
    first, start, blocked = (message(name, thread) for name in ("first", "start", SECRET))
    model = ScriptedModel((text("to first"),))

    async def attempt() -> None:
        with pytest.raises(expected) as raised:
            if operation == "respond":
                await collected(checked.respond(blocked))
            else:
                await checked.send(blocked)

        assert type(raised.value) is expected

    async with ctx.scope("test", model.state), timeout(5):
        assert await collected(unchecked.respond(first)) == "to first"
        context: ModelContext = (element(first), answer("to first"))
        if state == "idle":
            await attempt()

        elif state == "running":
            # the message fails while the turn of another one is still running
            model.extend((attempt, text("to start")))
            assert await collected(unchecked.respond(start)) == "to start"
            context = (*context, element(start), answer("to start"))

        else:
            model.extend((Interruption(),))
            with pytest.raises(Interruption):
                await collected(unchecked.respond(start))

            context = (*context, element(start))
            await attempt()

        assert await stored(memory, thread) == context

    assert SECRET not in dumped(model.contexts)
    assert len(model.contexts) == (1 if state == "idle" else 2)


@pytest.mark.asyncio
async def test_message_blocked_by_an_agent_used_as_a_tool() -> None:
    model, thread = ScriptedModel(), uuid4()
    inner = Agent.generative(
        AgentIdentity.of(name="inner"),
        instructions="",
        guardrails=AgentGuardrails(input=(Checks().safety(),)),
    )
    model.extend((request("i", "agent_inner_request", task=SECRET),), (text("done"),))
    async with ctx.scope("test", model.state):
        outer = agent_with(AgentMemory.volatile(), inner.as_tool())
        assert await collected(outer.respond(message("start", thread))) == "done"

    responses = model.contexts[-1][-1]
    assert isinstance(responses, ModelInput)
    (failed,) = responses.tool_responses
    assert failed.status == "error"
    assert "GuardrailsSafetyException" in failed.content.to_str()
    assert SECRET not in failed.content.to_str()


@pytest.mark.asyncio
async def test_cancelled_check_of_a_message_is_a_cancellation() -> None:
    checking = Event()

    async def hold(content: str) -> None:
        checking.set()
        await Event().wait()

    memory, thread = AgentMemory.volatile(), uuid4()
    agent = guarded(memory, AgentGuardrails(input=(Checks(hold).safety(),)))
    async with ctx.scope("test"), timeout(5):
        for operation in (
            collected(agent.respond(message("start", thread))),
            agent.send(message("sent", thread)),
        ):
            checking.clear()
            task = create_task(operation)
            await checking.wait()
            await _cancelled(task)

        assert await stored(memory, thread) == ()


# --- answers ---


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_answer_is_checked_after_it_was_streamed(streaming: bool) -> None:
    checking, unblocked = Event(), Event()

    async def hold(content: str) -> None:
        checking.set()
        await unblocked.wait()

    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    recorded: MutableSequence[Any] = []

    async def record(item: Any) -> None:
        recorded.append(item)

    checks = Checks(hold)
    agent = guarded(
        hooked(memory, recording=record),
        AgentGuardrails(output=(checks.safety(),), output_streaming=streaming),
    )
    model = ScriptedModel((text("first "), text("second")))
    async with ctx.scope("test", model.state), timeout(5):
        streamed: MutableSequence[str] = []

        async def consume() -> None:
            async for chunk in agent.respond(start):
                assert recorded == []  # an interruption must not lose what was stored
                streamed.append(chunk.to_str())

        task = create_task(consume())
        await checking.wait()
        for _ in range(10):
            await sleep(0)

        assert streamed == (["first ", "second"] if streaming else [])
        assert not task.done()
        assert recorded == []
        unblocked.set()
        await task
        assert streamed == ["first ", "second"]
        assert recorded == [answer("first second")]

    assert checks.calls == ["first second"]


@pytest.mark.asyncio
async def test_each_answer_of_a_turn_is_checked() -> None:
    checks, memory, thread = Checks(), AgentMemory.volatile(), uuid4()
    start, sent = message("start", thread), message("sent", thread)

    async def send() -> None:
        await agent.send(sent)

    model = ScriptedModel((send, text("first ")), (text(SECRET),))
    agent = guarded(memory, AgentGuardrails(output=(moderation(Checks(), checks),)))
    async with ctx.scope("test", model.state):
        with pytest.raises(GuardrailsOutputModerationException):
            await collected(agent.respond(start))

        assert await stored(memory, thread) == (element(start), answer("first "), element(sent))

    assert checks.calls == ["first ", SECRET]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_redacted_answer_is_stored_without_reasoning(streaming: bool) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    recorded: MutableSequence[Any] = []

    async def record(item: Any) -> None:
        recorded.append(item)

    agent = guarded(
        hooked(memory, recording=record),
        AgentGuardrails(output=(Checks().privacy(),), output_streaming=streaming),
    )
    model = ScriptedModel(
        (ModelReasoningChunk.of(text(f"about {SECRET}")), text(f"it is {SECRET}")),
    )
    async with ctx.scope("test", model.state):
        emitted = f"it is {SECRET if streaming else REDACTED}"
        assert await collected(agent.respond(start)) == emitted
        assert await history(memory, thread) == (element(start), answer(f"it is {REDACTED}"))

    assert recorded == [answer(f"it is {REDACTED}")]


@pytest.mark.parametrize("mode", ["blocking", "recording", "redacting"])
@pytest.mark.asyncio
async def test_unchanged_answer_is_stored_as_it_came(mode: Any) -> None:
    thread = uuid4()
    content = SECRET if mode == "recording" else "clean"
    script = (
        ModelReasoningChunk.of(text("thought")),
        text(f"{content} first"),
        ModelReasoningChunk.of(text("more")),
        text("second"),
    )
    histories: MutableSequence[ModelContext] = []
    model = ScriptedModel(script, script)
    async with ctx.scope("test", model.state):
        for guardrails in (None, AgentGuardrails(output=(Checks().privacy(mode),))):
            memory = AgentMemory.volatile()
            await collected(guarded(memory, guardrails).respond(message("start", thread)))
            histories.append(await history(memory, thread))

    assert histories[0][1:] == histories[1][1:]
    assert "thought" in dumped(histories[1:])


# known only when the completion ends, text beside tool requests is not an answer
@pytest.mark.asyncio
async def test_text_beside_tool_requests_is_held_and_emitted_unchecked() -> None:
    checks, emitted = Checks(), []

    @tool(name="lookup")
    async def looking(key: str) -> str:
        assert emitted == [f"about {SECRET}"]  # its output was stored after it was passed on
        return "result"

    async def nothing_emitted() -> None:
        assert emitted == []

    model = ScriptedModel((text(f"about {SECRET}"), nothing_emitted, REQUEST), (text("done"),))
    agent = guarded(AgentMemory.volatile(), AgentGuardrails(output=(checks.privacy(),)), looking)
    async with ctx.scope("test", model.state):
        async for chunk in agent.respond(message("start", uuid4())):
            emitted.append(chunk.to_str())

    assert emitted == [f"about {SECRET}", "done"]
    assert checks.calls == ["done"]


@pytest.mark.asyncio
async def test_output_requesting_tools_is_not_checked() -> None:
    checks, arguments, thread = Checks(), [], uuid4()

    @tool(name="lookup")
    async def tracked(key: str) -> str:
        arguments.append(key)
        return "result"

    model = ScriptedModel(
        (
            ModelReasoningChunk.of(text(f"thinking of {SECRET}")),
            text(f"looking up {SECRET}"),
            request("a", "lookup", key=SECRET),
        ),
        (text("done"),),
    )
    memory = AgentMemory.volatile()
    agent = guarded(memory, AgentGuardrails(output=(checks.safety(),)), tracked)
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(message("start", thread))) == (
            f"looking up {SECRET}done"
        )

    assert checks.calls == ["done"]
    assert arguments == [SECRET]


@pytest.mark.parametrize(
    ("checks", "mode", "expected"),
    [
        (Checks(), "blocking", GuardrailsSafetyException),
        (failing(Interruption()), "blocking", GuardrailsFailure),
        (failing(Interruption()), "recording", GuardrailsFailure),
        (failing(CancelledError()), "recording", GuardrailsFailure),
    ],
)
@pytest.mark.parametrize("continued_by", ["respond", "resume", "discard"])
@pytest.mark.asyncio
async def test_answer_not_passing_leaves_the_work_unfinished(
    checks: Checks,
    mode: Any,
    expected: type[Exception],
    continued_by: str,
) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start, following = message("start", thread), message("following", thread)
    agent = guarded(memory, AgentGuardrails(output=(checks.safety(mode),)), lookup)
    fixed = guarded(memory, AgentGuardrails(output=(Checks().safety(),)), lookup)
    second = request("b", "lookup", key="b")
    model = ScriptedModel((REQUEST,), (second,), (text(SECRET),))
    unfinished: ModelContext = (
        element(start),
        ModelOutput.of(REQUEST),
        ModelInput.of(response(REQUEST, f"{SECRET} result of a")),
        ModelOutput.of(second),
        ModelInput.of(response(second, f"{SECRET} result of b")),
    )
    async with ctx.scope("test", model.state):
        with pytest.raises(expected) as raised:
            await collected(agent.respond(start))

        assert type(raised.value) is expected
        assert await history(memory, thread) == ()
        assert await stored(memory, thread) == unfinished

        # blocked again as long as the answer does not pass
        for operation in (lambda: agent.respond(start), lambda: agent.resume(thread=thread)):
            model.extend((text(SECRET),))
            with pytest.raises(expected):
                await collected(operation())

            assert await stored(memory, thread) == unfinished

        model.extend((text("passing"),))
        if continued_by == "discard":
            await agent.discard(thread=thread)
            assert await collected(fixed.respond(following)) == "passing"
            assert await history(memory, thread) == (element(following), answer("passing"))

        else:
            continued = (
                fixed.respond(start) if continued_by == "respond" else fixed.resume(thread=thread)
            )
            assert await collected(continued) == "passing"
            assert await history(memory, thread) == (*unfinished, answer("passing"))

    assert len(model.contexts) == 6


@pytest.mark.asyncio
async def test_cancelled_check_of_an_answer_is_a_cancellation() -> None:
    checking = Event()

    async def hold(content: str) -> None:
        checking.set()
        await Event().wait()

    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel((text("answer"),))
    async with ctx.scope("test", model.state), timeout(5):
        agent = guarded(memory, AgentGuardrails(output=(Checks(hold).safety(),)))
        task = create_task(collected(agent.respond(start)))
        await checking.wait()
        await _cancelled(task)
        assert await stored(memory, thread) == (element(start),)


# --- memories without turns ---


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.asyncio
async def test_memory_without_turns(custom: bool) -> None:
    remembered: MutableSequence[ModelContext] = []

    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        return context

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        remembered.append(context)

    memory = (
        AgentMemory(recalling=recalling, remembering=remembering)
        if custom
        else AgentMemory.disabled
    )
    redacting = (Checks().privacy(),)
    model = ScriptedModel(
        (REQUEST,), (text(f"{SECRET} answer"),), (REQUEST_OUTPUT,), (text(SECRET),)
    )
    async with ctx.scope("test", model.state):
        agent = guarded(
            memory,
            AgentGuardrails(input=redacting, tools=redacting, output=redacting),
            lookup,
            handover,
        )
        assert await collected(agent.respond(message(SECRET, uuid4()))) == f"{REDACTED} answer"
        assert await collected(agent.respond(message(SECRET, uuid4()))) == f"{REDACTED} output of o"
        assert len(model.contexts) == 3
        assert len(remembered) == (2 if custom else 0)
        if custom:
            assert remembered[0][-1] == answer(f"{REDACTED} answer")
            assert remembered[1][-1] == direct_output(REQUEST_OUTPUT, f"{REDACTED} output of o")

        blocking = guarded(memory, AgentGuardrails(output=(Checks().safety(),)))
        with pytest.raises(GuardrailsSafetyException):
            async for chunk in blocking.respond(message("start", uuid4())):
                pytest.fail(f"emitted {chunk}")

    assert len(remembered) == (2 if custom else 0)
    assert SECRET not in dumped((*model.contexts, *remembered))


# --- logs and telemetry ---


@pytest.mark.parametrize("operation", ["message", "sent", "answer"])
@pytest.mark.asyncio
async def test_blocked_content_is_not_logged(
    operation: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    guardrails = (Checks().privacy("recording"), Checks().safety())
    agent = guarded(
        AgentMemory.volatile(),
        AgentGuardrails(input=guardrails, output=guardrails),
    )
    model = ScriptedModel((text(SECRET),))
    async with ctx.scope("test", model.state):
        with pytest.raises(GuardrailsException):
            match operation:
                case "message":
                    await collected(agent.respond(message(SECRET, uuid4())))
                case "sent":
                    await agent.send(message(SECRET, uuid4()))
                case _:
                    await collected(agent.respond(message("start", uuid4())))

    assert records_holding("guardrails.verdicts", caplog)
    assert records_holding("Scope error: Safety guardrails triggered: rule", caplog)
    assert not records_holding(SECRET, caplog)


# The text of a backend error can quote the content, only the caller gets it, in the cause.
@pytest.mark.parametrize("operation", ["message", "sent", "answer"])
@pytest.mark.asyncio
async def test_backend_error_text_is_not_logged(
    operation: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    error = ValueError(SECRET)
    guardrails = (failing(error).safety("recording"),)
    agent = guarded(
        AgentMemory.volatile(),
        AgentGuardrails(input=guardrails)
        if operation != "answer"
        else AgentGuardrails(output=guardrails),
    )
    model = ScriptedModel((text("answer"),))
    with pytest.raises(GuardrailsFailure) as raised:
        async with ctx.scope(
            "test",
            model.state,
            observability=LoggerObservability(debug_context=True),
        ):
            if operation == "sent":
                await agent.send(message("start", uuid4()))
            else:
                await collected(agent.respond(message("start", uuid4())))

    assert raised.value.cause is error
    assert records_holding("Scope error: Safety guardrails failed: ValueError", caplog)
    assert records_holding("Observability summary", caplog)
    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
async def test_check_cancelled_from_within_does_not_log_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    checks = failing(CancelledError(SECRET))
    agent = guarded(AgentMemory.volatile(), AgentGuardrails(input=(checks.safety(),)))
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure):
            await collected(agent.respond(message("start", uuid4())))

    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
async def test_parallel_threads_share_guardrails() -> None:
    checks, model = Checks(), ScriptedModel(*((text("done"),) for _ in range(5)))
    agent = guarded(AgentMemory.volatile(), AgentGuardrails(input=(checks.safety(),)))
    async with ctx.scope("test", model.state):
        outputs = await gather(
            *(collected(agent.respond(message(str(n), uuid4()))) for n in range(5))
        )

    assert outputs == ["done"] * 5
    assert sorted(checks.calls) == ["0", "1", "2", "3", "4"]
