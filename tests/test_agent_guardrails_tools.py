import logging
from asyncio import CancelledError, Event, create_task, sleep, timeout
from collections.abc import MutableSequence, Sequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import ctx

from draive.agents import (
    Agent,
    AgentGuardrails,
    AgentIdentity,
    AgentMemory,
    AgentMessage,
    AgentMessageHandled,
)
from draive.agents._loop import generative_turn
from draive.guardrails import GuardrailsSafety
from draive.models import (
    ModelContext,
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.models._context import interruption_response
from draive.multimodal import MultimodalContent, TextContent
from draive.tools import Toolbox, ToolError, tool
from draive.utils import ProcessingEvent
from tests._agent_guardrails import (
    BLOCKED_RESULT,
    REDACTED,
    SECRET,
    UNCHECKED_RESULT,
    Checks,
    dumped,
    failing,
    guarded,
    moderation,
    records_holding,
)
from tests._agent_turns import (
    IDENTITY,
    Interruption,
    ScriptedModel,
    answer,
    collected,
    direct_output,
    element,
    history,
    hooked,
    is_final,
    is_requesting,
    message,
    probe,
    raising_on,
    request,
    response,
    stored,
    text,
)


@tool
async def lookup(key: str) -> str:
    return f"result of {key}"


@tool(handling="output")
async def handover(key: str) -> str:
    return f"output of {key}"


REQUEST_A = request("a", "lookup", key=SECRET)
REQUEST_B = request("b", "lookup", key="b")
OUTPUT_A = request("oa", "handover", key=SECRET)
OUTPUT_B = request("ob", "handover", key="b")


def withheld(of: ModelToolRequest, content: str) -> ModelToolResponse:
    return ModelToolResponse.of(of.identifier, tool=of.tool, status="error", content=content)


# --- results ---


@pytest.mark.asyncio
async def test_redacted_result_replaces_the_original() -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    recorded: MutableSequence[Any] = []

    async def record(item: Any) -> None:
        recorded.append(item)

    model = ScriptedModel((REQUEST_A,), (text("done"),))
    agent = guarded(
        hooked(memory, recording=record), AgentGuardrails(tools=(Checks().privacy(),)), lookup
    )
    expected = response(REQUEST_A, f"result of {REDACTED}")
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(start)) == "done"
        assert await history(memory, thread) == (
            element(start),
            ModelOutput.of(REQUEST_A),
            ModelInput.of(expected),
            answer("done"),
        )

    assert recorded == [ModelOutput.of(REQUEST_A), expected, answer("done")]
    assert model.contexts[-1][-1] == ModelInput.of(expected)


@pytest.mark.parametrize("requested", [REQUEST_A, OUTPUT_A])
@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.asyncio
async def test_turn_stream_holds_checked_responses_only(
    requested: ModelToolRequest,
    blocking: bool,
) -> None:
    # everything the loop yields and stores, tool responses included
    checks = Checks()
    model, start = ScriptedModel((requested,), (text("done"),)), message("start", uuid4())
    responses: MutableSequence[ModelToolResponse] = []
    recorded: MutableSequence[Any] = []

    async def instructions() -> str:
        return ""

    async def record(item: Any) -> None:
        recorded.append(item)

    async with ctx.scope("test", model.state, probe(start.thread)):
        async for item in generative_turn(
            element(start),
            identity=IDENTITY,
            memory=hooked(AgentMemory.volatile(), recording=record),
            instructions=instructions,
            toolbox=Toolbox.of(lookup, handover),
            output="auto",
            max_iterations=None,
            guardrails=AgentGuardrails(
                tools=(checks.safety() if blocking else checks.privacy(),),
            ),
        ):
            if isinstance(item, ModelToolResponse):
                responses.append(item)

    (delivered,) = responses
    kind = "result" if requested is REQUEST_A else "output"
    assert delivered.content.to_str() == (BLOCKED_RESULT if blocking else f"{kind} of {REDACTED}")
    # the arguments of the request hold it and are not checked
    held = [item for item in recorded if not is_requesting(item)]
    assert held
    assert SECRET not in dumped((held,))


@pytest.mark.asyncio
async def test_results_of_parallel_tools_are_checked_concurrently() -> None:
    held, unblocked, second_recorded = Event(), Event(), Event()
    recording, overlapping = 0, False

    async def hold(content: str) -> None:
        if SECRET in content:
            held.set()
            await unblocked.wait()

        else:
            await held.wait()

    async def record(item: Any) -> None:
        nonlocal recording, overlapping
        recording += 1
        overlapping = overlapping or recording > 1
        for _ in range(5):
            await sleep(0)

        recording -= 1

    async def recorded(item: Any) -> None:
        if isinstance(item, ModelToolResponse) and item.identifier == "b":
            second_recorded.set()

    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((REQUEST_A, REQUEST_B), (text("done"),))
    agent = guarded(
        hooked(memory, recording=record, recorded=recorded),
        AgentGuardrails(tools=(Checks(hold).privacy(),)),
        lookup,
    )
    async with ctx.scope("test", model.state), timeout(5):
        task = create_task(collected(agent.respond(message("start", thread))))
        await second_recorded.wait()  # while the first one is still being checked
        assert not unblocked.is_set()
        unblocked.set()
        assert await task == "done"

    assert model.contexts[-1][-1] == ModelInput.of(
        response(REQUEST_A, f"result of {REDACTED}"),
        response(REQUEST_B, "result of b"),
    )
    assert not overlapping


@pytest.mark.asyncio
async def test_records_of_results_checked_together_run_one_at_a_time() -> None:
    checked, both, recording, overlapping = 0, Event(), 0, False

    async def together(content: str) -> None:
        nonlocal checked
        checked += 1
        if checked == 2:
            both.set()

        await both.wait()

    async def record(item: Any) -> None:
        nonlocal recording, overlapping
        recording += 1
        overlapping = overlapping or recording > 1
        for _ in range(5):
            await sleep(0)

        recording -= 1

    model = ScriptedModel((REQUEST_A, REQUEST_B), (text("done"),))
    agent = guarded(
        hooked(AgentMemory.volatile(), recording=record),
        AgentGuardrails(tools=(Checks(together).privacy(),)),
        lookup,
    )
    async with ctx.scope("test", model.state), timeout(5):
        assert await collected(agent.respond(message("start", uuid4()))) == "done"

    assert not overlapping


@pytest.mark.asyncio
async def test_results_of_failed_tools_are_checked() -> None:
    @tool(name="lookup")
    async def emitting(key: str) -> Any:
        yield TextContent.of(f"partial {key}")
        raise ToolError("failed")

    checks = Checks()
    model = ScriptedModel((REQUEST_A,), (text("done"),))
    agent = guarded(AgentMemory.volatile(), AgentGuardrails(tools=(checks.privacy(),)), emitting)
    async with ctx.scope("test", model.state):
        await collected(agent.respond(message("start", uuid4())))

    assert checks.calls == [f"partial {SECRET}<error>failed</error>"]
    assert model.contexts[-1][-1] == ModelInput.of(
        withheld(REQUEST_A, f"partial {REDACTED}<error>failed</error>")
    )


@pytest.mark.parametrize("requests", [(REQUEST_A,), (REQUEST_B, REQUEST_A)])
@pytest.mark.asyncio
async def test_cancelled_check_of_a_result_records_nothing(
    requests: Sequence[ModelToolRequest],
) -> None:
    checking = Event()

    async def hold(content: str) -> None:
        checking.set()
        await Event().wait()

    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel(requests)
    agent = guarded(memory, AgentGuardrails(tools=(Checks(hold).safety(),)), lookup)
    async with ctx.scope("test", model.state), timeout(5):
        task = create_task(collected(agent.respond(start)))
        await checking.wait()
        task.cancel()
        with pytest.raises(CancelledError):
            await task

        assert await stored(memory, thread) == (element(start), ModelOutput.of(*requests))

        # continued as interrupted calls, their fixed text is not checked
        checks = failing(Interruption())
        model.extend((text("done"),))
        resumed = guarded(memory, AgentGuardrails(tools=(checks.safety(),)), lookup)
        assert await collected(resumed.resume(thread=thread)) == "done"

    assert checks.calls == []
    assert model.contexts[-1][-1] == ModelInput.of(*map(interruption_response, requests))


@pytest.mark.asyncio
async def test_results_of_calls_run_again_are_checked() -> None:
    @tool(name="lookup", interruption="rerun")
    async def repeatable(key: str) -> str:
        return f"result of {key}"

    memory, thread = AgentMemory.volatile(), uuid4()
    guardrails = AgentGuardrails(tools=(Checks().safety(),))
    model = ScriptedModel((REQUEST_A,), (text("done"),))
    async with ctx.scope("test", model.state):
        interrupted = guarded(
            hooked(memory, recorded=raising_on(is_requesting)), guardrails, repeatable
        )
        with pytest.raises(Interruption):
            await collected(interrupted.respond(message("start", thread)))

        assert await collected(guarded(memory, guardrails, repeatable).resume(thread=thread)) == (
            "done"
        )

    assert model.contexts[-1][-1] == ModelInput.of(withheld(REQUEST_A, BLOCKED_RESULT))


@pytest.mark.parametrize(
    ("checks", "mode", "expected"),
    [
        (Checks(), "blocking", BLOCKED_RESULT),
        *(
            (failing(error), mode, UNCHECKED_RESULT)
            for error in (ValueError(SECRET), CancelledError(SECRET))
            for mode in ("blocking", "recording")
        ),
    ],
)
@pytest.mark.parametrize("requests", [(REQUEST_A,), (REQUEST_A, REQUEST_B)])
@pytest.mark.asyncio
async def test_result_not_passing_is_withheld(
    checks: Checks,
    mode: Any,
    expected: str,
    requests: Sequence[ModelToolRequest],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    ended: MutableSequence[str] = []

    @tool(name="lookup")
    async def tracked(key: str) -> str:
        if key == "b":  # still running when the other result is withheld
            for _ in range(50):
                await sleep(0)

        ended.append(key)
        return f"result of {key}"

    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel(requests, (text("done"),))
    agent = guarded(memory, AgentGuardrails(tools=(checks.safety(mode),)), tracked)
    async with ctx.scope("test", model.state):
        assert await collected(agent.respond(start)) == "done"
        context = await history(memory, thread)

    assert len(ended) == len(requests)
    responses = context[2]
    assert isinstance(responses, ModelInput)
    assert responses.tool_responses[0] == withheld(REQUEST_A, expected)
    assert model.contexts[-1] == context[:-1]
    assert SECRET not in dumped(((responses,),))
    records = [item for item in caplog.records if "Withheld" in item.getMessage()]
    assert len(records) == (1 if expected is BLOCKED_RESULT else len(requests))
    # nothing else, the identifier of the request is a text of the model
    error = "GuardrailsSafetyException" if expected is BLOCKED_RESULT else "GuardrailsFailure"
    warning = f"] Withheld the result of tool `lookup` due to {error}"
    for record in records:
        assert record.levelno == logging.WARNING
        assert record.getMessage().endswith(warning)

    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
async def test_result_is_withheld_when_its_check_breaks(caplog: pytest.LogCaptureFixture) -> None:
    async def broken(content: MultimodalContent, /, **extra: Any) -> Any:
        return None  # not a result of a backend, fails outside of the error handling of the check

    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((REQUEST_A,), (text("done"),))
    guardrails = AgentGuardrails(tools=(GuardrailsSafety(mode="blocking", sanitization=broken),))
    async with ctx.scope("test", model.state):
        agent = guarded(memory, guardrails, lookup)
        assert await collected(agent.respond(message("start", thread))) == "done"

    assert model.contexts[-1][-1] == ModelInput.of(withheld(REQUEST_A, UNCHECKED_RESULT))
    assert not records_holding(SECRET, caplog)


# --- direct output ---


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_direct_output_is_checked_as_a_result_and_an_answer(streaming: bool) -> None:
    results, answers, memory, thread = Checks(), Checks(), AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel((OUTPUT_A, REQUEST_B))
    agent = guarded(
        memory,
        AgentGuardrails(
            tools=(results.privacy(),),
            output=(moderation(Checks(), answers),),
            output_streaming=streaming,
        ),
        lookup,
        handover,
    )
    async with ctx.scope("test", model.state):
        result = f"output of {SECRET if streaming else REDACTED}"
        assert await collected(agent.respond(start)) == result
        assert await history(memory, thread) == (
            element(start),
            ModelOutput.of(OUTPUT_A, REQUEST_B),
            ModelInput.of(
                response(OUTPUT_A, f"output of {REDACTED}"),
                response(REQUEST_B, "result of b"),
            ),
            direct_output(OUTPUT_A, f"output of {REDACTED}"),
        )

    assert sorted(results.calls) == [f"output of {SECRET}", "result of b"]
    assert answers.calls == [f"output of {REDACTED}"]
    assert len(model.contexts) == 1


@pytest.mark.parametrize("point", ["tools", "output"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_blocked_direct_output_is_answered_by_the_model(point: str, streaming: bool) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel((OUTPUT_A,), (text(", answer"),))
    guardrails = AgentGuardrails.from_mapping(
        {point: (Checks().safety(),), "output_streaming": streaming}
    )
    async with ctx.scope("test", model.state):
        agent = guarded(memory, guardrails, handover)
        blocked = f"output of {SECRET}" if streaming else ""
        assert await collected(agent.respond(start)) == f"{blocked}, answer"
        assert await history(memory, thread) == (
            element(start),
            ModelOutput.of(OUTPUT_A),
            ModelInput.of(withheld(OUTPUT_A, BLOCKED_RESULT)),
            answer(", answer"),
        )


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_one_of_two_direct_outputs_blocked(streaming: bool) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((OUTPUT_A, OUTPUT_B))
    async with ctx.scope("test", model.state):
        guardrails = AgentGuardrails(output=(Checks().safety(),), output_streaming=streaming)
        agent = guarded(memory, guardrails, handover)
        streamed = await collected(agent.respond(message("start", thread)))
        assert (await history(memory, thread))[2:] == (
            ModelInput.of(withheld(OUTPUT_A, BLOCKED_RESULT), response(OUTPUT_B, "output of b")),
            direct_output(OUTPUT_B, "output of b"),
        )

    assert (f"output of {SECRET}" in streamed) is streaming
    assert "output of b" in streamed
    assert len(model.contexts) == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_output_of_a_failed_tool_is_left_to_the_model(streaming: bool) -> None:
    @tool(name="handover", handling="output")
    async def emitting(key: str) -> Any:
        yield TextContent.of("partial")
        raise Interruption

    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((OUTPUT_B,), (text(", answer"),))
    async with ctx.scope("test", model.state):
        guardrails = AgentGuardrails(output=(Checks().safety(),), output_streaming=streaming)
        agent = guarded(memory, guardrails, emitting)
        emitted = "partial" if streaming else ""
        assert await collected(agent.respond(message("start", thread))) == f"{emitted}, answer"

    responses = model.contexts[-1][-1]
    assert isinstance(responses, ModelInput)
    assert responses.tool_responses[0].status == "error"
    assert responses.tool_responses[0].content.to_str().startswith("partial")


# held output is passed on before it is stored as an answer, so a cut between them repeats it
@pytest.mark.parametrize("continued_by", ["resume", "respond"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_recorded_direct_output_is_not_checked_again(
    streaming: bool,
    continued_by: str,
) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start = message("start", thread)
    model = ScriptedModel((OUTPUT_A,))
    async with ctx.scope("test", model.state):
        interrupted = guarded(
            hooked(memory, recording=raising_on(is_final)),
            AgentGuardrails(tools=(Checks().privacy(),), output_streaming=streaming),
            handover,
        )
        streamed: MutableSequence[Any] = []
        with pytest.raises(Interruption):
            async for chunk in interrupted.respond(start):
                streamed.append(chunk.to_str())

        assert "".join(streamed) == f"output of {SECRET if streaming else REDACTED}"
        checks = failing(Interruption())
        guardrails = AgentGuardrails(
            tools=(checks.safety(),),
            output=(checks.safety(),),
            output_streaming=streaming,
        )
        agent = guarded(memory, guardrails, handover)
        resuming = continued_by == "resume"
        repeating = agent.resume(thread=thread) if resuming else agent.respond(start)
        if not streaming:
            assert await collected(repeating) == f"output of {REDACTED}"

        elif resuming:
            assert await collected(repeating) == ""

        else:
            with pytest.raises(AgentMessageHandled):
                await collected(repeating)

            await collected(agent.resume(thread=thread))

        assert await history(memory, thread) == (
            element(start),
            ModelOutput.of(OUTPUT_A),
            ModelInput.of(response(OUTPUT_A, f"output of {REDACTED}")),
            direct_output(OUTPUT_A, f"output of {REDACTED}"),
        )

    assert checks.calls == []
    assert len(model.contexts) == 1


# with guardrails of results only as well, the answer of the model is not checked then
@pytest.mark.asyncio
async def test_direct_output_is_held_while_events_and_completions_are_not() -> None:
    emitted: MutableSequence[str] = []

    @tool(name="handover", handling="output")
    async def progressing(key: str) -> Any:
        assert emitted == ["about it"]
        yield TextContent.of(key)
        yield ProcessingEvent.of("progress")
        await sleep(0)
        assert emitted == ["about it", "progress"]
        yield TextContent.of("!")

    async def streamed() -> None:
        assert emitted == ["about it"]

    model = ScriptedModel((text("about it"), streamed, OUTPUT_A))
    agent = guarded(
        AgentMemory.volatile(), AgentGuardrails(tools=(Checks().privacy(),)), progressing
    )
    async with ctx.scope("test", model.state):
        async for chunk in agent.respond(message("start", uuid4())):
            emitted.append(chunk.event if isinstance(chunk, ProcessingEvent) else chunk.to_str())

    assert emitted == ["about it", "progress", f"{REDACTED}!"]


@pytest.mark.asyncio
async def test_direct_output_run_again_is_checked() -> None:
    @tool(name="handover", handling="output", interruption="rerun")
    async def repeatable(key: str) -> str:
        return f"output of {key}"

    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((OUTPUT_A, OUTPUT_B))
    guardrails = AgentGuardrails(output=(Checks().privacy(),))
    async with ctx.scope("test", model.state):
        interrupted = guarded(
            hooked(memory, recorded=raising_on(is_requesting)), guardrails, repeatable
        )
        with pytest.raises(Interruption):
            await collected(interrupted.respond(message("start", thread)))

        resumed = await collected(guarded(memory, guardrails, repeatable).resume(thread=thread))
        assert resumed == f"output of {REDACTED}output of b"
        assert (await history(memory, thread))[-1] == ModelOutput.of(
            MultimodalContent.of(
                *direct_output(OUTPUT_A, f"output of {REDACTED}").content.parts,
                *direct_output(OUTPUT_B, "output of b").content.parts,
            )
        )

    assert len(model.contexts) == 1


async def _interrupted(memory: AgentMemory, start: AgentMessage) -> ModelContext:
    # the first of the calls did not end, the output of the second one was streamed already
    requests = ModelOutput.of(OUTPUT_A, OUTPUT_B)
    execution = probe(start.thread)
    await memory.begin(execution, element(start))
    await memory.record(execution, requests, response(OUTPUT_B, "output of b"))
    memory.release(execution)
    return (element(start), requests)


@tool(name="handover", handling="output", interruption="rerun")
async def repeatable_handover(key: str) -> str:
    return f"output of {key}"


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.asyncio
async def test_direct_output_run_again_follows_the_recorded_one(guard: bool) -> None:
    memory, start, model = AgentMemory.volatile(), message("start", uuid4()), ScriptedModel()
    guardrails = AgentGuardrails(tools=(Checks().privacy(),)) if guard else None
    result = f"output of {REDACTED if guard else SECRET}"
    async with ctx.scope("test", model.state):
        begun = await _interrupted(memory, start)
        # the message is answered by this very call, so repeating it is not refused
        agent = guarded(memory, guardrails, repeatable_handover)
        streamed = f"output of boutput of {REDACTED}" if guard else f"output of {SECRET}"
        assert await collected(agent.respond(start)) == streamed
        assert await history(memory, start.thread) == (
            *begun,
            ModelInput.of(response(OUTPUT_A, result), response(OUTPUT_B, "output of b")),
            ModelOutput.of(
                MultimodalContent.of(
                    *direct_output(OUTPUT_B, "output of b").content.parts,
                    *direct_output(OUTPUT_A, result).content.parts,
                )
            ),
        )


# what was streamed is not a part of the answer, all of which was given before unless it was held
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_repeated_message_when_the_output_run_again_is_withheld(streaming: bool) -> None:
    memory, start, model = AgentMemory.volatile(), message("start", uuid4()), ScriptedModel()
    async with ctx.scope("test", model.state):
        begun = await _interrupted(memory, start)
        guardrails = AgentGuardrails(tools=(Checks().safety(),), output_streaming=streaming)
        repeating = guarded(memory, guardrails, repeatable_handover).respond(start)
        if streaming:
            with pytest.raises(AgentMessageHandled):
                await collected(repeating)

        else:
            assert await collected(repeating) == "output of b"

        assert await stored(memory, start.thread) == (
            *begun,
            ModelInput.of(withheld(OUTPUT_A, BLOCKED_RESULT), response(OUTPUT_B, "output of b")),
            direct_output(OUTPUT_B, "output of b"),
        )


# an empty part is not an answer for the caller either
@pytest.mark.asyncio
async def test_repeated_message_is_refused_when_the_output_run_again_is_empty() -> None:
    @tool(name="handover", handling="output", interruption="rerun")
    async def empty_handover(key: str) -> str:
        return ""

    memory, start, model = AgentMemory.volatile(), message("start", uuid4()), ScriptedModel()
    async with ctx.scope("test", model.state):
        await _interrupted(memory, start)
        with pytest.raises(AgentMessageHandled):
            await collected(guarded(memory, None, empty_handover).respond(start))


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_agent_used_as_a_tool_hands_over_what_it_streamed(streaming: bool) -> None:
    model = ScriptedModel(
        (request("i", "agent_inner_send", message="go"),), (text(SECRET),), (text("done"),)
    )
    inner = Agent.generative(
        AgentIdentity.of(name="inner"),
        instructions="",
        guardrails=AgentGuardrails(output=(Checks().safety(),), output_streaming=streaming),
    )
    outer = guarded(
        AgentMemory.volatile(), AgentGuardrails(tools=(Checks().privacy(),)), inner.as_tool()
    )
    async with ctx.scope("test", model.state):
        assert await collected(outer.respond(message("start", uuid4()))) == "done"

    responses = model.contexts[-1][-1]
    assert isinstance(responses, ModelInput)
    (failed,) = responses.tool_responses
    assert failed.status == "error"
    assert failed.content.to_str().startswith(REDACTED if streaming else "<error>")
