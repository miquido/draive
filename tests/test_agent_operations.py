from asyncio import Event, create_task, gather, timeout
from collections.abc import AsyncGenerator, Awaitable, Callable, MutableSequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import Meta, ctx

import draive
import draive.agents
from draive.agents import (
    Agent,
    AgentMemory,
    AgentMessage,
    AgentMessageHandled,
    AgentsGroup,
    AgentThread,
    AgentUnsupported,
)
from draive.claude import claude_code_agent
from draive.codex import codex_agent
from draive.models import ModelContext, ModelInput, ModelOutput
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.skills import Skill
from draive.steps import Step, StepState, StepStream
from draive.tools import tool
from draive.utils import ProcessingEvent
from tests._agent_turns import (
    IDENTITY,
    Interruption,
    ScriptedModel,
    agent_with,
    answer,
    collected,
    element,
    history,
    message,
    request,
    response,
    stored,
    text,
)


@pytest.mark.parametrize("name", ["AgentSending", "AgentResuming", "AgentDiscarding"])
def test_protocols_are_exported_as_their_sibling(name: str) -> None:
    assert name in draive.agents.__all__
    assert name in draive.__all__
    assert getattr(draive, name) is getattr(draive.agents, name)


# each operation runs its callable with the thread of the agent bound in scope
@pytest.mark.asyncio
async def test_operations_run_with_the_thread_in_scope() -> None:
    threads: MutableSequence[AgentThread] = []
    messages: MutableSequence[AgentMessage] = []

    async def executing(message: AgentMessage) -> AsyncGenerator[MultimodalContentPart]:
        messages.append(message)
        threads.append(ctx.state(AgentThread))
        yield text("executed")

    async def sending(message: AgentMessage) -> None:
        messages.append(message)
        threads.append(ctx.state(AgentThread))

    async def resuming() -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        threads.append(ctx.state(AgentThread))
        yield text("resumed")

    async def discarding() -> None:
        threads.append(ctx.state(AgentThread))

    agent = Agent(
        IDENTITY,
        executing,
        sending=sending,
        resuming=resuming,
        discarding=discarding,
    )
    thread = uuid4()
    of = AgentMessage.of("hello", thread=thread, meta={"key": "message"})
    async with ctx.scope("test"):
        assert await collected(agent.respond(of)) == "executed"
        await agent.send(of)
        assert await collected(agent.resume(thread=thread, meta={"key": "resume"})) == "resumed"
        await agent.discard(thread=thread)

    assert messages == [of, of]
    assert [(item.identifier, item.agent_uri) for item in threads] == [(thread, IDENTITY.uri)] * 4
    assert [item.meta for item in threads] == [
        Meta.of({"key": "message"}),
        Meta.of({"key": "message"}),
        Meta.of({"key": "resume"}),
        Meta.empty,
    ]
    assert len({item.execution for item in threads}) == 4


async def _recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
    raise AssertionError("recalled")


async def _remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
    raise AssertionError("remembered")


def _steps_agent() -> Agent:
    memory = AgentMemory.volatile()
    return Agent.steps(
        memory.recall_step(),
        Step.looping_completion(),
        memory.remember_step(),
        agent="steps",
    )


@pytest.mark.parametrize(
    "create",
    [
        lambda: claude_code_agent("claude"),
        lambda: codex_agent("codex"),
        lambda: Agent.noop("noop"),
        lambda: AgentsGroup.of(IDENTITY)._agents[IDENTITY.uri],
        _steps_agent,
        lambda: agent_with(AgentMemory.disabled),
        lambda: agent_with(AgentMemory(recalling=_recalling, remembering=_remembering)),
    ],
    ids=["claude", "codex", "noop", "placeholder", "steps", "disabled", "custom"],
)
@pytest.mark.asyncio
async def test_operations_are_unsupported(create: Callable[[], Agent]) -> None:
    agent, thread = create(), uuid4()
    async with ctx.scope("test", ScriptedModel().state):
        with pytest.raises(AgentUnsupported):
            await agent.send(message("sent", thread))

        with pytest.raises(AgentUnsupported):  # by the call, before its stream is consumed
            agent.resume(thread=thread)

        with pytest.raises(AgentUnsupported):
            await agent.discard(thread=thread)


# as after a restart, the stored work is found by the name of the agent
@pytest.mark.asyncio
async def test_agent_created_again_continues_its_threads() -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((text("answered"),))
    async with ctx.scope("test", model.state):
        await Agent.generative("support", instructions="", memory=memory).send(
            message("question", thread)
        )
        again = Agent.generative("support", instructions="", memory=memory)
        assert await collected(again.resume(thread=thread)) == "answered"


# the identifier of the message replaces one in its metadata, for pipelines as well
@pytest.mark.parametrize("operation", ["respond", "send", "steps"])
@pytest.mark.asyncio
async def test_message_is_stored_with_its_identifier(operation: str) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    of = AgentMessage.of("hello", thread=thread, meta={"identifier": "other", "key": "value"})
    expected = ModelInput.of(
        MultimodalContent.of("hello"),
        meta=Meta.of({"identifier": str(of.identifier), "key": "value"}),
    )
    contexts: MutableSequence[ModelContext] = []

    async def capture(state: StepState) -> StepStream:
        contexts.append(state.context)
        yield state

    model = ScriptedModel((text("done"),))
    agent = agent_with(memory)
    async with ctx.scope("test", model.state):
        match operation:
            case "respond":
                await collected(agent.respond(of))
                contexts = model.contexts

            case "send":
                await agent.send(of)
                contexts.append(await stored(memory, thread))

            case _:
                await collected(Agent.steps(Step(capture), agent="steps").respond(of))

    assert contexts == [(expected,)]


@pytest.mark.asyncio
async def test_send_does_not_wait_for_the_running_turn() -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    started, unblocked = Event(), Event()

    async def start() -> None:
        started.set()

    model = ScriptedModel((start, unblocked, text("1")), (text("2"),))
    agent = agent_with(memory)
    async with ctx.scope("test", model.state):
        task = create_task(collected(agent.respond(message("start", thread))))
        await started.wait()
        async with timeout(1):
            await agent.send(message("sent", thread))

        assert not task.done()
        unblocked.set()
        assert await task == "12"


# tools called for a sent message get the metadata of the call owning the turn
@pytest.mark.parametrize("running", [True, False])
@pytest.mark.asyncio
async def test_sent_message_is_answered_with_the_metadata_of_the_turn(running: bool) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    sent = AgentMessage.of("sent", thread=thread, meta={"user": "sender"})
    metadata: MutableSequence[Meta] = []

    @tool
    async def lookup(key: str) -> str:
        metadata.append(ctx.state(AgentThread).meta)
        return "result"

    agent = agent_with(memory, lookup)

    async def send() -> None:
        await agent.send(sent)

    # with a running turn the tool is called only once the sent message has joined it
    model = ScriptedModel(
        *(((send, text("first")),) if running else ()),
        (REQUEST_A,),
        (text("done"),),
    )
    async with ctx.scope("test", model.state):
        if running:
            start = AgentMessage.of("start", thread=thread, meta={"user": "owner"})
            await collected(agent.respond(start))

        else:
            await send()
            await collected(agent.resume(thread=thread, meta={"user": "owner"}))

    assert element(sent) in model.contexts[-1]
    assert metadata == [Meta.of({"user": "owner"})]


@pytest.mark.asyncio
async def test_sent_messages_wait_for_the_next_turn() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    sent = [message(str(index), thread) for index in range(3)]
    new = message("new", thread)
    async with ctx.scope("test", model.state):
        for item in sent:
            await agent.send(item)

        assert model.contexts == []
        model.extend((text("done"),))
        assert await collected(agent.respond(new)) == "done"

    assert model.contexts == [tuple(element(item) for item in (*sent, new))]


@pytest.mark.asyncio
async def test_repeating_a_failed_message_answers_it_once() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((Interruption(),))
    agent = agent_with(memory)
    m, c = message("m", thread), message("c", thread)
    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(agent.respond(m))

        await agent.send(c)
        model.extend((text("done"),))
        assert await collected(agent.respond(m)) == "done"

    assert model.contexts == [(element(m),), (element(m), element(c))]


@pytest.mark.asyncio
async def test_sent_message_is_stored_once() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("done"),))
    agent = agent_with(memory)
    m, n = message("m", thread), message("n", thread)
    async with ctx.scope("test", model.state):
        await agent.send(m)
        await agent.send(n)
        await agent.send(m)
        assert await collected(agent.respond(m)) == "done"

        await agent.send(m)
        with pytest.raises(AgentMessageHandled):
            await collected(agent.respond(m))

        assert await stored(memory, thread) == (element(m), element(n), answer("done"))

    assert model.contexts == [(element(m), element(n))]


@pytest.mark.asyncio
async def test_resume_answers_queued_messages() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("done"),))
    agent, sent = agent_with(memory), message("sent", thread)
    async with ctx.scope("test", model.state):
        await agent.send(sent)
        assert await collected(agent.resume(thread=thread)) == "done"
        assert await history(memory, thread) == (element(sent), answer("done"))


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.asyncio
async def test_nothing_to_resume_or_discard(known: bool) -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel()
    agent = agent_with(memory)
    async with ctx.scope("test", model.state):
        if known:
            model.extend((text("done"),))
            await collected(agent.respond(message("start", thread)))

        context = await history(memory, thread)
        assert [chunk async for chunk in agent.resume(thread=thread)] == []
        await agent.discard(thread=thread)
        assert await stored(memory, thread) == context

    assert len(model.contexts) == int(known)


@pytest.mark.asyncio
async def test_discard_drops_what_the_failed_turn_had_taken() -> None:
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("first"),))
    agent = agent_with(memory)
    start, failed, taken, later, new = (
        message(name, thread) for name in ("start", "failed", "taken", "later", "new")
    )
    async with ctx.scope("test", model.state):
        await collected(agent.respond(start))
        await agent.send(taken)
        model.extend((Interruption(),))
        with pytest.raises(Interruption):
            await collected(agent.respond(failed))

        await agent.send(later)
        await agent.discard(thread=thread)
        model.extend((text("done"),))
        assert await collected(agent.respond(new)) == "done"

    assert model.contexts[-1] == (
        element(start),
        answer("first"),
        element(later),
        element(new),
    )


# a skill agent provides the operations as a generative one does
@pytest.mark.asyncio
async def test_skill_agent_supports_the_operations() -> None:
    skill = Skill.of("skill", description="tested", instructions="do it")
    memory, thread, model = AgentMemory.volatile(), uuid4(), ScriptedModel((text("done"),))
    agent = Agent.from_skill(skill, memory=memory)
    sent = message("sent", thread)
    async with ctx.scope("test", model.state):
        await agent.send(sent)
        assert await collected(agent.resume(thread=thread)) == "done"
        await agent.discard(thread=thread)
        assert await history(memory, thread, uri=agent.identity.uri) == (
            element(sent),
            answer("done"),
        )


def _custom(
    stored_context: ModelContext,
    remembered: MutableSequence[ModelContext],
) -> AgentMemory:
    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        return (*stored_context, *context)

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        remembered.append(context)

    return AgentMemory(recalling=recalling, remembering=remembering)


REQUEST_A = request("a", "lookup", key="a")
REQUEST_OUTPUT = request("o", "handover", key="o")


# a completion always comes first, whatever the recalled context looks like
@pytest.mark.parametrize(
    "recalled",
    [
        (ModelOutput.of(REQUEST_A),),
        (ModelOutput.of(REQUEST_OUTPUT), ModelInput.of(response(REQUEST_OUTPUT, "output"))),
    ],
    ids=["unanswered", "direct-output-due"],
)
@pytest.mark.asyncio
async def test_memory_without_turns_continues_nothing(recalled: ModelContext) -> None:
    calls: MutableSequence[str] = []
    remembered: MutableSequence[ModelContext] = []

    @tool(interruption="rerun")
    async def lookup(key: str) -> str:
        calls.append(key)
        return "result"

    @tool(handling="output")
    async def handover(key: str) -> str:
        calls.append(key)
        return "output"

    start, model = message("start", uuid4()), ScriptedModel((text("done"),))
    async with ctx.scope("test", model.state):
        agent = agent_with(_custom(recalled, remembered), lookup, handover)
        assert await collected(agent.respond(start)) == "done"

    assert calls == []
    assert len(model.contexts) == 1
    assert remembered == [(*recalled, element(start), answer("done"))]


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.asyncio
async def test_memory_without_turns_has_no_exclusion(disabled: bool) -> None:
    thread, model = uuid4(), ScriptedModel()
    started = [Event(), Event()]
    unblocked = Event()

    def start(event: Event) -> Callable[[], Awaitable[None]]:
        async def starting() -> None:
            event.set()

        return starting

    model.extend(*((start(event), unblocked, text("done")) for event in started))
    agent = agent_with(AgentMemory.disabled if disabled else _custom((), []))
    repeated = message("start", thread)
    async with ctx.scope("test", model.state):
        tasks = [create_task(collected(agent.respond(repeated))) for _ in range(2)]
        async with timeout(1):
            await gather(*(event.wait() for event in started))

        unblocked.set()
        assert await gather(*tasks) == ["done", "done"]


# an abandoned turn is not remembered, as before
@pytest.mark.asyncio
async def test_memory_without_turns_keeps_no_unfinished_work() -> None:
    remembered: MutableSequence[ModelContext] = []
    model = ScriptedModel((REQUEST_A,), (Interruption(),))

    @tool
    async def lookup(key: str) -> str:
        return "result"

    async with ctx.scope("test", model.state):
        with pytest.raises(Interruption):
            await collected(
                agent_with(_custom((), remembered), lookup).respond(message("1", uuid4()))
            )

    assert remembered == []
