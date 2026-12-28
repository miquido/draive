"""Tools sending messages between agents, with and without waiting for the answer.

The tests take the memory from the ``memories`` fixture, as those of ``test_agent_interruptions``.
"""

from asyncio import CancelledError, Event, create_task, sleep, timeout
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Mapping,
    MutableSequence,
    Sequence,
)
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import ctx

from draive.agents import (
    Agent,
    AgentIdentity,
    AgentMemory,
    AgentMessage,
    AgentsGroup,
    AgentUnavailable,
)
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelOutputChunk,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContentPart
from draive.tools import Tool, ToolError
from tests._agent_turns import (
    Interruption,
    MemoryFactory,
    Script,
    ScriptedModel,
    collected,
    history,
    hooked,
    message,
    probe,
    raising_on,
    rejection,
    request,
    text,
)

SENT = "The message was sent. The agent works on it, its answer will not reach you."
STORED = (
    "The message was stored, but no work was started for it. The agent reads it in its current turn"
    " or when it is called the next time, its answer will not reach you."
)
CIRCLE = "<error>The agent can't answer, its current work waits for you to finish."


@pytest.fixture
def memories() -> MemoryFactory:
    memory: AgentMemory = AgentMemory.volatile(turn_timeout=60)
    return lambda: memory


class _Team:
    """Agents by name with scripts of their own, each can send to all of them."""

    def __init__(self, memory: AgentMemory, **scripts: Sequence[Script]) -> None:
        self._models: Mapping[str, ScriptedModel] = {
            name: ScriptedModel(*script) for name, script in scripts.items()
        }
        self.contexts: Mapping[str, Sequence[ModelContext]] = {
            name: model.contexts for name, model in self._models.items()
        }
        self.state: GenerativeModel = GenerativeModel(generating=self._generating)
        self.group: AgentsGroup = AgentsGroup.of(*(AgentIdentity.of(name=name) for name in scripts))
        self.agents: Mapping[str, Agent] = {
            name: self.joined(name, memory, self.group.as_tool()) for name in scripts
        }

    def joined(self, name: str, memory: AgentMemory, *tools: Tool) -> Agent:
        agent = Agent.generative(name, instructions=name, tools=tools, memory=memory)
        self.group.bind(agent)
        return agent

    def extend(self, name: str, *scripts: Script) -> None:
        self._models[name].extend(*scripts)

    def _generating(
        self,
        *,
        instructions: str,
        **extra: Any,
    ) -> AsyncGenerator[ModelOutputChunk]:
        model: ScriptedModel = self._models[instructions]
        return model.state.completion(instructions=instructions, **extra)

    def responses(self, name: str) -> Sequence[ModelToolResponse]:
        """Tool responses given to the last completion of the agent."""
        last = self.contexts[name][-1][-1]
        assert isinstance(last, ModelInput)
        return last.tool_responses


def _send(identifier: str, agent: str, content: str, *, answer: bool = False) -> Script:
    return (request(identifier, "agent_send", agent=agent, message=content, answer=answer),)


async def _texts(memory: AgentMemory, thread: UUID, name: str) -> Sequence[str]:
    """Contents of the history, nothing for tool requests and responses."""
    context = await history(memory, thread, uri=f"agent://{name}")
    return [content for part in context if (content := part.content.to_str())]


@pytest.mark.asyncio
async def test_idle_receiver_works_after_the_sender_has_ended(memories: MemoryFactory) -> None:
    ended, thread = Event(), uuid4()
    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(ended, text("worked"))],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"
            ended.set()

        # the outer scope has waited for the receiver

    async with ctx.scope("test"):
        assert await _texts(memories(), thread, "receiver") == ["work", "worked"]
        assert await _texts(memories(), thread, "sender") == ["go", "sent"]

    (told,) = team.responses("sender")
    assert (told.status, told.content.to_str()) == ("success", SENT)


@pytest.mark.asyncio
async def test_nested_sender_does_not_hold_its_caller(memories: MemoryFactory) -> None:
    ended, thread = Event(), uuid4()
    team = _Team(
        memories(),
        lead=[_send("1", "sender", "delegate", answer=True), (text("done"),)],
        sender=[_send("2", "receiver", "work"), (text("sent"),)],
        receiver=[(ended, text("worked"))],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            assert await collected(team.agents["lead"].respond(message("go", thread))) == "done"
            ended.set()

    async with ctx.scope("test"):
        assert await _texts(memories(), thread, "receiver") == ["work", "worked"]


@pytest.mark.asyncio
async def test_busy_receiver_answers_in_its_running_turn(memories: MemoryFactory) -> None:
    thread, working, sent = uuid4(), Event(), Event()

    async def started() -> None:
        working.set()

    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "more"), (text("sent"),)],
        receiver=[(started, sent, text("one")), (text("two"),)],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            busy = create_task(collected(team.agents["receiver"].respond(message("own", thread))))
            await working.wait()
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"
            sent.set()
            assert await busy == "onetwo"

        async with ctx.scope("test"):
            assert await _texts(memories(), thread, "receiver") == ["own", "one", "more", "two"]


@pytest.mark.parametrize("moment", ["finishing", "finished"])
@pytest.mark.asyncio
async def test_message_sent_while_the_receiver_ends(memories: MemoryFactory, moment: str) -> None:
    thread, sends = uuid4(), [True]

    async def send(_: Any) -> None:
        if sends:  # only while the first turn ends
            sends.clear()
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"

    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "more"), (text("sent"),)],
        receiver=[(text("one"),), (text("two"),)],
    )
    hooks: Mapping[str, Callable[[Any], Awaitable[None]]] = {moment: send}
    receiver = team.joined("receiver", hooked(memories(), **hooks))
    async with timeout(10):
        async with ctx.scope("test", team.state):
            output = await collected(receiver.respond(message("own", thread)))
            assert output == ("onetwo" if moment == "finishing" else "one")

        async with ctx.scope("test"):
            assert await _texts(memories(), thread, "receiver") == ["own", "one", "more", "two"]


@pytest.mark.asyncio
async def test_agents_sending_to_each_other_in_parallel_end(memories: MemoryFactory) -> None:
    thread = uuid4()
    both: Sequence[Event] = (Event(), Event())

    def meeting(index: int) -> Callable[[], Awaitable[None]]:
        async def meet() -> None:
            both[index].set()
            await both[1 - index].wait()

        return meet

    team = _Team(
        memories(),
        lead=[
            (
                *_send("1", "first", "outer", answer=True),
                *_send("2", "second", "outer", answer=True),
            ),
            (text("done"),),
        ],
        first=[(meeting(0), *_send("3", "second", "from first")), (text("a"),), (text("b"),)],
        second=[(meeting(1), *_send("4", "first", "from second")), (text("a"),), (text("b"),)],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            assert await collected(team.agents["lead"].respond(message("go", thread))) == "done"

        async with ctx.scope("test"):
            for name, other in (("first", "second"), ("second", "first")):
                texts = await _texts(memories(), thread, name)
                assert texts.count("outer") == 1
                assert sum(f"from {other}" in content for content in texts) == 1


# the turn started for the message is not a part of the sender's, which it would wait for
@pytest.mark.asyncio
async def test_started_receiver_can_ask_the_sender(memories: MemoryFactory) -> None:
    thread, asking = uuid4(), Event()

    async def asks() -> None:
        asking.set()

    team = _Team(
        memories(),
        sender=[
            _send("1", "receiver", "work"),
            (asking, text("sent")),
            (text("helped"),),
        ],
        receiver=[(asks, *_send("2", "sender", "help", answer=True)), (text("worked"),)],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            # the question comes as a call of its own, after the turn or as its next answer
            await collected(team.agents["sender"].respond(message("go", thread)))

        async with ctx.scope("test"):
            assert await _texts(memories(), thread, "receiver") == ["work", "worked"]
            assert await _texts(memories(), thread, "sender") == ["go", "sent", "help", "helped"]

    (helped,) = team.responses("receiver")
    assert (helped.status, helped.content.to_str()) == ("success", "helped")


@pytest.mark.asyncio
async def test_cancelled_outer_scope_ends_the_receiver(memories: MemoryFactory) -> None:
    thread, working = uuid4(), Event()

    async def hang() -> None:
        working.set()
        await Event().wait()

    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(hang,), (text("worked"),)],
    )

    async def run() -> None:
        async with ctx.scope("test", team.state):
            await collected(team.agents["sender"].respond(message("go", thread)))

    async with timeout(10):
        running = create_task(run())
        await working.wait()
        running.cancel()
        with pytest.raises(CancelledError):
            await running

        async with ctx.scope("test", team.state):
            output = await collected(team.agents["receiver"].resume(thread=thread))
            assert output == "worked"


@pytest.mark.asyncio
async def test_failure_of_the_receiver_is_logged_only(
    memories: MemoryFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = uuid4()
    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(ValueError("secret"),), (text("worked"),)],
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):  # raises no failure of the receiver
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"

        failure = f"Background turn of agent agent://receiver thread {thread} failed: ValueError"
        (logged,) = [
            record.getMessage()
            for record in caplog.records
            if "Background turn" in record.getMessage()
        ]
        assert logged.endswith(failure)
        assert "secret" not in str(team.contexts["sender"])
        async with ctx.scope("test", team.state):
            output = await collected(team.agents["receiver"].resume(thread=thread))
            assert output == "worked"


# nobody waits for a started turn, so nobody would know that the thread needs a discard
@pytest.mark.asyncio
async def test_started_receiver_drops_a_rejected_message(memories: MemoryFactory) -> None:
    thread = uuid4()
    team = _Team(
        memories(),
        sender=[
            *(
                script
                for content in ("bad", "good")
                for script in (_send("1", "receiver", content), (text("sent"),))
            )
        ],
        receiver=[(rejection(),), (text("worked"),)],
    )
    async with timeout(10):
        for _ in range(2):  # the scope waits for the receiver on exit
            async with ctx.scope("test", team.state):
                await collected(team.agents["sender"].respond(message("go", thread)))

    async with ctx.scope("test"):
        assert await _texts(memories(), thread, "receiver") == ["good", "worked"]


# each message starts a turn, those which find theirs taken do not repeat the failed work
@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.asyncio
async def test_failure_of_messages_sent_together_is_not_retried(
    memories: MemoryFactory,
    rejected: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory, thread = memories(), uuid4()
    contents = [f"message {index}" for index in range(5)]
    team = _Team(
        memory,
        sender=[
            [part for content in contents for part in _send(content, "receiver", content)],
            (text("sent"),),
            _send("1", "receiver", "new"),
            (text("sent"),),
        ],
        receiver=[(rejection() if rejected else ValueError("outage"),), (text("worked"),)],
    )
    running = probe(thread, uri="agent://receiver")
    async with timeout(10):
        async with ctx.scope("test", team.state):  # waits for all of the started turns on exit
            await memory.begin(running, None)  # none of them begins until all messages are sent
            await collected(team.agents["sender"].respond(message("go", thread)))
            memory.release(running)

        ((*taken,),) = team.contexts["receiver"]
        assert sorted(item.content.to_str() for item in taken) == contents
        assert len([r for r in caplog.records if "Background turn" in r.getMessage()]) == 1

        async with ctx.scope("test", team.state):
            await collected(team.agents["sender"].respond(message("go on", thread)))

        async with ctx.scope("test"):
            texts = await _texts(memory, thread, "receiver")
            assert texts[-2:] == ["new", "worked"]
            assert sorted(texts[:-2]) == ([] if rejected else contents)


@pytest.mark.asyncio
async def test_chain_of_started_turns_is_limited(memories: MemoryFactory) -> None:
    thread = uuid4()

    def ended(name: str) -> Callable[[], Awaitable[None]]:
        async def end() -> None:  # waits for the turn of the agent
            thread_probe = probe(thread, uri=f"agent://{name}")
            await team_memory.begin(thread_probe, None)
            team_memory.release(thread_probe)

        return end

    team_memory = memories()
    team = _Team(team_memory, first=[], second=[])
    for name, other in (("first", "second"), ("second", "first")):
        for index in range(20):
            # the other one is idle, so a turn has to be started each time
            team.extend(
                name,
                (ended(other), *_send(str(index), other, "again")),
                (text("sent"),),
            )

    async with timeout(20):
        async with ctx.scope("test", team.state):
            await collected(team.agents["first"].respond(message("go", thread)))

    told = [
        response.content.to_str()
        for contexts in team.contexts.values()
        for context in contexts
        if isinstance(context[-1], ModelInput)
        for response in context[-1].tool_responses
    ]
    assert sorted(told) == sorted([SENT] * 8 + [STORED])


@pytest.mark.asyncio
async def test_interrupted_call_is_reported_and_delivered_once(memories: MemoryFactory) -> None:
    thread = uuid4()
    team = _Team(
        memories(),
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(text("worked"),)],
    )

    def unrecorded(item: Any) -> bool:
        return isinstance(item, ModelToolResponse)

    sender = team.joined(
        "sender",
        hooked(memories(), recording=raising_on(unrecorded)),
        team.group.as_tool(),
    )
    async with timeout(10):
        async with ctx.scope("test", team.state):
            with pytest.raises(Interruption):
                await collected(sender.respond(message("go", thread)))

        async with ctx.scope("test", team.state):
            sender = team.joined("sender", memories(), team.group.as_tool())
            assert await collected(sender.resume(thread=thread)) == "sent"

        async with ctx.scope("test"):
            assert await _texts(memories(), thread, "receiver") == ["work", "worked"]

    (told,) = team.responses("sender")
    assert told.status == "error"
    assert "Check what it changed before repeating it" in told.content.to_str()


# what a refused or impossible call tells the model


@pytest.mark.parametrize("optional", [True, False])
@pytest.mark.asyncio
async def test_refused_circle_advises_what_the_tool_can_do(optional: bool) -> None:
    team = _Team(
        AgentMemory.volatile(),
        first=[_send("1", "second", "go", answer=True), (text("done"),)],
        second=[],
    )
    tool = team.group.as_tool(name="ask", handling="response" if optional else "output")
    team.joined("second", AgentMemory.volatile(), tool)
    arguments = {"answer": True} if optional else {}
    team.extend(
        "second",
        (request("2", "ask", agent="first", message="back", **arguments),),
        *([(text("done"),)]),
    )
    async with ctx.scope("test", team.state):
        await collected(team.agents["first"].respond(message("go", uuid4())))

    (refused,) = team.responses("second")
    assert refused.content.to_str() == CIRCLE + (
        " Send the message again with `answer` set to false or go on without it.</error>"
        if optional
        else " Do not repeat the call, go on without it.</error>"
    )


@pytest.mark.asyncio
async def test_receiver_with_a_full_queue_refuses_the_message() -> None:
    thread = uuid4()
    team = _Team(
        AgentMemory.volatile(queue_limit=1),
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[],
    )
    async with ctx.scope("test", team.state):
        await team.agents["receiver"].send(message("waiting", thread))
        await collected(team.agents["sender"].respond(message("go", thread)))

    (refused,) = team.responses("sender")
    assert refused.content.to_str() == (
        "<error>The agent has too many waiting messages, this one was not sent."
        " Try again later or go on without it.</error>"
    )


@pytest.mark.asyncio
async def test_mixed_group_refuses_agents_which_have_to_answer() -> None:
    receiving = Agent.generative("receiving", instructions="", memory=AgentMemory.volatile())
    answering = Agent.noop("answering")
    tool = AgentsGroup.of(receiving, answering).as_tool()
    async with ctx.scope("test"):
        with pytest.raises(ToolError) as error:
            _ = [part async for part in tool.call(agent="answering", message="m", answer=False)]

        assert str(error.value) == (
            "The agent can only be called with `answer` set to true, the message was not sent."
        )
        assert [part async for part in tool.call(agent="answering", message="m", answer=True)] == []


def _properties(tool: Tool) -> Sequence[str]:
    parameters: Any = tool.specification.parameters
    assert tuple(parameters["required"]) == tuple(parameters["properties"])
    return tuple(parameters["properties"])


def test_answer_is_an_argument_only_when_it_can_be_chosen() -> None:
    receiving = Agent.generative("receiving", instructions="", memory=AgentMemory.volatile())
    answering = Agent.noop("answering")
    unbound = AgentIdentity.of(name="unbound")
    assert receiving.as_tool().name == "agent_receiving_send"
    assert _properties(receiving.as_tool()) == ("message", "answer")
    assert _properties(receiving.as_tool(handling="output")) == ("message",)
    assert _properties(answering.as_tool()) == ("message",)
    for agents, optional in (
        ((receiving, answering), True),
        ((unbound, answering), True),
        ((answering,), False),
    ):
        tool = AgentsGroup.of(*agents).as_tool()
        assert tool.name == "agent_send"
        assert _properties(tool) == ("agent", "message", *(("answer",) if optional else ()))

    handover = AgentsGroup.of(receiving).as_tool(handling="output")
    assert _properties(handover) == ("agent", "message")


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.asyncio
async def test_handover_waits_whatever_the_model_adds(grouped: bool) -> None:
    receiving = Agent.generative("receiving", instructions="", memory=AgentMemory.volatile())
    handover: Tool = (
        AgentsGroup.of(receiving).as_tool(handling="output")
        if grouped
        else receiving.as_tool(handling="output")
    )
    selection: Mapping[str, Any] = {"agent": "receiving"} if grouped else {}
    async with ctx.scope("test", ScriptedModel((text("answered"),)).state):
        parts = [part async for part in handover.call(message="m", answer=False, **selection)]

    assert [part.to_str() for part in parts] == ["answered"]


@pytest.mark.asyncio
async def test_unbound_agent_takes_no_messages() -> None:
    tool = AgentsGroup.of(AgentIdentity.of(name="unbound")).as_tool()
    async with ctx.scope("test"):
        with pytest.raises(AgentUnavailable):
            _ = [part async for part in tool.call(agent="unbound", message="m", answer=False)]


# nothing could wait for the turn, so none is started
@pytest.mark.asyncio
async def test_message_is_only_stored_without_an_outer_scope() -> None:
    receiver = Agent.generative("receiver", instructions="", memory=AgentMemory.volatile())

    async def executing(message: AgentMessage) -> AsyncGenerator[MultimodalContentPart]:
        async for part in receiver.as_tool().call(message="work", answer=False):
            assert isinstance(part, MultimodalContentPart)
            yield part

    sender = Agent(identity=AgentIdentity.of(name="sender"), executing=executing)
    assert await collected(sender.respond(message("go", uuid4()))) == STORED


# the scope of a stream is current in the loop consuming it, but it is not the outer one


@pytest.mark.asyncio
async def test_message_sent_within_a_consuming_loop_to_the_consumed_agent() -> None:
    memory, thread = AgentMemory.volatile(turn_timeout=None), uuid4()
    team = _Team(
        memory,
        sender=[_send("1", "receiver", "more"), (text("sent"),)],
        receiver=[(text("on"), text("e")), (text("two"),)],
    )
    received: MutableSequence[str] = []
    async with timeout(5):
        async with ctx.scope("test", team.state):
            async for chunk in team.agents["receiver"].respond(message("own", thread)):
                if not received:
                    sender = team.agents["sender"]
                    assert await collected(sender.respond(message("go", thread))) == "sent"

                if isinstance(chunk, MultimodalContentPart):
                    received.append(chunk.to_str())

    assert received == ["on", "e", "two"]
    async with ctx.scope("test"):
        assert await _texts(memory, thread, "receiver") == ["own", "one", "more", "two"]


@pytest.mark.asyncio
async def test_closing_a_consumed_stream_does_not_end_the_receiver() -> None:
    memory, thread, closed = AgentMemory.volatile(), uuid4(), Event()
    team = _Team(
        memory,
        consumed=[(text("one"), text("two"))],
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(closed, text("worked"))],
    )
    async with timeout(5):
        async with ctx.scope("test", team.state):
            stream = team.agents["consumed"].respond(message("own", thread))
            await anext(stream)
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"
            await stream.aclose()
            closed.set()

    async with ctx.scope("test"):
        assert await _texts(memory, thread, "receiver") == ["work", "worked"]


@pytest.mark.asyncio
async def test_message_is_only_stored_when_the_outer_scope_has_ended() -> None:
    memory, thread, ended = AgentMemory.volatile(), uuid4(), Event()
    team = _Team(
        memory,
        sender=[(ended, *_send("1", "receiver", "work")), (text("sent"),)],
        receiver=[(text("worked"),)],
    )
    async with timeout(5):
        async with ctx.scope("test", team.state):
            outliving = create_task(collected(team.agents["sender"].respond(message("go", thread))))
            await sleep(0)  # let it start within the scope

        ended.set()
        assert await outliving == "sent"
        (told,) = team.responses("sender")
        assert (told.status, told.content.to_str()) == ("success", STORED)
        async with ctx.scope("test", team.state):
            output = await collected(team.agents["receiver"].resume(thread=thread))
            assert output == "worked"


# what an earlier stream left behind must not reach the scopes entered later


@pytest.mark.parametrize("ending", ["dropped", "crossed"])
@pytest.mark.asyncio
async def test_receiver_starts_after_streams_ended_out_of_order(ending: str) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    team = _Team(
        memory,
        first=[(text("one"), text("two"))],
        second=[(text("one"), text("two"))],
        sender=[_send("1", "receiver", "work"), (text("sent"),)],
        receiver=[(text("worked"),)],
    )
    async with timeout(5):
        async with ctx.scope("earlier", team.state):
            if ending == "dropped":
                async for _ in team.agents["first"].respond(message("own", thread)):
                    break

            else:
                first = team.agents["first"].respond(message("own", thread))
                await anext(first)
                second = team.agents["second"].respond(message("own", thread))
                await anext(second)
                await first.aclose()
                await second.aclose()

        async with ctx.scope("later", team.state):
            assert await collected(team.agents["sender"].respond(message("go", thread))) == "sent"

    (told,) = team.responses("sender")
    assert told.content.to_str() == SENT
    async with ctx.scope("test"):
        assert await _texts(memory, thread, "receiver") == ["work", "worked"]
