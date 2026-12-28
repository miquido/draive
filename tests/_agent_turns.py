"""Shared part of the tests of agent turns.

Everything here uses a memory only through the ``AgentMemory`` methods, so the tests built with it
run against any memory providing turns.
"""

from asyncio import Barrier, CancelledError, Event, Task, create_task, timeout
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    MutableMapping,
    MutableSequence,
    Sequence,
)
from typing import Any
from uuid import UUID

import pytest
from haiway import ctx

from draive.agents import (
    Agent,
    AgentIdentity,
    AgentMemory,
    AgentMemoryTurns,
    AgentMessage,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentsGroup,
    AgentThread,
)
from draive.agents.agent import _background_turn
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelInputInvalid,
    ModelOutput,
    ModelOutputChunk,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
)
from draive.multimodal import MultimodalContent, MultimodalContentPart, TextContent
from draive.tools import Tool, Toolbox, tool

# Gives the memory of one storage. Called again after an interruption, it can give another
# instance using the same storage, as a restarted process would.
type MemoryFactory = Callable[[], AgentMemory]
type Recorded = ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted
type Script = Sequence[ModelOutputChunk | Exception | Event | Callable[[], Awaitable[None]]]


class Interruption(Exception):
    pass


class ScriptedModel:
    """Model running one script per completion and recording the context of each.

    Chunks of a script are streamed, exceptions raised, events and callables awaited.
    """

    def __init__(self, *scripts: Script) -> None:
        self._scripts: MutableSequence[Script] = list(scripts)
        self.contexts: MutableSequence[ModelContext] = []
        self.state: GenerativeModel = GenerativeModel(generating=self._generating)

    def extend(self, *scripts: Script) -> None:
        self._scripts.extend(scripts)

    def replace(self, *scripts: Script) -> None:
        self._scripts = list(scripts)

    async def _generating(
        self,
        *,
        instructions: str,
        tools: ModelTools,
        context: ModelContext,
        output: Any,
        **extra: Any,
    ) -> AsyncGenerator[ModelOutputChunk]:
        self.contexts.append(tuple(context))
        if not self._scripts:
            raise AssertionError("Unexpected completion")

        for item in self._scripts.pop(0):
            if isinstance(item, Exception):
                raise item

            elif isinstance(item, Event):
                await item.wait()

            elif callable(item):
                await item()

            else:
                yield item


IDENTITY: AgentIdentity = AgentIdentity.of(uri="agent://tested", name="tested")


def agent_with(
    memory: AgentMemory,
    *tools: Tool,
    identity: AgentIdentity = IDENTITY,
    max_iterations: int | None = 32,
) -> Agent:
    return Agent.generative(
        identity,
        instructions="",
        tools=Toolbox.of(tools),
        memory=memory,
        max_iterations=max_iterations,
    )


def message(text: str, thread: UUID) -> AgentMessage:
    return AgentMessage.of(text, thread=thread)


def element(of: AgentMessage) -> ModelInput:
    """What the message is stored as."""
    return ModelInput.of(of.content, meta=of.meta.with_identifier(of.identifier))


CLOSED_OUTPUT: ModelOutput = ModelOutput.of(
    MultimodalContent.of("[Stopped before this request was answered]"),
    meta={"closed": True},
)


def closed(of: AgentMessage, *items: ModelInput | ModelOutput) -> ModelContext:
    """What the unfinished work on the message leaves when another one closes it."""
    request = ModelInput.of(of.content, meta={**of.meta, "closed_identifier": str(of.identifier)})
    return (request, *items, CLOSED_OUTPUT)


def refused(of: ModelToolRequest) -> ModelToolResponse:
    """What replaces a result rejected by the provider when another message closes its work."""
    return ModelToolResponse.of(
        of.identifier,
        tool=of.tool,
        status="error",
        content="<error>The tool finished, but the model provider refused its result. The result"
        " is not available. Do not repeat the call to get it.</error>",
    )


REFUSED_ANSWER: ModelOutput = ModelOutput.of(
    MultimodalContent.of(
        "[The content which answered this request was refused by the model provider]"
    )
)


async def background(agent: Agent, started_by: AgentMessage) -> None:
    """The turn started for a queued message, a task of its own as for the tool sending it."""
    await create_task(_background_turn(agent, started_by, 1))


def text(value: str) -> TextContent:
    return TextContent.of(value)


def rejection() -> ModelInputInvalid:
    return ModelInputInvalid(provider="scripted", model="scripted", reason="secret-reason")


def answer(value: str) -> ModelOutput:
    return ModelOutput.of(MultimodalContent.of(value))


def request(identifier: str, tool: str, **arguments: Any) -> ModelToolRequest:
    return ModelToolRequest.of(identifier, tool=tool, arguments=arguments)


def response(of: ModelToolRequest, content: str) -> ModelToolResponse:
    return ModelToolResponse.of(of.identifier, tool=of.tool, content=content)


REQUEST_A: ModelToolRequest = request("a", "lookup", key="a")
REQUEST_B: ModelToolRequest = request("b", "lookup", key="b")
REQUEST_OUTPUT: ModelToolRequest = request("o", "handover", key="o")
REQUEST_RERUN: ModelToolRequest = request("r", "repeatable", key="r")


def direct_output(of: ModelToolRequest, content: str) -> ModelOutput:
    return ModelOutput.of(
        MultimodalContent.of(
            TextContent.of(content, meta={"tool": of.tool, "request": of.identifier})
        )
    )


async def collected(stream: AsyncGenerator[Any]) -> str:
    """Text of the whole stream, events not included."""
    return MultimodalContent.of(
        *[chunk async for chunk in stream if isinstance(chunk, MultimodalContentPart)]
    ).to_str()


def probe(thread: UUID, *, uri: str = IDENTITY.uri) -> AgentThread:
    """A new execution on the thread."""
    return AgentThread.of(thread, agent_uri=uri)


async def history(memory: AgentMemory, thread: UUID, *, uri: str = IDENTITY.uri) -> ModelContext:
    return tuple(await memory.recall(probe(thread, uri=uri), ()))


async def stored(memory: AgentMemory, thread: UUID, *, uri: str = IDENTITY.uri) -> ModelContext:
    """History with all of the pending work. Takes the queue as the next turn would.

    It also proves that the turn of the thread is free.
    """
    execution: AgentThread = probe(thread, uri=uri)
    async with timeout(1):
        context: ModelContext = tuple(await memory.begin(execution, None))

    memory.release(execution)
    return context or await history(memory, thread, uri=uri)  # recalled only when there is work


async def _nothing(item: Any) -> None:
    pass


def hooked(
    memory: AgentMemory,
    *,
    recording: Callable[[Recorded], Awaitable[None]] = _nothing,
    recorded: Callable[[Recorded], Awaitable[None]] = _nothing,
    finishing: Callable[[ModelContext], Awaitable[None]] = _nothing,
    finished: Callable[[Sequence[ModelInput]], Awaitable[None]] = _nothing,
    receiving: Callable[[Sequence[ModelInput]], Awaitable[None]] = _nothing,
) -> AgentMemory:
    """The memory calling back before and after records, around finish and after receive."""

    async def acquiring(thread: AgentThread) -> None:
        pass  # part of begin and discard

    async def record(thread: AgentThread, *items: Recorded) -> None:
        for item in items:
            await recording(item)

        await memory.record(thread, *items)
        for item in items:
            await recorded(item)

    async def finish(thread: AgentThread, context: ModelContext) -> Sequence[ModelInput]:
        await finishing(context)
        messages: Sequence[ModelInput] = await memory.finish(thread, context)
        await finished(messages)
        return messages

    async def receive(thread: AgentThread) -> Sequence[ModelInput]:
        messages: Sequence[ModelInput] = await memory.receive(thread)
        await receiving(messages)
        return messages

    return AgentMemory(
        preparing=memory.prepare,
        recalling=memory.recall,
        remembering=memory.remember,
        turns=AgentMemoryTurns(
            acquiring=acquiring,
            releasing=memory.release,
            beginning=memory.begin,
            receiving=receive,
            recording=record,
            finishing=finish,
            enqueuing=memory.enqueue,
            discarding=memory.discard,
        ),
    )


def raising_on[Item](matching: Callable[[Item], bool]) -> Callable[[Item], Awaitable[None]]:
    async def raising(item: Item) -> None:
        if matching(item):
            raise Interruption

    return raising


def is_requesting(item: Any) -> bool:
    return isinstance(item, ModelOutput) and bool(item.tool_requests)


def is_final(item: Any) -> bool:
    return isinstance(item, ModelOutput) and not item.tool_requests


def is_response_of(identifier: str) -> Callable[[Any], bool]:
    def matching(item: Any) -> bool:
        return isinstance(item, ModelToolResponse) and item.identifier == identifier

    return matching


BLOCK = ModelInput.of(MultimodalContent.of("what is known"), meta={"composed": True})


class Appending:
    """Stores each context in place of the recalled elements, so nothing can be given twice.

    With a limit it recalls only that many of the latest elements, after a block of its own.
    """

    def __init__(self, recalled: int | None = None) -> None:
        self.elements: MutableMapping[UUID, MutableSequence[Any]] = {}
        self.recalls: MutableSequence[ModelContext] = []
        self.failing: bool = False
        self.unavailable: bool = False
        self._limit: int | None = recalled
        self._known: MutableMapping[tuple[str, UUID], int] = {}

    async def recalling(
        self, thread: AgentThread, context: ModelContext, **extra: Any
    ) -> ModelContext:
        self.recalls.append(context)
        if self.unavailable:
            raise Interruption

        elements = self.elements.get(thread.identifier, [])
        if self._limit is not None:
            elements = [BLOCK, *elements[max(0, len(elements) - self._limit) :]]

        self._known[(thread.agent_uri, thread.identifier)] = len(elements)
        return (*elements, *context)

    async def remembering(self, thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        if self.failing:
            raise Interruption

        key = (thread.agent_uri, thread.identifier)
        known = self._known[key]
        if len(context) > known:  # otherwise only the recalled elements could change
            del self._known[key]

        elements = self.elements.setdefault(thread.identifier, [])
        own = 0 if self._limit is None else 1
        elements[len(elements) - (known - own) :] = context[own:]

    def memory(self) -> AgentMemory:
        return AgentMemory(recalling=self.recalling, remembering=self.remembering).with_turns(
            turn_timeout=60
        )


async def cancel_and_wait(task: Task[Any]) -> None:
    task.cancel()
    with pytest.raises(CancelledError):
        await task


@tool
async def lookup(key: str) -> str:
    return f"result of {key}"


@tool(handling="output")
async def handover(key: str) -> str:
    return f"output of {key}"


async def assert_mutual_delegation_ends(memory: AgentMemory) -> None:
    """Two agents called in parallel on one thread each call the other one."""
    both = Barrier(2)
    outputs: MutableSequence[ModelToolResponse] = []

    async def generating(
        *,
        instructions: str,
        context: ModelContext,
        **extra: Any,
    ) -> AsyncGenerator[ModelOutputChunk]:
        last = context[-1]
        assert isinstance(last, ModelInput)
        if last.tool_responses:
            if instructions != "lead":
                outputs.extend(last.tool_responses)

            yield text(f"{instructions} done")

        elif instructions == "lead":
            yield request("1", "agent_send", agent="first", message="outer", answer=True)
            yield request("2", "agent_send", agent="second", message="outer", answer=True)

        elif last.content.to_str() == "inner":
            yield text(f"{instructions} helped")

        else:
            await both.wait()
            other = {"first": "second", "second": "first"}[instructions]
            yield request("3", "agent_send", agent=other, message="inner", answer=True)

    group = AgentsGroup.of(AgentIdentity.of(name="first"), AgentIdentity.of(name="second"))
    for name in ("first", "second"):
        group.bind(
            Agent.generative(name, instructions=name, tools=(group.as_tool(),), memory=memory)
        )

    lead = Agent.generative("lead", instructions="lead", tools=(group.as_tool(),), memory=memory)
    async with ctx.scope("delegation", GenerativeModel(generating=generating)):
        async with timeout(10):
            assert await collected(lead.call(input="go")) == "lead done"

    refused, helped = sorted(outputs, key=lambda response: response.status)
    assert refused.status == "error"
    assert "waits for you" in refused.content.to_str()
    assert helped.status == "success"
    assert helped.content.to_str().endswith(" helped")
