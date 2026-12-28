# Agents

`Agent` is Draive's lightweight abstraction for building reusable async workers that:

- accept typed multimodal input,
- stream visible output chunks and `ProcessingEvent`s,
- preserve conversation thread and metadata through `ctx.scope(...)`, and
- can be exposed to other agents as tools through `AgentsGroup`.

The package is intentionally small. It builds on top of existing Draive primitives:

- `Step` for custom execution pipelines,
- `GenerativeModel` for model-backed execution,
- `Toolbox` for tool handling,
- `MultimodalContent` for input and output transport.

## Runtime Model

The agents API is intentionally built as a thin layer over existing Draive runtime abstractions.

- `AgentIdentity` describes the agent instance: `uri`, `name`, `description`, `meta`.
- `AgentMessage` is the fully prepared input payload: `thread`, `created`, `content`, `meta`,
    `identifier`.
- `AgentThread` is the scoped runtime state propagated through `ctx.scope(...)`: its `identifier`
    names the conversation thread shared across nested agent calls, while `agent_uri` marks the URI
    of the agent currently executing within it - agents bind a thread stamped with their own URI
    while handling a message.
- `AgentExecuting` is the executor protocol:
    `AgentMessage -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]`.

In other words, `Agent` itself is not a stateful conversation object. It is an immutable wrapper
that runs an executor inside a scoped agent context and streams output.

## 1. Build An Agent From `Step`s

Use `Agent.steps(...)` when you already have a `Step` pipeline and want to expose it as an agent.

```python
from collections.abc import AsyncGenerator

from draive import Agent, ProcessingEvent
from draive.multimodal import TextContent
from draive.steps import Step, StepState


async def execute(
    state: StepState,
) -> AsyncGenerator[ProcessingEvent | TextContent | StepState]:
    yield ProcessingEvent.of("progress", "Analyzing request...")
    yield TextContent.of("Done")
    yield state


worker: Agent = Agent.steps(
    Step(execute),
    agent="worker",
    description="Handles a small processing task",
)
```

Call the agent inside a context scope and consume the stream.

```python
from collections.abc import AsyncGenerator

from draive import ctx
from draive.multimodal import MultimodalContentPart
from draive.utils import ProcessingEvent


async with ctx.scope("agents.step"):
    stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = worker.call(
        input="Please help"
    )
    async for chunk in stream:
        print(chunk)
```

If you need lower-level control, build `AgentMessage` yourself and call `respond(...)` directly.

```python
from collections.abc import AsyncGenerator

from draive import AgentMessage
from draive.multimodal import MultimodalContentPart
from draive.utils import ProcessingEvent


message: AgentMessage = AgentMessage.of("Please help")

async with ctx.scope("agents.respond"):
    stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = worker.respond(
        message
    )
    async for chunk in stream:
        print(chunk)
```

### What `steps(...)` Does

- Seeds the initial pipeline context with the incoming agent message as a single `ModelInput`,
    carrying over the message metadata.
- Executes your steps as one `Step.sequence(...)` and streams it.
- Filters out `ModelReasoningChunk`.
- Filters out `ModelToolRequest` and `ModelToolResponse` chunks.
- Streams only user-visible content and `ProcessingEvent`s.

This makes step-backed agents a good fit when you want deterministic orchestration and typed state
updates, but a clean public output stream.

One important implication: if your step emits reasoning or tool protocol chunks, callers of the
agent will not see them - those chunks are dropped from the public stream. `Agent.steps(...)` is
intentionally a public-facing wrapper over a more verbose internal step stream.

A step-backed agent does not know what its steps use, so `send`, `resume` and `discard` (see
[Turns](#3-turns-queued-messages-and-unfinished-work)) raise `AgentUnsupported`. The same applies to
Claude Code and Codex agents, `Agent.noop(...)` and an `Agent(identity, executing)` built without
`sending=`, `resuming=` and `discarding=`.

## 2. Build A Generative Model-Backed Agent

Use `Agent.generative(...)` when the agent should directly call the configured
`GenerativeModel.completion(...)`.

```python
from collections.abc import AsyncGenerator

from draive import Agent, ctx, load_env, tool
from draive.multimodal import MultimodalContentPart
from draive.openai import OpenAI, OpenAIResponsesConfig
from draive.utils import ProcessingEvent


load_env()


@tool(description="Return current system status")
async def system_status() -> str:
    return "All systems operational"


assistant: Agent = Agent.generative(
    agent="support",
    description="Answers product support questions",
    instructions="You are a concise support assistant. Use tools when useful.",
    tools=[system_status],
)


async with ctx.scope(
    "agents.generative",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = assistant.call(
        input="Check the current system status"
    )
    async for chunk in stream:
        print(chunk)
```

### How The Generative Loop Works

For each call, the agent:

1. converts the incoming message into `ModelInput`,
1. calls `GenerativeModel.completion(...)`,
1. collects any `ModelToolRequest`s,
1. executes them through `Toolbox.handle(...)`,
1. appends `ModelToolResponse`s back into model context,
1. takes messages sent to the thread meanwhile, before each completion,
1. repeats until the model produces a final answer and no sent message waits.

If a tool uses `handling="output"`, the tool can stream visible output directly and terminate the
loop early.

The loop is bounded by `max_iterations` (32 by default, `None` removes the limit), which also counts
completions answering sent messages. An agent which keeps requesting tools past the limit fails with
an `AgentException`. The conversation completion loop is bounded the same way
(`Conversation.completion(max_iterations=...)`) and fails with a `ConversationException`.

By default the model context is local to a single request; the agent does not persist prior turns by
itself. Pass `memory=` to keep context across turns (see below), use higher level conversation APIs,
or provide the required context explicitly.

### Persist Context Across Turns With `AgentMemory`

`Agent.generative(...)` and `Agent.from_skill(...)` accept a `memory` argument controlling how model
context is prepared and resolved before each turn and how its work is stored. The default is
`AgentMemory.disabled`, which scopes context to a single turn. Both call `memory.prepare`, then use
[turns](#3-turns-queued-messages-and-unfinished-work) when the memory provides them, as the built-in
ones do, and plain `recall` and `remember` otherwise. `Agent.steps(...)` applies no memory
implicitly - compose the predefined memory steps (`memory.recall_step()`, `memory.remember_step()`)
into the pipeline where needed. There is no `prepare` step - a step cannot contribute the tools it
produces to the toolbox of a subsequent completion step - so preparation runs only in
`Agent.generative(...)` and `Agent.from_skill(...)`.

```python
from draive import Agent, AgentMemory

assistant: Agent = Agent.generative(
    agent="support",
    instructions="You are a concise support assistant.",
    memory=AgentMemory.volatile(threads_limit=32),
)
```

With `Agent.steps(...)` the same memory is composed explicitly - recall before the work, remember
after it.

```python
from draive import Agent, AgentMemory, ModelOutput
from draive.multimodal import MultimodalContent
from draive.steps import StepState, step


memory: AgentMemory = AgentMemory.volatile()


@step
async def reply(
    state: StepState,
) -> StepState:
    return state.appending_context(ModelOutput.of(MultimodalContent.of("reply")))


worker: Agent = Agent.steps(
    memory.recall_step(),
    reply,
    memory.remember_step(),
    agent="worker",
)
```

`recall_step()` replaces `StepState.context` with the recalled context, `remember_step()` persists
the current `StepState.context` and leaves state unchanged. Running recall twice within one pipeline
duplicates stored history; that is a composition error. Memory steps use plain recall and remember:
they neither wait for a turn nor see its unfinished work. Use one style per agent - either turns or
plain recall and remember - on its threads.

Memory operations receive the active `AgentThread` - the executing agent's URI together with the
conversation thread identifier - so one memory instance can serve multiple agents and multiple
concurrent conversation threads, as long as the implementation keys stored context by both (the
built-in ones do). Context is stored as the latest snapshot per agent and thread: whatever is
remembered after a turn becomes the next recalled context, exactly as provided, which allows steps
to compact, summarize, or replace the context freely.

The agent part of that key is its URI. An agent created with a name only gets the URI
`agent://<percent-encoded name>`, so it continues its stored threads after a restart. Agents with
the same name which share a memory share their threads as well. To keep them apart, or to rename an
agent without losing its threads, set the URI with `AgentIdentity.of("agent://support", name=...)`.

- `AgentMemory.volatile(...)` keeps threads in-process, optionally seeded with an `initial` context
    for new agent-thread entries, and with optional LRU-like eviction via `threads_limit`. An
    entry's usage is refreshed by `prepare`, `remember`, the end of a turn and `send`, but not by
    `recall`. Entries with unfinished work, queued messages or a running turn are never evicted, so
    the limit is exceeded when there are no others. Intended for local development, tests, and
    single-process deployments.
- `PostgresAgentMemory.instance()` (from `draive.postgres`) persists immutable snapshots, queued
    messages and unfinished turns in PostgreSQL, keyed by executing agent URI and thread; run
    `PostgresAgentMemory.migrate()` to create its schema, see [Postgres](./Postgres.md).
- `AgentMemory(recalling=..., remembering=...)` wraps custom async callables for any other backend;
    each receives the executing `AgentThread`, an optional `preparing=` callable runs before each
    turn, before it is granted, to set up state based on the agent's instructions (it must be
    idempotent per agent and thread), and an optional `turns=` provides turns.

`memory.with_ctx(*state, disposables=...)` binds state and resources to the memory operations. The
disposables are entered for each operation, except waiting for a turn and releasing it, and can be
entered concurrently: by turns of different threads, by a `send` during a turn, by the preparation
of a call waiting for its turn, and by the end of one turn and the start of the next. They have to
support repeated and overlapping use.

Three behavioral notes:

- With turns, work is stored as it happens and a turn which fails or is abandoned keeps it. Without
    turns, context is remembered only when a turn completes and its output stream is fully consumed.
- Memory steps (`recall_step`, `remember_step`) require an `AgentThread` bound in the current
    context and raise `AgentException` otherwise. Agents bind one stamped with their own URI
    automatically; when running memory steps outside an agent, enter a scope with an `AgentThread`
    instance first.
- `preparing=` may return tools (`Sequence[Tool] | None`); see below.

#### Add Turns To A Custom Memory

`with_turns()` gives a memory of your own recall and remember the
[turns](#3-turns-queued-messages-and-unfinished-work) the built-in memories have: one turn at a
time, `send`, `resume` and `discard`.

```python
from typing import Any

from draive import AgentMemory, AgentThread, ModelContext


async def recall(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
    # what your store has for `thread`, in any form, followed by the given context
    return (*await my_store.load(thread), *context)


async def remember(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
    await my_store.save(thread, context)


memory: AgentMemory = AgentMemory(recalling=recall, remembering=remember).with_turns()
```

The history stays in your store, while the queue and unfinished work are kept in the returned
instance, within the process. They are lost when it exits, so create the instance once and reuse it.
So is the record that a provider accepted an answer made of tool output. Implement
`AgentMemoryTurns` as described below when they have to survive.

- `recall` runs when a turn begins. Its `context` holds the messages to answer and, when unfinished
    work is continued, its model outputs and tool results. Return them unchanged at the end, after a
    history in any form: whole, shortened or summarized.
- `remember` gets the whole context of a turn, once, when the turn ends. Messages sent while it runs
    wait for the next turn. When it fails, or another message closes unfinished work, the next turn
    first recalls and remembers that work, then begins. Dropped rejected messages are never passed
    to it.
- `remember` also gets the history without a new turn, from `discard` as well, when a
    [refused answer made of tool output](#rejected-messages) is replaced in it. What it is given has
    to replace what was stored: a store which only appends keeps the refused content. The answer is
    found by the metadata of its parts, so `recall` has to keep them.
- Store all of the context or nothing in `remember`. When it stores and then fails or is cancelled
    before it returns, the next turn gives it the same work once more.
- An answered message is refused only while the recalled history holds it with its `identifier`.
    Otherwise repeating it asks it again. `send` checks only what is queued or unfinished.

#### Provide Turns From A Custom Memory

Pass `turns=AgentMemoryTurns(...)` to `AgentMemory` with all eight callables. Each takes the
executing `AgentThread` first; `thread.execution` identifies the call owning the turn.

| Callable     | Arguments after `thread` | What it does                                                                                                                                              |
| ------------ | ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `acquiring`  | none                     | Waits for the turn and takes it, waiters in order. Raises `AgentThreadBusy` on timeout and `AgentReentrant` when the owner is this call or an outer one.  |
| `releasing`  | none                     | Ends the turn, keeping stored work. Not async, never raises, does nothing for a call which is not the owner.                                              |
| `beginning`  | `message` or `None`      | Stores the message and any queued ones, returns stored context with all unfinished work. Raises `AgentMessageHandled` for an answered message.            |
| `receiving`  | none                     | Takes the queued messages into the turn and returns them.                                                                                                 |
| `recording`  | `*items`                 | Appends model outputs, tool responses and `AgentRequestRejected` to the unfinished work, keeps `AgentRequestAccepted` beside it.                          |
| `finishing`  | `context`                | Stores the context in place of the turn's work. Ends the turn and returns nothing, or, with queued messages, takes them, keeps the turn and returns them. |
| `enqueuing`  | `message`                | Queues a message without waiting for the turn, skipping one already stored. Raises `AgentMailboxFull` at the limit.                                       |
| `discarding` | none                     | Drops the unfinished work, keeping answered work and queued messages. Replaces a refused answer made of tool output.                                      |

`beginning`, `receiving`, `recording`, `finishing` and `discarding` raise `AgentTurnLost` when the
call does not own the turn. Every callable except `acquiring` has to take effect as one atomic step
on the thread.

- `thread.enclosing` holds the `execution` identifiers of the calls this one runs within.
    `acquiring` raises `AgentReentrant` when one of them owns the turn, as waiting for it could not
    end. The built-in memories also follow the waits of other calls and refuse one closing a circle.
- `ModelInput.meta["identifier"]` identifies a repeated message. A message is answered when a final
    output, a `ModelOutput` without tool requests, follows it in the merged context described below.
- `beginning` and `discarding` first move work which already has a final answer into the stored
    context. Messages which follow that answer stay unfinished work.
- `beginning` continues the unfinished work for no message or for one which is part of it. Any other
    message closes the work first, as described in
    [Continue Unfinished Work](#continue-unfinished-work). Store which messages came from the queue,
    they return to its front.
- When a provider rejects a request before any output, the agent records an `AgentRequestRejected`.
    Store it with the other items, but never put it into a context: it is not a part of the
    conversation. When the work to close holds only messages and a rejection, do not close it, drop
    all of it: the messages were [rejected](#rejected-messages). When it also holds a model output,
    close it with each tool response after its last output replaced by an error, and drop the
    messages after that output. Remove the rejection also when the work is continued: it tells only
    how the last attempt ended. A memory which ignores it closes the work as it is, and every later
    request then has the rejected content in it.
- When a provider starts to answer a request following an answer made of tool output, the agent
    records an `AgentRequestAccepted`. It is not a part of a context either, nor of the unfinished
    work: with nothing else stored there is nothing to continue. Keep it when the turn is finished
    or its work closed, dropped or discarded, until the next answer, a model output without tool
    requests, is recorded. It can be recorded again for the same answer, which changes nothing.
- When the work to close or discard has a rejection, but no model output and no acceptance, and the
    last model output of the stored context is an answer made of tool output, replace that answer
    and the tool responses of its round in the stored context too. Fixed outputs telling that a
    request was stopped do not count as the last one.
- A turn started in the background calls `beginning` without a message, as `resume` does. Only the
    built-in memories and `with_turns()` recognize it, as described in
    [Wait For The Answer Or Just Send](#wait-for-the-answer-or-just-send). A `beginning` of your own
    continues the unfinished work instead, once for each message sent that way.
- `beginning` then adds the queued messages to the unfinished work, and the given message after them
    unless it is stored already. When the message is already part of the unfinished work, the queue
    is left alone.

The context `beginning` returns is the stored one with the items of the unfinished work merged into
it, one by one in the order they were stored. The agent merges what it records and receives the same
way:

- A `ModelInput`, a message, goes to the end.
- A `ModelToolResponse` joins the responses to the last output. They form one `ModelInput` directly
    after that output, ahead of any messages which followed it, in the order of the requests and not
    of recording. A response which matches no request still without one is dropped. Requests sharing
    an identifier take one response each.
- A `ModelOutput` goes to the end. The exception is the output of `handling="output"` tools: the
    last output requested tools, and the new one holds only content, with at least one part, and
    every part has the identifier of one of those requests under `"request"` in its `meta`. It goes
    directly after the responses, ahead of the messages, which stay after it unanswered.

#### Let Memory Contribute Tools

`preparing=` can return tools to extend the agent toolbox for the prepared turn, which lets memory
expose its own operations to the model - looking up older context, recording a fact - without the
agent knowing about the backend. Returned tools may close over whatever preparation resolved, so no
extra keying by agent and thread is needed inside them.

```python
from collections.abc import Sequence
from typing import Any

from draive import AgentThread, ModelInstructions, Tool, tool


async def preparing(
    thread: AgentThread,
    instructions: ModelInstructions,
    **extra: Any,
) -> Sequence[Tool]:
    @tool(name="memory_search")
    async def memory_search(query: str) -> str:
        # the tool closes over the prepared turn scope
        return await search_archive(
            query,
            agent_uri=thread.agent_uri,
            thread=thread.identifier,
        )

    return (memory_search,)


# passed as AgentMemory(recalling=..., remembering=..., preparing=preparing)
```

- Prepared tools live for one turn and stay available across all of its tool-calling iterations.
- They are merged into the toolbox passed to the agent and **replace** provided tools using the same
    names, so prefix memory tool names to avoid shadowing agent tools by accident.
- They participate in the toolbox suggestion strategy; with `Toolbox.of(..., suggesting=True)` the
    model may be required to call one of them (Anthropic only suggests it, see
    [Tools](BasicToolsUse.md#4-use-toolbox-for-selection-strategy)).
- Returning `None` or an empty sequence contributes nothing and leaves the toolbox untouched.
- Requests and responses of prepared tools are part of the stored context, so it may reference a
    tool that a later turn no longer offers. Keep tool names stable, or drop those context elements
    before storing.

## 3. Turns, Queued Messages And Unfinished Work

`Agent.generative(...)` and `Agent.from_skill(...)` agents whose memory provides turns - both
built-in memories do - run each `respond` and `resume` as a turn of their thread. This section
applies to them. `AgentMemory.disabled` has no turns, so `send`, `resume` and `discard` raise
`AgentUnsupported` there.

```python
from draive import Agent, AgentMemory

memory: AgentMemory = AgentMemory.volatile()  # create once and reuse it

assistant: Agent = Agent.generative(
    "support",
    instructions="You are a concise support assistant.",
    memory=memory,
)
```

### One Turn At A Time

Only one turn runs for an agent and thread at a time. Other calls wait for it in order, while other
threads and agents are not affected. A call waits up to `turn_timeout` seconds, 600 by default
(`None` removes the limit), then raises `AgentThreadBusy`; nothing of that call is stored.
Instructions are resolved and `preparing=` runs before the turn is granted, so a call which waited
can work with older ones.

Agents calling each other on one thread can end up waiting in a circle: two agents running in
parallel each call the other one. The call which would close the circle raises `AgentReentrant` at
once, and the others go on. This works for agents sharing one memory instance. Separate instances do
not know the waits of each other, there only `turn_timeout` ends the wait. The same goes for a loop
consuming the stream of an agent when a call made inside it reaches that agent through others. A
task started by a tool counts as a part of the call it was started in, even when nothing waits for
it. Only a turn started by a [message sent without waiting](#wait-for-the-answer-or-just-send) does
not.

A turn lasts until its stream ends or is closed, so consume it fully or close it, for example with
`contextlib.aclosing`. Do not call `respond` or `call` for the same thread from inside the loop
consuming one: it waits for the turn the loop holds. `call` without `thread=` meets that thread too.
It takes the thread of the current `AgentThread`, which inside the loop is the one of the consumed
stream, and creates a new one only when there is none. Use `send` there.

Turns are exclusive within one memory instance only, and a built-in memory instance belongs to one
event loop. Use one instance, in one process, for a thread. When two overlap, for example when a new
process starts before the old one has ended, the snapshot stored last replaces the other: the other
turn's answers, and the messages it had taken, are missing from the history, or work both had merged
appears twice.

### Send Messages To A Thread

`send(message)` stores an `AgentMessage` in the queue of its thread and returns without waiting for
an answer. A running turn takes it before its next completion or at its end and answers it in its
own output stream. Without a running turn the message waits for the next `respond` or `resume`.
Nothing is started in the background.

All waiting messages reach the model together. The queue holds up to `queue_limit` messages per
thread, 128 by default (`None` removes the limit); past it `send` raises `AgentMailboxFull`.

A queued message is answered under the thread of the call which takes it: `AgentThread.meta` is that
of this call, not of the sender. Mind it when tools authorize from that metadata.

```python
from uuid import uuid4

from draive import AgentMessage, ctx
from draive.openai import OpenAI, OpenAIResponsesConfig


async with ctx.scope(
    "chat",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    thread = uuid4()
    detail_sent: bool = False
    async for chunk in assistant.respond(AgentMessage.of("Plan a trip to Rome", thread=thread)):
        print(chunk)
        if not detail_sent:  # stands for another request arriving while the agent works
            await assistant.send(AgentMessage.of("I travel with a dog", thread=thread))
            detail_sent = True
```

A stream can therefore hold several answers. Before each one after the first it has a
`ProcessingEvent` named `agent.answer`, with the identifiers of the messages the next answer is for
under `messages` in its `meta`:

```python
from collections.abc import MutableSequence

from draive import AgentMessage, ProcessingEvent
from draive.multimodal import MultimodalContent, MultimodalContentPart


async def answers(message: AgentMessage) -> list[MultimodalContent]:
    received: list[MutableSequence[MultimodalContentPart]] = [[]]
    async for chunk in assistant.respond(message):
        if not isinstance(chunk, ProcessingEvent):
            received[-1].append(chunk)

        elif chunk.event == "agent.answer":
            received.append([])

    return [MultimodalContent.of(*parts) for parts in received]
```

An [agent used as a tool](#6-expose-agents-as-tools) gives a single content, where an empty line
separates the answers instead of the event.

### Continue Unfinished Work

A turn which fails (a model error, a cancellation, the iteration limit) or is abandoned keeps what
it has finished: its messages, complete model outputs and tool responses. Partly streamed output is
not kept. What happens to that work depends on the next call:

- `respond` with the same `AgentMessage` continues it. This is the way to retry: it also adds the
    message when the failure came before it was stored, where `resume` would have nothing to do.
- `resume(thread=...)` continues it without a message and answers queued messages. It emits nothing
    which was stored before, and its stream is empty when there is nothing left to do.
- `respond` with another message closes it and answers only the new message. Content the provider
    [rejected](#rejected-messages) is left out.
- A new message of another agent which
    [does not wait for the answer](#wait-for-the-answer-or-just-send) closes it as well.

Nothing is retried automatically.

`Agent.call(...)` creates a new message every time, so calling it again after a failure closes or
drops the earlier attempt and starts anew.

Closed work stays in the history: its message, the finished model outputs and tool results, an
interruption error for each call without a result, and the fixed text
`[Stopped before this request was answered]`. The model can use those results, but does not go on
with the request. Messages which came from `send` do not get closed, they are queued again and
answered together with the new message.

```python
from uuid import UUID

from draive import AgentMessage, ctx


async def check_status(thread: UUID) -> None:
    # one message for both attempts, so the retry continues the first one
    message: AgentMessage = AgentMessage.of("Check the system status", thread=thread)
    try:
        async for chunk in assistant.respond(message):
            print(chunk)

    except Exception as exc:
        ctx.log_warning("Turn failed, retrying it", exception=exc)
        async for chunk in assistant.respond(message):
            print(chunk)
```

### Rejected Messages

A message or a tool result can be impossible to answer, such as one with an unsupported file, and
every later request holding it would fail as well. When a completion fails with `ModelInputInvalid`
before any output, the next other message leaves out what could be the cause:

- Unfinished work without a model output is dropped. The thread goes on without its messages, they
    do not appear in the history and their number is logged.
- Work with a model output is closed as described above, as the provider accepted everything up to
    its last output. After that output each tool result is replaced in the history with an error
    telling the model that the call finished but its result was refused, and messages are dropped.
    The tool calls stay visible, so the model does not repeat them.
- An answer made of tool output (`handling="output"`, handovers to other agents included) is in the
    history before any provider has seen it. When a request is rejected before a provider has
    accepted any with that answer, the answer and the tool results of its round are replaced in the
    history with such an error as well. The message it answered stays answered. A request counts as
    accepted once the first data of its reply arrives, whatever happens to the rest. Answers of the
    model and everything before them are never changed.

`discard` after a rejected request replaces such an answer in the same way, and drops the rest of
the work.

Mind that:

- Only `ModelInputInvalid` counts. Providers raise it for content which can't be put into a request
    and for a request the service refuses because of its content, such as a corrupt image or a
    prompt which is blocked or too long. Failures of authentication, billing, limits, availability
    or an unknown model close the work. Some services refuse a wrong setting as they refuse content,
    then the messages are dropped as well, unless the adapter knows the error.
- All messages and tool results added since the last accepted output are left out, messages which
    came from `send` included, as nothing tells which one was the cause. Messages which were not in
    the request are kept.
- `respond` with one of the same messages and `resume` still send them again. When they are
    accepted, the history looks as if they had never been rejected. When the attempt fails
    otherwise, its work is closed as described above.
- They are left out whatever the provider rejected. The cause can also be the history, the
    instructions, the settings or the tools, and then the next request fails too.
- Work rejected only after a part of the output was streamed is closed as it is.

### Repeated Messages

Each new `AgentMessage` gets its own `identifier`. Delivering a message with the same identifier
again repeats it instead of adding another one:

- while it is not answered, `respond` continues the work and does not add it twice,
- once it is answered, `respond` raises `AgentMessageHandled`; the answer is in the history and is
    not emitted again,
- `send` of a message which is already stored returns without storing it.

A message whose work was closed was not answered: `respond` or `send` with it asks it again as a new
one. In the history its `identifier` is replaced with `closed_identifier`. A dropped rejected
message is not stored at all, so it is a new one too.

The check looks for the message in the stored history. Compacting or summarizing the history so that
the message is gone ends the protection for it. The identifier is stored in the metadata of the
model input, replacing an `identifier` you put there.

### Interrupted Tool Calls

A turn can stop after the model requested tools and before all of their responses were stored. When
it is continued, each such call is handled depending on its tool:

- A tool whose function uses haiway's `@retry` runs again with the same arguments, and with all of
    its attempts available again.
- A call of any other tool is reported: the model gets an error saying that the call was
    interrupted, may have partly run, and should be checked before repeating it.

`@retry` declares that calling the function again is safe. A call can be interrupted also after its
effect was complete, so a tool with side effects has to be idempotent to use `@retry`, even with a
narrow `catching`. The arguments of `@retry` make no difference to interrupted calls.

A tool which is no longer in the toolbox, and a class of your own implementing `Tool`, are reported.
Calls with a stored response never run again. When another tool of the same round had already
produced the final output (`handling="output"`), the turn ends with that output and the model sees
the report in its next completion.

```python
from draive import retry, tool


@tool
@retry(limit=2, catching=ConnectionError)
async def order_status(order: str) -> str:
    """Read the status of an order."""
    return f"Order {order} is on its way"
```

Put `@tool` above `@retry`: the reverse makes a plain function, which is not a tool. Other
decorators made with `functools.wraps`, like haiway's `@timeout`, can be placed between them; what
they do is repeated too. For a tool streaming its output, an async generator, running again after an
interruption is the only effect of `@retry`: a failing stream is not retried.

When only a part of the work is safe to repeat, put `@retry` on a function doing that part instead
of the tool. An interrupted call is then reported, and the effect is never repeated on its own:

```python
from draive import retry, tool


@retry(limit=2, catching=ConnectionError)
async def recipient_address(customer: str) -> str:
    return await customers.address(customer)  # only reads, safe to repeat


@tool
async def send_email(customer: str, text: str) -> str:
    """Send an email to a customer."""
    await mailbox.send(await recipient_address(customer), text)
    return "The email was sent"
```

### Discard Unfinished Work

`discard(thread=...)` waits for a running turn and drops the unfinished work of the thread, along
with the messages that work had taken, those queued by `send` included. Answered history and still
queued messages are kept.

It is not needed to go on with something else, as another message closes the work or drops rejected
messages. Use `discard` in these cases:

- The work should not stay in the history as a stopped request. Call it before another message
    closes the work, closed work is a part of the history and is not dropped.
- Rejected messages should not wait for another message to be dropped.

```python
from draive import AgentMessage, ModelException


async def reply(message: AgentMessage) -> None:
    try:
        async for chunk in assistant.respond(message):
            print(chunk)

    except ModelException:
        # before another message puts the failed work in the history, refused tool output which was
        # the last answer is replaced there
        await assistant.discard(thread=message.thread)
        raise
```

Unfinished work of a thread nobody returns to stays stored until a turn continues, closes or drops
it or `discard` does.

### Errors

All of them subclass `AgentException`. `resume` raises `AgentUnsupported` when it is called, the
other errors when its stream is consumed. `AgentMemory.supports_turns` tells if a memory provides
turns.

| Error                 | Raised by                      | Meaning                                                           |
| --------------------- | ------------------------------ | ----------------------------------------------------------------- |
| `AgentThreadBusy`     | `respond`, `resume`, `discard` | The turn was not granted in time; nothing of the call was stored. |
| `AgentReentrant`      | `respond`, `resume`, `discard` | The current turn waits for the call, directly or through others.  |
| `AgentMessageHandled` | `respond`                      | The message was already answered; do not retry it.                |
| `AgentMailboxFull`    | `send`                         | The queue of the thread is full.                                  |
| `AgentUnsupported`    | `send`, `resume`, `discard`    | The agent lacks the operation or its memory has no turns.         |
| `AgentTurnLost`       | turn operations of a memory    | The call does not own the turn.                                   |

## 4. Check Content With Guardrails

`Agent.generative(...)` and `Agent.from_skill(...)` accept `guardrails=AgentGuardrails(...)`, which
runs [guardrails](./Basics.md#guardrails) at three points, with and without memory turns:

- `input` - each message of `respond` and `send`, before it is stored or waits for a turn,
- `tools` - each tool result, error results included, before it is stored or passed to the model,
- `output` - each final answer, before the caller receives it and before it is stored.

Only the guardrails given here run. Without the argument nothing is checked, and guardrails bound in
the scope are not picked up. `Agent.steps(...)`, Claude Code and Codex agents do not take it.

```python
from draive import (
    Agent,
    AgentGuardrails,
    GuardrailsModeration,
    GuardrailsPrivacy,
    GuardrailsSafety,
    ctx,
    guardrails_regex_pii_detector,
    tool,
)
from draive.openai import OpenAI, OpenAIResponsesConfig


openai = OpenAI()
personal_data = GuardrailsPrivacy(mode="redacting", detecting=guardrails_regex_pii_detector())
injection = GuardrailsSafety(mode="blocking")
moderation = GuardrailsModeration(
    input_checking=openai.content_moderation,
    input_mode="blocking",
    output_checking=openai.content_moderation,
    output_mode="blocking",
)


@tool(description="Read the latest ticket of the customer")
async def latest_ticket() -> str:
    return "Reported by ann@example.com: the printer is offline"


assistant: Agent = Agent.generative(
    agent="support",
    instructions="You are a concise support assistant.",
    tools=[latest_ticket],
    guardrails=AgentGuardrails(
        input=(personal_data, injection, moderation),
        tools=(personal_data, injection),
        output=(personal_data, moderation),
    ),
)


async with ctx.scope(
    "support",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(openai,),
):
    async for chunk in assistant.call(input="What is the state of my ticket?"):
        print(chunk)
```

### What Happens At Each Point

| Point    | Pass                                    | Block                                                                                                  | Failed check                                              |
| -------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `input`  | The returned content is stored.         | `respond` or `send` raises the exception of the guardrail; nothing is stored, no model is called.      | The same with `GuardrailsFailure`.                        |
| `tools`  | The returned content reaches the model. | The model gets a fixed error in place of the result; the turn goes on.                                 | The same, the error says the result could not be checked. |
| `output` | The returned content is the answer.     | `respond` or `resume` raises the exception of the guardrail; the answer is neither emitted nor stored. | The same with `GuardrailsFailure`.                        |

`recording` mode lets the content through, so it counts as a pass. A failed check, for example when
a backend is down, is not a finding: it stops a message or an answer in `recording` mode too. The
fixed errors say that the tool finished and that the call should not be repeated. They name neither
the rule nor the content.

A repeated message is checked again. When that check stops a message which an earlier attempt
stored, the stored copy stays in the unfinished work: `resume` answers it, unless you `discard` the
work.

The guardrails of a point run one after another in the given order, each on what the previous one
returned. The order therefore decides what a provider sees: list redaction before moderation, and
the moderation backend gets the redacted text. `GuardrailsModeration` checks messages and tool
results as input and answers as output.

A tool with `handling="output"` produces a tool result which is also an answer. It is checked as a
tool result, by the `tools` and then the `output` guardrails. When the check does not pass, it is
not the answer: the model gets the error and can answer another way, unless another tool of the same
round produced the output.

Not checked: instructions, metadata, processing events, reasoning, tool requests with their
arguments, text the model writes beside tool requests, and content stored earlier.

### Held And Streamed Answers

With `output` guardrails an answer is not streamed while the model writes it. It is held until it
was checked, then the caller receives the checked version. This changes the latency of the agent:

- The text of each completion is held until the completion ends, as only then it is known whether it
    is an answer. Text beside tool requests is passed on then, unchecked.
- The output of `handling="output"` tools is held until all tools of the round have ended, with
    `tools` guardrails as well.
- Processing events are never held.

Set `output_streaming=True` to stream everything while it is produced. The caller can then receive
text which is blocked or redacted afterwards: a blocked answer raises after its text was streamed, a
redacted one differs from the stored one without a signal, and a blocked result of a
`handling="output"` tool stays in the stream.

```python
from draive import AgentGuardrails

live: AgentGuardrails = AgentGuardrails(
    output=(moderation,),  # `moderation` as above
    output_streaming=True,
)
```

A redacted answer is stored without the reasoning of the model, which can repeat the original text.

With memory turns, a blocked answer leaves its messages as
[unfinished work](#continue-unfinished-work). A retry asks the model again and can pass, and another
message closes that work. When a turn is interrupted after the caller received an answer and before
it was stored, continuing it gives an answer again.

### Numbered Placeholders

The regex PII detector numbers placeholders within one content, so they can stand for different
values in different messages of one conversation, and the model cannot tell them apart:

```text
"Write to ann@example.com"  is stored as  "Write to [EMAIL_1]"
"Copy bob@example.com"      is stored as  "Copy [EMAIL_1]"
```

The agent never restores them.

### Agents Used As Tools

An [agent used as a tool](#6-expose-agents-as-tools) hands its parent agent what it emitted. Its own
`output` guardrails have checked the answer, but not text beside tool requests, and with
`output_streaming=True` the parent gets blocked and unredacted text as well. The `tools` guardrails
of the parent check all of it, so give the parent the ones it needs.

```python
from draive import Agent, AgentGuardrails, AgentsGroup


researcher: Agent = Agent.generative(
    agent="researcher",
    description="Collects background information",
    instructions="Collect the facts needed for the task.",
    guardrails=AgentGuardrails(output=(personal_data,)),  # `personal_data` as above
)

coordinator: Agent = Agent.generative(
    agent="coordinator",
    instructions="Delegate research first, then answer.",
    tools=[AgentsGroup.of(researcher).as_tool()],
    guardrails=AgentGuardrails(tools=(personal_data,)),
)
```

### Latency And Logs

A point adds the sum of the durations of its guardrails: once per message, once per tool result
(parallel tools are checked concurrently) and once per answer, before it is emitted. Give backends a
timeout, because a check of a tool result or an answer holds the turn.

The agent loop does not log checked content. The exceptions for a message or an answer can carry it
as an attribute (`content` of safety, moderation and quality exceptions). A `GuardrailsFailure` made
from an error of a backend names only the type of that error, as its text can quote the content. The
error is in the `cause` attribute: scopes do not log its text, but code which logs `cause` does.
Scopes opened inside a backend still log their errors with the text. That covers backends of your
own and evaluators which call a model: a failure of that call is logged by the scope of the call.

## 5. Preserve Thread And Metadata

`Agent.call(...)` automatically reuses the current `AgentThread` when present. That allows nested
agent calls to share a logical thread and metadata.

```python
from collections.abc import AsyncGenerator
from uuid import uuid4

from draive import Agent, AgentIdentity, AgentMessage, ctx
from draive.agents import AgentThread
from draive.multimodal import MultimodalContentPart, TextContent
from draive.utils import ProcessingEvent


async def echo(
    message: AgentMessage,
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    context = ctx.state(AgentThread)
    yield TextContent.of(
        f"thread={context.identifier} source={context.meta.get_str('source')}"
    )


agent: Agent = Agent(
    identity=AgentIdentity.of(name="echo"),
    executing=echo,
)


async with ctx.scope(
    "agents.context",
    AgentThread.of(identifier=uuid4(), agent_uri="agent://outer", meta={"source": "outer"}),
):
    stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = agent.call(
        input="hello",
        meta={"request": "nested"},
    )
    async for chunk in stream:
        print(chunk)
```

In practice:

- `thread=` on `call(...)` overrides the current context thread,
- `meta=` is merged with the current `AgentThread.meta`,
- `respond(...)` is useful when you already have a prepared `AgentMessage`.

This matters when agents call other agents. Nested calls inherit the active thread and metadata by
default, which makes it easier to correlate delegation chains in observability and preserve request
context without global state.

## 6. Expose Agents As Tools

`AgentsGroup` lets one agent delegate work to another using the same tool infrastructure used for
regular model tools.

```python
from draive import Agent, AgentsGroup
from draive.multimodal import TextContent
from draive.steps import Step


researcher: Agent = Agent.steps(
    Step.emitting(TextContent.of("Collected facts")),
    agent="researcher",
    description="Collects background information",
)

writer: Agent = Agent.generative(
    agent="writer",
    description="Writes the final response",
    instructions="Delegate research first, then answer clearly.",
    tools=[AgentsGroup.of(researcher).as_tool()],
)
```

The generated tool is named `agent_send` (`agent_<name>_send` for a single agent) and takes:

- `agent`: selected agent name, not present in the tool of a single agent,
- `message`: plain text sent to that agent,
- `answer`: `true` to wait for the answer, `false` to only send the message. It is left out when
    none of the agents has a memory with turns, the call always waits then.

The message goes to the thread of the caller. With a memory with turns, parallel tool calls to one
agent wait for each other, and one which waits longer than `turn_timeout` returns an error to the
model. An agent which reaches itself, directly or through other agents, on the same thread raises
`AgentReentrant`, and so does a call closing a circle of agents waiting for each other. Tools made
with `as_tool()` tell the model in both cases, as a tool error, what happened and what it can do
instead, such as sending the message without waiting.

### Wait For The Answer Or Just Send

The model decides it on each call. Tell it in the instructions when your agents need a rule.

- With `answer` set to `true` the call lasts until the other agent has finished, and returns its
    answer. It fits work whose result the sender needs to go on.
- With `answer` set to `false` the call confirms at once that the message was sent. It fits
    information, and work whose result the sender does not need. The answer stays in the history of
    the receiver and never reaches the sender. An agent which should report back has to send a
    message itself, so let the message say to whom.

A message sent without waiting joins the running turn of the receiver, as one of `Agent.send` does.
When no turn is running, one is started in the background, unlike with `Agent.send`. It
[closes unfinished work](#continue-unfinished-work) left on the thread, as `respond` with another
message does, and answers all waiting messages. When another turn has already taken the message, the
started one does nothing, however the other one ended. One which could not start within
`turn_timeout` leaves the message to the running turn and logs a warning. A failed turn is not
repeated: its work waits for the next message, `respond` or `resume`.

The background turn is not a part of the sender's turn, which ends without waiting for it. It
belongs to the scope in which you called the outermost agent, so its exit waits for the turn, and
cancelling it cancels the turn. A failure is logged with its type and does not reach the sender. The
work stays unfinished in the memory of the receiver.

```python
from draive import Agent, AgentIdentity, AgentMemory, AgentsGroup, ctx
from draive.openai import OpenAI, OpenAIResponsesConfig


memory: AgentMemory = AgentMemory.volatile()
team: AgentsGroup = AgentsGroup.of(
    AgentIdentity.of(name="editor", description="Writes the article"),
    AgentIdentity.of(name="archivist", description="Keeps notes on all decisions"),
)
for name, instructions in (
    ("editor", "Write what you are asked for. Tell the archivist about each decision."),
    ("archivist", "Note what you are told."),
):
    team.bind(
        Agent.generative(
            name,
            instructions=instructions,
            tools=[team.as_tool()],
            memory=memory,
        )
    )

async with ctx.scope(
    "article",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    async for chunk in team.call("editor", input="Write a title for a text about tea"):
        print(chunk)

    # the editor has ended, leaving the scope waits for the archivist
```

Mind that:

- Agents answering each other with new messages could go on without end. After 8 turns started one
    by another the next message is only stored, and the tool says so. It limits the length of a
    chain, not the number of turns: an agent sending to several others starts all of them.
- The turn starts in the process of the sender. Turns are exclusive within one memory instance, so
    do not send to a thread whose turns run in another process.
- When you call an agent inside the loop consuming the stream of another one, the turn belongs to
    the scope in which you called the other one.
- A tool used outside of an agent, in a `Conversation` for example, has no such outer scope. The
    call there lasts until the background turn has ended. When the outermost agent is called without
    any scope, or that scope has already ended, the message is only stored.
- A call interrupted before its confirmation was stored is reported to the model as one which may
    have run, like any other tool. The message may have been delivered by then.

`AgentsGroup` has no `send`, `resume` or `discard`; call those on the agent itself.

Agents are stored once, indexed by their identity URI. Direct `group.call(...)` accepts either a URI
or a name; generated tools select agents by name. Names and URIs must be unique, and a name cannot
match another agent's URI. `AgentsGroup.of(...)` raises `ValueError` for these conflicts. The
`AgentsGroup(agents)` constructor requires a mapping keyed by identity URI.

Pass an `AgentIdentity` to reserve an entry with a placeholder. Calling it raises `AgentUnavailable`
until `group.bind(agent)` supplies an implementation with the same URI. Binding also replaces an
existing concrete agent, including for tools already created from the group. An unknown URI raises
`AgentException`, also when the name matches.

```python
from draive import Agent, AgentIdentity, AgentsGroup, ctx


identity = AgentIdentity.of(name="worker")
group = AgentsGroup.of(identity)
group.bind(Agent.noop(identity))

async with ctx.scope("delegation"):
    async for chunk in group.call("worker", input="Hello"):
        ctx.log_info("Received agent output")
```

Replacement may update the agent's name if it remains unambiguous. Recreate generated tools after
changing names or descriptions to refresh their schemas and descriptions.

You can also expose a single agent directly as a tool when you do not need a group registry.

```python
from draive.tools import Tool


tools: list[Tool] = [
    researcher.as_tool(),
]
```

## 7. Choose Response vs Output Handling

Both `Agent.as_tool(...)` and `AgentsGroup.as_tool(...)` support two delegation modes through the
`handling=` argument.

### `handling="response"`

Use `handling="response"` when the delegated agent result should come back as a normal tool response
and be fed into the caller's model loop.

```python
from draive.tools import Tool


tools: Tool = AgentsGroup.of(researcher).as_tool(handling="response")
```

This behaves like any regular `handling="response"` tool.

Choose this mode when the caller agent should inspect the delegated result and continue its own
reasoning loop.

### `handling="output"`

Use `handling="output"` when the delegated agent should stream final output directly to the user.

```python
from draive.tools import Tool


tools: Tool = AgentsGroup.of(researcher).as_tool(handling="output")
```

This behaves like a `handling="output"` tool. Output chunks from the selected agent are streamed
immediately, and the tool still finishes by returning a `ModelToolResponse` with
`handling="output"`.

The tool is named `agent_handover` (`agent_<name>_handover` for a single agent). It has no `answer`
argument, as the answer of the selected agent becomes the final one.

Choose this mode when delegation should feel like a transfer of control rather than a background
lookup.

## 8. Typical Multi-Agent Pattern

```python
from draive import Agent, AgentsGroup


researcher: Agent = Agent.generative(
    agent="researcher",
    description="Finds facts and prepares structured findings",
    instructions="Gather only the information needed for the task.",
)

reviewer: Agent = Agent.generative(
    agent="reviewer",
    description="Checks output for completeness and correctness",
    instructions="Review the provided answer and suggest corrections.",
)

coordinator: Agent = Agent.generative(
    agent="coordinator",
    description="Routes tasks between specialized agents",
    instructions=(
        "Use `agent_send` to delegate work to the specialized agents. "
        "Combine their results into one final answer."
    ),
    tools=[AgentsGroup.of(researcher, reviewer).as_tool()],
)
```

This pattern works well when:

- one model-facing agent orchestrates the workflow,
- specialized agents have narrow responsibilities,
- you want delegation without introducing a separate orchestration framework.

Keep the specialized agents narrow. `AgentsGroup` is most useful when each delegated agent has a
clear role and the coordinator can select among them by name from the generated tool schema.

## 9. When To Use Each API

- Prefer `Agent.steps(...)` for deterministic pipelines, typed artifacts, and explicit control.
- Try `Agent.generative(...)` for prompt-first, tool-aware model agents.
- Use `Agent.from_skill(...)` to turn a lazy `Skill` into a model-backed agent. It reads nothing
    when created, loads the skill instructions at the start of every turn (a turn fails when they
    can't be loaded or verified) and reads the bundled resources on request - see
    [Skills](./Skills.md).
- Expose one concrete agent via `Agent.as_tool(...)` when a model should call it directly.
- Delegate using `AgentsGroup.as_tool(handling="response")` when the caller should continue
    reasoning after delegation.
- Delegate using `AgentsGroup.as_tool(handling="output")` when the delegated agent should take over
    visible output.

By default `Agent.generative(...)` keeps no history between requests; pass `memory=` when prior
turns should be recalled.

## 10. Public Types

The public agents API exported from `draive` includes:

- `Agent`
- `AgentDiscarding`
- `AgentException`
- `AgentExecuting`
- `AgentGuardrail`
- `AgentGuardrails`
- `AgentIdentity`
- `AgentMailboxFull`
- `AgentMemory`
- `AgentMemoryTurns`
- `AgentMessage`
- `AgentMessageHandled`
- `AgentReentrant`
- `AgentRequestAccepted`
- `AgentRequestRejected`
- `AgentResuming`
- `AgentSending`
- `AgentThread`
- `AgentThreadBusy`
- `AgentTurnLost`
- `AgentUnavailable`
- `AgentUnsupported`
- `AgentsGroup`
- `ProcessingEvent`

The memory protocols are exported from `draive.agents` only:

- `AgentMemoryPreparing`
- `AgentMemoryRecalling`
- `AgentMemoryRemembering`
- `AgentMemoryAcquiring`
- `AgentMemoryReleasing`
- `AgentMemoryBeginning`
- `AgentMemoryReceiving`
- `AgentMemoryRecording`
- `AgentMemoryFinishing`
- `AgentMemoryEnqueuing`
- `AgentMemoryDiscarding`
