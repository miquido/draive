# Agents

An `Agent` is a reusable async worker. It takes multimodal input and streams content and
`ProcessingEvent`s. It can call tools, keep a history per conversation, and be given to other agents
as a tool. It builds on `Step`, `GenerativeModel`, `Toolbox` and `MultimodalContent`.

An agent is immutable, not a conversation object. History lives in its
[memory](#keep-context-between-turns). Three terms appear throughout:

- **Identity** (`AgentIdentity`): the agent's `uri`, `name`, `description` and `meta`.
- **Message** (`AgentMessage`): one prepared input, with `thread`, `created`, `content`, `meta` and
    `identifier`.
- **Thread**: a conversation identifier shared by nested agent calls. The scoped `AgentThread` state
    holds it, together with `agent_uri`, the URI of the agent currently executing, and `meta`.

## Build A Generative Agent

`Agent.generative(...)` calls the configured `GenerativeModel.completion(...)` and runs its tools.

```python
from draive import Agent, ctx, load_env, tool
from draive.openai import OpenAI, OpenAIResponsesConfig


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
    async for chunk in assistant.call(input="Check the current system status"):
        print(chunk)
```

`call(...)` creates an `AgentMessage` from raw input. When you already have a message, or need to
keep it to [retry](#retry-a-failed-turn), use `respond(message)`. Create one with
`AgentMessage.of("Please help")`.

The stream has only content and `ProcessingEvent`s. Reasoning, tool requests and tool responses are
left out.

### How The Loop Works

For each call, the agent:

1. converts the incoming message into `ModelInput`,
1. takes messages [sent to the thread](#send-messages-to-a-thread) meanwhile, before each
    completion,
1. calls `GenerativeModel.completion(...)`,
1. runs any requested tools through `Toolbox.handle(...)` and adds their `ModelToolResponse`s to the
    model context,
1. repeats until the model gives a final answer and no sent message waits.

A tool with `handling="output"` can stream visible output directly and end the loop early.

`Agent.generative(max_iterations=...)` bounds the loop: 32 by default, `None` removes the limit.
`Agent.from_skill(...)` always uses the default. Completions answering sent messages count too. An
agent which keeps requesting tools past the limit fails with an `AgentException`. Conversations are
bounded the same way (`Conversation.completion(max_iterations=...)`) and fail with a
`ConversationException`.

## Keep Context Between Turns

By default an agent keeps nothing between requests. Pass `memory=` to `Agent.generative(...)` or
`Agent.from_skill(...)` to keep the history. You can also use the higher level conversation APIs, or
provide the context yourself.

```python
from draive import Agent, AgentMemory

memory: AgentMemory = AgentMemory.volatile()  # create once and reuse it

assistant: Agent = Agent.generative(
    "support",
    instructions="You are a concise support assistant.",
    memory=memory,
)
```

A conversation is identified by its thread. Pass the same `thread=` to continue it. Without it, a
call made outside of an agent starts a new conversation:

```python
from uuid import UUID, uuid4

from draive import ctx
from draive.openai import OpenAI, OpenAIResponsesConfig


thread: UUID = uuid4()

async with ctx.scope(
    "chat",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    for question in ("My name is Ann", "What is my name?"):
        async for chunk in assistant.call(thread=thread, input=question):
            print(chunk)
```

- `AgentMemory.volatile(...)` keeps threads in the process. It is meant for local development, tests
    and single-process deployments. `initial=` seeds new threads, and `threads_limit=`
    [evicts old ones](#volatile-memory-eviction).
- `PostgresAgentMemory.instance()` from `draive.postgres` stores history, queued messages and
    unfinished work in PostgreSQL. Run `PostgresAgentMemory.migrate()` to create its schema, see
    [Postgres](./Postgres.md).
- For any other store, [write your own memory](./AgentMemory.md).

History is stored per agent URI and thread. An agent created with only a name gets the URI
`agent://<percent-encoded name>`, so it continues its threads after a restart. Agents with the same
name which share a memory also share their threads. To keep them apart, or to rename an agent
without losing its threads, set the URI: `AgentIdentity.of("agent://support", name=...)`.

## Turns

With a memory which provides turns, as both built-in ones do, each `respond` and `resume` of an
agent made with `generative` or `from_skill` is a turn of its thread. This section is about such
agents. Others raise `AgentUnsupported` from `send`, `resume` and `discard`, see [Errors](#errors).

The rules of a turn:

- Only one turn runs for an agent and thread at a time. Other calls wait for it in order. Other
    threads and agents are not affected.
- A call waits up to `turn_timeout` seconds, 600 by default (`None` removes the limit). Then it
    raises `AgentThreadBusy`, and nothing of that call is stored.
- A turn lasts until its stream ends or is closed. Consume it fully or close it, for example with
    `contextlib.aclosing`.
- Do not call `respond` or `call` for the same thread from inside the loop consuming its stream. The
    call would wait for the turn the loop holds. `call` without `thread=` uses that thread too,
    because it takes the current `AgentThread`. Use `send` there.
- Use one memory instance, in one process, for a thread. See
    [Several Processes On One Thread](#several-processes-on-one-thread).

Agents which call each other can wait in a circle. The call which would close it raises
`AgentReentrant`, see [Agents Waiting In A Circle](#agents-waiting-in-a-circle).

### Retry A Failed Turn

A turn fails on a model error, a cancellation or the iteration limit, or is abandoned. It keeps what
it finished: its messages, complete model outputs and tool responses. Partly streamed output is not
kept. Nothing is retried automatically. The next call decides what happens to that work:

- `respond` with the **same** `AgentMessage` continues it. This is the way to retry. It also adds
    the message when the failure came before it was stored, where `resume` would have nothing to do.
    When it raises `AgentMessageHandled`, the message was answered already and only messages sent
    meanwhile can be left: continue those with `resume`.
- `resume(thread=...)` continues it without a new message and answers queued messages. It emits
    nothing which was stored before. Its stream is empty when nothing is left to do.
- `respond` with **another** message closes the work. It answers the new message and those queued by
    `send`, not the closed request. So does a message of another agent which
    [does not wait for the answer](#wait-for-the-answer-or-just-send).
    [Rejected content](#rejected-content) is left out.

`Agent.call(...)` creates a new message every time. Calling it again on the same thread after a
failure closes the earlier attempt and starts anew.

Closed work stays in the history: its message, the finished model outputs and tool results, an
interruption error for each call without a result, and the fixed text
`[Stopped before this request was answered]`. The model can use those results, but does not go on
with that request. Messages which came from `send` are not closed. They are queued again and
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

Delivering a message again never adds it twice, see [Repeated Messages](#repeated-messages).

### Send Messages To A Thread

`send(message)` stores a message in the queue of its thread and returns without waiting for an
answer. A running turn takes it before its next completion or at its end, and answers it in its own
output stream. Without a running turn the message waits for the next `respond` or `resume`; `send`
starts nothing.

All waiting messages reach the model together. The queue holds up to `queue_limit` messages per
thread, 128 by default (`None` removes the limit). Past it `send` raises `AgentMailboxFull`.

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

So one stream can hold several answers. Before each one after the first comes a `ProcessingEvent`
named `agent.answer`. Its `meta` lists under `messages` the identifiers of the messages the next
answer is for.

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

An [agent used as a tool](#use-agents-as-tools) gives a single content instead, where an empty line
separates the answers.

### Interrupted Tool Calls

A turn can stop after the model requested tools and before all responses were stored. When the turn
is continued, each call without a response depends on its tool:

- A tool whose function uses haiway's `@retry` **runs again** with the same arguments, with all of
    its attempts available.
- A call of any other tool is **reported**: the model gets an error saying that the call was
    interrupted, may have partly run, and should be checked before repeating it.

`@retry` declares that calling the function again is safe. A call can be interrupted after its
effect was complete, so a tool with side effects has to be idempotent to use `@retry`, even with a
narrow `catching`. The arguments of `@retry` make no difference to interrupted calls.

When only a part of the work is safe to repeat, put `@retry` on a function doing that part, not on
the tool. An interrupted call is then reported, and the effect is never repeated on its own.

```python
from draive import retry, tool

# `orders`, `customers` and `mailbox` stand for your own clients


@tool
@retry(limit=2, catching=ConnectionError)
async def order_status(order: str) -> str:
    """Read the status of an order."""
    return await orders.status(order)  # only reads, the whole tool is safe to repeat


@retry(limit=2, catching=ConnectionError)
async def recipient_address(customer: str) -> str:
    return await customers.address(customer)  # only reads, safe to repeat


@tool
async def send_email(customer: str, text: str) -> str:
    """Send an email to a customer."""
    await mailbox.send(await recipient_address(customer), text)
    return "The email was sent"
```

Also:

- Put `@tool` above `@retry`. The reverse makes a plain function, which is not a tool.
- Other decorators made with `functools.wraps`, like haiway's `@timeout`, can go between them. What
    they do is repeated too.
- For a tool which streams its output (an async generator), rerunning after an interruption is the
    only effect of `@retry`. A failing stream is not retried.
- A tool which is no longer in the toolbox, and a class of your own implementing `Tool`, are
    reported.
- Calls with a stored response never run again.
- When another tool of the same round had already produced the final output (`handling="output"`),
    the turn ends with that output. The model sees the report in its next completion.

### Rejected Content

A message or a tool result can be impossible to answer, such as one with an unsupported file, and
every later request holding it would fail too. When a completion fails with `ModelInputInvalid`
before any output, you have these options:

- **Send another message.** The agent leaves out what could be the cause. Work without a model
    output is dropped. Otherwise the tool results added since the last model output are replaced
    with an error, and messages added since are dropped. The tool calls stay visible, so the model
    does not repeat them.
- **`respond` with the same message, or `resume`.** The content is sent again unchanged.
- **[`discard`](#discard-unfinished-work).** It drops the work.

Another message and `discard` also replace a `handling="output"` result which was the last answer,
if no provider had accepted it.

The cause can also be the instructions, the settings, the tools or older history, such as a message
closed after an outage, before any provider had accepted it. Then the next request fails as well:
correct the settings, or go on in a new thread. The full rules are in
[Rules For Rejected Content](#rules-for-rejected-content).

### Discard Unfinished Work

`discard(thread=...)` waits for a running turn and drops the unfinished work of the thread,
including the messages that work had taken, those queued by `send` too. Answered history and still
queued messages are kept.

You do not need it to go on with something else, as another message closes the work or leaves out
rejected content. Use it when:

- the work should not stay in the history as a stopped request. Call it before another message
    closes the work: closed work is a part of the history and is not dropped.
- you want rejected messages dropped at once, not when the next message arrives.

After a rejected request, `discard` also replaces a
[refused answer made of tool output](#rules-for-rejected-content).

```python
from draive import AgentMessage, ModelException


async def reply(message: AgentMessage) -> None:
    try:
        async for chunk in assistant.respond(message):
            print(chunk)

    except ModelException:
        # the failed work does not stay in the history as a stopped request, and a refused tool
        # output which was the last answer is replaced there
        await assistant.discard(thread=message.thread)
        raise
```

Unfinished work of a thread nobody returns to stays stored until a turn continues, closes or drops
it, or `discard` does.

### Errors

All of them subclass `AgentException`. `resume` raises `AgentUnsupported` when it is called; the
other errors are raised when its stream is consumed.

| Error                 | Raised by                      | Meaning                                                           |
| --------------------- | ------------------------------ | ----------------------------------------------------------------- |
| `AgentThreadBusy`     | `respond`, `resume`, `discard` | The turn was not granted in time; nothing of the call was stored. |
| `AgentReentrant`      | `respond`, `resume`, `discard` | The current turn waits for the call, directly or through others.  |
| `AgentMessageHandled` | `respond`                      | The message was already answered; do not retry it.                |
| `AgentMailboxFull`    | `send`                         | The queue of the thread is full.                                  |
| `AgentUnsupported`    | `send`, `resume`, `discard`    | The agent lacks the operation or its memory has no turns.         |
| `AgentTurnLost`       | turn operations of a memory    | The call does not own the turn.                                   |

`AgentUnsupported` is raised by agents whose memory has no turns (`AgentMemory.supports_turns` tells
it), such as the default `AgentMemory.disabled`, by `Agent.steps(...)`, Claude Code and Codex
agents, `Agent.noop(...)`, and by an `Agent(identity, executing)` built without `sending=`,
`resuming=` and `discarding=`.

## Use Agents As Tools

Call `agent.as_tool()` to give one agent to another as a tool. `AgentsGroup` puts several agents
into one tool, and the model picks one by name.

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
    # for a single agent without a group: tools=[researcher.as_tool()]
)
```

Keep each specialized agent narrow, so the coordinator can pick one by name from the tool schema.

The tool of a group is named `agent_send`, the tool of one agent `agent_<name>_send`. It takes:

- `agent`: the selected agent name. The tool of a single agent does not have it.
- `message`: plain text sent to that agent.
- `answer`: `true` to wait for the answer, `false` to only send the message. It is left out when
    none of the agents has a memory with turns; the call always waits then.

The message goes to the thread of the caller. With a memory with turns, parallel tool calls to one
agent wait for each other. One which waits longer than `turn_timeout` returns an error to the model.
An agent which reaches itself on the same thread, directly or through others, raises
`AgentReentrant`, as does a call closing a [circle of waiting agents](#agents-waiting-in-a-circle).
In both cases, busy or reentrant, the tool tells the model what happened and what it can do instead,
such as sending the message without waiting.

### Wait For The Answer Or Just Send

The model decides this on each call. Tell it in the instructions when your agents need a rule.

- With `answer` set to `true` the call lasts until the other agent has finished, and returns its
    answer. Use it for work whose result the sender needs to go on.
- With `answer` set to `false` the call confirms at once that the message was sent. Use it for
    information, and for work whose result the sender does not need. The answer stays in the history
    of the receiver and never reaches the sender. An agent which should report back has to send a
    message itself, so let the message say to whom.

A message sent without waiting joins the running turn of the receiver, as with `Agent.send`. When no
turn is running, one is started in the background, unlike with `Agent.send`. That turn
[closes unfinished work](#retry-a-failed-turn) of the thread and answers all waiting messages. The
sender's turn ends without waiting for it. A failure is only logged, and nothing repeats it. See
[Background Turns](#background-turns) for the details.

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

### Hand Over The Answer

`as_tool(handling=...)` of an agent or a group sets what happens to the answer:

- `handling="response"` (default): the answer is a normal tool response. The calling agent reads it
    and continues its own loop.
- `handling="output"`: the selected agent takes over. Its output chunks are streamed to the caller
    immediately and become the final answer. The tool still ends by returning a `ModelToolResponse`
    with `handling="output"`.

For example, `AgentsGroup.of(researcher, reviewer).as_tool(handling="output")`.

The handover tool is named `agent_handover` (`agent_<name>_handover` for a single agent). It has no
`answer` argument, as the answer of the selected agent is the final one.

### Bind Agents Of A Group Later

A group stores agents by identity URI. `group.call(...)` accepts a URI or a name; generated tools
select by name. Names and URIs must be unique, or `AgentsGroup.of(...)` raises `ValueError`. Do not
name an agent with the URI of another one, `group.call(...)` looks for a URI first. The
`AgentsGroup(agents)` constructor takes a mapping keyed by identity URI.

Pass an `AgentIdentity` to reserve an entry, so agents can refer to each other before they exist, as
in the [editor and archivist example](#wait-for-the-answer-or-just-send). Calling it raises
`AgentUnavailable` until `group.bind(agent)` supplies an agent with the same URI. `bind` can also
replace an existing agent, including for tools already created from the group. An unknown URI raises
`AgentException`, also when the name matches. The replacement may rename the agent if the name stays
unambiguous. Recreate generated tools after changing names or descriptions to refresh their schemas
and descriptions.

A group has no `send`, `resume` or `discard`. Call those on the agent itself.

## Check Content With Guardrails

`Agent.generative(...)` and `Agent.from_skill(...)` accept `guardrails=AgentGuardrails(...)`, which
runs [guardrails](./Basics.md#guardrails) at three points, with and without memory turns:

- `input`: each message of `respond` and `send`, before it is stored or waits for a turn,
- `tools`: each tool result, error results included, before it is stored or passed to the model,
- `output`: each final answer, before the caller receives it and before it is stored.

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

| Point    | Pass                                    | Block                                                                                                  | Failed check                                              |
| -------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `input`  | The returned content is stored.         | `respond` or `send` raises the exception of the guardrail; nothing is stored, no model is called.      | The same with `GuardrailsFailure`.                        |
| `tools`  | The returned content reaches the model. | The model gets a fixed error in place of the result; the turn goes on.                                 | The same, the error says the result could not be checked. |
| `output` | The returned content is the answer.     | `respond` or `resume` raises the exception of the guardrail; the answer is neither emitted nor stored. | The same with `GuardrailsFailure`.                        |

- `recording` mode lets content through, so it counts as a pass. A failed check, for example when a
    backend is down, is not a finding: it stops a message or an answer in `recording` mode too.
- The fixed errors say that the tool finished and that the call should not be repeated. They name
    neither the rule nor the content.
- The guardrails of a point run one after another in the given order, each on what the previous one
    returned. So the order decides what a provider sees: list redaction before moderation, and the
    moderation backend gets the redacted text.
- `GuardrailsModeration` checks messages and tool results as input and answers as output.
- A `handling="output"` tool produces a tool result which is also an answer. The `tools` and then
    the `output` guardrails check it as a tool result. When the check does not pass, it is not the
    answer: the model gets the error and can answer another way, unless another tool of the same
    round produced the output.
- A repeated message is checked again. When that check stops a message which an earlier attempt
    stored, the stored copy stays in the unfinished work: `resume` answers it, unless you `discard`
    the work.

Not checked: instructions, metadata, processing events, reasoning, tool requests with their
arguments, text the model writes beside tool requests, and content stored earlier.

The regex PII detector [numbers placeholders per content](#numbered-placeholders), and the agent
never restores them. Guardrails also add [latency and can affect logs](#guardrail-latency-and-logs).

### Held And Streamed Answers

With `output` guardrails an answer is not streamed while the model writes it. It is held until it
was checked, then the caller receives the checked version:

- The text of each completion is held until the completion ends, as only then it is known whether it
    is an answer. Text beside tool requests is passed on then, unchecked.
- The output of `handling="output"` tools is held until all tools of the round have ended, with
    `tools` guardrails as well.
- Processing events are never held.

A redacted answer is stored without the reasoning of the model, which can repeat the original text.

Set `AgentGuardrails(..., output_streaming=True)` to stream everything while it is produced. The
caller can then receive text which is blocked or redacted afterwards: a blocked answer raises after
its text was streamed, a redacted one differs from the stored one without a signal, and a blocked
result of a `handling="output"` tool stays in the stream.

With memory turns, a blocked answer leaves its messages as [unfinished work](#retry-a-failed-turn).
A retry asks the model again and can pass, and another message closes that work. When a turn is
interrupted after the caller received an answer and before it was stored, continuing it gives an
answer again.

### Guardrails Across Agents

An [agent used as a tool](#use-agents-as-tools) hands its parent what it emitted. Its own `output`
guardrails have checked the answer, but not text beside tool requests, and with
`output_streaming=True` the parent also gets blocked and unredacted text. The `tools` guardrails of
the parent check all of it, so give the parent the ones it needs.

## Build An Agent From Steps

Use `Agent.steps(...)` to expose a `Step` pipeline as an agent. It suits deterministic orchestration
and typed state updates.

```python
from collections.abc import AsyncGenerator

from draive import Agent, ProcessingEvent, ctx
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

async with ctx.scope("agents.step"):
    async for chunk in worker.call(input="Please help"):
        print(chunk)
```

The agent puts the incoming message, with its metadata, into the pipeline context as one
`ModelInput`. It runs your steps as one `Step.sequence(...)` and streams it. Reasoning, tool request
and tool response chunks are dropped, so callers see only content and `ProcessingEvent`s.

A step-backed agent does not know what its steps use, so it has no `send`, `resume` or `discard` and
applies no memory by itself. To keep history, add
[memory steps](./AgentMemory.md#use-memory-steps-in-a-pipeline).

## Thread And Metadata

`Agent.call(...)` reuses the current `AgentThread` when there is one and creates a new thread
otherwise. Nested agent calls therefore share the thread and its metadata, which helps to correlate
delegation chains in observability and to keep request context without global state.

- `thread=` of `call(...)` overrides the thread of the context.
- `meta=` is merged with the current `AgentThread.meta`.

```python
from collections.abc import AsyncGenerator
from uuid import uuid4

from draive import Agent, AgentIdentity, AgentMessage, AgentThread, ProcessingEvent, ctx
from draive.multimodal import MultimodalContentPart, TextContent


async def echo(
    message: AgentMessage,
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    context = ctx.state(AgentThread)
    yield TextContent.of(f"thread={context.identifier} source={context.meta.get_str('source')}")


agent: Agent = Agent(
    identity=AgentIdentity.of(name="echo"),
    executing=echo,
)


async with ctx.scope(
    "agents.context",
    AgentThread.of(identifier=uuid4(), agent_uri="agent://outer", meta={"source": "outer"}),
):
    async for chunk in agent.call(input="hello", meta={"request": "nested"}):
        print(chunk)
```

This also shows the lowest level: an `Agent` wraps an identity and an executor (`AgentExecuting`),
an async generator from an `AgentMessage` to content parts and `ProcessingEvent`s. It runs the
executor inside a scoped agent context and streams its output.

## Choose An API

| You want                                                    | Use                                        |
| ----------------------------------------------------------- | ------------------------------------------ |
| A deterministic pipeline, typed artifacts, explicit control | `Agent.steps(...)`                         |
| A prompt-first, tool-aware model agent                      | `Agent.generative(...)`                    |
| An agent from a lazy `Skill`                                | `Agent.from_skill(...)`                    |
| One agent as a tool of a model                              | `Agent.as_tool(...)`                       |
| Delegation, then the caller goes on reasoning               | `AgentsGroup.as_tool(handling="response")` |
| Delegation where the other agent takes over the output      | `AgentsGroup.as_tool(handling="output")`   |

`Agent.from_skill(...)` reads nothing when created. It loads the skill instructions at the start of
every turn (a turn fails when they can't be loaded or verified) and reads the bundled resources on
request, see [Skills](./Skills.md).

## Details

Rare rules. You can skip this section until you need one.

### Agents Waiting In A Circle

Agents calling each other on one thread can wait in a circle, for example when two agents running in
parallel each call the other one. The call which would close the circle raises `AgentReentrant` at
once, and the others go on.

- This works for agents sharing one memory instance. Separate instances do not know each other's
    waits; there only `turn_timeout` ends the wait.
- Only `turn_timeout` also ends the wait when a call made inside the loop consuming the stream of an
    agent reaches that agent through others.
- A task started by a tool counts as a part of the call it was started in, even when nothing waits
    for it. A turn started by a [message sent without waiting](#background-turns) does not.

### Several Processes On One Thread

Turns are exclusive within one memory instance only, and a built-in memory instance belongs to one
event loop. When two instances overlap, for example when a new process starts before the old one has
ended, the snapshot stored last replaces the other. The other turn's answers, and the messages it
had taken, are then missing from the history, or work both had merged appears twice.

### Waiting Calls And Instructions

Instructions are resolved and `preparing=` runs before the turn is granted. A call which waited can
therefore work with older ones.

### Volatile Memory Eviction

With `threads_limit`, the least recently used agent and thread entry is evicted, with its history.
`prepare`, `remember`, the end of a turn and `send` refresh an entry's use; `recall` does not.
Entries with unfinished work, queued messages or a running turn are never evicted, so the limit is
exceeded when there are no others.

### Rules For Rejected Content

These rules apply when a completion fails with `ModelInputInvalid` before any output. The next
**other** message leaves out what could be the cause:

- Unfinished work without a model output is dropped. The thread goes on without its messages: they
    do not appear in the history, and their number is logged.
- Work with a model output is [closed](#retry-a-failed-turn), as the provider accepted everything up
    to its last output. After that output each tool result is replaced in the history with an error
    telling the model that the call finished but its result was refused, and messages are dropped.
    The tool calls stay visible, so the model does not repeat them.
- An answer made of tool output (`handling="output"`, handovers to other agents included) is in the
    history before any provider has seen it. When a request is rejected before a provider has
    accepted any with that answer, the answer and the tool results of its round are replaced in the
    history with such an error as well. The message it answered stays answered.
- A request counts as accepted once the first data of its reply arrives, whatever happens to the
    rest. Answers of the model and everything before them are never changed.

`discard` after a rejected request replaces such an answer in the same way, and drops the rest of
the work.

Mind that:

- Only `ModelInputInvalid` counts. Providers raise it for content which can't be put into a request
    and for a request the service refuses because of its content, such as a corrupt image, or a
    prompt which is blocked or too long. Failures of authentication, billing, limits, availability
    or an unknown model just close the work. Some services refuse a wrong setting as they refuse
    content; then the messages are dropped too, unless the adapter knows the error.
- All messages and tool results added since the last accepted output are left out, messages which
    came from `send` included, as nothing tells which one was the cause. Messages which were not in
    the request are kept.
- `respond` with one of the same messages, and `resume`, send them again. When they are accepted,
    the history looks as if they had never been rejected. When the attempt fails otherwise, its work
    is closed as usual.
- Everything added since the last accepted output is left out, whichever part of the request the
    provider rejected.
- Work rejected only after a part of the output was streamed is closed as it is.

### Repeated Messages

Each new `AgentMessage` gets its own `identifier`. Delivering a message with the same identifier
again repeats it instead of adding another one:

- while it is not answered, `respond` continues the work and does not add it twice,
- once it is answered, `respond` raises `AgentMessageHandled`; the answer is in the history and is
    not emitted again,
- `send` of a message which is already stored returns without storing it.

A message whose work was closed was not answered: `respond` or `send` with it asks it again as a new
one, and in the history its `identifier` is replaced with `closed_identifier`. A dropped rejected
message is not stored at all, so it is new as well.

The check looks for the message in the stored history. Compacting or summarizing the history so that
the message is gone ends the protection for it. The identifier is stored in the metadata of the
model input, replacing an `identifier` you put there.

### Background Turns

A turn started by a [message sent without waiting](#wait-for-the-answer-or-just-send):

- does nothing when another turn has already taken the message, however that one ended,
- leaves the message to the running turn and logs a warning when it could not start within
    `turn_timeout`,
- is not repeated when it fails. The failure is logged with its type and does not reach the sender.
    The work stays unfinished in the memory of the receiver, for the next message, `respond` or
    `resume`.

This holds for the built-in memories and `with_turns()`. Turns of your own differ, see
[Begin, Close And Discard](./AgentMemory.md#begin-close-and-discard).

Where it runs:

- It belongs to the scope in which you called the outermost agent. Its exit waits for the turn, and
    cancelling it cancels the turn.
- When you call an agent inside the loop consuming the stream of another one, the turn belongs to
    the scope in which you called the other one.
- A tool used outside of an agent, in a `Conversation` for example, has no such outer scope. The
    call there lasts until the background turn has ended.
- When the outermost agent is called without any scope, or that scope has already ended, the message
    is only stored.
- It starts in the process of the sender. Turns are exclusive within one memory instance, so do not
    send to a thread whose turns run in another process.

Also:

- Agents answering each other with new messages could go on without end. After 8 turns started one
    by another the next message is only stored, and the tool says so. This limits the length of a
    chain, not the number of turns: an agent sending to several others starts all of them.
- A call interrupted before its confirmation was stored is reported to the model as one which may
    have run, like any other tool. The message may have been delivered by then.

### Numbered Placeholders

The regex PII detector numbers placeholders within one content. They can stand for different values
in different messages of one conversation, and the model cannot tell them apart:

```text
"Write to ann@example.com"  is stored as  "Write to [EMAIL_1]"
"Copy bob@example.com"      is stored as  "Copy [EMAIL_1]"
```

### Guardrail Latency And Logs

A guardrail point adds the sum of the durations of its guardrails: once per message, once per tool
result (parallel tools are checked concurrently) and once per answer, before it is emitted. Give
backends a timeout, because a check of a tool result or an answer holds the turn.

The agent loop does not log checked content. The exceptions for a message or an answer can carry it
as an attribute (`content` of safety, moderation and quality exceptions). A `GuardrailsFailure` made
from an error of a backend names only the type of that error, as its text can quote the content. The
error is in the `cause` attribute: scopes do not log its text, but code which logs `cause` does.
Scopes opened inside a backend still log their errors with the text. That covers backends of your
own and evaluators which call a model: a failure of that call is logged by the scope of the call.

## Public Types

Exported from `draive`: `Agent`, `AgentsGroup`, `AgentIdentity`, `AgentMessage`, `AgentThread`,
`AgentExecuting`, `AgentSending`, `AgentResuming`, `AgentDiscarding`, `AgentGuardrail`,
`AgentGuardrails`, `AgentMemory`, `AgentMemoryTurns`, `AgentRequestRejected`,
`AgentRequestAccepted`, `ProcessingEvent`, and the errors `AgentException`, `AgentThreadBusy`,
`AgentReentrant`, `AgentMessageHandled`, `AgentMailboxFull`, `AgentUnsupported`, `AgentUnavailable`,
`AgentTurnLost`.

The memory protocols are exported from `draive.agents` only: `AgentMemoryPreparing`,
`AgentMemoryRecalling`, `AgentMemoryRemembering`, `AgentMemoryAcquiring`, `AgentMemoryReleasing`,
`AgentMemoryBeginning`, `AgentMemoryReceiving`, `AgentMemoryRecording`, `AgentMemoryFinishing`,
`AgentMemoryEnqueuing` and `AgentMemoryDiscarding`.
