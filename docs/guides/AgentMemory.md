# Agent Memory

This page is for writing a memory of your own. To use a built-in one, see
[Keep Context Between Turns](./Agents.md#keep-context-between-turns).

`Agent.generative(...)` and `Agent.from_skill(...)` call `memory.prepare` before each turn. They
then use [turns](./Agents.md#turns) when the memory provides them, as the built-in ones do, and
plain `recall` and `remember` otherwise. The default `AgentMemory.disabled` keeps context for one
turn only.

## Recall And Remember

`AgentMemory(recalling=..., remembering=...)` wraps your async callables for any store:

- `recall` returns the context for the new turn: typically the stored history followed by the
    context it was given.
- `remember` stores the context of the finished turn.
- An optional `preparing=` runs before each turn, before the turn is granted. It can set up state
    from the agent's instructions, so it must be idempotent per agent and thread. It can also
    [contribute tools](#let-memory-contribute-tools).
- An optional `turns=` [provides turns](#provide-turns-from-a-custom-memory).

Each operation receives the `AgentThread`: the URI of the executing agent (`agent_uri`) and the
thread `identifier`. Key the stored context by both, then one memory can serve many agents and
threads. The built-in memories do.

Context is stored as the latest snapshot per agent and thread. Whatever is remembered after a turn
is the next recalled context, exactly as provided, so you can compact, summarize or replace it
freely.

With turns, work is stored as it happens, and a turn which fails or is abandoned keeps it. Without
turns, context is remembered only when a turn completes and its output stream is fully consumed.

## Use Memory Steps In A Pipeline

`Agent.steps(...)` applies no memory implicitly. Add the memory steps to the pipeline: recall before
the work, remember after it.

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

- `recall_step()` replaces `StepState.context` with the recalled context. Running it twice in one
    pipeline duplicates the stored history, which is a composition error.
- `remember_step()` stores the current `StepState.context` and leaves the state unchanged.
- Memory steps use plain recall and remember. They neither wait for a turn nor see its unfinished
    work. Use one style on a thread: turns, or plain recall and remember.
- Both need an `AgentThread` bound in the current context, or they raise `AgentException`. Agents
    bind one with their own URI. To run the steps outside an agent, enter a scope with an
    `AgentThread` first.
- There is no `prepare` step, as a step cannot add the tools it produces to the toolbox of a later
    completion step. Preparation runs only in `Agent.generative(...)` and `Agent.from_skill(...)`.

## Bind State And Resources

`memory.with_ctx(*state, disposables=...)` binds state and resources to the memory operations. The
disposables are entered for each operation, except waiting for a turn and releasing it. They can be
entered concurrently: by turns of different threads, by a `send` during a turn, by the preparation
of a call waiting for its turn, and by the end of one turn and the start of the next. They have to
support repeated and overlapping use.

## Add Turns With `with_turns`

`with_turns()` gives your own recall and remember the [turns](./Agents.md#turns) of the built-in
memories: one turn at a time, `send`, `resume` and `discard`.

```python
from collections.abc import MutableMapping
from typing import Any
from uuid import UUID

from draive import AgentMemory, AgentThread, ModelContext


store: MutableMapping[tuple[str, UUID], ModelContext] = {}  # stands for your database


async def recall(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
    # the stored history, followed by the given context
    return (*store.get((thread.agent_uri, thread.identifier), ()), *context)


async def remember(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
    store[(thread.agent_uri, thread.identifier)] = context


memory: AgentMemory = AgentMemory(recalling=recall, remembering=remember).with_turns()
```

The history stays in your store. The queue, unfinished work and the record that a provider accepted
an answer made of tool output are kept in the returned instance, within the process. They are lost
when it exits, so create the instance once and reuse it.
[Provide turns yourself](#provide-turns-from-a-custom-memory) when they have to survive.

What your callables have to do:

- `recall` runs when a turn begins. Its `context` holds the messages to answer and, when unfinished
    work is continued, its model outputs and tool results. Return them unchanged at the end, after a
    history in any form: whole, shortened or summarized.
- `remember` gets the whole context of a turn, once, when the turn ends. Messages sent while
    `remember` runs wait for the next turn, those sent earlier are answered in this one. When it
    fails, or another message closes unfinished work, the next turn first recalls and remembers that
    work, then begins. Dropped rejected messages are never passed to it.
- Store all of the context or nothing in `remember`. When it stores and then fails or is cancelled
    before it returns, the next turn gives it the same work once more.
- `remember` also gets the history without a new turn, from `discard` as well, when a
    [refused answer made of tool output](./Agents.md#rules-for-rejected-content) is replaced in it.
    `discard` first calls `recall` with an empty context for that, which has to return the history
    alone. What `remember` is given has to replace what was stored: a store which only appends keeps
    the refused content. The answer is found by the metadata of its parts, so `recall` has to keep
    them.
- An [answered message is refused](./Agents.md#repeated-messages) only while the recalled history
    holds it with its `identifier`. Otherwise repeating it asks it again. `send` checks only what is
    queued or unfinished.

## Provide Turns From A Custom Memory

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

The docstrings of the protocols in `draive.agents`, `AgentMemoryBeginning` first of all, are the
full contract. They give the exact metadata of closed messages and outputs, and of replaced
responses. The sections below explain the rules.

### Ownership And Repeated Messages

- `thread.enclosing` holds the `execution` identifiers of the calls this one runs within.
    `acquiring` raises `AgentReentrant` when one of them owns the turn, as waiting for it could not
    end. The built-in memories also follow the waits of other calls and refuse one closing a circle.
- `ModelInput.meta["identifier"]` identifies a repeated message. A message is answered when a final
    output, a `ModelOutput` without tool requests, follows it in the
    [merged context](#merged-context).

### Begin, Close And Discard

- `beginning` and `discarding` first move work which already has a final answer into the stored
    context. Messages which follow that answer stay unfinished work.
- `beginning` continues the unfinished work when it gets no message, or one which is part of it. Any
    other message closes the work first, as described in
    [Retry A Failed Turn](./Agents.md#retry-a-failed-turn). Store which messages came from the
    queue: they return to its front.
- `beginning` then adds the queued messages to the unfinished work, and the given message after them
    unless it is stored already. When the message is already part of the unfinished work, the queue
    is left alone.
- A turn started in the background calls `beginning` without a message, as `resume` does. Only the
    built-in memories and `with_turns()` recognize it, as described in
    [Background Turns](./Agents.md#background-turns). A `beginning` of your own continues the
    unfinished work instead, once for each message sent that way.

### Rejected And Accepted Requests

- When a provider rejects a request before any output, the agent records an `AgentRequestRejected`.
    Store it with the other items, but never put it into a context: it is not a part of the
    conversation. Remove it also when the work is continued: it tells only how the last attempt
    ended. A memory which ignores it closes the work as it is, and every later request then has the
    rejected content in it.
- When the work to close holds only messages and a rejection, do not close it, drop all of it: the
    messages were [rejected](./Agents.md#rules-for-rejected-content). When it also holds a model
    output, close it with each tool response after its last output replaced by an error, and drop
    the messages after that output.
- When a provider starts to answer a request following an answer made of tool output, the agent
    records an `AgentRequestAccepted`. It is not a part of a context either, nor of the unfinished
    work: with nothing else stored there is nothing to continue. Keep it when the turn is finished
    or its work closed, dropped or discarded, until the next answer, a model output without tool
    requests, is recorded. It can be recorded again for the same answer, which changes nothing.
- When the work to close or discard has a rejection, but no model output and no acceptance, and the
    last model output of the stored context is an answer made of tool output, replace that answer
    and the tool responses of its round in the stored context too. Fixed outputs telling that a
    request was stopped do not count as the last one.

### Merged Context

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

## Let Memory Contribute Tools

`preparing=` can return tools which extend the agent toolbox for the prepared turn. This lets memory
expose its own operations to the model, such as looking up older context or recording a fact,
without the agent knowing about the backend. The tools can close over whatever preparation resolved,
so they need no extra keying by agent and thread.

```python
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from draive import AgentThread, ModelInstructions, Tool, tool


async def search_archive(query: str, *, agent_uri: str, thread: UUID) -> str:
    return "nothing found"  # stands for your search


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
- They are merged into the toolbox of the agent and **replace** provided tools using the same names,
    so prefix memory tool names to avoid shadowing agent tools by accident.
- They participate in the toolbox suggestion strategy. With `Toolbox.of(..., suggesting=True)` the
    model may be required to call one of them (Anthropic only suggests it, see
    [Tools](BasicToolsUse.md#4-use-toolbox-for-selection-strategy)).
- Returning `None` or an empty sequence contributes nothing and leaves the toolbox untouched.
- Their requests and responses are part of the stored context, so it may reference a tool which a
    later turn no longer offers. Keep tool names stable, or drop those context elements before
    storing.
