# Workflows - steps, agents, conversation, resources, guardrails

All names import from `draive` unless noted. Every provider-facing call needs a model in scope
(a provider's config state + its `disposables`, see `generation.md`); tests inject
`GenerativeModel(generating=fake)` with `fake(*, instructions, tools, context, output, **extra)`
returning an async iterable of chunks.

## Steps - `Step`, `StepState`

`StepState` is immutable: `context` (`ModelContext`) + `artifacts` (typed `State` values stored by
class name, or by keyword key). `Step` transforms it and streams output chunks. Composition returns
a new `Step`; nothing runs until you execute it inside `ctx.scope`.

```python
class Counter(State):
    n: int = 0

@step                                              # plain StepState -> StepState coroutine
async def bump(state: StepState) -> StepState:
    n = state.get(Counter, default=Counter()).n
    return state.updating_artifacts(Counter(n=n + 1))

async def below_three(state: StepState, iteration: int) -> bool:
    return state.get(Counter, default=Counter()).n < 3

pipeline = Step.emitting("hi") >> Step.loop(bump, condition=below_three)   # >> == .then == sequence

content = await pipeline.run()              # MultimodalContent of all emitted parts
state = await pipeline.process()            # final StepState
state.get(Counter, required=True)           # also key="name"; default=...
async for chunk in pipeline.stream(): ...   # output chunks only (no state)
```

Model driven branching - describe the steps with meta, the scope `DecisionModel` picks one:

```python
support = Step.generating_completion(instructions="Help.").with_meta(
    name="support", description="Problems with an existing product"
)
sales = Step.generating_completion(instructions="Answer.").with_meta(name="sales")
router = Step.route("What is the user asking about?", support, sales)   # input= overrides the context
# needs a DecisionModel in scope (Gemini()/Ollama()/SystemOne()) or
# DecisionModel(generating=generate_completion_decisions); fakes: DecisionModel(generating=fn)
```

Execution args: `run/process/stream(context=(), /, *artifacts, **keyed_artifacts)` or a ready
`StepState`. Artifacts given in one call must have unique keys (`ValueError`).

Builders (classmethods): `Step.sequence(*steps)`, `Step.loop(*steps, condition=, max_iterations=32)`
(condition is `async (state, iteration) -> bool`), `Step.concurrent(*steps, merge=)` (`merge` is
`async (branches: Iterable[StepState]) -> StepState`), `Step.selection(async (state) -> Step)`,
`Step.route(criteria, *steps, input=)` (the scope `DecisionModel` picks one step, offered by the
meta `name`/`description` set with `step.with_meta(name=, description=)`; no implicit fallback to
completions - bind a backend; a missing/repeated name raises `ValueError` when built, an unknown
answer raises `StepException`; wrapping `with_*` modifiers keep meta, `sequence`/`then` do not),
`Step.emitting(...)`, `Step.updating_artifacts/removing_artifacts`, `Step.appending_input/output`,
`Step.appending_context/replacing_context/mutating_context`,
`Step.preserving_state/restoring_state`, `Step.generating_completion(instructions=, tools=, input=,
output=)` (one model call), `Step.looping_completion(instructions=, tools=, input=, output=,
max_iterations=32)` (model + tool loop), `Step.handling_tools(tools)`,
`Step.decoding_artifact(Report)` (decode structured output into an artifact; request it with
`output=Report` on the completion).

Modifiers (instance methods, all return a `Step`; all but `with_meta` keep the step meta):
`with_meta(name=, description=)` (describes the step, `Step.meta`), `with_ctx(*state, disposables=)`,
`with_retry(limit=1, delay=, catching=)`, `with_fallback(step, catching=)`, `with_timeout(seconds)`,
`with_condition(bool | async pred, alternative=step)`, `with_isolated_context`,
`with_volatile_context()`, `with_volatile_tools()`, `with_suppressed_output()`,
`with_context_evaluation(...)`, `with_output_evaluation(...)`.

Failures carry the state they happened with (`exc.state`):

| Exception | When |
| --- | --- |
| `StepException` | loop / `looping_completion` exceeds `max_iterations`, decoding fails, evaluation fails with `raise_on_failure`, `Step.route` answered with an unknown step |
| `StepTimeout` | `with_timeout` exceeded (`exc.timeout`); time the consumer spends between chunks is not counted |
| `StepRetriesExhausted` | retried step still failing (`exc.attempts`; last error is `__cause__`) |

Gotchas:
- `max_iterations=None` disables the loop limit; `< 1` raises `ValueError`.
- A retried step restarts from the *original* input state (partial state is discarded) but chunks
  already emitted cannot be retracted. Errors not matched by `catching` are raised unchanged.
- Close a stream you stop consuming early (`ctx.closing`); leaving it to the GC finalizes it in
  the wrong context.
- Type custom callbacks with `StepExecuting`, `StepMerging`, `StepSelecting`, `StepProcessing`,
  `StepDecisionInputPreparing` (exported from `draive`/`draive.steps`).

## Agents - `Agent`, `AgentsGroup`, `AgentMemory`

`Agent` is an immutable wrapper: identity (`AgentIdentity`: `uri`, `name`, `description`, `meta`)
+ an executor `AgentMessage -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]`. It holds
no conversation; state lives in `AgentMemory` and the scoped `AgentThread`.

```python
worker = Agent.steps(                                # deterministic pipeline
    memory.recall_step(), reply_step, memory.remember_step(),
    agent="worker", description="Does X",            # str name or AgentIdentity
)
assistant = Agent.generative(                        # model + tools loop
    agent="support", description="...", instructions="...",   # str | Template
    tools=[some_tool], memory=AgentMemory.volatile(threads_limit=32),
    output="auto", max_iterations=32,
)
skilled = Agent.from_skill(skill, tools=..., memory=...)      # a lazy Skill (`generation.md`)

async with ctx.scope("app", *model_state):
    async for chunk in assistant.call(input="Hi", thread=thread_uuid):   # thread/meta optional
        ...
    # or with a prepared message: assistant.respond(AgentMessage.of("Hi", thread=uuid))
```

- `Agent.steps` seeds the context with the message as one `ModelInput`, runs the steps as a
  sequence and drops reasoning and tool request/response chunks - callers only see content and
  `ProcessingEvent`s. It applies **no** memory implicitly.
- `Agent.generative` / `from_skill` call `memory.prepare` and use memory turns themselves
  (`recall`/`remember` for a memory without turns); a
  tool-requesting model past `max_iterations` raises `AgentException`. `from_skill` loads the
  skill's instructions at the start of every turn.
- `call` reuses the active `AgentThread` (nested calls share the thread, `meta` is merged);
  `AgentThread.of(identifier, *, agent_uri=, meta=)` - both identifier and `agent_uri` are
  required. `Agent.noop(identity)` is a placeholder implementation.

### Guardrails of generative and skill agents

`Agent.generative` / `from_skill` take `guardrails=AgentGuardrails(input=(...), tools=(...),
output=(...))`, ordered guardrails States (see Guardrails below), each getting what the previous one
returned - put redaction before moderation. Not for `Agent.steps`, Claude Code or Codex. Without it
nothing is checked; States bound in the scope are not picked up.

- `input` (`respond`/`send`, before storing) and `output` (final answer, before emitting and
  storing): a block raises the kind exception, a broken backend `GuardrailsFailure` in any mode.
  A blocked answer stays unfinished work: retry it or go on with another message.
- `tools` (each result): a block or failed check gives the model a fixed error, the turn goes on.
  `handling="output"` results run `tools` then `output` and are handled the same way.
- With `output` guardrails completions are held until they end and answers until checked;
  `output_streaming=True` streams live, so the caller may receive blocked or unredacted text.
  Output of `handling="output"` tools is also held when there are `tools` guardrails. Events are
  never held. Instructions, metadata, events, reasoning, tool requests, text beside them and stored
  content are not checked.
- Regex PII placeholders (`[EMAIL_1]`) are numbered per content and never restored by the agent.
- An agent used as a tool hands the parent what it emitted, text beside tool requests unchecked:
  set the parent's `tools`.

### Turns, send, resume, discard

For `generative`/`from_skill` agents with a memory providing turns (`volatile`, Postgres):

- One turn per agent and thread; other `respond`/`resume`/`discard` wait in order, up to
  `turn_timeout` (600 s) -> `AgentThreadBusy`. The turn is held until the stream ends or is closed;
  never run `respond` or `call` (which without `thread=` takes the current thread) on the same
  thread inside its own consuming loop, use `send`.
- `await agent.send(AgentMessage.of(..., thread=t))` queues (`queue_limit` 128 ->
  `AgentMailboxFull`); the running turn takes it before its next completion or at its end, else
  the next `respond`/`resume`. No background task. A stream with several answers has a
  `ProcessingEvent` `"agent.answer"` (`meta["messages"]`: identifiers) before each after the first.
- Failed, cancelled and abandoned turns keep finished messages, outputs and tool responses.
  `agent.resume(thread=t)` continues them (emits nothing stored before; empty when done), and so
  does `respond` with the same `AgentMessage`. Another message closes them: they stay in the history
  as a stopped request and only the new message is answered (with `send` ones the work had taken).
  `await agent.discard(thread=t)` drops them (queued messages and answered history stay).
- `ModelInputInvalid` before any output of a completion: `resume` and the same message retry the
  work unchanged. Another message leaves out what was added since the last accepted output.
  - Work of messages only is dropped. `send` ones go too and are not in the history.
  - Work with a model output is closed. Tool results after its last output are replaced with an
    error, and messages after it are dropped.
  - An answer made of tool output (`handling="output"`, handovers) is replaced in the history the
    same way when a request is refused before a provider accepted any with it (the first reply
    data). `discard` does that too.
- `call` makes a new message each time. Retry with `respond` and the same `AgentMessage`; `resume`
  does nothing when the failure came before the message was stored.
  Same `identifier` again: not added twice; once answered -> `AgentMessageHandled` (protection ends
  if compaction removes the message).
- Interrupted tool calls are reported to the model; those of a tool with haiway's `@retry` below
  `@tool` run again. The call may have completed already, so a tool with side effects has to be
  idempotent to use `@retry`, even with a narrow `catching`.
- Agent tools: parallel calls to one agent wait for each other; reaching itself on the thread ->
  `AgentReentrant`. `send`/`resume`/`discard` raise `AgentUnsupported` for `Agent.steps`, Claude
  Code, Codex and memories without turns (`disabled`).
- Exclusive within one memory instance only: one instance and process per thread, otherwise the
  last stored snapshot replaces the other. Use a thread through turns or plain recall/remember, not
  both.

### AgentMemory

Context is stored as an immutable full snapshot per `(agent_uri, thread)`; latest wins, and
whatever is remembered becomes the next recalled context verbatim, so steps may compact or replace
context freely. Concurrent plain remembers on one thread are last-writer-wins. Memories with
turns also store queued messages and unfinished work.

Contract (all receive the `AgentThread`, plus `**extra`):
- `prepare(thread, instructions) -> Sequence[Tool] | None` - runs before each turn, must be
  idempotent per thread; returned tools live for that turn and replace same-named agent tools.
- `recall(thread, context) -> ModelContext` - gets the full turn context so far, returns stored
  history + it.
- `remember(thread, context) -> None` - persists the context produced by the turn.

```python
AgentMemory.volatile(initial=(), threads_limit=None, queue_limit=128, turn_timeout=600.0)
# in-process; LRU keeps entries with pending work or a running turn, even beyond threads_limit
AgentMemory(recalling=..., remembering=..., preparing=None, turns=None)   # custom backend
memory.with_turns(queue_limit=128, turn_timeout=600.0)   # adds in-process turns to a custom one:
# recall must end with the given context unchanged; remember gets each turn once, and the history
# alone when a refused answer is replaced in it: always replace what is stored, do not append
memory.with_ctx(SomeState(), disposables=(client(),))   # disposables are entered concurrently
AgentMemory.disabled                                          # default: context lives for one turn
```
Memory is keyed by `agent_uri`, by default `agent://<percent-encoded name>`: history is found after
a restart, and same-named agents sharing a memory share threads. Renaming an agent loses them unless
its URI is kept with `AgentIdentity.of(uri="agent://support", name=...)`.
Protocols `AgentMemoryPreparing/Recalling/Remembering` and the turn ones (`AgentMemoryAcquiring`,
`...Releasing/Beginning/Receiving/Recording/Finishing/Enqueuing/Discarding`) import from
`draive.agents`; `AgentMemoryTurns` (all eight) also from `draive`. `recording` also takes
`AgentRequestRejected` and `AgentRequestAccepted` (from `draive`): store them, never put them into a
context. Postgres:
`PostgresAgentMemory.instance(queue_limit=128, turn_timeout=600.0)` from `draive.postgres`; run
`migrate()` before a new version starts. Do not run agents with a bound `PostgresConnection` in a
transaction or shared with their tools - bind the pool only.

Memory steps (`recall_step(**extra)`, `remember_step(**extra)`) need an `AgentThread` in scope
(agents bind one; otherwise `AgentException`). Gotchas:
- Recalling twice in one pipeline duplicates history. There is no `prepare_step` - preparation (and
  memory-contributed tools) only works in `generative`/`from_skill`.
- Without turns, remember happens only after the output stream is fully consumed; abandoned or
  failed turns are not persisted.
- Requests/responses of memory-provided tools are stored in the context - keep tool names stable.

### Delegation

```python
group = AgentsGroup.of(researcher, reviewer)          # *Agent | AgentIdentity; unique, distinct names and URIs (ValueError)
coordinator = Agent.generative(
    agent="coordinator", instructions="Delegate research, then answer.",
    tools=[group.as_tool()],                          # tool `agent_send(agent, message, answer: bool)`
)
researcher.as_tool(handling="output")                 # single agent as tool; name=/description=/meta=
async for chunk in group.call("researcher", input="..."): ...   # name or URI
```

`handling="response"` (default) feeds the result back to the caller's loop; `"output"` streams the
delegate's output straight to the user (tool `agent_handover(agent, message)`, always waits). With
`answer=false` the model only sends: the message joins the receiver's running turn or starts one in
the background, owned by the scope the outermost agent was called in; the answer stays in the
receiver's history. A started turn closes unfinished work of the receiver, does nothing when another
turn already took the message, and is never retried automatically. The argument exists only when a
receiver has a memory with turns, or is still a placeholder at the time the tool is created. An
`AgentIdentity` in the group is a placeholder: calling it
raises `AgentUnavailable` until `group.bind(agent)` (same URI; unknown URI -> `AgentException`).
Recreate generated tools after renaming agents.

## Conversation

```python
async with ctx.scope("chat", *model_state):
    stream = Conversation.completion(          # classmethod; or Conversation().completion(...)
        instructions="...",                    # str | Template
        message="Hi",                          # Multimodal | Template
        tools=[a_tool],                        # Toolbox | Iterable[Tool]
        memory=ConversationMemory.volatile(),  # or Sequence[ConversationTurn] (read-only history)
        max_iterations=32,                     # tool rounds limit, None disables it
    )
    async for chunk in stream: ...             # content parts, reasoning chunks, ConversationEvent
```

- Output chunk is `MultimodalContentPart | ModelReasoningChunk | ConversationEvent` (tool
  requests/responses/events arrive as `ConversationEvent`). The tool loop is capped by `max_iterations`
  (32 by default, `None` disables it, `< 1` raises `ValueError`) -> `ConversationException`.
- `ConversationMemory(fetching=, recalling=, remembering=)`: `fetch(pagination)` pages of
  `ConversationUserTurn`/`ConversationAssistantTurn`, `recall(pagination=None) -> ModelContext`,
  `remember(*turns)` (a user + assistant turn is stored per completion). `.disabled` is the
  default, `.constant(turns)` replays fixed history and ignores writes, `.volatile()` accumulates
  in-process and supports no pagination tokens.
- Realtime: `RealtimeConversation.prepare(instructions=, tools=, memory=, output="auto")` returns
  an async context manager yielding a `RealtimeConversationSession` (needs a realtime model):

```python
async with RealtimeConversation.prepare(instructions="...") as session:
    await session.write(TextContent.of("Hello"))   # ConversationInputChunk
    async for chunk in session.reader(): ...       # loops until the session errors/closes
    # also session.read(), session.writer(input_stream)
```

## Resources

Addressed by URI. `ResourceReference.of(uri, name=, description=, mime_type=)` points at one;
`ResourceContent.of(bytes | base64 str, mime_type=)` holds data (`to_bytes()`, `to_data_uri()`;
`to_str()` is a markdown placeholder, not the decoded text); `Resource.of(content, uri=,
mime_type=)` binds uri + content (or a collection of references for a directory), read back as
`resource.resource`; `resource.reference` derives the reference.

`ResourcesRepository` (State, wire it in scope) delegates to four replaceable functions:

```python
ResourcesRepository(
    list_fetching=..., fetching=..., uploading=..., deleting=...,   # ResourceListFetching etc.
)
res = await ResourcesRepository.fetch("https://x/y", required=False)   # Resource | None
await ResourcesRepository.fetch(ref, default=fallback)                  # or required=True (raises ResourceMissing)
await ResourcesRepository.upload(Resource.of(b"..", uri=..., mime_type="text/plain"))   # -> Meta
await ResourcesRepository.fetch_list(pagination=None)                   # Paginated[ResourceReference]
await ResourcesRepository.delete(res)
```

The default repository speaks HTTP(S) only (`ResourceUnresolveable` for other schemes) and has no
listing (`fetch_list` raises `NotImplementedError`). Uploading a `Resource` that holds references
raises `ResourceCorrupted`. Errors: `ResourceException` > `ResourceMissing`, `ResourceCorrupted`,
`ResourceInaccessible`, `ResourceUnresolveable`.

Resource templates declare an RFC 6570 URI and resolve through an async function:

```python
@resource(uri_template="https://api.example.com/{org}/issues/{issue_id}{?state}")
async def issue(org: str, issue_id: int, state: str = "open") -> ResourceContent:
    return ResourceContent.of(f"{org}#{issue_id}".encode(), mime_type="text/plain")

res = await issue.resolve(org="acme", issue_id=1)                       # -> Resource
res = await issue.resolve_from_uri("https://api.example.com/acme/issues/1?state=closed")
issue.matches_uri(uri)   # bool, no resolving; issue.available (availability_check=)
```

Every template variable must match an argument by name or `Alias`, else `ValueError` at declaration;
values from a URI are coerced to the annotated types. `@resource` also takes `mime_type=`, `name=`,
`description=`, `availability_check=`, `meta=`. Matching is strict: variables span one non-empty
segment, traversal (`..`), control chars and (for templates without `{?...}`) undeclared query
parameters are refused - use it as the guard before fetching. A failing resolver surfaces as
`ResourceCorrupted`. `URITemplate.of(...)` (`expand`, `match`, `variables`) works standalone.

## Guardrails

Four State-backed checks, each a `statemethod` (call on the class with the instance in scope, or
on an instance), all accept `Multimodal` and `**extra`. Every State requires a mode (moderation one
per direction): `blocking` raises on a violation, `recording` only records it, `redacting` (safety,
privacy) hands onward redacted content and raises on a violation it cannot redact. A class call with
no State bound raises `ContextStateMissing`.

| State | Call | Raises when enforcing |
| --- | --- | --- |
| `GuardrailsModeration(input_checking=, input_mode=, output_checking=, output_mode=)` | `check_input(c)`, `check_output(c)` -> `GuardrailsAssessment` | `GuardrailsInputModerationException` / `GuardrailsOutputModerationException` |
| `GuardrailsQualityVerification.of(evaluator, mode=)` | `verify(c)` -> `GuardrailsAssessment` | `GuardrailsQualityException` |
| `GuardrailsSafety(mode=, sanitization=)` | `sanitize(c)` -> `GuardrailsProtectedContent` | `GuardrailsSafetyException` |
| `GuardrailsPrivacy(mode=, detecting=)` | `protect(c)` -> `GuardrailsProtectedContent` | `GuardrailsPrivacyException` |

- `GuardrailsAssessment`: `findings` by rule id, `.violations` / `.near_misses` (each with
  `score: GuardrailsScore | None` - `value`, `threshold`, `worse`), `meta`.
  `GuardrailsProtectedContent`: `.content` (use this onward), `.assessment`, `.restore`
  (`await restore(content)`; `None` outside redacting mode or with nothing to restore).
- Exceptions carry `.violations` (by rule id), `.meta` and `.content` (no content on
  `GuardrailsPrivacyException`). A broken backend raises `GuardrailsFailure` (`.cause`) in every
  mode. All derive `GuardrailsException`.
- A backend never raises to signal a violation - it returns it. Moderation and quality backends
  return a `GuardrailsAssessment`; safety and privacy backends (`GuardrailsRedacting`) return
  `GuardrailsRedaction` or `GuardrailsUnredactable`.

```python
async def no_bad_words(content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
    if "bad" in content.to_str():
        return GuardrailsAssessment(findings={"bad_word": GuardrailsViolation(score=None)})

    return GuardrailsAssessment(findings={})

async with ctx.scope(
    "moderation",
    GuardrailsModeration(
        input_checking=no_bad_words,
        input_mode="blocking",
        output_checking=no_bad_words,
        output_mode="recording",
    ),
):
    await GuardrailsModeration.check_input(user_text)  # raises on a violation
```

- Provider clients register no guardrails State: bind `OpenAI.content_moderation`,
  `Mistral.content_verification` or `Bedrock.content_input_verification` /
  `content_output_verification` of a client entered as a disposable. The Bedrock methods need
  `BedrockInputGuardrailsConfig` / `BedrockOutputGuardrailsConfig` (`guardrail_identifier`,
  `guardrail_version`) bound in the scope or passed as `config=`.
- `GuardrailsSafety(mode=...)` defaults to `guardrails_regex_sanitizer()` whose rules target prompt
  injection (ignore-instructions, system-prompt exfiltration, role override, encoded instructions),
  not generic PII/secrets. Custom rules:
  `guardrails_regex_sanitizer(rules=(RegexSanitizationRule(identifier=, pattern=re.compile(..),
  mask="***" | None, validator=None),))` - `mask=None` cannot be redacted; identifiers must be
  unique. Masks apply only in redacting mode. `text/*` file parts are checked like text (and
  masked in redacting mode), read as UTF-8: a text file declaring another charset than UTF-8/ASCII
  or not valid UTF-8 fails the check. Visible artifacts (e.g. structured MCP results) are checked
  string by string, keys included, and never masked: a match blocks in blocking and redacting
  mode. Hidden artifacts, images, audio, other files and links pass unchecked. Rules match a folded copy (invisible format characters dropped, space separators
  and tabs as one space, digits of every script as ASCII, dashes as `-`, other characters NFKC;
  superscripts, circled numbers and fractions kept; line breaks, look-alike letters of other
  scripts and combining marks not mapped). Validators get the copy; masks replace the whole
  original characters.
- `guardrails_regex_pii_detector()` finds emails, phones, cards (12-19 digits, Luhn) and IBANs
  (mod-97) as `pii:email|phone|card|iban`, replaces them with `[EMAIL_1]`-style placeholders and
  restores them, matching the same folded copy as the safety rules. Any non-text part fails the
  check. A card or IBAN failing its check is a near miss and doesn't stop the phone check (`+44 20 7946 0958` is redacted as a phone); a valid card or
  IBAN next to other digits or words is still found. Placeholders are numbered per call: restore
  only content derived from the same protected result, and not into automatically rendered or
  fetched output (e.g. links) unless intended, as restoring puts personal data back.
- Near misses are recorded, never enforced: OpenAI/Mistral scores at or above `near_miss_floor` on
  their moderation configs (off unless set), validator-rejected safety matches, cards/IBANs
  failing their check, and Bedrock entries with action `NONE` which are `detected` (detect mode) or
  content filters rated LOW/MEDIUM/HIGH confidence and let through by the filter strength. Bedrock
  violations are `BLOCKED`/`ANONYMIZED` entries (or the guardrail, when it intervened with none).
  Requests use `outputScope="FULL"`, which per AWS does not apply to word filters and regexes, so
  those are near misses only in detect mode. Matched text is never read.
- Telemetry: `guardrails.verdicts`, `guardrails.violations`, `guardrails.near_misses` counters and
  `guardrails.violation`, `guardrails.near_miss` events - rule ids and scores, never content.
- `GuardrailsQualityVerification.of(...)` takes a prepared evaluator or evaluator scenario
  (`providers-and-data.md`); an errored evaluation is a `GuardrailsFailure`, not a quality verdict.
- Guardrails are explicit calls - nothing in steps/conversation invokes them, and agents only run
  those passed as `guardrails=` to `Agent.generative` / `from_skill`. Otherwise call `check_input`
  before and `check_output` after the model.
