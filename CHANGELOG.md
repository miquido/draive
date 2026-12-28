# Changelog

## 0.128.0

### Breaking

- `PostgresVectorIndex` raises `ValueError` instead of `AssertionError` for a non-positive
    `mmr_multiplier`, an `attribute` that is neither a path nor a function, and a `score_threshold`
    given without a `query`.
- `SurrealConversationMemory` rejects the legacy offset pagination tokens, `"0"` included, with
    `ValueError`.
- `SurrealSessionContext.__aexit__` and `SurrealTransactionContext.__aexit__` return `bool | None`
    and take their arguments positional-only, as `contextlib.AbstractAsyncContextManager` does;
    implementations returning `None` still conform.
- `ModelOutputLimit.max_output_tokens` is `int | None`: `None` when the call had no configured limit
    (it was `0`), and the message then omits the token count.
- `BedrockInputGuardraisConfig` and `BedrockOutputGuardraisConfig` are renamed
    `BedrockInputGuardrailsConfig` and `BedrockOutputGuardrailsConfig`.
- `BedrockChatConfig.guardrail`, a `BedrockGuardrail(identifier=, version=)`, replaces
    `guardrail_identifier` and `guardrail_version`, so a half-set guardrail is no longer possible
    (it was skipped silently).
- An output selection a provider does not support raises `NotImplementedError` from Anthropic,
    Ollama and Bedrock, as the other adapters do (it was `ModelOutputFailed` or
    `ModelInputInvalid`).
- OpenAI, Anthropic, Gemini, Mistral, Ollama and vLLM completions raise `ModelInputInvalid` instead
    of `ModelOutputFailed` when the service refuses the content of a request, prompts blocked by
    Gemini included. Code catching `ModelOutputFailed` for this has to catch `ModelInputInvalid`.
- Bedrock completions, Claude on Bedrock included, raise `ModelOutputFailed` for a
    `ValidationException` known to be about the account or the model, such as an invalid model
    identifier (Bedrock Converse raised `ModelInputInvalid`).
- `ModelToolFunctionSpecification.parameters` is always present and defaults to the empty object
    schema, `None` is no longer accepted. Every adapter sends it as is; Gemini live and OpenAI
    realtime now send the explicit empty schema for a tool without arguments.
- Ollama and Bedrock read their config when the response stream is first consumed, as the other
    adapters do (it was when the call was made).
- `DecisionModel.decide` and `DecisionGeneration.decide` raise `ValueError` instead of
    `AssertionError` for empty questions or questions with repeated identifiers, also under
    `python -O`, which used to skip the check.
- `ConversationCompleting` implementations receive a `max_iterations` keyword argument
    (`int | None`, `None` for no limit) and have to honor it; an implementation still shaped as
    before, taking `**extra`, receives it there and enforces no limit.
- A `max_iterations` passed among the extra arguments of `Conversation.completion`, which used to
    reach the provider, is now the limit of model and tool rounds.
- The telemetry attribute recording the message template of `Conversation.completion` is
    `input.template` (was `message.template`), as in every other facade.
- A generative agent step run without an `AgentThread` in the context raises `AgentException` (was
    `ValueError`), as the agent memory operations do; the missing context state is chained as its
    cause.
- Every guardrails State requires a mode; `GuardrailsModeration` takes one per direction
    (`input_mode`, `output_mode`). See [Guardrails](docs/guides/Basics.md#guardrails).
- A guardrails check called on the class with no State bound raises `ContextStateMissing`. Before,
    moderation and quality checks passed and safety applied the default regex rules (the privacy
    check already raised).
- Guardrails backends return a `GuardrailsAssessment`, or a `GuardrailsRedaction` /
    `GuardrailsUnredactable` for safety and privacy; a backend raising to signal a violation now
    fails the check. Custom quality backends supply the evaluator report through
    `GuardrailsAssessment.meta`, which the exception keeps in `meta`.
- `check_input`, `check_output` and `verify` return a `GuardrailsAssessment`; `sanitize` returns
    `GuardrailsProtectedContent`, and a failing sanitizer raises `GuardrailsFailure` instead of
    being reported as blocked content with a `GuardrailsSafetyException`.
- The exceptions of every guardrails kind carry `violations`, a
    `Mapping[str, GuardrailsViolation]` (on the moderation exceptions it was
    `Mapping[str, float]`); `reason` and `replacement` are removed.
- The message of those exceptions is `<Kind> guardrails triggered: <rules>`, where the kind
    is `Input moderation`, `Output moderation`, `Safety`, `Privacy` or `Quality`; the Bedrock
    output message no longer quotes AWS's `actionReason`.
- A `GuardrailsFailure` made from a backend error names only the type of failure in its message,
    not the error text, and is raised without the chained original, which stays in `cause`. Code
    logging `cause` logs that text. Results of failed evaluations name the type as `error_type` in
    their metadata, next to the text in `error`; for them `cause` is a plain `Exception` with it.
- For the same reason a failed request of the OpenAI and Mistral moderation methods raises
    `ModelOutputFailed` naming only the type and status of the error, and one of the Bedrock
    guardrails raises `GuardrailsFailure` instead of the error of the AWS client.
- `GuardrailsPrivacy` and `protect` replace `GuardrailsAnonymization` and `anonymize`, and the
    backend parameter `anonymizing` is now `detecting`. `GuardrailsRedacting` replaces
    `GuardrailsSafetySanitization` and `GuardrailsContentAnonymizing`, `GuardrailsProtectedContent`
    replaces `GuardrailsAnonymizedContent`, and `GuardrailsRestoring` replaces
    `GuardrailsContentDeanonymizing`.
- `guardrails.verdicts` gains `guardrails.mode` and the outcomes `recorded` and `redacted`.
- Custom `RegexSanitizationRule` validators receive the match and text of the folded copy the
    sanitizer matches against (see Changed).
- Bedrock word-policy findings are identified as `word:custom` and `word:managed` (were `word:`
    followed by the matched word), and a regex entry without a name as `regex` (it was not reported
    as a rule).
- The OpenAI, Mistral and Bedrock clients no longer register `GuardrailsModeration`, and their
    `features` types exclude it; applications bind the moderation methods. The OpenAI `features`
    type is now a collection of `GenerativeModel`, `RealtimeGenerativeModel`, `TextEmbedding` and
    `ImageGeneration` (was of any `State` type).
- The pass-everything defaults of moderation and quality guardrails are removed.
- Bedrock guardrail requests send `outputScope="FULL"` in both directions.
- The regex safety sanitizer no longer raises on a violation; its 3 masking rules block in blocking
    mode and mask only in redacting mode. It now checks `text/*` resources like text, read as UTF-8,
    and fails with `GuardrailsFailure` on one declaring a charset other than UTF-8 or ASCII or which
    is not valid UTF-8. It also checks each string of visible artifacts, such as the structured
    result of an MCP tool, which passed unchecked. A match there can't be masked, so it blocks in
    blocking and redacting mode.
- Bedrock findings no longer carry the score 1.0; grounding findings carry the service's score and
    threshold.
- `RegexSanitizationRule.reason` is removed, which moves `mask` to the third position, and the
    constructor is now keyword-only, so rules have to be built with keywords.
    `guardrails_regex_sanitizer` returns `GuardrailsRedacting`.
- OpenAI moderation fails on non-image resources and references, Mistral moderation on any resource
    or reference.
- `ClaudeCodeLocalLogin` passes the login of the user through instead of copying a token to a file.
    draive never reads, validates, copies or watches the login: each run points Claude Code at the
    store of the login with `CLAUDE_SECURESTORAGE_CONFIG_DIR` (in the environment of the run only,
    the run keeps its private home and configuration directory), and Claude Code reads, renews and
    locks the login itself, so runs near expiry renew it and concurrent runs share one refresh
    (verified with Claude Code 2.1.353). On macOS the home of the run links the keychains of the
    user, and `~/.claude` for the default store, until the run ends, and the run gets `USER`, the
    account of the keychain item. The `config_directory` string is passed as spelled, so on macOS it
    has to be the one the Claude Code of the user gets as `CLAUDE_CONFIG_DIR`.
- Entering the `ClaudeCode` scope no longer checks a `ClaudeCodeLocalLogin`, and account connectors
    are no longer refused before the run for want of the `user:mcp_servers` scope - connectors the
    account can not use are reported by Claude Code once the run started. `ClaudeCodeLoginUnusable`
    is raised from the report of Claude Code (its `authentication_failed` message, as the reason)
    when a run's login is not logged in, expired and not renewable, or rejected.
- `ClaudeCodeAccessToken` and `ClaudeCodeResolvedCredential` are removed,
    `ClaudeCodeLaunch.credential` is a `ClaudeCodeCredential | Missing`, and
    `ClaudeCodeWorkspace.prepare` takes `login=` (the `ClaudeCodeLocalLogin` of the run, or `None`)
    instead of `protected=`. A launch with a local login uses the store its workspace was prepared
    with, and fails with `ClaudeCodeUnavailable` when the workspace was prepared without one, as a
    launch with another credential does on a workspace prepared with a login.
    `ClaudeCodeWorkspace.protected` is now a read-only property derived from its `login`, so it can
    no longer be passed to the constructor or to `.updating()`.
- The configuration directory of a `ClaudeCodeLocalLogin` has to be absolute once `~` is expanded: a
    relative `config_directory` fails validation, a relative `CLAUDE_CONFIG_DIR` fails the run with
    `ClaudeCodeUnavailable`.
- The static helpers of `ClaudeCodeLaunch` used only to build a launch - `prepare_settings`,
    `prepare_files`, `prepare_arguments`, `prepare_environment`, `inherited_environment`,
    `verify_connectors`, `verify_sandbox`, `verify_claude_md` and `verify_allowed_servers` - are
    removed from it; build a launch with `ClaudeCodeLaunch.of`.
- `Tool.parameters` is a `ModelToolParametersSpecification`, no longer optional, as
    `ModelToolFunctionSpecification.parameters` is.
- A Claude Code agent call without a bound `AgentThread` fails with the `AgentException` the other
    agents raise instead of `ClaudeCodeException`, and no longer reports `claude_code.failed` for
    it.
- A Codex agent call without a bound `AgentThread` fails with `AgentException` instead of haiway's
    `ContextStateMissing`.
- With `ClaudeCodeSandbox` and a local login, a path the configuration allows the run (allowed reads
    or writes, additional or plugin directories, the working directory, in any spelling, case or
    matching pattern) at or within the store of the login, or the keychains of the user on macOS,
    fails the run with `ClaudeCodeUnavailable`, as one reaching the private directory of the runs
    does. Before, such a path opened the login to the file tools and `Bash`. On macOS paths are
    compared ignoring case and unicode form and through the `/System/Volumes/Data` firmlink, and the
    store is denied in that canonical spelling as well; on Linux they are compared exactly, so the
    private directory check no longer refuses a path which differs from it in case only.
- Default agents with a memory providing turns, the built-in ones included, run one turn of an
    agent and thread at a time. Other calls wait in order, up to `turn_timeout` (600 seconds), then
    raise `AgentThreadBusy`. A turn lasts until its stream ends or is closed, so keeping an abandoned
    stream open, or calling the same agent and thread inside the loop consuming its stream, now waits
    and then raises `AgentThreadBusy`: close the stream, and use `send` within the loop. Use separate
    threads for concurrent work.
- Such agents keep the work of a failed or abandoned turn. `resume`, or `respond` with the same
    `AgentMessage`, continues it. Another message, which every `Agent.call` creates, closes it: what
    was finished stays in the history as a request which was not answered. `discard` drops it.
- Messages for which such an agent failed with `ModelInputInvalid` before any output are dropped by
    the next other message instead of staying in the history, where they would make every later
    request fail. All messages of the rejected request are dropped, those queued by `send` included.
    When the work already has a model output, only what follows its last output is left out: messages
    are dropped, and tool results are replaced in the history with an error telling the model that
    they were refused. So is an answer made of tool output (`handling="output"`) when a request
    is refused before a provider has accepted any with that answer; `discard` replaces it as well.
    See [Agents](docs/guides/Agents.md#rejected-messages).
- `respond` of such an agent with an `AgentMessage` which was already answered on the thread
    raises `AgentMessageHandled`. Create a new message for a new question.
- Such an agent which reaches its own thread from within its turn raises `AgentReentrant`, and so
    does a call closing a circle of agents sharing a memory which wait for each other. Pass another
    `thread` to the inner call.
- The tools of `Agent.as_tool` and `AgentsGroup.as_tool` take `message` instead of `task`. With
    `handling="response"` they are named `agent_<name>_send` and `agent_send` (were
    `agent_<name>_request` and `agent_request`) and require `answer` when an agent behind them has a
    memory with turns.
- The default URI of an agent is `agent://<percent-encoded name>` instead of a random one, so its
    stored threads are found after a restart. Agents with the same name which share a memory now
    share their threads; give them different names or an explicit `AgentIdentity.of(uri, name=...)`.
- Default agents raise `AgentException` when a memory or a model raises `CancelledError` while the
    call is not cancelled, instead of looking like a cancelled call.
- A guardrails check whose backend raises `CancelledError` while the call is not cancelled raises
    `GuardrailsFailure` and records the outcome `failed`, for the same reason.
- `AgentMemory.volatile` never evicts an entry with unfinished work, queued messages or a running
    turn, so `threads_limit` can be exceeded.
- `PostgresAgentMemory` needs the new `agent_memory_pending` table: run `migrate()` before the new
    version starts. Existing snapshots stay as they are.
- A default agent with Postgres memory is not supported with a `PostgresConnection` bound in scope
    which is in an open transaction, or which a tool, a nested agent or a `send` uses while another
    tool of the turn runs. Run the agent outside of the transaction and bind only the pool.
- Agents store the message identifier in the metadata of the model input, replacing an
    `identifier` the caller put there.

### Added

- Guardrails modes `blocking`, `recording` and, for safety and privacy, `redacting`, and an
    assessment of violations and near misses returned by every check.
- `guardrails_regex_pii_detector()` detects emails, phone numbers, card numbers and IBANs, redacts
    them with placeholders and restores them.
- Guardrails telemetry of violations and near misses: the `guardrails.violations` and
    `guardrails.near_misses` counters and the `guardrails.violation` and `guardrails.near_miss`
    events.
- `OpenAIModerationConfig` and `MistralModerationConfig` have an optional score floor for near
    misses, `near_miss_floor`, unset by default.
- `Agent.send`, `Agent.resume` and `Agent.discard` queue a message for a thread, continue its
    unfinished work and drop it. `Agent` accepts `sending=`, `resuming=` and `discarding=`;
    `AgentMessage` gains `identifier` and `AgentThread` gains `execution` and `enclosing`.
- A default agent answering several messages in one stream, as `send` can make it do, emits an
    `agent.answer` event with their identifiers before each answer after the first. An agent used
    as a tool separates them with an empty line.
- Tools made from agents let the model choose by `answer` if a call waits for the other agent or only
    sends the message. An idle receiver starts working in the background then, within the scope the
    outermost agent was called in, closing unfinished work as any other message does. A failed turn
    is not repeated automatically. `Agent.supports_background` tells if an agent can receive so. See
    [Agents](docs/guides/Agents.md#wait-for-the-answer-or-just-send).
- `AgentMemory` gains `turns=` (`AgentMemoryTurns` and its protocols) with `begin`, `receive`,
    `record`, `finish`, `release`, `enqueue` and `discard`. `AgentMemory.volatile` and
    `PostgresAgentMemory.instance` provide turns and accept `queue_limit` (128) and `turn_timeout`;
    `AgentMemory.supports_turns` tells if a memory does. `AgentMemory.with_turns` adds them, kept
    in the process, to a memory of your own recall and remember. `record` also takes
    `AgentRequestRejected`, stored for a request the provider refused, and `AgentRequestAccepted`,
    stored when it starts to answer a request following an answer made of tool output. A full
    implementation of `AgentMemoryTurns` has to handle both.
- `AgentThreadBusy`, `AgentReentrant`, `AgentMessageHandled`, `AgentMailboxFull`,
    `AgentUnsupported` and `AgentTurnLost`, all subclasses of `AgentException`.
- `Toolbox.resume` and agents continuing a turn handle tool calls interrupted before their response
    was stored: a tool whose function uses haiway's `@retry` runs again, a call of any other tool is
    reported to the model as interrupted. Existing tools with `@retry` below `@tool` run again too.
    The call may have completed already, so check that those with side effects are idempotent. See
    [Agents](docs/guides/Agents.md#interrupted-tool-calls).
- `Agent.generative` and `Agent.from_skill` accept `guardrails=`, an `AgentGuardrails` listing
    the guardrails which check messages, tool results and final answers. Without it nothing is
    checked. With `output` guardrails answers are held until they were checked, unless
    `output_streaming=True`. See [Agents](docs/guides/Agents.md#4-check-content-with-guardrails).
- `ModelToolRequest.decoded` decodes the tool arguments received from a provider into a request.
- `ClaudeCodeWorkspace.home_of` returns the private home of the process within the root of a run.
- `draive` re-exports haiway's `ConstantDefault`, `ComputedDefault`, `RequirementCondition` and its
    records `RequirementEqual`, `RequirementNotEqual`, `RequirementTextMatch`,
    `RequirementContains`, `RequirementContainsAny`, `RequirementContainedIn`, `RequirementAnd` and
    `RequirementOr`.

### Changed

- haiway 0.75.1. Its breaking changes reach the symbols draive re-exports: `DefaultValue` is the
    union of `ConstantDefault` and `ComputedDefault`, `AttributeRequirement` exposes one typed
    `condition` instead of `operator`, `lhs` and `rhs`, and `ctx.disposables`, `AttributePath`
    and the jobs value types raise as described in the haiway changelog. The Postgres, Qdrant and
    SurrealDB filters translate the new conditions and build the same queries as before.
- Every completion, of agents, steps and conversations, first pairs tool requests with their
    responses in the context sent to the model, logging a warning when it had to correct it. The
    stored context is not changed.
- `Surreal.transaction()` hands the failure of its scope exit, such as a task spawned within the
    transaction which fails, to the transaction exit, which rolls back instead of committing; a
    failed commit reaches the session exit instead of a later failure replacing it.
- S3, SQS and CloudWatch translate AWS errors the same way: access denial is reported before a
    missing resource when both match, and every message ends with
    `[provider=aws_<service> operation=<operation> resource=<resource>]`. S3 messages gain that
    suffix, SQS messages name the queue as `resource=` instead of `queue=`.
- Tool arguments are decoded the same way in every adapter: argument errors carry the same
    reasons, and blank or whitespace-only arguments, as well as JSON `null`, are `{}` everywhere.
- An error while building a request, other than an unsupported capability, is `ModelInputInvalid`
    in every completion adapter. Previously some reached the caller raw (Gemini request config,
    Anthropic tools) or as `ModelOutputFailed` (Anthropic system, thinking and output config,
    Ollama response format and tools).
- Gemini generating, like Gemini live, maps errors whose message contains `RESOURCE_EXHAUSTED` or
    `quota` to a rate limit (`ModelQuotaLimit` when the reported quota is zero, `ModelRateLimit`
    otherwise), and errors with `UNAVAILABLE` in the message or status 503 to a retryable
    `ModelRateLimit`.
- Internal refactoring of the Ollama, System One and Gemini decision adapters: one owner for the
    question keys, the expansion of a selection into one question per option and its reassembly,
    the level criteria and the choice of the rated level. Each adapter keeps its own wire types,
    limits and confidence.
- `Conversation.completion(max_iterations=...)` makes the limit of model and tool rounds
    configurable: 32 by default, `None` removes it, a value below 1 raises `ValueError` when the
    stream starts. The limit message names the configured number.
- `TemplatesRepository.resolved` and `TemplatesRepository.resolved_str` resolve a `Template` and
    record its identifier under the given telemetry attribute; any other content is returned as
    it is, without rendering braces in plain text.
- Internal refactoring: steps, agents and conversation share one model and tools round and one
    default iteration limit; each keeps its own loop, limit exception and telemetry scope names.
    Conversation groups its output with `model_output_blocks`. Image and audio generation share
    one default generator.
- Internal refactoring of `draive.evaluators`: the LLM-judged evaluators share one helper for the
    judge request and one for rendering a model context, with prompts, inputs and scores
    unchanged.
- Once the Codex app-server process exited, reads of its output wait up to one second in total for
    more of it (was half a second), as Claude Code runs do, before a command which inherited the
    output and holds it open no longer holds the run back; the end of its error output is waited
    for as long.
- Directories a Codex run creates for its session, the missing parents of
    `CodexSessions.state_directory` included, are created readable by their owner only, as Claude
    Code sessions are; before, missing parents got the default permissions.
- Stopping a Claude Code run gives writing the interrupt of the turn and waiting for its result one
    `stop_grace` together, as Codex runs do; before, the interrupt had its own flush first, bounded
    by the greater of `stop_grace` and one second. When Claude Code does not take its input within
    the grace the process is stopped with the interrupt late or not written, so that session may
    not be resumable. The worst case of a
    stop is about 10 × `stop_grace`.
- A Claude Code run whose stop fails - recording the child processes of the process or
    interrupting the turn - logs the type of the error instead of dropping it; the run still ends
    as it did and the process is stopped as before.
- `CodexConfig` and `CodexHTTPMCPServer` refuse a time which is not finite and positive with
    `Value has to be a finite positive number`, and `max_output_bytes` below one with `Value has to
    be at least 1`, as `ClaudeCodeConfig` does.
- `ClaudeCodeConfig` and `CodexConfig` refuse an output schema which is not one of an object with
    `Value has to be a JSON Schema of an object`, and a path which is not absolute with `Path
    '<path>' has to be absolute`; the wording of these errors differed between the two before.
- With a local login the sandboxed `Bash` and the file tools are denied `~/Library/Keychains` on
    macOS as well as the login directory, and commands do not see `CLAUDE_SECURESTORAGE_CONFIG_DIR`;
    commands excluded from the sandbox, like those of `ClaudeCodeNoSandbox`, can reach the login.
- With a local login on macOS every run creates or keeps a `Claude Code-write-check` item in the
    login keychain of the user, and sandboxed runs create empty directories (`bridge-spawn`,
    `daemon`, `debug`, `telemetry` and others) in the `.claude` of the run home, the `~/.claude` of
    the user with the default store.
- A Claude Code call whose session state directory is accessible by its group or others records
    the `claude_code.state_directory_open` attribute on every such call instead of logging a
    warning once a process.
- Template instructions of Claude Code and Codex agents record the `instructions.template`
    attribute, as other agents do.
- Sandboxed Claude Code commands on Linux may read `/etc/alternatives`, through which Debian links
    default tools such as `cc`; before, a `cargo` build failed to find its linker.
- The regex PII detector and safety sanitizer match against a copy of the text folded character by
    character: invisible format characters (zero-width spaces and joiners, soft hyphens, bidi
    controls, variation selectors, tag characters) are dropped, space separators and tabs become a
    space and runs of spaces collapse, decimal digits of every script become ASCII digits, dashes
    and the minus sign become `-`, and other characters take their NFKC form (full-width forms,
    ligatures). Superscripts, subscripts, circled numbers, fractions and similar symbols are not
    folded, so a footnote mark next to a value doesn't hide it. Line breaks are not joined, and
    look-alike letters of other scripts and combining marks are not mapped. Matches redact or mask
    the whole original characters they cover, and restore returns the original text. A card number with a doubled space between groups is now a card,
    and equal values share a placeholder only when written the same.
- OpenAI moderation reports every category its API returns, including ones the SDK does not
    declare; a category without a `<name>_threshold` in `OpenAIModerationConfig` follows the
    provider flag.
- `OpenAIRealtimeConfig.input_parameters` and `output_parameters` are optional, and the API
    defaults apply to what is left out.
- The design specifications (`specs/`) are removed.

### Fixed

- Bedrock Converse failures reported once a response stream has started are told apart as those of a
    request are: throttling raises `ModelRateLimit` and refused content `ModelInputInvalid`; all of
    them raised `ModelOutputFailed`.
- `PostgresAgentMemory` recalls what was remembered last also when the clock of the server went back
    since the previous snapshot.
- The error of `PostgresAgentMemory` about an unsupported element of a stored snapshot names its
    kind only, it quoted the whole element.
- The regex PII detector redacts an email address followed by a dash which does not continue its
    domain (`john@example.com- ok`, `john@example.com—ok`); it was left unredacted.
- OpenAI moderation of content with nothing to send, such as hidden artifacts only, makes no
    request and returns an empty assessment, as Mistral does; it sent an empty input.
- Mistral and Ollama treat a resource as text only for the `text/` MIME type, ignoring case and
    parameters, as the safety sanitizer does; any type starting with `text` was inlined before, and
    `Text/Plain` was not. Bedrock guardrails and the Postgres and SurrealDB vector indexes follow
    the same rule.
- Concurrent turns of one thread of a default agent no longer overwrite each other in a built-in
    memory instance, and a failed turn no longer loses its finished work.
- `PostgresConversationMemory` no longer returns a pagination token, and so an empty next page,
    when the last page holds exactly `limit` turns.
- `PostgresVectorIndex` search forwards its extra arguments to the query embedding, as the other
    vector indexes do.
- Gemini live no longer sends `history_config` in the session setup, which `gemini-live-1` rejects.
    The initial history is sent as before, and both `gemini-live-1` and `gemini-4-live` recall it.
- Claude Code events and the kept stderr tail of Claude Code and Codex runs redact secrets which
    overlap or contain one another as one merged span, the tail also when a secret arrives split
    across reads. Before, a shorter secret replaced first could break a longer one and leave part
    of it in the output.
- A Codex agent run that fails releases its run (the stream of the `CodexRunning`, with the
    process, the session lock and the staged configuration it holds) before it yields the
    `codex.failed` event, as the Claude Code agent does, and a failure while releasing it is added
    as a note to the original error instead of replacing it. The default runner already released
    on failure; this matters for `CodexRunning` implementations that release on `aclose()`.
- A Codex structured-output answer or model catalog nested deeper than the JSON parser can follow
    fails with `CodexProtocolError` (`Codex final message is not valid JSON`, `Invalid Codex model
    catalog`) instead of escaping as `RecursionError`.
- A Codex run of a session whose time runs out, or which is cancelled, while it prepares the
    directories of the session or of the run waits for that file work before it releases its
    session, and still fails with `CodexTimedOut`; the timeout is now reported once that work
    ended. Before, the abandoned work could create directories in the session after the lock was
    released. Staging the configuration is still given up at the deadline.
- A Claude Code output line nested deeper than the JSON parser can follow is skipped as malformed,
    as other lines which are not messages are, instead of ending the run with `RecursionError`.
- A ChatGPT access token refreshed during a Codex run is redacted from the `codex.mcp_server` event
    of a server which failed to start afterwards, as the token the run started with is.
- On macOS a Claude Code configuration allowing a `?` glob aimed at a protected name which is
    plain ASCII only after case folding (`Straße`, `ﬁles`) is refused like other globs which may
    match the store of the login or the private directory of the runs. Before, the folded name was
    taken for ASCII and the pattern was allowed.
- Claude Code runs disable the built-in plugins `cc-plugin-flag` and `cc-plugin-flag-gate` which
    Claude Code 2.1.355 registers, and no longer warn that they are unknown to the isolating
    settings.

## 0.127.3

### Changed

- **Breaking:** `MCPServer` checks the `Host` header of every request against the new
    `allowed_hosts`, against DNS rebinding: a request whose `Host` is missing, repeated or not
    listed is answered with 421 before any other check. The default accepts loopback only
    (`localhost`, `127.0.0.1`, `[::1]`, on any port), so a server reached under a real hostname, or
    behind a proxy forwarding the public `Host`, has to list it. See
    [Server Authorization](docs/cookbooks/BasicMCP.md#server-authorization).
- A Claude Code run with `mcp_servers` and no draive tools or skills sets
    `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` unless `env`, `inherit_env` or the
    `env` of `settings` give them, so its connection to a draive `MCPServer`, which speaks only the current MCP revision, no
    longer depends on the default of Claude Code; servers of earlier revisions still connect.
- The [MCP cookbook](docs/cookbooks/BasicMCP.md#connecting-other-clients) lists Claude Code among
    the clients connecting to `MCPServer`.
- haiway 0.74.3: on macOS too, what a Claude Code or Codex run leaves running is found by the
    `HAIWAY_SUBPROCESS` marker and stopped with the run, except Apple system binaries and processes
    which rewrote their arguments, which only the snapshots of the process tree find. The guides,
    docstrings and tests no longer say the marker is Linux only.

## 0.127.2

### Changed

- The skills tools of `MCPSkillsClient.tools(...)` answer an unknown server with
    `Unknown MCP server: <server>`, as the tasks tools do, and no longer list the known servers.
- Internal refactoring of `draive.mcp`: one owner each for routing a model-given server name,
    following listing cursors, the fields of task answers, the cache fields of results and the root
    of a skill entry; `MCPServer._extended` removed.

### Fixed

- The skills tools escape the server name and the skill URI a model passes before quoting them in
    an error, which draive logs, so they can no longer forge log lines.

## 0.127.1

### Fixed

- `CoroutineTool` refuses a function whose declared result is never multimodal content however it
    is built: constructed directly and through `updating(function=...)` too, not only by `tool`. A
    copy keeping its function is not checked again. A self-referencing type alias is accepted
    instead of raising `RecursionError`, and so are `Enum` and `ReprEnum`, as `StrEnum` members are
    text.
- `MCPClients.tools_fetch` passes through a tool name one server lists twice, as `MCPClient` does,
    instead of raising `ValueError`; tools of different servers sharing a name after renaming are
    still refused.
- A `tools/call` of a task tool cancelled while its job is stored no longer leaves a running task
    whose ID never reached the client: the stored job is cancelled, as is one whose summary could not
    be read.
- When a Claude Code run ends, the task jobs of its tools server get the grace of the calls in
    flight, and the pending ones are cancelled instead of starting.
- The docstrings of Claude Code runs list every skill configuration error raised as `ValueError`.

### Added

- The [MCP tasks](docs/guides/MCPTasks.md) guide says that a cancelled task tool which never checks
    `MCPServerTasks.cancel_requested()` keeps its place in the jobs runtime until it ends, two of
    them blocking the tasks of a Claude Code run. Cancellation stays cooperative.
- The [Basic MCP](docs/cookbooks/BasicMCP.md) cookbook says how Codex, MCP Inspector and the
    TypeScript SDK connect to `MCPServer`.

## 0.127.0

### Added

- `draive.mcp` is rewritten on the protocol itself: MCP version `2026-07-28` over Streamable HTTP,
    with no `mcp` SDK. `MCPClient.streamable_http(...)` takes `authentication`
    (`MCPClientAuthentication`, headers for every request and a decision on a 401 or 403),
    `request_timeout`, `message_limit`, `keep_alive_interval`, `extensions` and `http_client`, and
    sends the headers a tool schema marks with `x-mcp-header`. A client is entered once. Typed MCP
    messages, errors (`MCPException` and its subclasses) and the limits are exported from
    `draive.mcp`.
- `MCPServer` is a haiway `Disposable` serving over HTTP: `MCPServer.endpoint` is mounted with an
    exact Starlette `Route` in a haiway application whose `ServerContext` lists the server among its
    disposables, and `MCPServer.asgi(disposables=..., jobs_store=...)` prepares an application of
    its own. It takes `authorization` (`MCPServerAuthorization`, a bearer token mapped to a
    principal `State` the tools read with `ctx.state(...)`), `allowed_origins`, `message_limit` and
    `observability`. Requests run in the scope `draive.mcp.request`, and in `draive.mcp.endpoint` too
    for a mounted endpoint of a server given `observability`; presets of the host apply to them.
    One `MCPServer` serves per host context.
- Skills over MCP (Beta extension `io.modelcontextprotocol/skills`): `MCPServer(skills=...)` serves
    skills, `MCPSkillsClient` reads them as lazy `Skill` values and `MCPSkillsClient.tools(...)`
    gives models the skills of servers as tools. The frontmatter of a served or received `SKILL.md`
    is refused when it holds a YAML anchor or alias, is larger than 64 KiB or nests nodes deeper
    than 8; a skill description holding a control character other than whitespace, and a skill URI
    (`skill://<name>/<path>`) holding a control, space, separator or bidirectional character, are
    refused.
- Tasks over MCP (extension `io.modelcontextprotocol/tasks`): `MCPServer(tasks=MCPServerTasks(...))`
    runs the tools marked `execution="task"` as jobs on the host's jobs runtime, with task IDs
    sealed by a key, and `MCPServerTasks.cancel_requested()` tells a running tool its task was
    cancelled. `MCPTasksClient` starts (`start`), reads (`get`), waits for (`wait`) and cancels
    (`cancel`) tasks, and `MCPTasksClient.tools(...)` gives models the tools `mcp_task_status` and
    `mcp_task_cancel`. See the new guide [MCP Tasks](docs/guides/MCPTasks.md).
- Tools carry `execution`, `"inline"` or `"task"`: `tool(execution=...)`,
    `Tool.updating(execution=...)` and `ToolExecution` exported from `draive`.
- `SkillVerificationFailed`, `SkillUnavailable` and `SkillLoading` are exported from `draive`.
- Claude Code runs serve their skills: `ClaudeCodeConfig.skills` are served by the draive MCP server
    of the run. They have no effect yet with Claude Code 2.1.348, which reaches no skills of the
    server.
- Logins kept in the macOS keychain are supported by `ClaudeCodeLocalLogin`.
- `draive` re-exports `JobObservabilityPreparing` of haiway 0.73.0.
- `claude_code_agent` of `draive.claude` yields a `claude_code.usage` event for each API request
    of the main agent, with its model, message, tokens and `ttft_ms`, as a live view that does not
    feed the metrics; `events_of` reports them as `ClaudeCodeRequestStarted` and
    `ClaudeCodeRequestFinished`.
- `claude_code.result` and `claude_code.failed` (for `ClaudeCodeErrored` and
    `ClaudeCodeStructuredOutputMissing`) carry the same statistics of the run: `models` (tokens,
    cost, context window and maximum output of each model), `thinking_tokens`,
    `web_search_requests`, `ttft_ms`, `terminal_reason`, `denied_tools` (names only, never the
    input), `session_cost_usd`, `session_duration_api_ms`, and `model` and `version` of the start
    of the run. `ClaudeCodeUsage` gained `thinking_tokens`, `web_search_requests`,
    `context_window` and `max_output_tokens`, `ClaudeCodeResult` gained `ttft_ms`,
    `terminal_reason`, `thinking_tokens` and `web_search_requests`, `ClaudeCodeSuccess` gained
    `terminal_reason`. The thinking tokens are recorded as reasoning output tokens, and the cost
    of each model as the `agent.claude_code.cost` counter.

### Changed

- **Breaking:** the draive tools of `claude_code_agent(tools=...)` are served over HTTP on a
    loopback port with a bearer token made for each run, by an `MCPServer`, in place of a Unix
    socket and a relay process. Claude Code 2.1.292 or newer is required for them: a run launches it
    with `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` and fails with
    `ClaudeCodeUnavailable` when the `draive` server does not connect. The bridge also serves tasks;
    Claude Code 2.1.349 runs task tools synchronously, as it does not declare the extension on tool
    calls.
- **Breaking:** `ClaudeCodeConfig.mcp_servers` accepts HTTP entries only; an entry with `command`,
    without `type` or of the type `stdio` fails validation naming the server.
- **Breaking:** `CodexConfig.mcp_servers` takes `CodexHTTPMCPServer` values only.
- **Breaking:** `Skill` is lazy. It holds the paths and metadata of its files and reads a file
    through its loader when `await skill.resource(path)` is called, `SKILL.md` included, so it is
    not serializable and two skills built separately are not equal. `SkillResource` holds a path and
    metadata, no content. `Skill.of(name, *, description, instructions, files=..., meta=...)`
    renders `SKILL.md` and takes the other files as `files`, `Skill.instructions()` is async and
    verifies the frontmatter, and a remote skill without a file list has `resources == "dynamic"`.
    `Agent.from_skill(...)` reads the instructions of the skill at every turn, not at creation.
- The `mcp` extra installs `haiway[httpx]`, `haiway[starlette]`, `starlette` and `uvicorn` in place
    of the `mcp` and `httpx2` packages. `httpx2` is no longer required by the extra itself, it comes
    through `haiway[httpx]`.
- Dependencies updated: draive requires haiway 0.74.2, anthropic 2.22, openai 3.72, boto3 1.45,
    cohere 7.4 and mistralai 3.12. haiway 0.74 changes the Postgres job store: job tables created by
    an earlier haiway must be dropped and recreated, and the default `waking="notifications"` needs a
    pool with `connection_limit` of at least 2 (or pass `waking="polling"`).
- Development uses uv 0.14.0, ruff 0.17.8 and the GIL build of Python 3.15 (`.python-version` is `3.15+gil`).
- **Breaking:** `ClaudeCodeLocalLogin` of `draive.claude` no longer lets draive renew the login. Each
    run reads the login from where Claude Code stores it - the keychain on
    macOS, `<config directory>/.credentials.json` elsewhere - and writes the access token, its
    expiry and its scopes, never the refresh token, to a credentials file (mode `0600`) in its
    private launch directory, linked as `.credentials.json` of the run's configuration directory. While
    the run lasts the stored login is read again every 15 seconds, and at once when the API rejects
    the token (a retry with HTTP 401), and the file is rewritten atomically when the token, its expiry or
    its scopes changed.
    Claude Code (verified with 2.1.346) reads it before every request, so a login renewed meanwhile by the user's own
    Claude Code (`claude /login`, or on its own when it is used) is picked up without restarting the run.
- **Breaking:** a `ClaudeCodeLocalLogin` whose token has expired fails with
    `ClaudeCodeLoginUnusable` when entering the `ClaudeCode` scope and when a run starts, and a run
    whose token expires and is not renewed in time fails with `ClaudeCodeAuthenticationFailed`.
- **Breaking:** `ClaudeCodeLocalLogin.config_directory` is `str | None = None`, where `None` is the
    directory the Claude Code of the user uses by default (`CLAUDE_CONFIG_DIR` of the environment,
    else `~/.claude`). On macOS it selects the keychain item the way Claude Code names it:
    `Claude Code-credentials` without a directory and without `CLAUDE_CONFIG_DIR`, otherwise
    `Claude Code-credentials-<first 8 hex digits of the SHA-256 of the directory string>` -
    `config_directory` after `~` expansion, `CLAUDE_CONFIG_DIR` as it is set - so an explicit
    `"~/.claude"` does not select the default item. An empty `config_directory` is refused. The directory of
    the login is never readable by the file tools nor by the sandboxed `Bash` of the run - `Bash` under
    `ClaudeCodeNoSandbox` runs unconfined and can reach the stored login, the keychain on macOS too.
- The file tools `Read` and `Edit` are denied on the `.credentials.json` of the run's configuration
    directory, and forked sessions never copy its link, which is removed when the run ends.
- **Breaking:** with `ClaudeCodeSandbox` a run fails with `ClaudeCodeUnavailable` before Claude Code
    starts when its configured working directory or a path it allows (additional and plugin
    directories, `allowed_reads`, `allowed_writes`, `permissions.additionalDirectories` and
    `sandbox.filesystem.allowRead`/`allowWrite` of the settings) is the private directory of the runs
    (`/tmp/drv-<uid>`, in any spelling, the `/System/Volumes/Data` one of macOS included) or lies
    within it, or is a glob pattern which may match a path there (`/tmp/drv-*`, `/tmp/**`; any
    syntax but `*` and `?` is taken to match) - it holds the launch directories with the credentials
    files. Ancestors such as `/tmp` stay allowed, the private directory and the home stay hidden
    within them. A configured path with a NUL byte fails with `ClaudeCodeUnavailable` instead of `ValueError`.
- The tokens and the cost a Claude Code call reports (`ClaudeCodeResult`, `claude_code.result`
    and the usage metrics) are of that call only. They were the totals of the whole session, so
    every call which resumed a session counted its earlier calls again. The totals of the session
    are `session_cost_usd` and `session_duration_api_ms`.
- **Breaking:** `ClaudeCodeResult.duration_api_ms` and the `duration_api_ms` meta of
    `claude_code.result` are renamed to `session_duration_api_ms`, `ClaudeCodeResult.cost_usd` is
    the sum of the models of the call, and `ClaudeCodeResult.permission_denials` is a sequence of
    `ClaudeCodePermissionDenial` (tool and identifier) instead of a count - the
    `permission_denials` meta stays the count.
- **Breaking:** Claude Code runs always pass `--include-partial-messages`, also without
    `stream_deltas`, which now decides only whether the text and reasoning fragments reach the
    caller; the fragments count toward `max_output_bytes`.
- Development uses uv 0.13.15.
- Dependencies updated: draive requires haiway 0.73.0, the `openai`, `openai_realtime` and `vllm`
    extras require OpenAI 3.68, `anthropic` and `anthropic_bedrock` Anthropic 2.20, `gemini`
    google-genai 3.9.0 and `fastapi` FastAPI 0.168; no major version changed. With haiway 0.73.0
    the job tries run by `ServerContext` of `draive.starlette` and `draive.fastapi` record through
    the application's `observability`, as its requests do; without one they log through the root
    logger instead of a logger named after the job.

### Removed

- **Breaking:** `MCPClient.stdio` and `MCPClient.sse`: `draive.mcp` supports HTTP only, stdio
    servers are unsupported. Use `MCPClient.streamable_http`.
- **Breaking:** `MCPServer.run_stdio`, `MCPServer.prepare_asgi`,
    `MCPServer.prepare_streamable_http_asgi` and `MCPServer.run`, with the `disposables` of the
    `MCPServer` constructor. Mount `MCPServer.endpoint` or use `MCPServer.asgi(...)`. See the
    migration section of the
    [Basic MCP](docs/cookbooks/BasicMCP.md#migrating-from-the-sdk-based-api) cookbook.
- **Breaking:** the relay process of the Claude Code tools (`draive.claude._mcp_relay`) and its Unix
    socket.
- **Breaking:** `CodexStdioMCPServer` and `CodexMCPServer` of `draive.codex`.
- **Breaking:** `ClaudeCodeResolving` and `ClaudeCodeRunner.resolving` of `draive.claude`. Only runs
    of `claude_code_agent` support a `ClaudeCodeLocalLogin`, a launch of your own
    (`ClaudeCodeLaunch` with `runner.running`) takes a key or a token only - `run_process` refuses
    the access token of a login with `ClaudeCodeUnavailable` before Claude Code starts, unless the
    configuration directory of the run links its own credentials file.
- **Breaking:** the refresh of a local login - `refresh_margin`, its cooldown and lock, the use of
    `claude auth status`, `DEFAULT_LOGIN_DIRECTORY`, the `CLAUDE_CODE_OAUTH_SCOPES` variable of the
    process and `ClaudeCodeAccessToken.descriptor`. Leaving the `ClaudeCode` scope no longer waits
    for refreshes.

## 0.126.1

### Fixed

- `draive.codex` raises `CodexEnded` when the app-server exits while a command it started keeps its
    output open, instead of waiting for the deadline and raising `CodexTimedOut`. Reads waiting for
    more of its output get half a second after the exit.
- `draive.codex` adds its managed variables (`HOME`, `TMPDIR`, `TMPPREFIX` and, on Linux, the
    process marker `HAIWAY_SUBPROCESS`) to a non-empty `include_only` or to `filters` with an include
    rule of `shell_environment_policy`. Codex applies these lists after `set`, so they used to strip
    the private home and temporary directory of commands and let detached commands outlive the run
    on Linux. An `include_only` which is not an array raises `ValueError`.
- `draive.claude` interrupts the turn before stopping the process also when its output exceeds
    `max_output_bytes`, as every other stop does, which keeps the session resumable.
- The resumed-output guarantee of `draive.claude` holds for output within `max_output_bytes` only:
    a consumer which resumes after the output exceeded it gets `ClaudeCodeOutputTooLarge`. The
    guide states this and the exception of the input flush, bounded by the greater of `stop_grace`
    and one second; the worst case of a stop counts one more such flush, of a reply written by the
    stream itself before the interrupt, and one for each permission reply still sent after the
    stop cancelled its handler.
- A read of the Claude Code or Codex output cancelled while it ends after waiting keeps the last
    line it buffered and leaves the output free for the reader which takes over.
- A run cancelled while its process starts reads both outputs while the process is stopped, so a
    process blocked on a full pipe can exit when its input closes.
- A secret holding an undecodable byte of the environment is redacted from the error output as the
    process writes it, instead of failing the start with `UnicodeEncodeError`.
- Failures of reading the output after a run was released, and unexpected failures of stopping
    its process, are logged through `ctx` instead of being dropped or replacing the failure of the
    run.

### Changed

- `draive.codex` no longer disables the `skill_search` feature, which Codex 0.174 and newer
    report as removed.

## 0.126.0

### Changed

- `draive.claude` and `draive.codex` run their CLI process through haiway `Subprocess.running` and
    their temporary directories as haiway `TemporaryDirectory` scopes. Requires haiway 0.72.0,
    which provides `Subprocess.snapshot` and `SubprocessMarker`.
- Stopping a run records the child processes of the CLI (Codex only while a turn runs), sends the
    in-band interrupt (`interrupt` control request, `turn/interrupt`), waits up to `stop_grace` for
    the turn to end and releases the process to haiway, which closes its input, terminates the
    group, kills what remains and kills the recorded and the discovered descendants, see the
    Shutdown section of the haiway documentation of processes. Each of these waits is bounded by
    `stop_grace`, the interrupt of Claude Code by at least one second, so the worst case of a stop
    is longer than before: up to about 10 × `stop_grace` plus twice the greater of `stop_grace` and
    one second for Claude Code and 10 × `stop_grace` for Codex on Linux, one `stop_grace` less on
    macOS. The deadline still stops the process while the consumer is paused.
- Processes a command detached are killed when they were recorded before the interrupt and, on
    Linux, when they carry the haiway marker `HAIWAY_SUBPROCESS`, which replaces `DRAIVE_CLAUDE_RUN`
    and `DRAIVE_CODEX_RUN`. On macOS haiway sets no marker, so a command which leaves the tree
    before a record can outlive the run, on Linux one which drops the marker. `HAIWAY_SUBPROCESS`
    is reserved for Claude Code in `env`, `inherit_env` and `settings["env"]` on all platforms.
    Codex copies the marker of the run into `shell_environment_policy.set`, where setting it
    yourself is refused on Linux only, like `TMPDIR` and `HOME`.
- When a run delivered a successful result and only stopping the process, or what it left running,
    fails, the call raises `ClaudeCodeUnavailable` or `CodexUnavailable`. After a failed or
    cancelled run, an error result of Claude Code (maximum of turns, API error) included, the
    failure is only logged and recorded as the haiway event `subprocess.stop_failed`, and the
    agent raises `ClaudeCodeErrored`.
- Once Claude Code exited, reads waiting for more of its output get one second in total, a
    consumer which resumes later still receives everything Claude Code wrote. The stderr tail of
    Codex is read through the stop. Codex maps a missing system temporary directory to `CodexUnavailable`.
- **Breaking:** `ClaudeCodeConfig.stop_grace` must be positive.
- **Breaking:** `ClaudeCodeWorkspace` has a required `launch` field, a haiway `TemporaryDirectory`,
    and `ClaudeCodeRunDirectories.launch` is removed. The launch directory is always a private
    `launch-*` directory of its own next to the other private directories of a run, also without a
    session. A prepared workspace is meant for one run: the launch files, written only when `Bash`
    is among the tools, are written exclusively, so a second `run_process` on it which writes them
    raises `ClaudeCodeUnavailable`.
- **Breaking:** `ClaudeCodeLaunch.marker` and `draive.claude.config.RUN_MARKER_VARIABLE` are
    removed, haiway owns the marker of the process.

### Removed

- **Breaking:** `draive.utils.processes`, the process reaper of draive, and its output pipes. The
    markers `DRAIVE_CLAUDE_RUN` and `DRAIVE_CODEX_RUN` are gone.

## 0.125.0

### Fixed

- `draive.claude` no longer fails to start for too long command lines: the settings, MCP servers,
    subagents, instructions, output schema (no longer capped at 128 KiB) and plugin directories go
    within the `initialize` request, never as arguments nor files on disk. Claude Code confirms the
    settings, servers, subagents and plugins before the prompt. Only what has no other form remains
    an argument - the model, tools, setting sources, protocol, session and turn limits and a few
    switches. `verbose` is always set in the settings and refused within `settings`. Effort and
    fallback model use settings, with explicit configuration fields taking precedence.
- `draive.claude` requires Claude Code 2.1.336 or newer for directory initialization, verified with
    2.1.339. The initialization request carries file tool denials, additional directories and
    `forwardSubagentText`; both denials and directories must be confirmed before the prompt. Late
    confirmations time out and premature success or control requests fail. Arbitrary stderr is no
    longer included as an exception reason.
- `draive.claude` confines default sandbox reads to runtime paths, public OS configuration and
    explicitly allowed paths, and uses canonical run and temporary paths on macOS. Allowed paths
    are spelled through the links of the root as well (`/tmp/...` for `/private/tmp/...`), Claude
    Code checks commands writing the working directory that way. On macOS sandboxed commands read
    the time zone and the selected developer tools, so `/usr/bin/git` and `python3` shims work, and
    the links `/etc`, `/var` and `/tmp` as links only. Toolchains
    outside the runtime roots need `allowed_reads`. A Bash environment file removes inherited
    credential variables, telemetry headers and the API endpoint even for excluded or unsandboxed
    commands; explicit `env` values remain
    available. Sandbox filesystem path lists and environment variable names are validated.
- `draive.claude` no longer sets `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`, with which Claude Code forces
    the permission mode to `default`.

### Changed

- **Breaking:** Direct `ClaudeCodeLaunch` constructors and custom runners must provide and honor
    `settings`, `mcp_servers`, `subagents`, `instructions`, `system_prompt`,
    `additional_directories`, `denied_tools`, `plugin_directories` and `output_schema` and send
    `initialize_request()` and wait for its confirmations. `ClaudeCodeLaunch.prepare_settings`
    returns the settings as a mapping, `prepare_files` only the environment file of `Bash`.
    `ClaudeCodeLaunch.of` derives the fields.
- `allowed_tools` and `disallowed_tools` are settings permission rules. Claude Code also applies
    these rules to the `Bash` sandbox: `Edit(...)` allows can widen writes and
    `WebFetch(domain:...)` allows can widen network access. Explicit sandbox overrides and excluded
    commands can weaken isolation; the sandbox confines `Bash`, not the whole CLI or MCP processes.
- `permission_mode` is `permissions.defaultMode` of the settings, while `model` remains an argument.
    `settings` rejects both `model` and `permissions.defaultMode`.
- Haiway 0.70 (`haiway~=0.70.0`): `Annotated` has to be the outermost annotation of an attribute
    now, so the validators of the optional fields of the `draive.claude` and `draive.codex`
    configurations wrap the whole value (`Annotated[int | None, Verifier(...)]`) and pass an absent
    one through. The internal `_ToolFunction._invoke` is renamed `_invoke_tool`: `Function._invoke`
    is a hook of haiway now.

## 0.124.0

### Added

- `draive.codex` adds `Codex`, `CodexConfig` and `codex_agent` to run the Codex app-server as a
    managed Draive agent with isolated process directories, read-only sandboxing, no sandboxed
    network access and disabled optional capabilities by default. Project instructions and settings
    are separate opt-ins.

- Typed sandbox variants and raw configuration overrides control native execution; persistent native
    sessions, Draive dynamic tools, API key and externally managed ChatGPT token authentication,
    streamed output and lifecycle errors are supported.

- A [Codex agent guide](docs/guides/Codex.md) and opt-in real CLI smoke tests using a local mock
    Responses API, including sandbox checks.

- `draive.claude` runtime permission handling: `ClaudeCode(handling=...)` takes a typed
    `ClaudeCodePermissionHandling` deciding each tool call that is not pre-allowed
    (`ClaudeCodePermissionAllow` / `ClaudeCodePermissionDeny`); without a handler every prompt is
    denied. Handler failures raise `ClaudeCodeHandlerFailed`. `permission_mode` accepts `"default"`.

- Opt-in Claude Code smoke tests (`DRAIVE_CLAUDE_SMOKE=1`) running the real CLI against a local stub
    Messages API, covering sandbox reads, run isolation, environment scrubbing, approvals,
    interrupts and process cleanup.

- `draive.claude` sandboxing on Linux: a run with sandboxed `Bash` is refused with
    `ClaudeCodeUnavailable` when `bwrap` or `socat` is not on its `PATH`, and a sandbox which fails
    to start fails the run with it too.

- `draive.claude` runs sessions with your own identifiers through the low-level API:
    `ClaudeCodeSessionRoot` is exported, `ClaudeCodeSessions.opened(identifier, timeout=None)`
    prepares the root of a session and holds its lock (`ClaudeCodeSessionBusy` when `timeout`
    expires, `ValueError` for a non-UUID identifier), `ClaudeCodeSessions.has_session(identifier)`
    tells whether Claude Code stored its transcript, and `ClaudeCodeConfig.default_allowed_tools`
    gives the permission rules allowed when `allowed_tools` is not set, so a caller can append its
    own. `claude_code_agent` opens its sessions the same way.

- `ToolError`, exported from `draive` and `draive.tools`, reports a failure of a tool to the model:
    its message is presented to the model as it is (truncated like argument errors) and logged.
    Remote MCP tools answering with an error result raise it with the remote content.

- Jobs of haiway 0.68 are exported from `draive`: `Jobs`, `Job`, `JobFunction`, `JobException`,
    `JobSummary`, `JobStatus`, `JobAttempt` with its ends (`JobAttemptEnd`, `JobAttemptFailed`,
    `JobAttemptFinished`, `JobAttemptRetried`, `JobAttemptReturned`), `JobsStore`,
    `InMemoryJobsStore`, `JobsMissing`, `JobDecodeFailure` and `JobContentRejected`, along with
    `ObservabilityLink`. `draive.postgres` exports `PostgresJobStore` and `migrate_postgres_jobs`,
    `draive.rabbitmq` the queue protocols `RabbitMQQueueAccessing`, `RabbitMQQueueDeclaring`,
    `RabbitMQQueueDeleting` and `RabbitMQQueuePurging`.

### Changed

- **Breaking:** requires haiway 0.68: `ctx.spawn_background`, `BackgroundTaskGroup` and
    `ctx.shutdown_background_tasks` are gone - work outliving its scope is a job (`Jobs.register`,
    `Jobs.scope`, `Jobs.spawn`), and `ctx.spawn` outside of any scope raises `ContextMissing`.
    Draive keeps the cleanup it leaves running and the records `CloudwatchObservability` delivers
    alive on its own.

- `CloudwatchObservability` accepts the `links` of a scope: a linked scope starts a trace of its own
    with no parent span and lists the linked traces and spans in its `span.start` event
    (`span.links.trace_id`, `span.links.span_id`). Entering a scope returns the hex of its trace, as
    haiway requires, where it returned the scope identifier.

- Dependencies updated to their latest releases, among them anthropic 2.17, openai 3.63, mistralai
    3.11, google-genai 3.7, mcp 2.3, qdrant-client 1.20 and fastapi 0.165.

- **Breaking:** the model sees a failure of a tool only through `ToolError` and
    `ToolArgumentsException` messages; any other exception is reported by its type only
    (`Tool execution failed with <ExceptionType>`), since earlier releases showed messages which can
    carry secrets. `Toolbox.call` raises `ToolException` with the message of a `ToolError`, and the
    Codex tools bridge answers the model with the message of the `ToolException` of the toolbox.

- Only the latest CLIs are supported: Claude Code 2.1.334 and codex-cli 0.173.0. Legacy code paths
    (the shared Claude Code session layout and its warning, unversioned MCP server statuses, session
    records without hashes) are removed.

- **Breaking:** `draive.claude` drives the CLI over the stream-json control protocol: the prompt is
    a stream-json message, permission prompts reach the host (`--permission-prompt-tool stdio`
    instead of `--permission-prompts none`) and are denied when there is no handler, and stopping a
    run (cancellation, deadline, closing the stream) interrupts the turn first, then closes input,
    terminates and kills, so an interrupted run's session stays resumable.

- `draive.claude` sandboxing: Bash and the file tools can not read the real home, the login's config
    directory or other runs; run roots, launch files and tool sockets live in a private
    `/tmp/drv-<uid>` parent. Subprocess environments are scrubbed
    (`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`, `CLAUDE_CODE_MCP_ALLOWLIST_ENV`). `settings["env"]` is
    validated like `env`. With project or local setting sources the workspace's
    `.claude/settings*.json` are not writable. Subagent text is forwarded.

- **Breaking:** `ClaudeCodeConfig.settings` rejects (`ValueError`) the keys running host commands or
    taking over the credential: `hooks`, `statusLine`, `apiKeyHelper`, `awsAuthRefresh`,
    `awsCredentialExport`, `gcpAuthRefresh`, `otelHeadersHelper`, `proxyAuthHelper`,
    `forceLoginMethod`, `forceLoginOrgUUID` and `fileSuggestion`.

- **Breaking:** a bare `ClaudeCodeRunner` refuses a `ClaudeCodeLocalLogin` credential with
    `ClaudeCodeUnavailable` - only the `ClaudeCode` scope resolves it, as it waits for the refreshes
    of the login.

- **Breaking:** `ClaudeCodeLaunch` lost `directory` (use `workspace.directory`) and gained `files`,
    `workspace`, `budget`, `max_output_bytes` and `handling`; `ClaudeCodeLaunch.prepare_arguments`
    takes `workspace=` instead of `directory=`. Settings and system prompts are passed to the CLI as
    0600 files (`--settings`, `--system-prompt-file`, `--append-system-prompt-file`) instead of
    arguments.

- **Breaking:** `ClaudeCodeWorkspace.prepare` takes a `ClaudeCodeSessionRoot` (from
    `ClaudeCodeSessions.root` or `ClaudeCodeSessions.opened`) instead of `ClaudeCodeSessions`, and
    the state of a session lives in `<state>/runs/<id>/`: sessions stored in the previous shared
    `<state>/claude/` layout are not found.

- **Breaking:** `ClaudeCodeEvent` gained members (`ClaudeCodeReasoning`, `ClaudeCodeReasoningDelta`,
    `ClaudeCodeCompacted`, `ClaudeCodeRetrying`, `ClaudeCodeRateLimit`); a `match` over it needs
    cases for them.

- `draive.codex` stops runs in order - `turn/interrupt`, input EOF, SIGTERM, SIGKILL - and then
    kills the commands the app-server left behind. Shell commands get a minimal `PATH`,
    commentary-phase messages become `codex.commentary` events instead of answer text, a managed
    workspace is its own project root (no parent walk), more default-on Codex features are disabled,
    tool calls outside an active turn are rejected and file errors are translated to typed
    exceptions.

- `draive.claude` on Linux does not set `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`, whose profile opens
    host-wide writable roots (`/tmp`, `/var`, `/home`...) and makes concurrent runs race; the
    `inherit_env` variables are visible to sandboxed commands there, credentials never are. Every
    run, sessions included, gets a short private temporary directory (`/tmp/drv-<uid>`) for the
    sockets of the sandbox. Claude Code leaves `.claude/` in a caller's working directory.

- `draive.codex` hands commands the private temporary directory as `TMPDIR` through
    `shell_environment_policy.set`; setting `TMPDIR` or the run marker there raises `ValueError`.

- Both integrations reap the process tree of a run (snapshots before every stop step, plus an
    environment marker on Linux); on macOS a process detaching before any snapshot can survive.

- Development uses uv 0.13.12.

- `draive.claude` makes `plugin_directories` readable (never writable) by sandboxed commands and the
    file tools, and the default `Read`, `Grep` and `Glob` rules also cover them and the sandbox
    `allowed_reads`; the editing tools stay scoped to the working and additional directories.

## 0.123.0

### Added

- `draive.claude` can use the connectors of a claude.ai account (cloud MCP servers, tools named
    `mcp__claude_ai_<Name>__*`) per run: `ClaudeCodeConfig.connectors` takes
    `ClaudeCodeAccountConnectors(wait=True)`, the default is `ClaudeCodeNoConnectors()`. Connectors
    need a credential with the `user:mcp_servers` scope, a run with any other one fails with
    `ClaudeCodeUnavailable` instead of silently having no connector tools.
- `ClaudeCodeLocalLogin`, a credential of a local Claude Code login (`claude /login`) read from
    `<config_directory>/.credentials.json` (logins kept in the keychain (macOS) are not supported).
    A token about to expire is refreshed under a lock file in `config_directory` (it coordinates
    draive processes only) through `claude auth status`; a run only gets a short-lived
    `ClaudeCodeAccessToken` and can not refresh it, so `refresh_margin` has to be longer than the
    longest run. A run whose token is still valid waits for a refresh at most `refresh_timeout` and
    goes on with its token, the `ClaudeCode` scope waits for refreshes still in flight when it
    exits.
- `ClaudeCodeLoginUnusable`, a `ClaudeCodeUnavailable` raised when a `ClaudeCodeLocalLogin` gives no
    valid token - its credentials file is missing, unreadable or malformed, or its token has expired
    and could not be refreshed - so a caller can tell that logging in again is needed.
- `ClaudeCodeConfig.claude_md` loads the `CLAUDE.md` of the working directory per run without
    enabling the project settings: `ClaudeCodeProjectClaudeMd()` (default `ClaudeCodeNoClaudeMd()`).
    It reads `<directory>/CLAUDE.md` and `<directory>/.claude/CLAUDE.md` only - no ancestors, no
    `CLAUDE.local.md`, no nested files - and the hooks and settings of the project stay off. The
    `CLAUDE.md` of additional directories is excluded unless
    `additional_directories=ClaudeCodeLoadAdditionalClaudeMd()`.
- `ClaudeCodeAccountConnectors` filters connectors: `excluded` (display names, never prefixed with
    `claude.ai `), `excluded_urls` (URL patterns) and `allowed`, `ClaudeCodeAllConnectors()` by
    default or `ClaudeCodeConnectorsAt(urls=...)`, which loads only the connectors at the URLs. An
    allowlist keeps the configured `mcp_servers` (allowed by their names automatically, a run fails
    with `ClaudeCodeUnavailable` when a name has other characters than letters, digits, `_` and `-`)
    and drops every other MCP server, the ones of plugins included. `claudeMdExcludes`,
    `allowedMcpServers` and `deniedMcpServers` of `ClaudeCodeConfig.settings` have to be lists and
    are added to the derived entries instead of replacing them.
- `ClaudeCodeAuthenticationFailed`, a `ClaudeCodeErrored` raised when the API rejected the
    credential of a run (HTTP 401 or an `authentication_error`), so a caller using
    `ClaudeCodeLocalLogin` can tell it and run again. `ClaudeCodeFailure.api_error_type`,
    `ClaudeCodeMCPServer.status` (`ClaudeCodeMCPStatus`) and `.source` are reported from the stream.
- A run with account connectors records the connectors which failed or need an authorization as
    `claude_code.connectors_unavailable` (names only, at most ten) -
    `ClaudeCodeStarted.unavailable_connectors` - and warns only about the ones which failed
    (`ClaudeCodeStarted.failed_connectors`): most connectors which need an authorization were never
    authorized by the account. `ClaudeCodeStarted.failed_mcp_servers` lists the other servers which
    did not connect. Connectors removed by the filters are not reported by Claude Code at all.
- `claude_code_agent(tools=...)` exposes draive tools to Claude Code over MCP, as the `draive`
    server (reserved name, allowed automatically, also next to an allowlist of connectors). Only
    tools with the `response` handling are accepted, a run fails with `ClaudeCodeUnavailable` when
    that server does not connect.
- `ClaudeCodeUnfinished`, a `ClaudeCodeFailed` raised when the output of a run ended without a
    result while no exit of the process is known (it kept running, or a custom runner ended its
    stream).
- A run logs the built-in plugins of Claude Code which the isolating settings do not know (warning)
    and the ones an organization enforces despite being disabled (info), with
    `ClaudeCodeLaunch.leaked_plugins` and `ClaudeCodeLaunch.enforced_plugins`.

### Changed

- **Breaking:** requires haiway 0.67.0. Its State validation and JSON are stricter: a mutable plain
    default (`{}`, `[]`, `set()`) of a State attribute raises `TypeError` when the class is created
    \- use `Default(factory=...)` or an immutable value - no string is parsed into a number, and
    `to_json` writes compact, strict JSON. The JSON schema of a State describes the strict form it
    writes: `datetime`, `time`, `timedelta`, `UUID` and `bytes` state a `pattern` of their spelling
    instead of a `format`, enums list their values without the names of their members and a closed
    tuple states `minItems` and `maxItems`.
- OpenAI strict structured output and strict tool parameters keep the `pattern` of a string, which
    strict mode accepts and follows - the spelling of a datetime, time, duration, UUID or bytes
    value is enforced as well. A fine-tuned model (`ft:`), whose strict mode does not support
    `pattern`, gets such a schema unenforced instead.
- The simplified schema injected into a model prompt names a datetime, a time and a duration
    (`date-time`, `time`, `duration`) by the pattern haiway states for them.
- Development uses uv 0.13.10.
- **Breaking:** `claude_code_agent` keeps memory only as `sessions` (`ClaudeCodeSessions`), the
    `memory` argument and `AgentMemory` support are removed - a call without sessions is a fresh
    session.
- **Breaking:** `ClaudeCodeConfig.tools` is empty by default, a run has no built-in tools unless
    they are listed (it was `Read`, `Grep` and `Glob`).
- **Breaking:** runs with `Bash` among the `tools` are sandboxed by default -
    `ClaudeCodeConfig.sandbox` is `ClaudeCodeSandbox()`, which confines the commands to the working
    and additional directories with the sandbox of Claude Code (strict: nothing reruns outside of
    it, a run fails when the sandbox can not start - Linux needs bubblewrap, socat and unprivileged
    user namespaces). Commands stay allowed by the `allowed_tools` rules (no auto-approval), network
    is blocked unless `allowed_domains`; `ClaudeCodeSandbox` takes `allowed_writes`,
    `denied_writes`, `denied_reads`, `allowed_reads`, `excluded_commands`, `allowed_domains` and
    `denied_domains`. Use `ClaudeCodeNoSandbox()` within a container which isolates the run, extra
    keys go to `settings["sandbox"]`. Without the sandbox `Bash` can call draive tools directly, so
    `disallowed_tools` rules for them are not enforced against it.
- The `claude` executable is resolved from `binary=`, `CLAUDE_CODE_BINARY` and the `PATH` only.
- The launch helpers (`build_launch`, `claude_arguments`, `claude_environment`, `claude_settings`,
    `inherited_environment`, `verify_connectors`, `verify_allowed_servers` and `verify_claude_md`)
    are no longer module functions of `draive.claude.launch`, they are `ClaudeCodeLaunch.of`,
    `prepare_arguments`, `prepare_environment`, `prepare_settings`, `inherited_environment`,
    `verify_connectors`, `verify_allowed_servers` and `verify_claude_md`. The plugin which an
    organization enforces is no longer hardcoded.
- Runs always exclude the private `CLAUDE.md` of the user (`~/CLAUDE.md`, `~/CLAUDE.local.md`,
    `~/.claude/CLAUDE.md` and `~/.claude/**`) through `claudeMdExcludes`, configured exclusions are
    added to them.
- The text blocks of the agent are streamed apart as paragraphs.
- `ClaudeCodeLaunch.credential` is now a `ClaudeCodeResolvedCredential`, and `ClaudeCodeRunner` has
    a `resolving` (`ClaudeCodeResolving`) of the credential of each run. New exports:
    `ClaudeCodeAccessToken`, `ClaudeCodeResolvedCredential`, `ClaudeCodeResolving` and
    `ClaudeCodeConnectors`.
- `ClaudeCodeMCPServer` keeps the `status` and `source` Claude Code reports, `connected` is derived
    from the status and it is no longer a constructor argument.
- `ClaudeCodeErrored` and `ClaudeCodeUnavailable` are not `final` anymore,
    `ClaudeCodeAuthenticationFailed` and `ClaudeCodeLoginUnusable` extend them.
- `MCP_CONNECTION_NONBLOCKING` is a reserved environment variable of runs, a configuration setting
    it in `env` or `inherit_env` is refused.
- Provider model support moves to the current generations (OpenAI GPT 5.0+, Claude 5.0+, Gemini 4
    and `gemini-3.8-flash`): model name `Literal`s of `OpenAIResponsesConfig` (gpt-6.x, gpt-5.4+),
    `OpenAIRealtimeConfig` and `AnthropicConfig` list the current models only.
- `OpenAIResponsesConfig.reasoning` accepts `"minimal"`. **Breaking:**
    `OpenAIImageGenerationConfig.model` defaults to `gpt-image-2.6-sunburst` (the gpt-image-1 family
    shuts down on 2026-12-01).
- `AnthropicConfig.thinking` accepts `"between_tools"`.
- `GeminiConfig.thinking_level` accepts `"xhigh"`. **Breaking:** `GeminiConfig.thinking_budget` is
    removed, use `thinking_level`.
- `MistralChatConfig.reasoning_effort` (`none`, `low`, `medium`, `high`) is sent with the request
    when set.
- **Breaking:** `BedrockChatConfig.temperature` defaults to `Missing` and is sent only when set (it
    was always sent as `1.0`).
- **Breaking:** Anthropic falls back to automatic tool selection, with a warning, when a tool call
    is required or a specific tool is selected - Claude Fable 5.2, Opus 5.5 and Sonnet 5.5 reject a
    forced `tool_choice`, the fallback applies to every model alike. A toolbox suggestion no longer
    guarantees a tool call on Anthropic.

### Fixed

- Ollama structured output names the spelling of a datetime and a time as a `format` and of a
    timedelta in the field description, instead of dropping haiway's pattern unguided. An optional
    field (`anyOf` with `null`) no longer turns the whole schema into generic JSON.
- Ollama structured output accepts closed tuples, haiway 0.67 states them with `items` of `false`
    which failed schema normalization with a `TypeError`.
- Completion-based decisions list options as `<option identifier="...">description</option>`, a
    `- id: description` listing made models answer with the whole line and fail the decision.
- SurrealDB field definitions keep their types under haiway 0.67.0: they follow the attributes as
    haiway resolves them - type aliases, forward references and tuples included - instead of the
    JSON schema of a State, which no longer tells a `datetime` or a `bool` apart. An attribute which
    can be `Missing` is an `option`, as a missing value is left out of the record.
- An MCP tool whose input schema has a closed tuple without `minItems` and `maxItems` loads again:
    the length of the tuple is stated - every position required unless the schema says otherwise,
    and no more items than positions - after references are inlined and their sibling bounds merged.
    A closed tuple which requires more items than its positions is refused.
- Bedrock Converse requests leave out `stopSequences` when none are configured - every request
    without them carried the unset value and was refused by botocore before it was sent.

## 0.122.0

### Changed

- Requires haiway 0.65.0. A `TypedDict` attribute now refuses keys it does not declare instead of
    dropping them, and `State.from_mapping`, `State.from_json` and `State.from_json_array` accept
    `ignore_extra=True` to skip unknown keys.
- Dependencies refreshed to their latest releases.
- `ModelToolFunctionSpecification.parameters`, `Tool.parameters` and the `parameters` of
    `CoroutineTool` and `tool` take `ModelToolParameters`: a `ModelToolParametersSpecification` or a
    plain JSON schema mapping, as declared by external tools.

### Fixed

- MCP tool input schemas are translated into `ModelToolParametersSpecification`, they failed to
    convert under haiway 0.65.0: references to `$defs` and `definitions` are inlined (recursive
    definitions anchored as recursive States are), references with sibling keywords and `allOf`
    branches are combined, `oneOf` becomes `anyOf`, `const` a single value `enum`, arguments of root
    `anyOf` branches become arguments (alternatives of a property kept as `anyOf`), objects get an
    explicit `additionalProperties` and keywords which only constrain values further (`default`,
    `minimum`, `pattern`...) are skipped. A tool whose schema can not be translated without changing
    what it accepts is skipped with a warning instead of failing the whole tools fetch. Schemas with
    keywords outside of `ModelToolParametersSpecification` (`title`, `default`, `minimum`, `$defs`
    and `$ref`, `oneOf`...) failed to convert under haiway 0.65.0, and `$defs` were dropped before.
- Gemini skips the thinking config when the thinking budget is zero (0.121.1).

## 0.121.0

### Changed

- Requires haiway 0.64.0.
- `Gemini()` and `Ollama()` provide `DecisionModel` within their default features.
- Gemini requires google-genai 3.6.1, Ollama requires ollama 0.6.3.
- Public re-exports from haiway now include `StateResponse` of `draive.starlette` and
    `draive.fastapi` (haiway 0.64.0), which answers with a `State` or a sequence of them as the JSON
    body.

### Added

- `draive.claude` - a Claude Code agent (`claude_code_agent`) running the `claude` executable as a
    fully managed process, no extra needed (see `docs/guides/ClaudeCode.md`):
    - Authenticates only with the given credential, `ClaudeCodeApiKey` or `ClaudeCodeOAuthToken`
        (`ClaudeCode`), handed over through a file descriptor and kept out of arguments, environment
        and reprs. The user login is out of reach of the isolated process and runs reporting another
        authentication are stopped.
    - `ClaudeCodeConfig` configures the model and effort, permission mode, tools and rules, limits
        (turns, cost, deadline), MCP servers, subagents, plugins, settings, directories, environment
        and compaction. It refuses what can not work when created, `compaction` and credentials are
        sum types. Runs are isolated and read-only by default, the file tools are confined to the
        working and additional directories, `setting_sources` opts into the project `CLAUDE.md`.
    - Streams text and tool use as `ProcessingEvent`s, supports images, failures are the variants of
        `ClaudeCodeFailed` (`ClaudeCodeErrored`, `ClaudeCodeTimedOut`, `ClaudeCodeEnded`,
        `ClaudeCodeOutputTooLarge`) and `ClaudeCodeUnavailable`, MCP servers which fail to connect are
        reported.
    - The `memory` of the agent is either `AgentMemory` of draive or `ClaudeCodeSessions` kept by
        Claude Code in a state directory, resumed also after an interrupted run. Sessions are found by
        the stable identity of the agent.
    - Exports Claude Code telemetry to the collector of draive with the trace of the calling agent
        continued (`ClaudeCodeTelemetry`), and records usage and cost in draive telemetry.
    - A run is stopped with its closed stream, cancellation or deadline - terminated gracefully,
        killed after `stop_grace` - and on Linux what it started with its environment marker is
        stopped too, also a command detached from the process group. POSIX platforms only.
- `Step.route(criteria, *steps, input=)` lets `DecisionModel` pick the step to execute from the
    context (or a custom `StepDecisionInputPreparing`), steps are offered by the `name` and
    `description` of their meta.
- `Step.meta` and `Step.with_meta(...)`, wrapping modifiers (`with_retry`, `with_timeout`,
    `with_fallback`, ...) keep the meta of the step.
- Decision generation: `DecisionGeneration` with `decide`, `check`, `choose`, `select` and `rate`
    answering `DecisionCheck`, `DecisionChoice`, `DecisionSelection` and `DecisionRating` questions
    about a shared input. Options and levels are `DecisionOption`s carrying caller meta, answers
    carry the decided option with backend specific values (i.e. calibrated probabilities) in meta. A
    decision backend has to be bound; `generate_completion_decisions` is the optional implementation
    answering with structured `GenerativeModel` completions (slow and costly, never used
    implicitly). See `docs/guides/BasicDecisionGeneration.md`.
- `DecisionModel` (`draive.models`) - thin decision layer next to `GenerativeModel` holding the
    decision question and answer types and the backend, `DecisionGeneration` is the high level
    facade over it. Providers install `DecisionModel`.
- Gemini Decisions API support (`GeminiDecisionConfig`), Ollama decision models support
    (`OllamaDecisionConfig`) and `draive.systemone` (`draive[systemone]`) for any System One API
    server - TypeSafe Jev, Ollama, gateways or self-hosted OpenJev.
- Decision telemetry: `record_decision_invocation` (attributes `decision.provider`,
    `decision.model`, `decision.questions`, `decision.question_types`) and `record_decision_metrics`
    (counters `decision.questions`, `decision.requests`), recorded by the Gemini, Ollama, System One
    and completion based decision backends.
- `State` types take a `description` class keyword (haiway 0.63.0), e.g.
    `class Answer(State, description="Final answer")`. It is written into the type's JSON schema, so
    structured output, tool arguments and MCP specifications carry it, and it survives `python -OO`.

### Fixed

- Merging many text chunks into `MultimodalContent` is linear instead of quadratic, joining a run of
    texts once. Together with a text fast path of `model_output_blocks` aggregating long output
    streams is up to ~35x faster (32k chunks: 131 ms to 3.7 ms).
- Gemini requests with system instructions no longer fail on the Gemini Developer API, the client
    uses its `v1beta` API version unless a version or Vertex AI is selected explicitly.

## 0.120.0

### Changed

- Requires Python 3.15 and haiway 0.62.1.
- `draive.utils.gather_all` is removed in favor of haiway `gather` (exported from `draive`). Several
    coroutines failing together now raise an `ExceptionGroup` instead of the first failure.
- `draive.fastapi` no longer exports `ExceptionHandling` (removed in haiway 0.62.1), pass the
    unhandled error handler to `application(..., exception_handler=...)` as a plain callable.
- Resource templates use haiway `URITemplate` for expansion, matching and verification.
    `ResourceReferenceTemplate.template_uri` is a `URITemplate` (serialized as
    `{"template": "..."}`), `@resource(uri_template=...)` accepts a string or a `URITemplate`. URIs
    carrying undeclared query parameters (for templates without a query) or encoded separators
    within host variables are refused, a missing required variable fails the expansion, aliased
    variables expand correctly.
- Resource template variables always have to match declared function arguments, a variadic
    `**kwargs` no longer makes the declaration accept an undeclared variable. It remains available
    for extra arguments of `resolve(...)`.
- Public re-exports from haiway now include `URITemplate`, `DefaultEnv`, `DefaultFactory`,
    `Directory`, `PaginationToken`, `Paths`, `ScopeKind`, `gather` and `parse_bool`.
- Mistral reads `MISTRAL_ENDPOINT` as an alias for `MISTRAL_SERVER_URL`.
- SurrealDB 3.x or newer is required (verified with 3.2 and 4.0).

### Added

- `ToolArgumentsException` is exported from `draive` and `draive.tools`.
- `skills/draive` - an Agent Skill for coding agents writing Draive code.
- Telemetry: provider failure/rate-limit metrics, embedding token usage, tool invocations, guardrail
    verdicts, evaluator suite case errors and durations, Qdrant and SurrealDB operation metrics,
    per-root AWS CloudWatch traces.
- `ConversationException`; iteration limits raising typed exceptions: `max_iterations` for agents
    and steps, a fixed limit of 32 for conversation completion.
- `docs/guides/Resources.md`.
- `GenerationOutputMissing` raised by image and audio generation instead of a bare `ValueError`;
    `AWSInvalidArgument`.

### Fixed

- MCP resource URIs survive the client identifier round trip: custom schemes without an authority
    (`notes:///docs/a`) keep their `//`, and dots within client identifiers are escaped
    (`my%2Eserver`) so listed URIs route back to the client which listed them unambiguously.
- MCP: cyclic pagination cursors no longer loop forever, a failing `MCPClients` enter releases the
    clients which already entered, closing releases every client, duplicate client identifiers are
    rejected, tool name collisions across servers are logged, resource links are passed through
    instead of failing the tool call (client and server), the ASGI apps no longer return debug
    tracebacks, the SSE endpoint returns a response on disconnect and clients accept an optional
    `request_timeout` for every request.
- Ollama tool calls no longer emit a Pydantic serializer warning for open tool parameters.
- Provider adapters translate SDK failures into typed model exceptions consistently (OpenAI,
    Anthropic, Mistral, Gemini, Ollama, Cohere, vLLM, Bedrock).
- Evaluation: invalid score bounds and empty suites are rejected, suite case errors become failed
    results, evaluator signature errors surface. Out-of-range evaluator scores become errored zero
    results, `EvaluationScore` ordering accepts ints, `Evaluator.average` is rounding-safe, suite
    file storage bootstraps a missing file on `add_case` (written atomically, a missing file raises
    `FileNotFoundError` on load), `add_case` rejects duplicate identifiers with `ValueError`,
    scenario names with spaces are normalized, brief case reports format performance.
- Guardrails: `GuardrailsFailure` from a moderation checker stays a failure. Bedrock guardrails
    report topic, PII, word and contextual grounding violations. Vector similarity evaluators absorb
    float error for identical vectors and score NaN as zero.
- Postgres, Qdrant and SurrealDB integrations: transactions, batching, MMR overfetch, quoting and
    error types.
- Unsupported multimodal elements and non-multimodal tool results raise typed errors.
- Toolbox: a tool cancelled from within still answers its request; `filtered(tools="name")` matches
    exact names. Skills load from paths below symlinked directories. Rate limit delays are finite
    and non-negative. `ModelSessionEvent` turn payloads round-trip JSON. Realtime conversations keep
    memory order across tool calls and deliver tool events while the provider is silent; templated
    conversation messages keep multimodal arguments.
- Tools: argument validation failures (invalid, missing or unexpected argument) reach the model with
    an actionable message, other tool errors stay generic. `Toolbox.handle` returns responses in
    request order while still executing concurrently and streaming events. Input validation in
    `Toolbox`, `AgentMemory.volatile` and `ModelGeneration.generate` raises `ValueError`/`TypeError`
    instead of asserting. `model_rate_limit` honours HTTP-date `Retry-After`. Skill loading
    tolerates a leading BOM and ignores unknown frontmatter keys.
- Realtime conversations: a failed or cancelled tool handler answers its request with an error
    response, an assistant turn interrupted by a user turn is remembered separately, empty turns are
    not remembered. OpenAI realtime completes each assistant item once, sends one `response.create`
    per tool-call batch, tolerates benign error events and malformed tool arguments or audio (typed
    `ModelOutputInvalid`). Gemini live drops interrupted partial output and keeps generated
    function-call identifiers stable.
- Providers: OpenAI Responses maps in-stream rate limits to `ModelRateLimit`, fails on a missing
    terminal event, separates reasoning summary parts. Gemini 503/UNAVAILABLE and Bedrock stream
    `serviceUnavailable` are retryable. Anthropic and Bedrock skip blank text blocks and empty
    turns, Bedrock keeps role alternation. Mistral and vLLM put tool messages before user content,
    Mistral groups parallel tool calls in one assistant message. Foreign reasoning blocks are
    dropped on replay instead of raising (OpenAI, Anthropic, Gemini).
- Evaluation: scenarios raise on invalid arguments, `EvaluatorResult.performance` is 100% for zero
    thresholds, `Evaluator.average` keeps errors of failed inputs, results compare with foreign
    types via `NotImplemented`, keyword matching uses `casefold`, reports escape XML. Bedrock
    guardrails reject unsupported media with `GuardrailsFailure` and skip empty content. `suite(n)`
    int is a count, float a fraction, bool is rejected.
- Templates and steps: file-backed `TemplatesRepository` serializes access and writes atomically;
    `prepare_instructions` teaches `{%variable%}` placeholders; splitters respect `part_size` with
    overlap; `with_timeout` only reports its own timeout and rejects non-finite or non-positive
    limits; resource template parameters keep text for string unions; embedding search/MMR handle
    negative limits, NaN and empty vectors; `ArtifactContent` `get_int` rejects bool, `get_float`
    accepts int, `to_str` keeps unicode readable, `of(hidden=False)` un-hides; `cosine_similarity`
    never leaks NaN for infinite input.
- MCP server: readable validation message for missing tool arguments, `text/*` and `+json` resources
    are served as text, resource templates of mixed arities type-check.
- AWS: S3 references percent-encode keys, failures are translated consistently, failed downloads
    leave no partial file and written files get the umask-default mode, `list(limit=0)`
    short-circuits, non-ASCII metadata raises `AWSInvalidArgument`. SQS translates missing queues,
    formats booleans, accepts `http(s)` queue URLs, `reject()` releases the message immediately
    (configure a dead-letter queue). Observability attribute sanitizing never raises.
- Qdrant: `limit=0` returns nothing, `None` in equal/not-equal requirements is supported.
- Realtime conversation memory remembers tool requests and responses (as `ConversationEvent`
    entries), so recalled context matches what the model saw.
- Conversation memory recall merges adjacent same-kind context elements (inputs or outputs) into
    one, so providers always get a valid input/output alternation after interrupted or empty turns.
- OpenAI realtime requests the follow-up response only after the originating response finished and
    all of its tool calls were answered. Realtime conversations wait for tool output only while a
    tool is running. AWS observability reports unsupported attribute values by type name only.
    `Evaluator.average` ignores non-text `error` meta. `EvaluatorSuite.add_case` bootstraps only the
    built-in file storage, a custom storage raising `FileNotFoundError` propagates. The MCP server
    serves undecodable text resources as blobs.
- Gemini Live coalesces adjacent audio chunks of a completed turn into a single resource block (the
    live stream still emits every chunk). Bedrock raises `ValueError` when the closing model input
    has no deliverable content instead of sending a request ending on an assistant message.
- vLLM materializes message content so SDK request retries no longer send empty tool or user
    content, sends empty tool results as an empty string and raises `ModelOutputInvalid` for
    non-object tool arguments. Ollama sends tool messages before user content and skips empty
    assistant messages. vLLM and Ollama failure reasons are never empty. Anthropic tool-result
    content is materialized as well (retry-serialization pin tests for Anthropic and OpenAI).
- Mistral: non-object tool arguments raise `ModelOutputInvalid`, moderation keeps the highest score
    per category across inputs. Cohere on Bedrock: throttling and capacity errors raise
    `ModelRateLimit`, validation errors `ModelInputInvalid`. Mistral and Cohere embeddings raise
    `ModelOutputInvalid` for inconsistent responses instead of `ValueError`. Mistral HTTP errors
    report only the status and the short provider message, never the response body.
- Realtime conversation memory remembers tool exchanges observed from the session (OpenAI Realtime)
    and flushes pending assistant output on session close and once a tool-using turn completes
    (Gemini Live), deduplicating requests and responses by identifier. User text written through
    `write()` is still not remembered.

### Breaking behavior notes

- S3 `s3://bucket/key` references are percent-decoded when parsed. References stored by earlier
    releases whose keys contain a literal `%XX` sequence must be re-encoded.
- Tool responses of `Toolbox.handle` follow request order, evaluator scenarios raise on invalid
    arguments, S3 upload raises `AWSInvalidArgument` for non-ASCII metadata, Bedrock guardrail
    violation keys carry a category prefix (`topic:`, `pii:`, `word:`, `grounding:`),
    `ModelSessionEvent.turn_completed` accepts only `ModelInput | ModelOutput`.
