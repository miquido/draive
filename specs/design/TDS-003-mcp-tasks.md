# TDS-003 — MCP tasks

- Status: draft
- Version: 0.1 (round 1: grounded outline, requirement list and open questions; requirement bodies
    follow the answers to the blocking questions)
- Date: 2026-12-07
- Author: not given by the brief
- Grounded at: d1e0390 (branch `feature/mcp-rewrite`, plus uncommitted changes to `AGENTS.md`,
    `Makefile` and `README.md` and the untracked `specs/`); haiway 0.68.1 as installed in `.venv`
- Related: [TDS-001](TDS-001-mcp-core.md) (the MCP core this specification builds on; changes to it
    in [Required from TDS-001](#required-from-tds-001)); [TDS-002](TDS-002-mcp-skills.md) (the
    extension layering this document follows)

## Purpose

This specification defines draive's implementation of the MCP Tasks extension
(`io.modelcontextprotocol/tasks`) in `draive.mcp`, built on the extension points of
[TDS-001](TDS-001-mcp-core.md) and on haiway's durable jobs: an `MCPServer` running draive tools as
MCP tasks backed by haiway jobs, and an `MCPClient` driving a remote task of a `tools/call` to its
final result. It also defines how a task reaches the model and the migration of existing callers.
Its audience are the draive maintainers who implement it.

The document is a `draft` of round 1. It holds the facts the design rests on, the requirement list
and the open questions; the blocking questions ([OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs) to
[OQ-9](#oq-9--task-handles-on-the-client)) decide the interfaces, so the requirement statements and
acceptance criteria are written once they are answered.

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals. Quotations of the MCP specification and of its extensions keep their own capitalised
keywords; they bind the protocol, not this document.

## Glossary

Terms of [TDS-001](TDS-001-mcp-core.md#glossary) (MCP, extension, `MCPClient`, `MCPServer`,
model-visible failure, tools bridge, server lifespan, request metadata) keep their meaning here.

| Term             | Definition                                                                                                                                                                                                    |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tasks extension  | The MCP extension `io.modelcontextprotocol/tasks`, specified by SEP-2663 and the `ext-tasks` repository ([R-1](#references), [R-4](#references), [R-7](#references)).                                         |
| Task             | The durable state machine of one `tools/call` the server chose to run asynchronously, identified by a task ID and polled with `tasks/get` ([R-1](#references)).                                               |
| Task ID          | The `taskId` string of a task; the only handle a client holds ([R-6](#references)).                                                                                                                           |
| Task status      | One of `working`, `input_required`, `completed`, `failed`, `cancelled`; the last three are terminal ([R-1](#references)).                                                                                     |
| Task result      | `CreateTaskResult`: a result with `resultType: "task"` carrying the task fields, the answer to a `tools/call` the server runs as a task ([R-6](#references)).                                                 |
| Declaring client | A client whose request carries `io.modelcontextprotocol/tasks` in `clientCapabilities.extensions` ([R-1](#references)); the declaration travels per request (TDS-001 FR-68).                                  |
| Task tool        | A draive tool of an `MCPServer` that the server runs as a task for a declaring client ([OQ-4](#oq-4--which-tools-run-as-tasks)).                                                                              |
| Job              | A haiway durable job: a registered coroutine function with one `State` argument and a `State` result, stored in a job store and run by a jobs runtime (`haiway/context/jobs/access.py:142-150`).              |
| Job store        | A haiway `JobsStore`: `InMemoryJobsStore` (one process) or `PostgresJobStore` (shared by every runtime using one database) (`haiway/context/jobs/memory.py:323-335`, `haiway/postgres/jobs.py:875-893`).      |
| Jobs runtime     | What `Jobs.scope(store=..., concurrency_limit=...)` binds for its duration: it makes `Jobs.spawn`, `Jobs.handle` and `Jobs.query` available and claims and runs jobs (`haiway/context/jobs/access.py:27-98`). |
| Job status       | haiway `JobStatus`: `pending`, `claimed`, `failed` or `finished`, derived from the job's last attempt (`haiway/context/jobs/types.py:40`, `501-518`).                                                         |
| Task owner       | The principal of TDS-001 FR-111 under which a task was created, reduced to a key the server compares on every task request, if [OQ-7](#oq-7--access-to-a-task) binds tasks to their creator.                  |
| Task TTL         | `ttlMs` of a task: how long after creation the server keeps it, in integer milliseconds, `null` for unlimited ([R-6](#references)). Not the cache `ttlMs` of TDS-001 D-15, which describes result caching.    |
| Poll interval    | `pollIntervalMs` of a task: the suggested delay between two `tasks/get` of one task, in integer milliseconds ([R-6](#references)).                                                                            |

## Decisions

| ID  | Question | Decision                                                                                                                                                                                                                                                                                                                                                                                            | Source | Date       |
| --- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ---------- |
| D-1 | brief    | The Tasks extension is built strictly on the extension points of [TDS-001](TDS-001-mcp-core.md) (FR-65 to FR-70, FR-86, FR-87, FR-131, FR-132); TDS-001 is not edited, and what it lacks is listed as [Required from TDS-001](#required-from-tds-001).                                                                                                                                              | brief  | 2026-12-07 |
| D-2 | brief    | TDS-001 decisions bind: modern `2026-07-28` protocol only (TDS-001 D-6); Streamable HTTP only, no stdio (TDS-001 D-20); OAuth postponed, the authentication and authorization hooks only (TDS-001 D-24, D-34); no elicitation, prompts, completions, roots, sampling or logging (TDS-001 D-7 to D-9); no progress notifications (TDS-001 D-19); JSON responses except subscriptions (TDS-001 D-17). | brief  | 2026-12-07 |
| D-3 | brief    | Tool failures stay visible to the model (TDS-001 D-5); the server sets the cache fields `ttlMs` `0` and `cacheScope` `"private"` (TDS-001 D-15); `structuredContent` maps to artifacts (TDS-001 D-18, D-31, D-32); metrics are recorded per method and outcome (TDS-001 D-22).                                                                                                                      | brief  | 2026-12-07 |
| D-4 | brief    | The extension is opt-in per side, as TDS-002 D-8, because MCP requires a developer opt-in for every extension at every stage ([R-2](#references)): a client declares it only when configured to, a server serves tasks only when configured to.                                                                                                                                                     | brief  | 2026-12-07 |
| D-5 | brief    | Tasks run on haiway durable jobs (`haiway.context.jobs`), with `InMemoryJobsStore` and `PostgresJobStore` as the stores; every statement about jobs is grounded in the installed haiway 0.68.1.                                                                                                                                                                                                     | brief  | 2026-12-07 |
| D-6 | brief    | The project is pre-release: no backward-compatibility guards; existing callers are migrated.                                                                                                                                                                                                                                                                                                        | brief  | 2026-12-07 |
| D-7 | brief    | Project rules bind: strict typing; haiway `State` without `from __future__ import annotations` in `State` modules; `ctx` scoping and observability; typed exceptions; each layer releases its streams in an inline `try`/`finally`; public type-specific helpers are class or static methods; `ctx.spawn` for concurrency and haiway `Jobs` for durable or detached work.                           | brief  | 2026-12-07 |
| D-8 | brief    | How a task reaches the model (blocking call, handle polled by a tool, or result deferred to a later turn) is not assumed; it is [OQ-2](#oq-2--how-a-task-reaches-the-model). Whether tasks reach Claude Code and Codex is not decided; it is recorded as an assumption or a question.                                                                                                               | brief  | 2026-12-07 |

## Context and scope

### The extension as found

Facts in this section are per WebExplorer unless marked as read here (see
[Unverified](#unverified)).

- Stage. The extensions overview lists "MCP Tasks | Beta, to Core" ([R-2](#references)); the
    `ext-tasks` README lists the `2026-07-28` schema as "Stable" and `draft` as "Development"
    ([R-3](#references)). Neither is Experimental ([C-1](#conflicts-between-sources)). Extensions
    "are always disabled by default and require explicit opt-in from the developer, at every stage";
    "An absent `revision` means the initial revision, and a peer that receives a `revision` it does
    not know should not enable the extension" ([R-2](#references)).
- Declaration. The server puts `"io.modelcontextprotocol/tasks": {}` under `capabilities.extensions`
    of `server/discover`; a client puts the same key under
    `_meta["io.modelcontextprotocol/clientCapabilities"].extensions` of a request.
    `TasksExtensionCapability = Record<string, never>`: "An empty object indicates support; no
    extension-specific settings are currently defined." ([R-1](#references), [R-6](#references)).
- Creation. Only `tools/call` can become a task. "The server is the sole decider; clients do not
    signal task preference on the request itself." The legacy `task` parameter of `CallToolRequest`
    "is removed; servers MUST ignore it" ([R-4](#references), [R-7](#references)). There is no
    per-tool `execution.taskSupport` in the extension's schema ([R-6](#references)).
- Durability. A server MUST NOT return a task result "until a `tasks/get` for the returned `taskId`
    would resolve"; "In eventually-consistent environments, the server MUST wait for consistency
    before responding" ([R-4](#references), [R-7](#references)).
- Task fields ([R-6](#references)): `taskId` (string), `status`, `statusMessage?` (string),
    `createdAt` and `lastUpdatedAt` (ISO 8601 strings, both required; `lastUpdatedAt` is only "ISO
    8601 timestamp when the task was last updated"), `ttlMs` (integer or `null`, required),
    `pollIntervalMs?` (integer). Variants by status: `InputRequiredTask` adds `inputRequests`,
    `CompletedTask` adds `result: { [key: string]: unknown }`, `FailedTask` adds
    `error: JSONRPCErrorObject` (`code`, `message`, `data?`); `working` and `cancelled` add nothing.
    `CreateTaskResult` is `Result & Task` with `resultType: "task"`.
- Methods ([R-4](#references), [R-6](#references)): `tasks/get` (`taskId`) returns the detailed task
    with `resultType: "complete"`; `tasks/update` (`taskId`, `inputResponses`) answers outstanding
    input requests and returns an empty acknowledgement; `tasks/cancel` (`taskId`) returns an empty
    acknowledgement. There is no `tasks/list` and no `tasks/result`: "Because there is no
    `tasks/list`, a server cannot inadvertently leak the existence of one caller's tasks to
    another."
- Status rules. "`completed`, `failed`, and `cancelled` are terminal — once reached, the task's
    state does not change" ([R-1](#references)). "If the request completed with a result (even if
    `isError: true` for tool results), the task uses `completed` status"; `failed` "MUST NOT be used
    to represent non-JSON-RPC errors" ([R-4](#references)).
- Errors. "Invalid or nonexistent taskId: -32602 (Invalid params)", which servers MUST return for
    `tasks/get` and SHOULD for `tasks/update` and `tasks/cancel`, with the example message "Failed
    to retrieve task: Task has expired"; "Missing required client capabilities: -32021", which
    servers MUST return to a non-declaring client sending `tasks/get`, `tasks/update` or
    `tasks/cancel`, or asking for task notifications on `subscriptions/listen`; `-32603` for
    internal errors ([R-4](#references), Protocol Errors and Task Status Notifications;
    [R-7](#references)).
- Non-declaring clients. "A server MUST NOT return CreateTaskResult to a client that did not include
    the extension capability on its request", "regardless of prior declarations"; "If a server is
    unable to service a request to a client that does not declare this extension capability without
    returning CreateTaskResult, the server MUST return an error with the code -32021"
    ([R-4](#references), Capability Negotiation).
- TTL. "Time-to-live duration from creation in integer milliseconds, null for unlimited. The server
    may discard the task after the TTL elapses. This value MAY change over the lifetime of a task.";
    servers "MAY mark a task as `failed` at any point after the TTL elapses, and subsequently delete
    it at any time"; "Servers are not required to retain tasks indefinitely" ([R-4](#references),
    [R-6](#references), [R-7](#references)).
- Polling. `pollIntervalMs`: "Clients SHOULD honor this value to avoid overwhelming the server";
    "Servers MAY rate-limit clients polling more frequently than the recorded `pollIntervalMs`"
    ([R-4](#references), [R-6](#references)).
- Push. "Servers MAY push status updates via `notifications/tasks` notifications in addition to
    servicing client polls"; clients "MAY continue polling `tasks/get` ... but need not do so"; a
    `subscriptions/listen` filter gains `taskIds`, whose acknowledgement lists "the task IDs it has
    agreed to send task status notifications for, if any"; and "`notifications/progress` and
    `notifications/message` notifications MUST NOT be sent on the `subscriptions/listen` stream for
    a task" ([R-4](#references)). The base subscriptions page has no `taskIds` ([R-8](#references)).
- Input. A task in `input_required` lists its `inputRequests` in `tasks/get`, answered through
    `tasks/update`; "Servers SHOULD resolve multi round-trip exchanges synchronously before
    returning a task" ([R-4](#references), [R-7](#references)).
- Cancellation. On `tasks/cancel`, "The server MUST acknowledge the request with an empty result";
    "A server is not obligated to actually stop the work; it is only obligated to acknowledge the
    request. Eventual transition to `cancelled` is not guaranteed."; "The `notifications/cancelled`
    notification MUST NOT be used for task cancellation"; "Servers SHOULD return a JSON-RPC error if
    the taskId does not correspond to a known task" ([R-4](#references)). Cancelling a terminal task
    is not addressed in the sections read.
- Security. Task IDs: "A server MAY use task IDs as bearer tokens for a server's stored state";
    "Servers MUST generate them with sufficient entropy that a third party cannot enumerate or guess
    them"; "Auth binding. Servers MUST perform authentication and authorization checks on each
    task-related request to ensure that the client has permission to access a task"; "Because there
    is no `tasks/list`, a server cannot inadvertently leak the existence of one caller's tasks to
    another". The text read does not say that a task is visible only to the principal that created
    it ([C-7](#conflicts-between-sources)). Hosts "MUST apply the same trust model to these payloads
    as they would to standard elicitation/sampling requests. A task is not a higher-trust channel."
    ([R-4](#references)).
- Clients. Clients "SHOULD persist task IDs to durable storage so that polling can resume after a
    crash or restart" ([R-4](#references)). `statusMessage` "MAY be exposed to the end-user or
    model"; the extension says nothing else on how a host presents a task to a model
    ([R-4](#references)).
- Implementations. Claude Code: "MCP tasks are in public beta in the Claude Code terminal", for
    servers "connected on protocol revision 2026-07-28", with the opt-out
    `CLAUDE_CODE_DISABLE_MCP_TASK_BACKGROUND` ([R-10](#references), 2026-11-06); whether it declares
    the identifier and polls `tasks/get` is not verified, and the client matrix leaves its Tasks
    cell blank ([R-11](#references)). Codex: no statement found ([R-16](#references)). The
    conformance suite has server-side task scenarios ([R-12](#references)).

### The current system

- Tools. `Toolbox.handle` runs the requests of one model turn concurrently and yields a
    `ModelToolResponse` for every request, in request order, before the generation loop continues
    (`src/draive/tools/toolbox.py:288-322`); the agent loop feeds those responses into the same
    iteration (`src/draive/agents/agent.py:289-300`). `ModelToolResponse` has `identifier`, `tool`,
    `status` (`"success"` or `"error"`), `content` and `meta`, and no pending state (per
    CodeExplorer: `src/draive/models/types.py:523-588`). `ModelToolHandling` is `"response"` or
    `"output"` (`src/draive/models/types.py:441`). No mechanism delivers a tool result on a later
    turn (per CodeExplorer: searches for `deferred`, `detached`, `background`, `pending`).
- Tool failures. `ToolError` and `ToolArgumentsException` reach the model with their text, any other
    exception by its type name (`src/draive/tools/toolbox.py:704-714`); `Toolbox.call` raises
    `ToolException` carrying that text (per CodeExplorer: `toolbox.py:743-749`).
- Tool metadata. `tool(name=..., description=..., parameters=..., handling=..., meta=...)` keeps
    `meta` on the tool's specification; the current MCP server does not send it (per CodeExplorer:
    `src/draive/tools/function.py:307-327`, `src/draive/mcp/server.py:369-373`).
- Serialization. `MultimodalContent`, its parts and `ModelToolResponse` are `serializable` `State`s,
    media are base64 text (per CodeExplorer: `src/draive/multimodal/content.py:37`,
    `src/draive/resources/types.py:213-214`, `src/draive/models/types.py:523`).
- Integrations. The Claude Code tools bridge serves draive tools from an `MCPServer` (TDS-001 FR-82;
    `src/draive/claude/tools.py:140`). Codex receives draive tools through its dynamic-tool API, not
    through `draive.mcp` (per CodeExplorer: `src/draive/codex/runtime.py:280-281`, `358-392`).
- Jobs in draive. draive re-exports haiway's `Jobs`, `JobsStore`, `InMemoryJobsStore` and
    `migrate_postgres_jobs` and uses none of them (per CodeExplorer: `src/draive/__init__.py:52`,
    `64-66`; `src/draive/postgres/__init__.py:12`, `35`).
- TDS-001 extension points: `MCPServerExtension` (identifier, settings, `unsupported`, `methods`,
    `wrapping`) and `MCPClientExtension` (identifier, settings, `unsupported`, `result_types`)
    ([TDS-001 Extensions](TDS-001-mcp-core.md#extensions)); `unsupported` is one value per extension
    (TDS-001 FR-87). TDS-001 FR-137: "The core binds no haiway `Jobs` runtime; the Tasks extension
    specifies its own". `MCPRequest` and the principal are bound in the request scope of every
    handler and tool call (TDS-001 FR-67, FR-111, FR-137).

### haiway jobs as found

All paths are under `.venv/lib/python3.15/site-packages/haiway/`; each was opened here unless marked
per CodeExplorer.

- API. `Jobs.scope(*, store, concurrency_limit=2)` opens the store, binds the runtime and claims
    jobs for its duration; `concurrency_limit=0` only spawns (`context/jobs/access.py:27-66`).
    `Jobs.register(function, /, *, name=None, time_limit=3600.0, retry_limit=0, retry_delay=None, retry_catching=Exception)`
    (`access.py:100-141`); `Jobs.spawn(job, /, argument) -> Job[Result]` (`access.py:230-273`);
    `Jobs.handle(identifier, /) -> Job[State] | Missing` (`access.py:275-303`);
    `Jobs.query(*, names=None, statuses=None, pagination) -> Paginated[JobSummary]`
    (`access.py:305-361`). `Job` has `identifier: UUID`, `name: str`, `result()` and `typed()`
    (`context/jobs/runtime.py:130-221`). No other operation exists: no cancel, no wait, no update.
- Registration. One positional `State` argument, a `State` result, stored as `to_json` text
    (`access.py:148-150`; `context/jobs/registration.py:47-77`; `runtime.py:63-73`). The registry is
    global to the process, keyed by name, and "Registering a name which is taken raises
    `ValueError`, the registry never replaces a job" (`access.py:158-159`;
    `registration.py:100-110`). With Postgres, "registered names have to be unique per database"
    (`postgres/jobs.py:880-883`).
- Identifiers. The store makes the job's UUID; the caller cannot supply one: `uuid7()` in the memory
    store, `uuid4()` in Postgres (per CodeExplorer: `context/jobs/memory.py:151`,
    `postgres/jobs.py:692`). Python's `uuid7` is a 48-bit millisecond timestamp, a 42-bit counter
    incremented within one millisecond, and 32 random bits
    (`cpython-3.15.1/lib/python3.15/uuid.py:845-881`).
- Status. `JobStatus = Literal["pending", "claimed", "failed", "finished"]`, derived from the last
    attempt; `finished` and `failed` are final (`context/jobs/types.py:40`, `501-518`;
    `context/jobs/store.py:109-119`). There is no cancelled status.
- Context. A job runs "in a context copied when the runtime was entered, so nothing of the spawning
    scope reaches the job but its argument and, when spawned inside a scope, its position"
    (`access.py:239-244`; `context/jobs/executor.py:64-67`). The runtime is a context variable set
    by `Jobs.scope` (`access.py:78`); `JobsRuntime.binding()` binds it elsewhere, but `JobsRuntime`
    is not exported by `haiway.context.jobs` (`runtime.py:119-127`;
    `context/jobs/__init__.py:48-89`).
- Execution. A try is cancelled at its `time_limit` and fails with `TimeoutError`; a failure is
    retried only while `attempt <= retry_limit` and `retry_catching` accepts it; the stored failure
    detail is the exception's qualified type name, never its message (`executor.py:262-376`;
    `types.py:244-259`). Each try runs in `ctx.scope(<job name>)`, whose exit logs a regular
    exception's message at error level (`executor.py:288-295`; `context/observability.py:899-907`).
- Crash and restart. A claim is a lease with the deadline `time_limit` after the claim, never
    renewed; a claim that passes its deadline without a release counts as a try, and "a job claimed
    once its tries are used up fails with `TimeoutError` at once, without running"
    (`access.py:174-180`; `executor.py:271-274`). Stopping a runtime gives its running jobs back
    uncounted (`JobReturn`) (`access.py:42-47`).
- Results. `Job.result()` returns the result, `Missing` while pending, or raises `JobException` with
    the type name; it decodes with the result type registered in the reading process and raises
    `RuntimeError` when none is (`runtime.py:151-194`). Waiting is polling only: "Poll it to wait
    for a job running elsewhere" (`runtime.py:155-156`).
- Query. `Jobs.query` filters by names and statuses only; the store's `JobQuery` has `identifiers`,
    but the runtime does not pass it (`types.py:341-361`; `runtime.py:98-111`). `JobSummary` holds
    `name`, `identifier`, `attempts` and `created`, never the argument or outcome
    (`types.py:473-499`). No job carries metadata other than its name, argument and observability
    origin (`types.py:188-206`).
- Retention. `InMemoryJobsStore` keeps pending jobs and the 256 jobs that settled last, and is for
    one process (`memory.py:39`, `323-335`); `PostgresJobStore` never deletes rows: "how long
    settled jobs are kept is up to the deployment" (`postgres/jobs.py:887-889`). Its schema is
    installed with `migrate_postgres_jobs` (`postgres/jobs.py:536-560`). Claims use
    `FOR UPDATE SKIP LOCKED`, "so concurrent claims, of one runtime or of many, never hand out one
    job twice" (`postgres/jobs.py:902-905`).

### Gaps between the extension and haiway jobs

| ID  | The extension needs                                                                   | haiway 0.68.1 offers                                                                                                                                                 | Decided by                                                                                        |
| --- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| G-1 | `createdAt` and `lastUpdatedAt` of one task on every `tasks/get`                      | Times only in `JobSummary`, reachable through `Jobs.query` by name and status, not by identifier (`runtime.py:98-111`)                                               | [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs)                                                    |
| G-2 | Access checks per task request against the creator                                    | No owner or metadata field; the argument cannot be read back (`types.py:188-206`, `473-499`)                                                                         | [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs), [OQ-7](#oq-7--access-to-a-task)                   |
| G-3 | Unguessable task IDs                                                                  | `uuid4` in Postgres; `uuid7` in memory, guessable from a neighbour within 32 random bits (`uuid.py:845-881`)                                                         | [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs)                                                    |
| G-4 | `tasks/cancel`, and the `cancelled` status if work is stopped                         | No cancel operation and no cancelled status (`access.py`, `types.py:40`)                                                                                             | [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs), [OQ-8](#oq-8--cancellation)                       |
| G-5 | `ttlMs` and expiry                                                                    | No retention setting; Postgres keeps rows, memory keeps 256 settled jobs (`memory.py:39`; `postgres/jobs.py:887-889`)                                                | [OQ-10](#oq-10--task-ttl-and-expiry)                                                              |
| G-6 | Spawning from request handlers                                                        | The runtime is a context variable of the context `Jobs.scope` entered (`access.py:78`; `runtime.py:119-127`); a lifespan task's context does not reach request tasks | [OQ-3](#oq-3--jobs-runtime-and-job-names), [OQ-5](#oq-5--reaching-the-jobs-runtime-from-requests) |
| G-7 | One job per served tool call, per server                                              | A process-global registry with unique names, per database in Postgres (`registration.py:100-110`)                                                                    | [OQ-3](#oq-3--jobs-runtime-and-job-names)                                                         |
| G-8 | The request context of the tool call (`MCPRequest`, principal; TDS-001 FR-67, FR-111) | Only the argument reaches the job (`access.py:239-244`)                                                                                                              | [OQ-6](#oq-6--request-context-inside-a-task)                                                      |

### In scope

- Serving draive tools as tasks from an `MCPServer`: declaration, task creation on `tools/call`,
    `tasks/get`, `tasks/update`, `tasks/cancel`, the jobs behind them, access scoping, TTL,
    failures, restarts and several server instances.
- Driving a remote task of a `tools/call` to its final result in `MCPClient`, and the client API for
    it.
- How a task reaches the model ([OQ-2](#oq-2--how-a-task-reaches-the-model)) and what it needs from
    `src/draive/tools/`.
- The tools bridge of Claude Code, as far as [OQ-15](#oq-15--tasks-over-the-claude-code-bridge)
    decides.
- Tests, documentation and public exports of the above.

### Non-goals

- Tasks for requests other than `tools/call`: the extension defines none ([R-4](#references)).
- Input requests inside a task (`input_required`, `tasks/update` with responses): draive declares no
    input kinds (TDS-001 D-7) and its tools raise none.
- Progress notifications (TDS-001 D-19), and `notifications/progress` or `notifications/message` on
    a task subscription.
- A `tasks/list` method: the extension has none ([R-4](#references)).
- Codex: draive tools reach Codex through its dynamic-tool API, not through `draive.mcp`
    (`src/draive/codex/runtime.py:280-281`, per CodeExplorer).
- Deleting settled jobs from a Postgres job store: retention of rows stays the deployment's
    (`postgres/jobs.py:887-889`), whatever [OQ-10](#oq-10--task-ttl-and-expiry) decides about
    reported expiry.
- Editing TDS-001 or haiway: their changes are listed below for their owners to apply.

### Required from TDS-001

Changes to TDS-001 this design needs whatever the answers are; rows marked "pending" depend on the
named question and are completed with the answers. Bare requirement IDs are TDS-001's.

| ID   | TDS-001 text                                                               | Change                                                                                                                                                                                                                                                                                                                         | New acceptance                                                                                                             |
| ---- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| RQ-1 | FR-87, [Extensions](TDS-001-mcp-core.md#extensions)                        | `unsupported` per extension cannot express the Tasks extension, which falls back to core for `tools/call` (its wrapper inactive) and rejects its own `tasks/*` methods with `-32021` ([R-4](#references)). Change: an extension's own methods always need the declaration (`-32021`); `unsupported` governs only its wrappers. | Given the tasks extension, a non-declaring client gets `-32021` for `tasks/get` and a synchronous result for `tools/call`. |
| RQ-2 | [`MCPServer`](TDS-001-mcp-core.md#mcpserver) constructor                   | Pending [OQ-3](#oq-3--jobs-runtime-and-job-names) and [OQ-4](#oq-4--which-tools-run-as-tasks): the parameter that enables tasks and names the job store and task tools.                                                                                                                                                        | Pending.                                                                                                                   |
| RQ-3 | FR-131, [Server lifespan state](TDS-001-mcp-core.md#server-lifespan-state) | Pending [OQ-3](#oq-3--jobs-runtime-and-job-names): if the server owns the jobs runtime, entering the lifespan enters it after the disposables, and exiting stops it before the disposables.                                                                                                                                    | Pending.                                                                                                                   |
| RQ-4 | FR-67, FR-137                                                              | Pending [OQ-6](#oq-6--request-context-inside-a-task): what a task-run tool finds of `MCPRequest` and the principal.                                                                                                                                                                                                            | Pending.                                                                                                                   |
| RQ-5 | FR-82                                                                      | Pending [OQ-15](#oq-15--tasks-over-the-claude-code-bridge).                                                                                                                                                                                                                                                                    | Pending.                                                                                                                   |

No change to TDS-001 FR-70 (the wrapper runs before the core handler and can return the task result
without running the tool) or FR-86 (the client completion takes over `resultType: "task"`).

### Assumptions and risks

| ID  | Assumption                                                                                                                                                                                                    | Risk if it fails                                                                                                    |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| A-1 | The `2026-07-28` schema of `ext-tasks` stays as read at `cc9aaac`; a breaking change adds a `revision` ([R-2](#references), [R-3](#references)).                                                              | An unannounced change breaks interoperability; an announced one disables the extension on the client until updated. |
| A-2 | A process that crashes while running a task's job leaves the task `working` until the claim's deadline, `time_limit` after the claim (3600 s by default), and then fails or retries it (`access.py:167-180`). | Clients poll a dead task for up to `time_limit`; [OQ-11](#oq-11--execution-limits) sets the limit.                  |
| A-3 | Every server instance sharing a job store and a job name serves the same tools with the same behavior (G-7).                                                                                                  | An instance claims a job for a tool it does not have and the task fails.                                            |
| A-4 | Claude Code declares the Tasks extension towards an HTTP server and polls `tasks/get` ([R-10](#references); unverified).                                                                                      | Tasks on the bridge never run as tasks; [OQ-15](#oq-15--tasks-over-the-claude-code-bridge) asks for a live check.   |
| A-5 | `InMemoryJobsStore` is used only by servers running as one process; tasks of several instances need `PostgresJobStore` (`memory.py:323-335`).                                                                 | A poll reaching another instance answers `-32602` for a task that exists.                                           |

### Conflicts between sources

| ID  | Conflict                                                                                                                                                                                                                                                                                         | How this document records it                                                                                    |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| C-1 | The extensions overview says "Beta, to Core" ([R-2](#references)); the `ext-tasks` README says the `2026-07-28` schema is "Stable" ([R-3](#references)).                                                                                                                                         | Both are non-experimental, so the project rule on experimental features does not apply; D-4 binds.              |
| C-2 | `specification/2026-07-28/tasks.md` was edited (commit `899c1bb`, 2026-10-09) after the "lock 2026-07-28 specification and schema" commit `0d0a6bd` (2026-08-24) ([R-3](#references), per WebExplorer).                                                                                          | The file at `cc9aaac` binds; recorded under [Unverified](#unverified).                                          |
| C-3 | SEP-2663 examples show `resultType: "task"` on `tasks/get` responses; the current specification requires `"complete"` ([R-4](#references), [R-7](#references)).                                                                                                                                  | The specification binds; the SEP is a historical record.                                                        |
| C-4 | The Claude Code changelog says MCP tasks are in public beta ([R-10](#references)); the client matrix leaves Claude Code's Tasks cell blank ([R-11](#references)).                                                                                                                                | A-4; a live check before any bridge requirement ships.                                                          |
| C-5 | TDS-001 FR-67 binds `MCPRequest` for "the tool calls of every request", while a job sees only its argument (G-8).                                                                                                                                                                                | [OQ-6](#oq-6--request-context-inside-a-task); RQ-4.                                                             |
| C-6 | A job's per-try scope logs a regular exception's message at error level (`context/observability.py:899-907`), while TDS-001 FR-72 never logs tool results; a tool's own exception message is logged today only for `ToolError` (`src/draive/tools/toolbox.py:717`, per CodeExplorer).            | The job body never raises for a tool failure: it returns the `isError` result of TDS-001 FR-49 (planned FR-10). |
| C-7 | The brief asks that a task be visible only to the principal that created it "if the extension requires that"; the extension requires an authorization check on each task request and allows task IDs as bearer tokens, without naming the creator ([R-4](#references), Security Considerations). | [OQ-7](#oq-7--access-to-a-task) offers both readings.                                                           |

## Components and responsibilities

Planned, pending the blocking questions:

| Component     | Module                       | Responsibility                                                                                                                            | Requirements   |
| ------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| Task protocol | `draive/mcp/tasks/types.py`  | `State` types of the task variants, `CreateTaskResult`, the requests and results of `tasks/get`, `tasks/update`, `tasks/cancel`.          | FR-12, FR-30   |
| Task server   | `draive/mcp/tasks/server.py` | The server extension: the `tools/call` wrapper, the job of a task tool, `tasks/*` methods, task IDs, access checks, status mapping, TTL.  | FR-1 to FR-26  |
| Task client   | `draive/mcp/tasks/client.py` | The client extension: declaration, the completion of `resultType: "task"`, polling, cancellation, failure mapping, handles if any (OQ-9). | FR-30 to FR-41 |
| Tools layer   | `draive/tools/`              | What [OQ-2](#oq-2--how-a-task-reaches-the-model) requires.                                                                                | FR-45          |
| Claude Code   | `draive/claude/tools.py`     | What [OQ-15](#oq-15--tasks-over-the-claude-code-bridge) requires.                                                                         | FR-46          |

## Interfaces

Pending [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs) to [OQ-9](#oq-9--task-handles-on-the-client):
the server configuration (job store, task tools, limits), the jobs runtime ownership, the client
extension and any task handle depend on them. Fixed already:

- The extension identifier is the constant `MCP_TASKS_EXTENSION = "io.modelcontextprotocol/tasks"`,
    declared with settings `{}` on both sides ([R-6](#references)).
- New client exceptions derive from `MCPException` (TDS-001
    [Exceptions](TDS-001-mcp-core.md#exceptions)): a task the server cancelled and a task the client
    cannot complete are listed with the client requirements (FR-34, FR-35).

## Data model

### Wire types

Each type mirrors [R-6](#references) under the rules of
[TDS-001](TDS-001-mcp-core.md#rules-for-every-protocol-type); the field list is to be re-checked
against the schema text before code is written ([Unverified](#unverified)).

| draive type            | Schema interface    | Fields                                                                                                                                |
| ---------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPWorkingTask`       | `WorkingTask`       | `task_id`, `status: Literal["working"]`, `status_message`, `created_at`, `last_updated_at`, `ttl_ms: int \| None`, `poll_interval_ms` |
| `MCPInputRequiredTask` | `InputRequiredTask` | as above with `status: Literal["input_required"]` and `input_requests`; decoded on the client only (non-goal on the server)           |
| `MCPCompletedTask`     | `CompletedTask`     | as above with `status: Literal["completed"]` and `result`                                                                             |
| `MCPFailedTask`        | `FailedTask`        | as above with `status: Literal["failed"]` and `error: MCPError`                                                                       |
| `MCPCancelledTask`     | `CancelledTask`     | as above with `status: Literal["cancelled"]`                                                                                          |
| `MCPTask`              | `DetailedTask`      | the union of the five variants, tagged by `status`                                                                                    |

`created_at` and `last_updated_at` are ISO 8601 strings on the wire and `datetime` in draive;
`ttl_ms` is `None` exactly for an unlimited TTL ([R-6](#references)). The task's `ttlMs` is its
retention, not the cache field of TDS-001 FR-16 and D-15, which TDS-001 sets on five other methods,
not on `tools/call` or `tasks/*` results; no task result carries `cacheScope`.

### Task state on the server

| Job status (haiway)              | Task status | Variant fields                                                 |
| -------------------------------- | ----------- | -------------------------------------------------------------- |
| `pending` (not claimed, retried) | `working`   | —                                                              |
| `claimed`                        | `working`   | —                                                              |
| `finished`                       | `completed` | `result`: the `CallToolResult` of the tool, `isError` included |
| `failed`                         | `failed`    | `error`: `-32603` `Internal error`                             |
| (unknown to the store)           | —           | `tasks/get` answers `-32602`                                   |

The `cancelled` status and expiry depend on [OQ-8](#oq-8--cancellation) and
[OQ-10](#oq-10--task-ttl-and-expiry). The server never produces `input_required` (non-goal).

## Behavior requirements

The requirement list below fixes IDs, titles, sources and the questions each depends on. Statements
and acceptance criteria are written once the blocking questions are answered; IDs are kept.

| ID    | Title                              | Planned content                                                                                                                        | Source                                                     | Blocked by       |
| ----- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------- |
| FR-1  | Server declaration                 | `io.modelcontextprotocol/tasks: {}` in `server/discover` exactly when tasks are configured.                                            | D-4; [R-1](#references); TDS-001 FR-66                     | OQ-3, OQ-4       |
| FR-2  | Task tools                         | Which tools run as tasks and how they are named; configuration errors.                                                                 | brief                                                      | OQ-4             |
| FR-3  | Task creation                      | The `tools/call` wrapper of a task tool spawns the job and returns the task result with status `working` only after the job is stored. | [R-4](#references); TDS-001 FR-70                          | OQ-1, OQ-3, OQ-5 |
| FR-4  | Non-declaring clients              | A `tools/call` of a task tool from a non-declaring client per OQ-16; `tasks/*` from it get `-32021`.                                   | [R-4](#references); TDS-001 FR-87; RQ-1                    | OQ-16            |
| FR-5  | Legacy `task` parameter            | A `task` parameter of `tools/call` is ignored.                                                                                         | [R-7](#references)                                         | —                |
| FR-6  | No input requests in tasks         | A task tool's input-required result is never turned into an `input_required` task.                                                     | D-2; [R-4](#references)                                    | —                |
| FR-7  | Job registration and names         | The job function of task tools, its registered name and namespacing.                                                                   | D-5; `registration.py:100-110`; `postgres/jobs.py:880-883` | OQ-3             |
| FR-8  | Job argument                       | The `State` argument: tool name, arguments, the context of OQ-6, owner data of OQ-1.                                                   | D-5; `access.py:148-150`                                   | OQ-1, OQ-6, OQ-7 |
| FR-9  | Job result                         | The `State` result holding the `CallToolResult` as the core converts it (TDS-001 FR-49, D-18, D-31).                                   | D-3; `access.py:148-150`                                   | —                |
| FR-10 | Job body                           | Runs the tool through the server's toolbox and returns the `isError` result for a tool failure instead of raising.                     | D-3; C-6; TDS-001 FR-49                                    | OQ-3, OQ-6       |
| FR-11 | Request context in a task          | What a task-run tool reads of `MCPRequest` and the principal.                                                                          | C-5                                                        | OQ-6             |
| FR-12 | `tasks/get`                        | The detailed task by the mapping of [Data model](#task-state-on-the-server), `resultType: "complete"`.                                 | [R-4](#references); [R-6](#references)                     | OQ-1             |
| FR-13 | Task times                         | `createdAt` and `lastUpdatedAt`.                                                                                                       | [R-6](#references); G-1                                    | OQ-1             |
| FR-14 | Task IDs                           | Unguessable task IDs and their relation to job IDs.                                                                                    | [R-4](#references); G-3                                    | OQ-1             |
| FR-15 | Task access                        | The authorization check of every task request: bearer task IDs or the task owner.                                                      | [R-4](#references); TDS-001 FR-111; G-2                    | OQ-1, OQ-7       |
| FR-16 | Unknown tasks                      | `-32602` for an unknown, foreign or expired task ID on `tasks/get`, `tasks/update`, `tasks/cancel`.                                    | [R-4](#references)                                         | OQ-10            |
| FR-17 | `tasks/update`                     | Every `tasks/update` answers `-32602`, since no task has outstanding input requests.                                                   | [R-4](#references); FR-6                                   | —                |
| FR-18 | `tasks/cancel`                     | Acknowledgement and what happens to the job.                                                                                           | [R-4](#references); G-4                                    | OQ-1, OQ-8       |
| FR-19 | Task TTL                           | `ttlMs` reported and expiry behavior.                                                                                                  | [R-6](#references); G-5                                    | OQ-10            |
| FR-20 | Poll interval                      | `pollIntervalMs` reported.                                                                                                             | [R-6](#references)                                         | OQ-12            |
| FR-21 | Failed jobs                        | A failed job is a `failed` task with `-32603` `Internal error`, the failure logged by type.                                            | D-3; `types.py:244-259`; TDS-001 FR-147                    | —                |
| FR-22 | Time limit and retries             | `time_limit` and `retry_limit` of the job.                                                                                             | `access.py:167-191`; A-2                                   | OQ-11            |
| FR-23 | Restarts and several instances     | Behavior on restart and with instances sharing a store.                                                                                | `access.py:42-47`; `postgres/jobs.py:880-905`; A-3, A-5    | OQ-3             |
| FR-24 | Jobs runtime                       | Who enters `Jobs.scope`, when, with which context.                                                                                     | D-5; TDS-001 FR-131, FR-137; G-6                           | OQ-3, OQ-5       |
| FR-25 | Task subscriptions                 | Push of `notifications/tasks` and the `taskIds` filter.                                                                                | [R-4](#references)                                         | OQ-14            |
| FR-26 | Server metrics and logs            | Task outcomes recorded and logged without payloads.                                                                                    | D-3; TDS-001 FR-72, FR-73                                  | —                |
| FR-30 | Client declaration                 | The client extension constant, passed in `extensions=`; inactive when the server does not declare (`unsupported="core"`).              | D-4; TDS-001 FR-68, FR-150                                 | —                |
| FR-31 | Completing a task result           | The completion of `resultType: "task"` polls `tasks/get` until a terminal status.                                                      | [R-4](#references); TDS-001 FR-86                          | OQ-13            |
| FR-32 | Completed tasks                    | `result` processed as a `tools/call` result (TDS-001 FR-59, FR-60).                                                                    | [R-4](#references); D-3                                    | —                |
| FR-33 | Failed tasks                       | `error` raised as `MCPProtocolError` with its code.                                                                                    | [R-6](#references); TDS-001 Exceptions                     | —                |
| FR-34 | Tasks cancelled by the server      | A `cancelled` task the caller did not cancel raises a new `MCPException` subclass.                                                     | [R-1](#references)                                         | —                |
| FR-35 | Input-required tasks               | An `input_required` task raises `MCPInvalidMessage` and is cancelled, since the client declares no input kinds.                        | D-2; TDS-001 FR-29                                         | —                |
| FR-36 | Caller cancellation                | Cancelling the caller sends `tasks/cancel`, never `notifications/cancelled`, then propagates.                                          | [R-4](#references); TDS-001 FR-21                          | OQ-9, OQ-13      |
| FR-37 | Overall bound                      | The bound on waiting for one task and what happens at it.                                                                              | brief                                                      | OQ-13            |
| FR-38 | Polling failures                   | A failed `tasks/get` (transport, timeout, `-32602`).                                                                                   | brief                                                      | OQ-13            |
| FR-39 | Poll cadence                       | Honoring `pollIntervalMs`, the interval without one, bounds.                                                                           | [R-6](#references)                                         | OQ-13            |
| FR-40 | Task handles                       | Whether callers get handles and can resume a task by ID.                                                                               | brief; [R-4](#references) (persist task IDs)               | OQ-9             |
| FR-41 | Client metrics and logs            | Polls and task outcomes recorded, no payloads.                                                                                         | D-3; TDS-001 FR-72, FR-73                                  | —                |
| FR-45 | Tasks and the model                | How a remote task reaches the model and what the tools layer gains.                                                                    | D-8                                                        | OQ-2             |
| FR-46 | Claude Code bridge                 | Tasks on the bridge or not, and its live check.                                                                                        | D-8; A-4                                                   | OQ-15            |
| FR-50 | Tests                              | Unit tests without network, on `InMemoryJobsStore`; a Postgres test where the repository runs one.                                     | `AGENTS.md`, Testing & CI                                  | —                |
| FR-51 | Documentation                      | Guide, mkdocs navigation, docstrings.                                                                                                  | `AGENTS.md`, Documentation                                 | —                |
| FR-52 | Public exports                     | Exports from `draive.mcp`.                                                                                                             | `AGENTS.md`                                                | —                |
| NFR-1 | Strict typing and `State` rules    | Pyright strict, no `from __future__ import annotations` in `State` modules.                                                            | D-7                                                        | —                |
| NFR-2 | Type-specific helpers on the class | Public helpers as class or static methods.                                                                                             | D-7                                                        | —                |
| NFR-3 | No blocking of the event loop      | Polling and spawning are awaited, never slept synchronously.                                                                           | D-7; `AGENTS.md`, Concurrency & Async                      | —                |

FR-27 to FR-29 and FR-42 to FR-44 and FR-47 to FR-49 are reserved for requirements the answers add.

## Security and failure modes

### Trust boundaries

| Boundary                   | Trusted side | Rule                                                                                                                             |
| -------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| Client → `MCPServer` tasks | the server   | Every task request passes `authorizing` and the access rule of OQ-7 (FR-15); task IDs are unguessable (FR-14).                   |
| Job store                  | the server   | Holds tool arguments and results in clear text (`postgres/jobs.py:880-893`); access to the database is the deployment's.         |
| Remote task → `MCPClient`  | the client   | A task is not a higher-trust channel ([R-4](#references)); its `result` is validated as any `tools/call` result (TDS-001 FR-59). |

### Failure modes

| Failure                                                                                                          | What happens                                                                            | Requirement  |
| ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------ |
| Tool raises inside a task                                                                                        | `completed` task whose `result` has `isError: true`.                                    | FR-10        |
| Job fails (time limit, decode, crash, type)                                                                      | `failed` task, `-32603` `Internal error`.                                               | FR-21        |
| Server crashes while the job runs                                                                                | Task `working` until the claim's deadline, then retried or failed.                      | FR-22, FR-23 |
| Job store unavailable when creating                                                                              | `tools/call` answers `-32603`; no task is returned.                                     | FR-3         |
| Store rejects the argument (`JobContentRejected` from `Jobs.spawn`, for example an escaped `\u0000` in Postgres) | Nothing stored (`access.py:266-267`); `tools/call` answers `-32603`.                    | FR-3, FR-8   |
| Store rejects the result                                                                                         | The job fails with detail `JobContentRejected` (`executor.py:231-245`): `failed` task.  | FR-9, FR-21  |
| Store fails a release                                                                                            | The job stays claimed until its deadline, then counts as a try (`executor.py:247-255`). | FR-22, FR-23 |
| Unknown, foreign or expired task ID                                                                              | `-32602`.                                                                               | FR-16        |
| Remote task `failed`                                                                                             | `MCPProtocolError` with the task's error code.                                          | FR-33        |
| Remote task `cancelled` by the server                                                                            | New `MCPException` subclass.                                                            | FR-34        |
| Remote task `input_required`                                                                                     | `MCPInvalidMessage`; `tasks/cancel` sent.                                               | FR-35        |
| Caller cancelled while polling                                                                                   | `tasks/cancel` sent; cancellation propagates.                                           | FR-36        |

## Compatibility and migration

The project is pre-release (D-6): no compatibility guard. The changed public surface (the
`MCPServer` parameter of RQ-2, the client extension, any task handle) and the callers to migrate are
listed once the blocking questions are answered. At the grounded commit no draive code uses haiway
jobs (per CodeExplorer), so no existing job data needs migrating; a Postgres deployment installs the
job schema with `migrate_postgres_jobs` (`postgres/jobs.py:536-560`). Rollback is reverting the
change; settled jobs left in a Postgres store are inert rows.

## Coverage

Preliminary. Columns as in [TDS-001 Coverage](TDS-001-mcp-core.md#coverage): **N** normal path;
**In** input classes; **Err** errors; **Conc** concurrency; **Int** interruption and restart; **St**
states; **Lim** limits; **Sec** security; **Cfg** configuration; **Obs** observability; **Mig**
compatibility and migration; **Life** resource lifecycle. "DM" refers to [Data model](#data-model).

| Row                    | N            | In                | Err                                | Conc                                     | Int                                  | St                         | Lim                         | Sec                         | Cfg             | Obs                       | Mig                        | Life                           |
| ---------------------- | ------------ | ----------------- | ---------------------------------- | ---------------------------------------- | ------------------------------------ | -------------------------- | --------------------------- | --------------------------- | --------------- | ------------------------- | -------------------------- | ------------------------------ |
| Server declaration     | FR-1         | FR-2              | FR-2                               | N/A: fixed at construction               | N/A: stateless per request           | N/A: no state              | N/A: constant `{}`          | FR-1 (opt-in, D-4)          | OQ-3, OQ-4      | FR-26                     | FR-51                      | N/A: allocates nothing         |
| Client declaration     | FR-30        | N/A: no input     | FR-30 (server not declaring)       | N/A: constant                            | N/A: per request                     | N/A: no state              | N/A: constant `{}`          | FR-30 (opt-in, D-4)         | FR-30           | N/A: nothing to report    | FR-51                      | N/A: allocates nothing         |
| Task creation          | FR-3         | FR-5, FR-8        | FR-3                               | FR-3 (one job per call)                  | FR-3 (stored before answering)       | DM server state            | FR-8 (store content limits) | FR-14, FR-15                | OQ-4            | FR-26                     | N/A: new                   | FR-24                          |
| Non-declaring client   | FR-4         | FR-4              | FR-4                               | N/A: no task created                     | TDS-001 FR-22                        | N/A: no task               | N/A: no task                | FR-4                        | OQ-16           | FR-26                     | N/A: new                   | N/A: no job                    |
| Job argument           | FR-8         | FR-8              | FR-8 (`JobContentRejected`)        | N/A: immutable once stored               | FR-23 (survives restart in Postgres) | N/A: immutable             | FR-8                        | OQ-6 (secrets in the store) | N/A: no setting | N/A: never logged (FR-26) | N/A: new                   | FR-24 (owned by the job store) |
| Job result             | FR-9         | FR-9              | FR-9 (`JobContentRejected`), FR-21 | N/A: written once by the claiming runner | FR-23                                | DM server state            | FR-9                        | FR-15                       | N/A: no setting | N/A: never logged (FR-26) | N/A: new                   | OQ-10 (retention)              |
| Job execution          | FR-10        | FR-8              | FR-10, FR-21                       | FR-23 (claims)                           | FR-22, FR-23                         | DM server state            | FR-22                       | FR-11                       | OQ-11           | FR-26                     | N/A: new                   | FR-24                          |
| Jobs runtime and store | FR-24        | OQ-3              | OQ-3                               | OQ-5                                     | FR-23                                | OQ-3                       | OQ-3 (concurrency limit)    | N/A: no caller input        | OQ-3            | FR-26                     | FR-51 (Postgres migration) | OQ-3                           |
| Task IDs and access    | FR-14, FR-15 | FR-16             | FR-16                              | N/A: IDs made once at creation           | FR-23                                | N/A: no state of their own | N/A: fixed length           | FR-14, FR-15                | OQ-7            | FR-26                     | N/A: new                   | OQ-1                           |
| `tasks/get`            | FR-12, FR-13 | FR-16             | FR-16                              | N/A: read-only                           | FR-23                                | FR-12                      | FR-20                       | FR-15                       | OQ-12           | FR-26                     | N/A: new                   | N/A: reads only                |
| `tasks/update`         | FR-17        | FR-17             | FR-17                              | N/A: always rejected                     | N/A: always rejected                 | FR-6                       | N/A: always rejected        | FR-15                       | N/A: no setting | FR-26                     | N/A: new                   | N/A: allocates nothing         |
| `tasks/cancel`         | FR-18        | FR-16             | FR-16                              | OQ-8                                     | OQ-8                                 | OQ-8                       | N/A: one task per call      | FR-15                       | N/A: no setting | FR-26                     | N/A: new                   | OQ-8                           |
| TTL and expiry         | FR-19        | N/A: server value | FR-16                              | N/A: computed per read                   | OQ-10                                | OQ-10                      | OQ-10                       | N/A: no caller input        | OQ-10           | FR-26                     | N/A: new                   | OQ-10                          |
| Task subscriptions     | FR-25        | OQ-14             | FR-4 (non-declaring), OQ-14        | OQ-14                                    | OQ-14                                | OQ-14                      | OQ-14                       | FR-15                       | OQ-14           | FR-26                     | N/A: new                   | OQ-14                          |
| Client completion      | FR-31, FR-32 | FR-35             | FR-33, FR-34, FR-38                | TDS-001 NFR-5                            | FR-36, OQ-9                          | DM wire types              | FR-37, FR-39                | FR-32                       | FR-30, OQ-13    | FR-41                     | N/A: new                   | FR-36                          |
| Task handles           | OQ-9         | OQ-9              | OQ-9                               | OQ-9                                     | OQ-9                                 | OQ-9                       | OQ-9                        | OQ-9                        | OQ-9            | OQ-9                      | OQ-9                       | OQ-9                           |
| Model-facing behavior  | OQ-2         | OQ-2              | OQ-2                               | OQ-2                                     | OQ-2                                 | OQ-2                       | OQ-2                        | OQ-2                        | OQ-2            | OQ-2                      | OQ-2                       | OQ-2                           |
| Claude Code bridge     | OQ-15        | OQ-15             | OQ-15                              | N/A: one bridge per run                  | OQ-15                                | OQ-15                      | OQ-15                       | OQ-15                       | OQ-15           | OQ-15                     | OQ-15                      | OQ-15                          |

Cells naming an open question, or a requirement it blocks, are completed with the answers.

## Open questions

OQ-1 to OQ-9 are blocking; OQ-10 to OQ-16 are not, and their requirements are written with the
recommended or first option marked as open. Ask OQ-7 with or before OQ-1 (its "Bearer task IDs"
option removes G-2 from OQ-1), OQ-1 before OQ-5 and OQ-8, OQ-3 before OQ-5 (one answer of OQ-3 voids
OQ-5), and OQ-2 before OQ-9.

### OQ-1 — Closing the gaps of haiway jobs

- **Header:** Jobs gaps
- **Question:** haiway 0.68.1 jobs have no owner field, no per-job time lookup, no cancellation and
    no cancelled status, all of which MCP tasks need (G-1 to G-4); where should draive get them?
- **Why it matters:** Blocking. Decides FR-3, FR-8, FR-12 to FR-15, FR-18 and the options of OQ-5,
    OQ-7 and OQ-8; decides whether this work waits for a haiway release and whether a second store
    exists.
- **Options:**
    - **Extend haiway first** — haiway gains a lookup of one job's summary by identifier, an owner tag
        stored with a job and checked on lookup, a cancel operation with a `cancelled` outcome, and a
        public way to bind a runtime in another scope; this document lists them as a "Required from
        haiway" table and ships after that haiway release; the job store stays the one owner of every
        task datum.
    - **draive task records** — draive adds its own task store (in-memory and Postgres, with its own
        migration) holding per task the owner key, the job ID, the creation and update times and a
        cancel request; the job store keeps execution and outcome; two stores to deploy and keep
        consistent, linked by the job ID.
- **Recommendation:** Extend haiway first: every gap is a missing capability of the job store
    (`haiway/context/jobs/runtime.py:98-111`, `store.py:82-136`, `types.py:40`), and draive task
    records would keep a second copy of each task's lifecycle beside the job it describes. A task ID
    sealing the job ID, owner and creation time with a server secret, without any store, was
    considered and left out: it has no source for `lastUpdatedAt` of a failed task (`JobError`
    carries no time, `types.py:90-108`).

### OQ-2 — How a task reaches the model

- **Header:** Model view
- **Question:** When a model calls a remote MCP tool whose server answers with a task, should the
    tool call block until the task ends, return a handle the model polls with a tool, or deliver the
    result on a later turn?
- **Why it matters:** Blocking. Decides FR-40, FR-45 and whether `src/draive/tools/` changes. Today
    every tool request is answered within the same `Toolbox.handle` call and generation iteration
    (`src/draive/tools/toolbox.py:288-322`; `src/draive/agents/agent.py:289-300`), and
    `ModelToolResponse` has no pending state (per CodeExplorer:
    `src/draive/models/types.py:523-588`).
- **Options:**
    - **Block until done** — the remote tool awaits the task inside its call; the model sees one tool
        response as for a synchronous tool; no tools-layer change; the turn waits up to the bound of
        OQ-13.
    - **Handle and status tool** — the tool returns at once with the task ID; a draive tools provider
        of the client adds a tool reading a task's status and result by ID; the model spends turns
        polling; handles live per client entering (OQ-9).
    - **Deferred result** — the tool answers "started" and the result is added to the context on a
        later turn; needs a new pending state of tool responses, storage of pending results per
        conversation and changes to every generation loop that calls `Toolbox.handle` (agents,
        completion, steps, realtime; per CodeExplorer).
- **Recommendation:** none; the choice is a product decision.

### OQ-3 — Jobs runtime and job names

- **Header:** Runtime
- **Question:** Who enters haiway's `Jobs.scope` for a server's task tools, and how are job names
    chosen, given the process-wide registry and names unique per database?
- **Why it matters:** Blocking. Decides RQ-2, RQ-3, FR-7, FR-23, FR-24. A name registered twice
    raises `ValueError` (`registration.py:100-110`), so two `MCPServer`s of one name in one process
    (tests, the bridge per run) cannot each register; a job runs in the context copied when
    `Jobs.scope` was entered (`access.py:239-244`), so the server's tools must be in that context.
- **Options:**
    - **Server lifespan owns it** — `MCPServer` takes the job store and a concurrency limit; entering
        its lifespan enters the disposables, then `Jobs.scope` with the tools in context; the job name
        is derived from the server name and registered once per process; `concurrency_limit=0` makes a
        web instance spawn only, for worker instances constructed with the same server.
    - **Application owns it** — the application enters `Jobs.scope` itself around its host and
        registers the server's job function, which `MCPServer` exposes; the server only spawns and
        reads; the application binds the tools the job body needs before entering the scope.
- **Recommendation:** none; both are sound and differ in who owns the runtime.

### OQ-4 — Which tools run as tasks

- **Header:** Task tools
- **Question:** Which tools of a tasks-enabled `MCPServer` run as tasks for a declaring client:
    every tool, tools named in the server's task configuration, or tools flagged on the tool itself?
- **Why it matters:** Blocking. Decides FR-2, RQ-2 and the tool interface. The extension has no
    per-tool `taskSupport`, so the server alone decides ([R-4](#references), [R-6](#references)).
- **Options:**
    - **Every tool** — enabling tasks makes every tool a task tool for a declaring client; short tools
        pay a job store write and at least one poll.
    - **Named in the server** — the task configuration lists tool names; an unknown name raises
        `ValueError` at construction; tools stay unchanged.
    - **Flag on the tool** — a tool declares itself a task tool (a new `tool(...)` parameter or a
        reserved `meta` key); the tools layer gains the flag and every tool provider carries it.
- **Recommendation:** none.

### OQ-5 — Reaching the jobs runtime from requests

- **Header:** Spawn path
- **Question:** If the server lifespan enters `Jobs.scope` (OQ-3), request handlers do not run in
    the context where it bound the runtime; how should the `tools/call` wrapper spawn and read jobs?
- **Why it matters:** Blocking (feasibility of FR-3, FR-12, FR-24) when OQ-3 picks "Server lifespan
    owns it"; void when the application enters `Jobs.scope` around its host before the listener
    starts, since request tasks then inherit the runtime (inferred, see [Unverified](#unverified)).
    haiway binds the runtime as a context variable in the scope's context (`access.py:78`);
    `JobsRuntime.binding()` exists but `JobsRuntime` is not exported (`runtime.py:119-127`;
    `context/jobs/__init__.py:48-89`); TDS-001 opens request scopes with the lifespan's states, not
    in the lifespan's context (TDS-001 FR-137), and runs each bridge call in the context captured at
    bridge entry (TDS-001 FR-136). Ask after OQ-1 and OQ-3.
- **Options:**
    - **Public haiway binding** — haiway exports a way to bind an entered runtime in another scope
        (with OQ-1 "Extend haiway first"); the request scope binds it.
    - **haiway internal** — draive imports `JobsRuntime` from `haiway.context.jobs.runtime` and uses
        `current()` and `binding()`; works on 0.68.1 and breaks silently when haiway changes them.
    - **Lifespan spawner task** — a task started in the runtime's context serves spawn and read
        requests from handlers through a bounded queue; public API only; one extra hop per request and
        a queue bound to choose.
- **Recommendation:** none until OQ-1 is answered; with "Extend haiway first", the first option.

### OQ-6 — Request context inside a task

- **Header:** Task context
- **Question:** A task-run tool runs in a job and sees neither `ctx.state(MCPRequest)` (TDS-001
    FR-67) nor the principal (TDS-001 FR-111); should the job rebuild them from its argument?
- **Why it matters:** Blocking. Decides FR-8, FR-11, RQ-4 and whether the principal must be
    serializable (C-5).
- **Options:**
    - **Rebuild both** — the argument carries the `MCPRequest` and the principal; `authorizing` must
        return a serializable `State` when tasks are enabled; a principal holding secrets puts them in
        the job store in clear text.
    - **Request only** — the argument carries the `MCPRequest` (protocol data); the principal is not
        available to task-run tools; RQ-4 amends TDS-001 FR-67 and FR-137 for them.
    - **Neither** — task-run tools see neither; RQ-4 amends TDS-001 FR-67 and FR-137; tools that need
        them are not task tools.
- **Recommendation:** none.

### OQ-7 — Access to a task

- **Header:** Task access
- **Question:** Should a draive server let only the principal that created a task read and cancel
    it, and if so, how should it derive that principal's key, given that the principal is any
    `State` returned by `authorizing`?
- **Why it matters:** Blocking. Decides FR-14, FR-15 and the server configuration. The extension
    requires "authentication and authorization checks on each task-related request" and allows task
    IDs as bearer tokens, without binding a task to its creator (C-7). With binding, OQ-1 decides
    where the key is kept.
- **Options:**
    - **Bearer task IDs** — any request that passes `authorizing` and holds the unguessable task ID
        reaches the task; no owner key is kept, so G-2 needs no answer; a leaked task ID exposes the
        task's result to any authorized caller.
    - **Owner by application function** — the task configuration takes a function from the principal
        (or `None` without `authorizing`) to a string key, kept with the task and compared on every
        task request; a foreign task answers as unknown (`-32602`).
    - **Owner by principal JSON** — the key is the SHA-256 of the principal's JSON, no setting; a
        principal with a field that changes between requests (an expiry, a token) locks its creator
        out of the task.
- **Recommendation:** none.

### OQ-8 — Cancellation

- **Header:** Cancel
- **Question:** What should `tasks/cancel` do to the job of a task: only acknowledge, or stop the
    work and make the task `cancelled`?
- **Why it matters:** Blocking. Decides FR-18 and the `cancelled` row of the state mapping. The
    extension requires only an acknowledgement ([R-4](#references)); haiway has no cancel (G-4). Ask
    after OQ-1.
- **Options:**
    - **Acknowledge only** — the task runs on to `completed` or `failed`; `cancelled` is never
        reported by a draive server.
    - **Stop the work** — a pending job never runs and a running one is cancelled, the task becomes
        `cancelled`; needs the cancel capability of OQ-1's first or second option.
- **Recommendation:** none.

### OQ-9 — Task handles on the client

- **Header:** Handles
- **Question:** Should `MCPClient` expose task handles to callers (start a task tool call, read its
    status, cancel it, resume it by task ID after a restart), or only the final result of a tool
    call?
- **Why it matters:** Blocking for the client interface (FR-40). Clients "SHOULD persist task IDs to
    durable storage so that polling can resume after a crash or restart" ([R-4](#references)). Ask
    after OQ-2: its second and third options need handles.
- **Options:**
    - **No handles** — a tool call returns its final result; task IDs live in memory and are lost when
        the process ends, against the extension's SHOULD.
    - **Handle API** — `MCPClient` gains calls to start a tool call as a task, read and cancel it by
        task ID, and resume it after a restart; persisting task IDs is the caller's.
- **Recommendation:** none.

### OQ-10 — Task TTL and expiry

- **Header:** Task TTL
- **Question:** What `ttlMs` should a draive server report, and what should it answer for a task
    older than it?
- **Why it matters:** Not blocking. Decides FR-16, FR-19. Postgres never deletes jobs and the memory
    store forgets all but the last 256 settled jobs (G-5).
- **Options:**
    - **Unlimited** — `ttlMs` `null`; a task is answered as long as the store holds its job.
    - **Server setting** — a TTL setting with a default to choose; past it, `tasks/get`,
        `tasks/update` and `tasks/cancel` answer `-32602` "Task has expired"; rows stay until the
        deployment deletes them.
- **Recommendation:** none.

### OQ-11 — Execution limits

- **Header:** Limits
- **Question:** What time limit per try and how many retries should the job of a task tool get?
- **Why it matters:** Not blocking. Decides FR-22 and A-2. A crashed try keeps the task `working`
    until its deadline (`access.py:167-180`); a retried tool call repeats its side effects.
- **Options:**
    - **haiway defaults** — 3600 s per try, no retry (`access.py:115-116`).
    - **Server settings** — `time_limit` and `retry_limit` settings of the task configuration, with
        defaults to choose.
    - **Per tool** — limits per task tool, falling back to server settings.
- **Recommendation:** none.

### OQ-12 — Poll interval of the server

- **Header:** Poll hint
- **Question:** Should a draive server send `pollIntervalMs`, and with which value?
- **Why it matters:** Not blocking. Decides FR-20.
- **Options:**
    - **Omit** — clients choose their own cadence.
    - **Server setting** — a setting with a default to choose, sent on every task.
- **Recommendation:** none.

### OQ-13 — Client polling bounds

- **Header:** Client poll
- **Question:** How long should `MCPClient` wait for one task, how often should it poll when the
    server sends no `pollIntervalMs`, and what should a failed poll do?
- **Why it matters:** Not blocking. Decides FR-31, FR-36 to FR-39.
- **Options:**
    - **No overall bound** — wait until a terminal status or the caller's cancellation; a default
        interval to choose when none is sent; a failed `tasks/get` fails the call.
    - **Task timeout setting** — `MCPClient.streamable_http(task_timeout=...)` with a default to
        choose; at it, `tasks/cancel` is sent and `MCPTimeout` raised; a default interval to choose; a
        failed `tasks/get` is retried a number of times to choose before failing.
- **Recommendation:** none.

### OQ-14 — Pushed task notifications

- **Header:** Push
- **Question:** Should a draive server push `notifications/tasks` on `subscriptions/listen` and the
    client listen for them, or should both rely on polling?
- **Why it matters:** Not blocking. Decides FR-25. Pushing is optional ([R-4](#references)).
- **Options:**
    - **Polling only** — the server pushes nothing, acknowledges a `taskIds` subscription with an
        empty list of agreed task IDs (inferred from "if any", [R-4](#references)), and the client
        polls.
    - **Server push** — the server polls its job store per subscribed task and pushes status changes;
        the client listens instead of polling.
- **Recommendation:** Polling only: haiway jobs offer polling only
    (`haiway/context/jobs/runtime.py:151-156`), so a push would itself poll the store.

### OQ-15 — Tasks over the Claude Code bridge

- **Header:** Bridge
- **Question:** Should the Claude Code tools bridge serve draive tools as tasks to Claude Code?
- **Why it matters:** Not blocking. Decides FR-46, RQ-5. Claude Code's task support is a public beta
    whose declaration of the extension is unverified (A-4, C-4); Codex does not use `draive.mcp`.
- **Options:**
    - **Not on the bridge** — the bridge's server enables no tasks; Claude Code waits on each tool
        call as today.
    - **Serve tasks** — the bridge's server enables tasks with an in-memory store per run; a live
        check of the pinned Claude Code passes before this ships, as TDS-002 FR-61.
- **Recommendation:** none.

### OQ-16 — Task tools called by non-declaring clients

- **Header:** Fallback
- **Question:** When a client that does not declare the Tasks extension calls a task tool, should
    the server run it synchronously or reject the call?
- **Why it matters:** Not blocking. Decides FR-4. The server "MUST NOT return CreateTaskResult" to
    such a client, and returns `-32021` when it is "unable to service" the request without a task
    ([R-4](#references), Capability Negotiation); both options comply.
- **Options:**
    - **Run synchronously** — the tool runs in the request as without tasks.
    - **Reject** — `-32021` naming the extension; a task tool is only for declaring clients. Needs a
        TDS-001 change: with `unsupported="core"` the `tools/call` wrapper is inactive for a
        non-declaring client (TDS-001 FR-87), so it cannot answer; the wrapper would run for every
        client and decide itself (an RQ added with this answer).
- **Recommendation:** none.

## Unverified

- Every statement attributed to [R-1](#references) to [R-12](#references) and [R-16](#references) is
    per WebExplorer; quotes came from fetches capped at short fragments, and the schema field list
    from a summarized fetch of `schema.json`. They are re-checked against the raw files before the
    requirement statements are written.
- A second, targeted fetch of `specification/2026-07-28/tasks.md` and `schema.ts` at `cc9aaac`
    confirmed the quotes on errors, non-declaring clients, security, polling, cancellation and
    notifications, again through a summarizer capping quotes at about 125 characters; no section was
    copied byte for byte. Commit `7b8e2bd` ("restore auth binding requirement", 2026-08-20) changed
    only `specification/draft/tasks.md`, while the fetched `2026-07-28` file holds the same "Auth
    binding" bullet; when it entered that file was not checked.
- That request tasks inherit a `Jobs.scope` the application entered around its host before the
    listener started (OQ-5) is inferred from asyncio copying the current context into the callbacks
    and tasks it creates and from uvicorn creating request tasks without an explicit context
    (`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:248-254`, cited by
    TDS-001); it was not run.
- An empty list of agreed task IDs for a server that does not push (OQ-14) is inferred from "if
    any"; the extension does not say it.
- Claude Code's support of the extension (A-4) and Codex's (no source found).
- C-2: the `2026-07-28` specification file changed after its lock commit.
- Code facts marked "per CodeExplorer" were not re-opened here.

## Traceability

Each planned requirement's source and blocking questions are in the table of
[Behavior requirements](#behavior-requirements); the full table with acceptance counts follows the
answers. D-1 to D-8 trace to the brief.

## References

Web sources were fetched on 2026-12-07 (per WebExplorer). `ext-tasks` files were read at main,
commit `cc9aaac1047a9440b07486e38f37060bbebeef4c` (2026-11-04, "v0.2.3").

| ID   | Source                                                                                                                             |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------- |
| R-1  | MCP Tasks extension overview, `https://modelcontextprotocol.io/extensions/tasks/overview.md` (TDS-001 R-13)                        |
| R-2  | MCP extensions overview, `https://modelcontextprotocol.io/extensions/overview.md`                                                  |
| R-3  | `ext-tasks` README, `github.com/modelcontextprotocol/ext-tasks`, commit `cc9aaac`                                                  |
| R-4  | `ext-tasks` specification, `specification/2026-07-28/tasks.md` and `specification/draft/tasks.md`, commit `cc9aaac`                |
| R-5  | Reserved.                                                                                                                          |
| R-6  | `ext-tasks` schema, `schema/2026-07-28/schema.ts` and `schema.json`, commit `cc9aaac`                                              |
| R-7  | SEP-2663 Tasks Extension, `https://modelcontextprotocol.io/seps/2663-tasks-extension.md` (Final, created 2026-04-27)               |
| R-8  | MCP 2026-07-28 Subscriptions, `https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions.md`           |
| R-9  | MCP 2026-07-28 Multi round-trip requests, `https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr.md`        |
| R-10 | Claude Code MCP tasks announcement, `https://claude.com/changelog/claude-code-mcp-tasks` (2026-11-06)                              |
| R-11 | MCP extensions client matrix, `https://modelcontextprotocol.io/extensions/client-matrix.md` (undated)                              |
| R-12 | MCP conformance suite, `src/scenarios/server/tasks/`, `github.com/modelcontextprotocol/conformance`, commit `96a6f94` (2026-11-10) |
| R-13 | [TDS-001](TDS-001-mcp-core.md), version 0.8 or later                                                                               |
| R-14 | [TDS-002](TDS-002-mcp-skills.md), version 0.3                                                                                      |
| R-15 | haiway 0.68.1, `.venv/lib/python3.15/site-packages/haiway/context/jobs/` and `haiway/postgres/jobs.py`                             |
| R-16 | Codex MCP documentation, `https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli` (undated; no mention of tasks)                 |
