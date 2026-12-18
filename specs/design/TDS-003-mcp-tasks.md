# TDS-003 — MCP tasks

- Status: implemented
- Version: 0.18 (round 18: the main agent's behavior-preserving MCP refactoring round of 2026-12-18
    (7ba18d54 to f9882999) as D-93, with no change of requirement: `MCPTasksClient.wait` is bounded
    by the seam's `overall_deadline`, formerly `listing_deadline` (FR-37), the tasks tools route a
    server name through the seam's `routed`, shared with the skills tools (FR-47), and the fields
    every task answer shares have one owner, `_task_fields`; the statement of
    [haiway jobs as found](#haiway-jobs-as-found) that draive's source calls no `Job.wait`
    corrected, as the Claude Code bridge waits for its claimed task jobs with it since 17f2f2f
    (FR-77); a note of 2026-12-18 on D-27, D-31 and D-32 that draive's only poller of task state is
    `MCPTasksClient.wait`; citations of this round pinned at f9882999; the grounding moved to
    f9882999; after the round, the user's answer of 2026-12-18 on how clients wait for a task as
    D-94, "Keep polling": no code change, D-27, D-31 and D-32 stand and their notes on haiway 0.74.0
    point to D-94; round 17: the user's answer of 2026-12-18 to OQ-22 as D-92, "Keep cooperative,
    document": no code change, FR-28 and D-17 stand, and FR-51's tasks guide states that a task tool
    which never checks `MCPServerTasks.cancel_requested()` keeps its place of the jobs runtime's
    `concurrency_limit` until it ends, up to 3600 s, two places on the Claude Code bridge; the guide
    text is cited by its section heading, as it is uncommitted at the time of this round; no
    question open; round 16: the main agent's 0.127.1 follow-up fixes of 2026-12-18 as D-89 to D-91:
    a `tools/call` cancelled while its task job is being stored cancels the stored job (FR-76), a
    failed summary read cancels the job stored before it (FR-55), and the Claude Code bridge's exit
    cancels its pending task jobs and gives its running ones the grace of the calls in flight
    (FR-77); the `_bridge.py` citations of FR-46 and [Unverified](#unverified) re-pinned at 17f2f2f;
    a cancelled task's hold on its jobs runtime's concurrency recorded as the open question OQ-22,
    which blocks no requirement; the bound of FR-28 acceptance 2 set to the 3 s its test asserts
    since d5c48ac, which loosened 100 ms against CI delays with the 10 ms poll unchanged; haiway
    0.74.2 checked for [RQ-H-6](#rq-h-6--identifier-of-the-running-job), still outstanding; the
    grounding moved to the code commit 17f2f2f; round 15: the user's decision of 2026-12-18 after
    the interop testing as D-87, with the main agent's derived D-88: `MCPTasksClient` names its task
    requests with `Mcp-Name` (FR-74), the server answers a task request whose `Mcp-Name` is missing
    or mismatching with 400 and `-32020` (FR-75), and a `taskId` that is no string gets that answer
    over HTTP instead of FR-16's; the grounding moved to the code commit 24bc06a; round 14: the
    grounding moved to 6d88d83, which requires haiway 0.74.0, with no change of requirement or
    decision; the user's decision of 2026-12-17 on what a task run on the Claude Code bridge of an
    agent without a jobs runtime sees, as D-86: the gap is documented, not fixed (FR-46, FR-51), and
    leaves [Unverified](#unverified); the status set to `implemented` at the final code commit
    61d6e42, with [RQ-H-6](#rq-h-6--identifier-of-the-running-job) the one change still outstanding
    on haiway; the grounding stated against 61d6e42, the record of questions asked outside
    [Open questions](#open-questions) completed with D-81 and D-82, and D-38 annotated with the
    current name of its marker; round 13: the user's answers of 2026-12-17 to the review of the
    implementation as D-83 to D-85: a principal that does not decode back to itself is refused at
    task creation (FR-29, FR-51), `MCPServerTasks.cancel_requested()` is `False` in a request served
    within a task run (FR-11, FR-60), and tools served through the Claude Code bridge see the agent's
    jobs runtime, the bridge's own serving only its tasks (FR-46), with the case of an agent without
    a jobs runtime recorded in [Unverified](#unverified); round 12: the user's answer of 2026-12-17
    on tools the listing skips as D-82: a tool `tools_fetch` leaves out counts as not listed, so
    `start` sends it no `x-mcp-header` headers (FR-73); round 11: the user's answer of 2026-12-17 to
    Q-5 as D-81: `MCPTasksClient.start` sends the called tool's `x-mcp-header` headers (FR-73,
    FR-40); round 10: the user's answers of 2026-12-17 to the escalation of phase 5 as D-74 to D-77,
    with the job ID of task-run logs required from haiway as RQ-H-6, and the main agent's points for
    the guide of FR-51 as D-78 to D-80; round 9: haiway 0.73.1 pinned and the grounding stated
    against the landed MCP swap e006f4a as D-73; round 8: TDS-001 D-105 of 2026-12-15 applied: task
    results are no longer checked against an `outputSchema` (FR-32, C-7); round 7: plan step 0.4 of
    2026-12-14: the citations re-grounded at 4fa0d24 and every decision ID of TDS-001 named with its
    document as D-71, and the live probe of Claude Code 2.1.346 recorded as D-72; round 6: haiway
    0.73.0 provides RQ-H-4, applied as D-69, and every haiway citation is re-grounded at 0.73.0 as
    D-70; round 5: the decisions of 2026-12-14 applied as D-46 to D-68 to match TDS-001 version
    0.12; round 4: review triage of version 0.3 applied as D-36 to D-45; round 3: the answers of
    2026-12-11 to OQ-10 to OQ-21 as D-20 to D-30, the main agent's defaults as D-31 to D-34 and its
    record of implied choices as D-35; no question open)
- Date: 2026-12-18
- Author: not given by the brief
- Grounded at: f9882999 (branch `refactor/mcp`, clean before this round's edits of `specs/`), the
    last commit of the refactoring round D-93 records; the citations that name f9882999 are read
    there. D-94, recorded after the round at 28274e28 (the branch's HEAD then, with uncommitted
    changes of the main agent outside `specs/`), cites no new line: against f9882999, 28274e28
    changes in `src/` and `tests/` only `src/draive/mcp/extensions.py` (a comment in `paged`),
    `src/draive/mcp/skills/client.py`, `src/draive/mcp/skills/types.py` and
    `tests/test_mcp_skills_tools.py` (`git diff --stat f9882999 28274e28`), no file this document
    cites at f9882999 except `extensions.py`, whose lines after 474 move down by one there. f9882999
    descends from 7ba18d54 on `main` (release 0.127.1, the squash of `fix/mcp-follow-ups` onto
    121b5618); the round's commits change `src/draive/mcp/client.py`, `extensions.py`, `server.py`,
    `skills/client.py`, `skills/server.py`, `skills/types.py`, `tasks/client.py`, `tasks/server.py`,
    `tests/test_mcp_client_extensions.py`, `tests/test_mcp_server_capabilities.py`,
    `tests/test_mcp_server_handlers.py`, `tests/test_mcp_skills_client.py` and
    `tests/test_mcp_skills_tools.py` (`git diff --stat 7ba18d54 f9882999`), so a citation of one of
    those files at an earlier commit holds at that commit only; `src/draive/claude/_bridge.py` is
    the same at 7ba18d54 and f9882999, and against 17f2f2f, 7ba18d54 changes in `src/` and `tests/`
    only the files d5c48ac and 677e23b change below (`git diff --stat 17f2f2f 7ba18d54`). Round 16
    was grounded at 17f2f2f (branch `fix/mcp-follow-ups`), the code commit of the follow-up fixes
    that round records; the citations that name 17f2f2f are read there. The branch moved on while
    the round was written: d5c48ac and 677e23b, its HEAD then, with uncommitted changes to
    `CHANGELOG.md`, `pyproject.toml` and `uv.lock`, change `src/draive/claude/_bridge.py` (the
    comment on line 342 only), `src/draive/tools/function.py`, `tests/test_mcp_skills_client.py`,
    `tests/test_mcp_skills_server.py`, `tests/test_mcp_tasks_client.py` and
    `tests/test_mcp_tasks_server.py` (its lines after 295 move), so a citation of those files at
    17f2f2f holds at 17f2f2f only. 17f2f2f descends from 121b5618 on `main`, the squash of
    `feature/mcp-rewrite`, whose `src/draive/mcp/`, `src/draive/claude/` and MCP and Claude Code
    tests are those of 24bc06a (`git diff --stat 24bc06a 121b5618` names only
    `src/draive/tools/function.py`, `tests/test_tool_call.py`, `tests/test_toolbox.py` and files
    outside `src/` and `tests/`), and which requires haiway 0.74.2 (`pyproject.toml:27` at
    121b5618), installed in `.venv`; the haiway citations of round 16 name 0.74.2. The commits of
    `feature/mcp-rewrite` named below are on `origin/feature/mcp-rewrite`, not ancestors of 17f2f2f.
    Against 121b5618, 17f2f2f changes `src/draive/claude/_bridge.py`, `src/draive/claude/agent.py`,
    `src/draive/claude/config.py`, `src/draive/claude/tools.py`, `src/draive/mcp/client.py`,
    `src/draive/mcp/tasks/server.py`, `src/draive/tools/function.py`,
    `tests/test_claude_bridge_runs.py`, `tests/test_claude_tools.py`,
    `tests/test_mcp_tasks_server.py`, `tests/test_mcp_tools.py` and `tests/test_toolbox.py` besides
    `docs/`, so a citation of one of those files at an earlier commit holds at that commit only.
    Against 6d88d83, 24bc06a and its parent 4fc4d39 change only `src/draive/mcp/http.py`,
    `src/draive/mcp/_schema.py`, `tests/test_mcp_endpoint.py`, `tests/test_mcp_schema.py`,
    `tests/test_mcp_tasks_server.py`, `tests/test_mcp_tools.py` and `tests/test_mcp_transport.py`
    besides `specs/` and `CHANGELOG.md` (D-87, D-88), and no citation that names 6d88d83 or 61d6e42
    names one of those files, so every such citation also holds at 24bc06a; a citation of one of
    those files at an earlier commit, such as `tests/test_mcp_tasks_server.py:742-784` at 909456b in
    [Unverified](#unverified), holds at that commit only. 6d88d83 updates haiway from 0.73.1 to
    0.74.0 and the other dependencies: against 61d6e42, the implementation's final commit, it
    changes `pyproject.toml`, `uv.lock`, `docs/guides/Postgres.md` and line 382 of
    `tests/test_mcp_tasks_job.py` (`Job.wait()` without `interval`), and no line of `src/`, so every
    citation that holds at 61d6e42 also holds at 6d88d83; citations of haiway name 0.73.1 or 0.74.0
    as [haiway jobs as found](#haiway-jobs-as-found) states. Citations of draive name the commit
    they were read at, with `git show <commit>:<path>`, and hold at that commit: e006f4a (the landed
    MCP swap; haiway 0.73.1 and uvicorn 0.56.0 as installed in `.venv`), 533d7e1 (its child, which
    changes only `pyproject.toml`, `uv.lock`, `tests/test_mcp_types.py` and `specs/` to pin haiway
    0.73.1), a222775 (the implementation of this document, phase 5), 2601347 (whose `src/` is that
    of d65fb40, which makes `start` send the listed headers) and 909456b (which implements D-83 to
    D-85), each an ancestor of 61d6e42 on the same branch. Between 909456b and 61d6e42, `src/` is
    unchanged and `tests/` differs only in `tests/test_claude_tools.py`, where 61d6e42 inserts a
    test at line 454, so every citation at 909456b also holds at 61d6e42 except that file's lines
    after 451, which [Unverified](#unverified) gives at both commits; citations at the earlier
    commits were not re-read at 61d6e42, and files they cite changed since
    (`git diff --stat <commit> 61d6e42`). Citations that name no commit are read at 4fa0d24 (main at
    6dcecab with the specification commits), an ancestor of e006f4a on the same branch, and describe
    the system before the MCP rewrite (D-73); `docs/guides/ClaudeCode.md` is cited at 61d6e42
    (D-86); commits between 6d88d83 and 4fc4d39 change only this catalog's documents and
    `CHANGELOG.md`; the MCP subscriptions page is cited at
    `modelcontextprotocol/modelcontextprotocol` commit e913a6032fb7dcb9862ddf25953f07cbc6f2c563.
    7bc4353, which D-60, D-71 and [Unverified](#unverified) name, is "Add MCP rewrite design specs"
    as committed before the branch was rebased, on main's 328ce70; it is on no branch now. Its
    rebased counterpart b2675c3 carries the same patch on main's dbd60c1, but the trees of the two
    differ in 22 files of `src/`, so the citations read at 7bc4353 are not rewritten to b2675c3
- Related: [TDS-001](TDS-001-mcp-core.md) (the MCP core this specification builds on, version 0.12,
    which applies the changes listed in [Required from TDS-001](#required-from-tds-001));
    [TDS-002](TDS-002-mcp-skills.md) (the extension layering this document follows)

## Purpose

This specification defines draive's implementation of the MCP Tasks extension
(`io.modelcontextprotocol/tasks`) in `draive.mcp`, built on the extension points of
[TDS-001](TDS-001-mcp-core.md) and on haiway's durable jobs: an `MCPServer` running flagged draive
tools as MCP tasks backed by haiway jobs, an `MCPClient` extension that hands a remote task to the
model as a handle, a tools provider through which the model reads and cancels the task, a task
handle API for applications, and tasks on the Claude Code tools bridge. Its audience are the draive
maintainers who implement it.

The document is `implemented`: every question is resolved, the last,
[OQ-22](#oq-22--concurrency-held-by-cancelled-task-runs), by D-92, and the implementation is
complete at 61d6e42, with the follow-up fixes of D-89 to D-91 at 17f2f2f.
[RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability) (D-66) is provided by haiway
0.73.0 (D-69); draive pinned haiway 0.73.1 (D-73), required haiway 0.74.0 at 6d88d83 and requires
0.74.2 at 17f2f2f (`pyproject.toml:27` at each). One change stays outstanding on haiway, the only
one, also in 0.74.2: [RQ-H-6](#rq-h-6--identifier-of-the-running-job) (D-74), for the job ID in the
log records of task runs (FR-26, FR-71). The live check of Claude Code (FR-61) of 2026-12-16 passed
with task tools run synchronously, and the bridge keeps its tasks (D-77).

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals. Quotations of the MCP specification, of its extensions and of RFCs keep their own
capitalised keywords; they bind the protocol, not this document.

## Glossary

Terms of [TDS-001](TDS-001-mcp-core.md#glossary) (MCP, extension, `MCPClient`, `MCPServer`,
model-visible failure, tools bridge, host context, serving state, task job, request metadata) keep
their meaning here.

| Term             | Definition                                                                                                                                                                                                                                                                                         |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tasks extension  | The MCP extension `io.modelcontextprotocol/tasks`, specified by SEP-2663 and the `ext-tasks` repository ([R-1](#references), [R-4](#references), [R-7](#references)).                                                                                                                              |
| Task             | The durable state machine of one `tools/call` the server chose to run asynchronously, identified by a task ID and polled with `tasks/get` ([R-1](#references)).                                                                                                                                    |
| Task ID          | The `taskId` string of a task; on a draive server the sealed form of a job ID defined in [Task IDs](#task-ids) (D-10).                                                                                                                                                                             |
| Task tag         | The 32-byte HMAC-SHA256 under the task key of a fixed label, the server name and a job ID, the part of a task ID that makes it a bearer token (D-10, D-47).                                                                                                                                        |
| Task key         | The secret of a server's task configuration under which task tags are computed (`MCPServerTasks.key`, FR-27).                                                                                                                                                                                      |
| Task status      | One of `working`, `input_required`, `completed`, `failed`, `cancelled`; the last three are terminal ([R-1](#references)).                                                                                                                                                                          |
| Task result      | `CreateTaskResult`: a result with `resultType: "task"` carrying the task fields, the answer to a `tools/call` the server runs as a task ([R-6](#references)).                                                                                                                                      |
| Declaring client | A client whose request carries `io.modelcontextprotocol/tasks` in `clientCapabilities.extensions` ([R-1](#references)); the declaration travels per request (TDS-001 FR-68).                                                                                                                       |
| Task tool        | A draive tool whose `execution` is `"task"` (FR-49); an `MCPServer` with tasks runs it as a task for a declaring client (D-16).                                                                                                                                                                    |
| Handle text      | The text a remote task tool returns to the model in place of the task's result (FR-31, [Handle text](#handle-text)).                                                                                                                                                                               |
| Status tool      | The tool `mcp_task_status` of `MCPTasksClient.tools(...)`, through which the model reads a task's status and result (FR-42, D-11, D-20).                                                                                                                                                           |
| Cancel tool      | The tool `mcp_task_cancel` of `MCPTasksClient.tools(...)`, through which the model cancels a task (FR-43, D-25).                                                                                                                                                                                   |
| Job              | A haiway durable job: a registered coroutine function with one `State` argument and a `State` result, stored in a job store and run by a jobs runtime (`haiway/context/jobs/access.py:203-211`).                                                                                                   |
| Job name         | The name a job is registered and stored under; the task job's is `draive.mcp.tasks` (FR-7).                                                                                                                                                                                                        |
| Job store        | A haiway `JobsStore`: `InMemoryJobsStore` (one process) or `PostgresJobStore` (shared by every runtime using one database) (`haiway/context/jobs/memory.py:399-430`, `haiway/postgres/jobs.py:647-690`).                                                                                           |
| Jobs runtime     | What `Jobs.scope(store=..., concurrency_limit=...)` binds for its duration: it makes `Jobs.spawn`, `handle`, `query`, `cancel` and `binding` available and claims and runs jobs (`haiway/context/jobs/access.py:28-125`). The host enters the one task jobs run on (TDS-001 FR-131, FR-161; D-46). |
| Job status       | haiway `JobStatus`: `pending`, `claimed`, `failed`, `finished` or `cancelled`, derived from the job summary (`haiway/context/jobs/types.py:44`, `641-661`).                                                                                                                                        |
| Task TTL         | `ttlMs` of a task: how long after creation the server keeps it, in integer milliseconds, `null` for unlimited ([R-6](#references)). Not the cache `ttlMs` of TDS-001 D-15, which describes result caching.                                                                                         |
| Poll interval    | `pollIntervalMs` of a task: the suggested delay between two `tasks/get` of one task, in integer milliseconds ([R-6](#references)).                                                                                                                                                                 |

## Decisions

| ID   | Question                                                                                                                                     | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Source                                                                       | Date       |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | ---------- |
| D-1  | brief                                                                                                                                        | The Tasks extension is built strictly on the extension points of [TDS-001](TDS-001-mcp-core.md) (FR-65 to FR-70, FR-86, FR-87, FR-131, FR-132); TDS-001 is not edited, and what it lacks is listed as [Required from TDS-001](#required-from-tds-001).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | brief                                                                        | 2026-12-07 |
| D-2  | brief                                                                                                                                        | TDS-001 decisions bind: modern `2026-07-28` protocol only (TDS-001 D-6); Streamable HTTP only, no stdio (TDS-001 D-20); OAuth postponed, the authentication and authorization hooks only (TDS-001 D-24, TDS-001 D-34); no elicitation, prompts, completions, roots, sampling or logging (TDS-001 D-7 to TDS-001 D-9); no progress notifications (TDS-001 D-19); JSON responses except subscriptions (TDS-001 D-17).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | brief                                                                        | 2026-12-07 |
| D-3  | brief                                                                                                                                        | Tool failures stay visible to the model (TDS-001 D-5); the server sets the cache fields `ttlMs` `0` and `cacheScope` `"private"` (TDS-001 D-15); `structuredContent` maps to artifacts (TDS-001 D-18, TDS-001 D-31, TDS-001 D-32); metrics are recorded per method and outcome (TDS-001 D-22).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | brief                                                                        | 2026-12-07 |
| D-4  | brief                                                                                                                                        | The extension is opt-in per side, as TDS-002 D-8, because MCP requires a developer opt-in for every extension at every stage ([R-2](#references)): a client declares it only when configured to, a server serves tasks only when configured to.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | brief                                                                        | 2026-12-07 |
| D-5  | brief                                                                                                                                        | Tasks run on haiway durable jobs (`haiway.context.jobs`), with `InMemoryJobsStore` and `PostgresJobStore` as the stores; every statement about jobs is grounded in the installed haiway, 0.73.0 since round 6 (0.72.0 in rounds 2 to 5, 0.68.1 in round 1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | brief                                                                        | 2026-12-11 |
| D-6  | brief                                                                                                                                        | The project is pre-release: no backward-compatibility guards; existing callers are migrated.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | brief                                                                        | 2026-12-07 |
| D-7  | brief                                                                                                                                        | Project rules bind: strict typing; haiway `State` without `from __future__ import annotations` in `State` modules; `ctx` scoping and observability; typed exceptions; each layer releases its streams in an inline `try`/`finally`; public type-specific helpers are class or static methods; `ctx.spawn` for concurrency and haiway `Jobs` for durable or detached work.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | brief                                                                        | 2026-12-07 |
| D-8  | brief                                                                                                                                        | How a task reaches the model is not assumed; it is [OQ-2](#oq-2--how-a-task-reaches-the-model) (answered by D-11). Whether tasks reach Claude Code is [OQ-15](#oq-15--tasks-over-the-claude-code-bridge).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | brief                                                                        | 2026-12-07 |
| D-9  | [OQ-1](#oq-1--closing-the-gaps-of-haiway-jobs)                                                                                               | Partly superseded by D-66 (G-11 opened: RQ-H-4) and D-69 (haiway 0.73.0 closes G-11). Extend haiway first: the job store stays the single owner of task data, with no draive task store. haiway 0.71 and 0.72 delivered most of it; after D-46 and D-47 no gap remains (D-62).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                         | 2026-12-07 |
| D-10 | [OQ-7](#oq-7--access-to-a-task)                                                                                                              | Sealed bearer task IDs: task ID = job ID + HMAC(server key, job ID), with the encoding, the key's type and source as a `Sensitive` setting and constant-time verification specified; a bad or foreign tag answers like an unknown task. No owner binding. Logs show only job IDs, which cannot reach a task without the tag. Rotating the key invalidates open tasks, and the documentation says so.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                                                         | 2026-12-11 |
| D-11 | [OQ-2](#oq-2--how-a-task-reaches-the-model)                                                                                                  | Handle and status tool: a remote MCP tool answering with a task returns the task handle to the model at once; a client tools provider adds a status/result tool (and a cancel tool if judged needed, a question if it is a product call) that the model polls.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                         | 2026-12-07 |
| D-12 | [OQ-9](#oq-9--task-handles-on-the-client)                                                                                                    | Partly superseded by D-52 (no `result`: a result is read with `get` or `wait`). Implied by D-11: a client task handle API (start, read status, read result, cancel, resume by task ID). Persisting task IDs is the caller's job.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                                                         | 2026-12-07 |
| D-13 | [OQ-3](#oq-3--jobs-runtime-and-job-names)                                                                                                    | Superseded by D-46 (the host provides the jobs runtime) and D-47 (one static task job). The server lifespan owns `Jobs.scope`: `MCPServer` takes the job store and a concurrency limit; entering the lifespan enters `Jobs.scope` after the disposables. The job name is derived from the server name and registered once per process, handling haiway's duplicate-registration `ValueError` for same-name servers in one process.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                         | 2026-12-07 |
| D-14 | [OQ-5](#oq-5--reaching-the-jobs-runtime-from-requests)                                                                                       | Superseded by D-46: request handlers run in the host's request scope, where the host binds its jobs runtime. Request handlers reach the runtime through the public `Jobs.binding()` captured in the lifespan (follows from D-9 and D-13).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                         | 2026-12-07 |
| D-15 | [OQ-6](#oq-6--request-context-inside-a-task)                                                                                                 | Rebuild both: the job rebuilds `MCPRequest` and the principal from its argument; `authorizing` must return a serializable `State`; principal secrets land in the job store in clear text, recorded as a security note, minding that haiway's `Sensitive` does not hide values from serialization.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                                                         | 2026-12-07 |
| D-16 | [OQ-4](#oq-4--which-tools-run-as-tasks)                                                                                                      | Flag on the tool: a `tool(...)` parameter and a `Tool` attribute mark a task tool; `MCPServer` runs flagged tools as tasks for clients that declare the extension.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                         | 2026-12-11 |
| D-17 | [OQ-8](#oq-8--cancellation)                                                                                                                  | Leave it to tools: `tasks/cancel` calls `Jobs.cancel` and the task reports `cancelled` at once; draive neither watches nor interrupts the running tool; a tool may call `Jobs.cancel_requested()` itself to stop early, and the documentation says so; haiway discards a late result. Note of 2026-12-18: the place a cancelled run holds in the jobs runtime until its tool ends, raised as [OQ-22](#oq-22--concurrency-held-by-cancelled-task-runs), is kept and documented by D-92.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                         | 2026-12-11 |
| D-18 | [OQ-16](#oq-16--task-tools-called-by-non-declaring-clients)                                                                                  | Run synchronously: a task tool called by a client not declaring the extension runs in the request as without tasks.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user                                                                         | 2026-12-07 |
| D-19 | notes of the haiway maintainer                                                                                                               | Job identifiers are not secret: haiway writes them to error and warning logs and lists them in query results, so a design using identifiers as bearer tokens protects those logs and who can query jobs. haiway 0.70.0 broke custom stores (they implement cancel), added the `cancelled` status, refuses old in-memory page tokens, and a `Job` handle kept after its scope closed raises `JobsMissing`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                         | 2026-12-11 |
| D-20 | [OQ-21](#oq-21--tool-of-a-resumed-task)                                                                                                      | Partly superseded by D-52 (no `result`). Task ID and tool name: the handle text names the tool, the status tool takes `server`, `tool` and `task_id`, `result` takes the tool's name, and persisted handles keep both; task results are checked and labelled exactly like direct results.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                         | 2026-12-11 |
| D-21 | [OQ-11](#oq-11--execution-limits)                                                                                                            | haiway defaults: 3600 s per try, no retry, no setting.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                         | 2026-12-11 |
| D-22 | [OQ-10](#oq-10--task-ttl-and-expiry)                                                                                                         | Unlimited: `ttlMs` `null`; a task is answered as long as the store holds its job.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                                                         | 2026-12-11 |
| D-23 | [OQ-18](#oq-18--observability-of-task-runs)                                                                                                  | Superseded by D-46: task runs record through the observability of the host's jobs runtime context. Server setting: the task configuration takes an observability in the forms `asgi(...)` takes, used for every task run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                         | 2026-12-11 |
| D-24 | [OQ-13](#oq-13--waiting-for-a-task-on-the-client)                                                                                            | Wait helper: `wait(task_id, ..., *, timeout)`; the user gave no defaults (D-32 to D-34).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                         | 2026-12-11 |
| D-25 | [OQ-20](#oq-20--cancel-tool-for-the-model)                                                                                                   | Cancel tool: `mcp_task_cancel` in the same provider.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                                                         | 2026-12-11 |
| D-26 | [OQ-12](#oq-12--poll-interval-of-the-server)                                                                                                 | Server setting, sent on every task and shown in the status tool's text; the user gave no default (D-31).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                         | 2026-12-11 |
| D-27 | [OQ-14](#oq-14--pushed-task-notifications)                                                                                                   | Polling only. Premise changed in haiway 0.74.0: OQ-14 reasoned that haiway jobs offer no change notification, while `Job.wait` of 0.74.0 returns once the store sees the job settled, through `LISTEN`/`NOTIFY` with Postgres ([haiway jobs as found](#haiway-jobs-as-found), Waiting); the decision stands as taken, and D-94 keeps it with that premise known. Note of 2026-12-18 (MCP refactoring round): draive runs no loop of its own that polls a job store for task state: the server reads the store once for each `tasks/get` it answers (`src/draive/mcp/tasks/server.py:450-457` at f9882999); the only poller is `MCPTasksClient.wait`, which polls a remote server over MCP with `tasks/get` (FR-39; `src/draive/mcp/tasks/client.py:285-303` at f9882999); and the Claude Code bridge already waits for its claimed task jobs with haiway's `Job.wait` (FR-77; `src/draive/claude/_bridge.py:350` at f9882999).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                         | 2026-12-11 |
| D-28 | [OQ-15](#oq-15--tasks-over-the-claude-code-bridge)                                                                                           | Partly superseded by D-46 (the in-memory store is the bridge host's jobs runtime's, TDS-001 FR-161) and D-47 (gated only by the live check). Serve tasks: the bridge's server gets an in-memory store and a random key per run; a live check of the pinned Claude Code passes before shipping, as TDS-002 FR-61; where Claude Code does not declare tasks, task tools run synchronously.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                         | 2026-12-11 |
| D-29 | [OQ-17](#oq-17--stopping-early-outside-a-task)                                                                                               | draive helper: a static method of `MCPServerTasks`, `False` outside a task.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                         | 2026-12-11 |
| D-30 | [OQ-19](#oq-19--default-concurrency-limit)                                                                                                   | Superseded by D-46: the concurrency of task jobs is the host's. Default 2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                         | 2026-12-11 |
| D-31 | default left open by D-26                                                                                                                    | `MCPServerTasks.poll_interval` defaults to 1.0 s, sent as `pollIntervalMs` `1000`: haiway's own `Job.wait` polls a store every 1.0 s by default (`runtime.py:398-415`), and Claude Code polls once per interval ([R-17](#references)). Premise changed in haiway 0.74.0: its `Job.wait` no longer reads the store at an interval ([haiway jobs as found](#haiway-jobs-as-found), Waiting); the default stands as taken, and D-94 keeps it with that premise known. See the note of 2026-12-18 on D-27: no loop of draive polls the job store.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (defaults left open by the user)                                  | 2026-12-11 |
| D-32 | default left open by D-24                                                                                                                    | `wait` polls at the task's `pollIntervalMs` when it is above 0, otherwise every 1.0 s, haiway's `Job.wait` default (`runtime.py:398-415`). Premise changed in haiway 0.74.0: its `Job.wait` has no interval and so no default one ([haiway jobs as found](#haiway-jobs-as-found), Waiting); the 1.0 s stands as taken, and D-94 keeps it with that premise known. See the note of 2026-12-18 on D-27: this wait, over MCP, is draive's only poller of task state.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (defaults left open by the user)                                  | 2026-12-11 |
| D-33 | default left open by D-24                                                                                                                    | `wait` has `timeout: float = 3600.0` seconds, the per-try limit of a draive task job (D-21); at the timeout it raises `MCPTimeout` and leaves the task running, sending no `tasks/cancel`, as cancelling haiway's `Job.wait` "never affects the job" (`runtime.py:409`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (defaults left open by the user)                                  | 2026-12-11 |
| D-34 | default left open by D-24                                                                                                                    | A failed `tasks/get` inside `wait` ends the wait at once with that failure, no retry, task untouched: each request already has its timeout and authentication retry (TDS-001 FR-20, FR-123), and haiway's `Job.wait` propagates read failures (`runtime.py:442-447`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (defaults left open by the user)                                  | 2026-12-11 |
| D-35 | choices implied by the round-2 answers                                                                                                       | Partly superseded by D-46, D-47, D-49 and D-51 (the `MCPServerTasks` fields, the job name, the public client extension). Kept unless the user overrides them: the derived tasks extension with `unsupported="reject"` and the TDS-001 FR-87 clarification (RQ-1); the `MCPServerTasks` fields; the task ID format; the job name `draive.mcp.tasks/<server name>`; `ToolExecution`; `MCPTasksClient`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent                                                                   | 2026-12-11 |
| D-36 | DocsReviewer finding 1                                                                                                                       | The job result is one private `State`, `_MCPTaskOutcome`, whose field `outcome` is `_MCPTaskCompleted \| _MCPTaskError`, told apart by `kind` (`Literal["completed"]`, `Literal["error"]`): haiway registers a job only with a single `State` subclass as its result (`registration.py:124-137`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                                                   | 2026-12-11 |
| D-37 | DocsReviewer finding 2                                                                                                                       | Superseded by D-46: the task job reads the serving state of TDS-001 FR-131 (FR-68). The task job function is one module-level function; it finds its server's core `tools/call` handler and task settings through a private state `_MCPTasksServing` bound in the lifespan context before `Jobs.scope` is entered, never through a closure, so a second same-name server never runs the first one's tools.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                   | 2026-12-11 |
| D-38 | DocsReviewer finding 3                                                                                                                       | Partly superseded by D-46: the host's states and observability come from the context of the host's jobs runtime. Each run of the job opens its scope with the lifespan's states, the rebuilt `MCPRequest` and principal, the marker `_MCPTaskRun` and the task observability. Note of 2026-12-17: the marker is now the private state `MCPTaskRun`, which carries the run's `request` (D-84; [Private context states](#private-context-states); `src/draive/mcp/tasks/types.py:159-167` at 61d6e42).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent (review triage)                                                   | 2026-12-11 |
| D-39 | DocsReviewer finding 6                                                                                                                       | `tasks/update` of a task the server finds is acknowledged with an empty result; an unknown or invalid task ID still gets `-32602` `Unknown task`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                                                   | 2026-12-11 |
| D-40 | DocsReviewer finding 7                                                                                                                       | A `failed` task carries `statusMessage` equal to its `error.message`, which is always a fixed text of draive (`Internal error`, or a core error message such as `Unknown tool: <name>`), never exception text; a tool's `isError` result stays a `completed` task as it is.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (review triage)                                                   | 2026-12-11 |
| D-41 | DocsReviewer finding 8                                                                                                                       | Superseded by D-52. `start` binds a private state `_MCPTaskStarting` holding an `asyncio.Future[MCPTaskCreated]` it creates for its one call; the completion resolves it, so `start` never parses the handle text.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (review triage)                                                   | 2026-12-11 |
| D-42 | DocsReviewer finding 10                                                                                                                      | Reworded by D-63. draive's choice: `MCPServerTasks.cancel_requested()` returns `True` when haiway raises `JobsMissing` inside a task run, which haiway documents for a closed runtime running the job (`haiway/context/jobs/access.py:438-440`): nothing will take the result then, as haiway itself answers `True` for a job its store no longer holds (`access.py:426-428`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (review triage)                                                   | 2026-12-11 |
| D-43 | DocsReviewer finding 14                                                                                                                      | Superseded by D-47: the server name replaces the job name in the tag input. The task tag is the HMAC of a fixed label, the job name and the job ID, so a task ID verifies only for the job name it was made for; the task ID stays 64 characters.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                                                   | 2026-12-11 |
| D-44 | DocsReviewer finding 16                                                                                                                      | The status tool reports `input_required` as a model-visible `ToolError` saying the task waits for input this client cannot give, and puts the status message in parentheses after the status.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage)                                                   | 2026-12-11 |
| D-45 | DocsReviewer finding 4                                                                                                                       | Superseded by D-46. Until haiway limits claims (RQ-H-2), the guide tells applications that a process serving tasks enters no other `Jobs.scope` with `concurrency_limit` above 0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                                                   | 2026-12-11 |
| D-46 | U1: haiway-native hosting                                                                                                                    | Partly superseded by D-67 (`jobs_store` is an argument of `MCPServer.asgi`, TDS-001 D-93). Task jobs spawn and run on the jobs runtime of the host: a `ServerContext` enters it after binding the serving state (TDS-001 FR-131), the tools bridge is its own host with its own `Jobs.scope` on an in-memory store (TDS-001 FR-161). `MCPServerTasks` loses `store`, `concurrency_limit` and `observability`: the store is the host's (`MCPServer(jobs_store=...)` for `asgi()`), and the concurrency and the observability of task runs are the host's. Withdraws FR-24, FR-54, FR-58, FR-70, RQ-H-2, RQ-H-3 and C-8; rewrites FR-11, FR-23, FR-56 and FR-68. Supersedes D-13, D-14, D-23, D-30, D-37, D-45 and parts of D-28, D-35 and D-38.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-14                                                             | 2026-12-14 |
| D-47 | U2: one static task job                                                                                                                      | One task job, `draive.mcp.tasks`, is registered when `draive.mcp` imports its tasks module (FR-7); the server name travels in the job argument (FR-8) and replaces the job name in the input of the task tag (FR-14); a run whose argument names a server other than the one serving in its runtime's context fails the task with a fixed error (FR-71); the trade-off, one jobs store per MCP server, is documented (FR-51). Drops RQ-H-1; tasks on the bridge are gated only by the live check of FR-61. Supersedes D-43 and parts of D-13 and D-35.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user, 2026-12-14                                                             | 2026-12-14 |
| D-48 | U3: ack and close subscriptions (allowed by the verified MCP text)                                                                           | A declaring client's `subscriptions/listen` with `taskIds` is acknowledged with `notifications` `{}` and ended at once (FR-59; TDS-001 FR-25, FR-26); `-32021` for `taskIds` from a non-declaring client stays, through `subscription_members` (FR-25; TDS-001 FR-167); the live check watches for a client resubscribing in a loop (FR-61).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-14                                                             | 2026-12-14 |
| D-49 | U4: private extension seam                                                                                                                   | The extension types are private to `draive.mcp` (TDS-001 D-72): `MCPTasksClient` carries its client extension privately instead of a public `extension` attribute (FR-30), and `MCPServer` takes no explicit extensions, which withdraws FR-57.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user, 2026-12-14                                                             | 2026-12-14 |
| D-50 | U5: single-use client                                                                                                                        | An `MCPClient` is entered at most once (TDS-001 FR-172); `MCPTasksClient` owns its extension declaration, so it cannot be built over a client lacking it (FR-72, form D-55).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-14                                                             | 2026-12-14 |
| D-51 | U6: one endpoint configuration                                                                                                               | The principal class of task runs is the `principal` of `MCPServer(authorization=MCPServerAuthorization(...))` (TDS-001 D-74); `MCPServerTasks.principal` goes, and a server with `authorization` always has the class, so FR-29 keeps only the runtime checks.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-14                                                             | 2026-12-14 |
| D-52 | U7: smaller cuts                                                                                                                             | `MCPTasksClient.result` is dropped, `get` and `wait` cover it (FR-48 withdrawn); `start` reads the created task through the private raw-result request of TDS-001 FR-171 and decodes `resultType` itself (FR-73), which drops `_MCPTaskStarting`, FR-67 and RQ-12. Supersedes D-41 and parts of D-12 and D-20.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-14                                                             | 2026-12-14 |
| D-53 | S1: two MCP servers in one host context                                                                                                      | At most one `MCPServer` per host context (per `ServerContext`, per jobs runtime), as TDS-001 D-76 states; a shadowed server's endpoint answers 503 (TDS-001 FR-114), a task run naming another server fails per D-47 (FR-71), and the documentation says so (FR-51).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-54 | S2: `close_timeout`                                                                                                                          | `MCPServer(close_timeout=...)` is removed (TDS-001 D-77): the server claims no bound on the exit of the host's jobs runtime, which withdraws FR-58 and C-8.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-55 | S3: client wrapper form                                                                                                                      | `MCPTasksClient(client)` raises `ValueError` when the client was not built with its extension (FR-72); a client declares tasks with `MCPClient.streamable_http(..., extensions=(MCPTasksClient,))` (TDS-001 FR-173).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-56 | T1: optional wire fields                                                                                                                     | Optional wire fields of the task types are `T \| Missing = Missing`; `ttl_ms` stays `int \| None`, its wire value being `null`; every decode of a received task names `from_json(..., ignore_extra=True)` ([Wire types](#wire-types)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-57 | T4: `Sensitive`                                                                                                                              | haiway 0.72.0's `Sensitive` redacts `str` and `repr`, while `to_json` and `to_mapping` return the raw value; this document says so where it relies on it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-58 | B1: exports                                                                                                                                  | The task types are exported from `draive.mcp` only, which needs the `mcp` extra (TDS-001 FR-81); `ToolExecution` stays in `draive` (FR-52).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-59 | M2: principal of the bridge                                                                                                                  | Task runs on the bridge decode the private `_ClaudeCodeBridgePrincipal` of TDS-001 FR-115 (FR-46).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-60 | M4: citations                                                                                                                                | Every draive and library citation is re-grounded at 7bc4353 (haiway 0.72.0, uvicorn 0.56.0).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-61 | M5: TDS-001 references                                                                                                                       | TDS-001 version 0.12 is cited; [Required from TDS-001](#required-from-tds-001) gains an Applied as column; `Depends on` names TDS-001 FRs instead of RQ rows; the stale context of the extension seam is refreshed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-62 | M6: haiway dependencies                                                                                                                      | Partly superseded by D-66 (FR-51 and FR-56 depend on the haiway change RQ-H-4, listed again under [Required from haiway](#required-from-haiway)) and D-69 (haiway 0.73.0 provides RQ-H-4, so nothing waits on haiway again). Nothing waits on haiway: the Required from haiway list is removed and the Purpose says so.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-63 | m9: D-42                                                                                                                                     | D-42 is reworded as draive's choice, citing haiway `context/jobs/access.py:438-440`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-64 | m13: moved library citations                                                                                                                 | The moved haiway citations are corrected (`executor.py:532-536` for the logged job IDs).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-65 | cross-spec review of 2026-12-14                                                                                                              | Partly superseded by D-69 (a `ServerContext` host records task runs through the observability it was given, also when its ASGI server runs inside a `ctx.scope`). FR-71 also fails a run whose argument holds no principal while the serving server has `authorization` (derived choice, symmetric with the existing case; A-3 updated); FR-11 points decode failures to FR-10; FR-56 and FR-51 state that a `ServerContext` host logs task runs through `draive.mcp.tasks` only when the ASGI server runs outside any haiway scope, and through the enclosing scope's observability otherwise.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-66 | task logs of a `ServerContext` host (escalated by the main agent from FR-51 and FR-56)                                                       | Partly superseded by D-69 (haiway 0.73.0 provides RQ-H-4; the interim text is dropped). Change haiway: the `ServerContext` jobs runtime runs each job try within the application's observability (the observability `ServerContext` was given), so job scopes record through it; requested as [RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability). Until it ships, the current behavior stays as the interim one: FR-51 and FR-56 keep their text and depend on RQ-H-4. Partly supersedes D-9 and D-62.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user, 2026-12-14                                                             | 2026-12-14 |
| D-67 | answer to TDS-001 OQ-35 (TDS-001 D-92, TDS-001 D-93)                                                                                         | `jobs_store` moves from `MCPServer(...)` to `MCPServer.asgi(jobs_store=...)` (TDS-001 D-93), so the text naming it follows; a mounted endpoint records its requests through the server's `observability` when given (TDS-001 D-92, FR-174), while task runs keep the host's observability (D-46, FR-56). Partly supersedes D-46.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (triage of the user's answer), 2026-12-14                         | 2026-12-14 |
| D-68 | review of 2026-12-14 (FR-56, RQ-H-4)                                                                                                         | FR-56 states its effect as recording through the observability of the try's scope, which holds before and after RQ-H-4 whatever binding haiway chooses for it; RQ-H-4 names its effect on every `ServerContext` user (job records of a default `ServerContext` move from per-job loggers to the root logger) and states the base of its paths so it can be handed to haiway's maintainers as is.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-69 | haiway 0.73.0 (brief of 2026-12-14)                                                                                                          | haiway 0.73.0 provides [RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability) and `pyproject.toml:27` pins `haiway~=0.73.0`: `Jobs.scope(..., observability=...)` prepares the observability of each try right before its scope is entered, still linked to the spawning scope (`context/jobs/access.py:35`, `101-108`; `context/jobs/executor.py:683-703`; `context/jobs/types.py:47-57`), and `ServerContext` passes `observability=self._job_observability`, which prepares its `observability` with `traceparent=None` and `tracestate=None` (`starlette/context.py:214-218`, `313-337`). FR-56 and FR-51 state this behavior as normative and drop the interim text, FR-56's acceptance 4 replaces its acceptance 2 and 3 and is numbered 2, FR-50 no longer excludes it, A-8 is withdrawn, G-11 is closed and nothing is required from haiway any more. Partly supersedes D-9, D-62, D-65 and D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-70 | haiway 0.73.0 citations (brief of 2026-12-14)                                                                                                | Every haiway citation is re-grounded at haiway 0.73.0, diffed against 0.72.0: lines moved in `context/jobs/access.py`, `executor.py`, `runtime.py`, `types.py` and `__init__.py`, `starlette/context.py` and `attributes/state.py`, and the other cited files are unchanged. The probes of a `type[State]` attribute and of the job result round trip were run again on 0.73.0 with the same outcome. The one new failure 0.73.0 adds to task runs, an exception raised by the host's job observability preparer, fails the try like one the job raises (`context/jobs/access.py:105-106`; `executor.py:684-693`); FR-22 and the coverage of task run observability name it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-71 | citations and cross-document decisions (brief of 2026-12-14, plan step 0.4)                                                                  | Every citation of the current system is re-grounded at 4fa0d24 by finding each cited block of 7bc4353 at its new lines (`src/draive/claude/launch.py`, `process.py`, `src/draive/__init__.py`); no statement about the current system changed. Every decision ID of TDS-001 is written `TDS-001 D-n`, also inside [Required from TDS-001](#required-from-tds-001), where this document's own decision in RQ-1 is written `TDS-003 D-35`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-72 | live probe of 2026-12-14 (brief of 2026-12-14)                                                                                               | The live probe of Claude Code 2.1.346 ([R-22](#references)) is recorded in A-9, FR-61 and [Unverified](#unverified): it declares the extension only when it can reach Anthropic, and it subscribes only to a server declaring `tools.listChanged`, which the bridge never declares (TDS-001 FR-26). D-28 is unchanged; FR-61 was not run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-73 | haiway 0.73.1 and the landed MCP swap (brief of 2026-12-16)                                                                                  | draive pins `haiway~=0.73.1` (`pyproject.toml:27` at 533d7e1), which provides TDS-001 RQ-H-5 (TDS-001 D-122); every `.py` file of haiway 0.73.1 is byte-identical to 0.73.0, only the native extension `_native/_nstruct` differing (per the brief), so every haiway citation of this document holds at 0.73.1 and no requirement changes. The MCP swap landed as e006f4a on `feature/mcp-rewrite`; this document cites no commit of the former branch `mcp-swap`, and its citations that name no commit stay read at 4fa0d24, the system before the rewrite, as most of them no longer hold at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-74 | task job ID in logs (escalated by the main agent from FR-26 and FR-71, phase 5)                                                              | Add haiway accessor: the user adds to haiway a public accessor for the identifier of the running job, and draive adds the job ID to the log records of task runs once a haiway release has it. haiway 0.73.1 holds that identifier only in the private `JobsExecutor._current` (`context/jobs/executor.py:79-81`, `541`; `context/jobs/access.py:444-452`), so the change is requested as [RQ-H-6](#rq-h-6--identifier-of-the-running-job). Until a haiway release draive pins provides it, the current behavior is the interim one: those records name the server names and, for a failed run, the error type, without the job ID (`src/draive/mcp/tasks/server.py:80-151` at a222775); FR-26 and FR-71 keep their text, FR-71 gains acceptance 5, and both depend on RQ-H-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-17                                                             | 2026-12-17 |
| D-75 | principal of another class in FR-29 (escalated by the main agent, phase 5)                                                                   | Amend the tasks spec: FR-29 acceptance 1 expects HTTP 500, matching the core; no code change. The endpoint refuses a principal whose type is not exactly `authorization.principal`, a subclass included, as an authorization failure with HTTP 500 and no body, logging its class name, before dispatch (`src/draive/mcp/http.py:407-410`, `414-421` at e006f4a; TDS-001 FR-111), so the tasks wrapper never sees it. FR-29 keeps `-32603` for a principal whose `to_json` raises; its statement, rationale and source and the failure modes follow.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user, 2026-12-17                                                             | 2026-12-17 |
| D-76 | task admission limits (escalated by the main agent, phase 5)                                                                                 | Document only: no limit is set on the tasks a client may have pending or working; only the runtime's `concurrency_limit` (default 2, `context/jobs/access.py:34`) bounds how many run at once. FR-51's guide states that each client can queue any number of tasks and that `InMemoryJobsStore`, which keeps the 256 latest settled jobs and removes the oldest beyond them (`context/jobs/memory.py:43`, `186-191`), suits only single-client servers such as the Claude Code bridge.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user, 2026-12-17                                                             | 2026-12-17 |
| D-77 | tasks on the Claude Code bridge after the live check of FR-61 (escalated by the main agent, phase 5)                                         | Keep it: the bridge keeps its per-run `MCPServerTasks`, and FR-46 stands. Claude Code 2.1.349 declares the extension on `server/discover` and `tools/list` but not on `tools/call`, so task tools run synchronously (FR-4), which FR-61 acceptance 1 counts as a pass ([Unverified](#unverified)); FR-51's Claude Code guide states this outcome.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user, 2026-12-17                                                             | 2026-12-17 |
| D-78 | guide point: jobs runtimes of processes that do not host the server (brief of 2026-12-17, plan step 6.1)                                     | FR-51's guide warns that a process that does not host the MCP server but runs a haiway jobs runtime (`Jobs.scope` with `concurrency_limit` above 0) on a store an MCP host uses claims that host's tasks, as every process importing `draive.mcp` registers `draive.mcp.tasks` (FR-7; `src/draive/mcp/server.py:52`, `src/draive/mcp/tasks/server.py:80` at a222775), and fails them (FR-71).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (brief), 2026-12-17                                               | 2026-12-17 |
| D-79 | guide point: serializing `MCPServerTasks` (brief of 2026-12-17, plan step 6.1)                                                               | FR-51's guide warns not to serialize `MCPServerTasks`: haiway's `Sensitive` hides the key only in `repr` and `str`, while `to_json` and `to_mapping` emit it in clear (D-57; `sensitive.py:17-22`, `53-56`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (brief), 2026-12-17                                               | 2026-12-17 |
| D-80 | principals after revocation (brief of 2026-12-17)                                                                                            | A task keeps the principal captured at its creation and acts with it after the token is revoked (D-15); this is known and accepted. FR-51 already lists the point, so no requirement changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (brief), 2026-12-17                                               | 2026-12-17 |
| D-81 | Q-5: headers of `MCPTasksClient.start` (escalated by the main agent)                                                                         | Look up the listing: `MCPTasksClient.start` sends the `Mcp-Param-<name>` headers that the called tool's `inputSchema` defines with `x-mcp-header` (TDS-001 FR-38), as the client's remote tool calls send them (`src/draive/mcp/client.py:830-845` at a222775). To know the schema, `start` uses the client's cached tool listing, sending one `tools/list` listing, with its pages, when the cache is empty or expired (TDS-001 FR-17), then one `tools/call`; a tool missing from the listing is called without headers. Until now `start` sent the `tools/call` through the raw-result request without headers (`src/draive/mcp/tasks/client.py:163-166` at a222775), so a tool requiring header-mirrored arguments could reject it. Private only: a private `headers` keyword on the raw-result request (TDS-001 FR-171) and private access to the listed schemas. Amends FR-73 and FR-40.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-17                                                             | 2026-12-17 |
| D-82 | tools the listing skips, and the `headers` keyword of TDS-001 FR-171 (escalated by the main agent)                                           | "Spec: skipped = unlisted": a tool the server lists but the client leaves out of its listing because its `inputSchema` can not be translated into tool parameters (TDS-001 FR-59) counts as not listed, so `start` calls it with no `Mcp-Param-<name>` header even when its schema declares `x-mcp-header` annotations. The client keeps the schemas only of the tools it does not skip (`src/draive/mcp/client.py:808-825` at 2601347), and finds none for a tool it skipped (`client.py:769-771` at 2601347). The private `headers` keyword of the raw-result request is recorded in TDS-001 FR-171 (TDS-001 D-128). Amends FR-73.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user, 2026-12-17                                                             | 2026-12-17 |
| D-83 | principals that do not round-trip through the job store (review of the implementation, escalated by the main agent)                          | Refuse at task creation: for a `tools/call` of a task tool the server decodes the principal's `to_json` text once more with the principal's class and compares the result with the bound principal by `State` equality; when they differ, or when encoding or decoding raises, it answers `-32603` `Internal error`, logs the principal's class name and no value, and stores no job (FR-29). The review found that a principal class with a union field such as `who: Admin \| Member` can decode as another, more privileged member, because haiway decodes a union to the first member that fits; it was reproduced (the tool read `Member` when called directly and `Admin(admin=True)` as a task). Implemented at `src/draive/mcp/tasks/server.py:210-237` at 909456b. FR-29 gains acceptance 3 and FR-51 the point that a principal has to decode back to itself.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user, 2026-12-17                                                             | 2026-12-17 |
| D-84 | `cancel_requested()` in a call made through the Claude Code bridge of a task run (review of the implementation, escalated by the main agent) | Isolate: False, as FR-60 states: an ordinary call that a Claude Code agent run by a task tool makes back through its bridge runs in a copy of the task run's context and is outside that run, so `MCPServerTasks.cancel_requested()` returns `False` there. The run marker `MCPTaskRun` carries the very `MCPRequest` object the run binds (`src/draive/mcp/tasks/types.py:159-166`, `src/draive/mcp/tasks/server.py:124-131` at 909456b), and the helper reads the job only when the bound `MCPRequest` is that object (`types.py:226-231` at 909456b). FR-11 and FR-60 say so and FR-60 gains acceptance 5 to 7; no other requirement changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-17                                                             | 2026-12-17 |
| D-85 | jobs runtime the tools served through the Claude Code bridge see (review of the implementation, escalated by the main agent)                 | Partly superseded by D-86 (the case of an agent without a jobs runtime is documented, not awaited). Fix: scope tasks only: the bridge's per-run jobs runtime serves only the bridge's own MCP task handling (creating, reading and cancelling its tasks and running their jobs); tools served through the bridge see the jobs runtime bound in the context of the agent's caller, or none. Since the core swap they saw the bridge's runtime, so a tool using the application's durable jobs inside a Claude Code run reached the wrong store. The bridge copies its request context before it enters its own `Jobs.scope` and binds, per request, the private state `MCPTasksJobs` holding a haiway `JobsBinding` of its runtime, which the tasks extension enters to spawn, query, read and cancel its tasks; it binds `MCPTaskToolsJobs` holding a binding of the agent's runtime, when the agent has one, in the context its runtime is entered in, and a task run enters it around the tool (`src/draive/claude/_bridge.py:150-187`, `291-302`, `368`; `src/draive/mcp/tasks/server.py:134`, `241`, `365`, `404`, `415`, `434-440`; `src/draive/mcp/tasks/types.py:170-190` at 909456b; haiway `context/jobs/access.py:454-481`, `runtime.py:267-317`, `executor.py:113-117`). FR-46 and TDS-001 FR-136 and FR-161 (TDS-001 D-129) follow. A task run of an agent without a jobs runtime still sees the bridge's runtime, as haiway 0.73.1 has no public way to bind the absence of a runtime; that case awaits a decision of the user and is recorded in [Unverified](#unverified). Note of 2026-12-18: the cited `_bridge.py` lines are `src/draive/claude/_bridge.py:164-201`, `365-376` and `442` at 17f2f2f, and `server.py:134` and `434-440` are `src/draive/mcp/tasks/server.py:136` and `481-487` there, as FR-46 cites them (D-91); `types.py` is unchanged since, and the other `server.py` lines hold at 909456b only. | user, 2026-12-17                                                             | 2026-12-17 |
| D-86 | what a task run on the Claude Code bridge of an agent without a jobs runtime sees (D-85, escalated by the main agent)                        | "Document the gap", with no change of haiway for it: a tool run as a task through the Claude Code bridge, when the agent's context binds no jobs runtime, keeps seeing the bridge's per-run jobs runtime, because haiway 0.73.1 has no public way to bind the absence of a jobs runtime, and the jobs such a tool starts are lost when the run ends. FR-46 states the case and FR-51 has the Claude Code guide state it, as `docs/guides/ClaudeCode.md:853-859` at 61d6e42 does; the item leaves [Unverified](#unverified).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user, 2026-12-17                                                             | 2026-12-17 |
| D-87 | `Mcp-Name` on task requests (interop testing of 2026-12-18, escalated by the main agent)                                                     | "Fix both sides": `MCPTasksClient` sends `Mcp-Name` equal to the `taskId` of its `tasks/get` and `tasks/cancel` (FR-74), as the extension requires ("the client MUST set the `Mcp-Name` header to the value of `params.taskId`", [R-4](#references), `specification/2026-07-28/tasks.md:511` at `cc9aaac` and `09781e8`, and `specification/draft/tasks.md:511` at `09781e8`), and the server answers a `tasks/get`, `tasks/update` or `tasks/cancel` whose `Mcp-Name` is missing or mismatching with 400 and `-32020` `Header mismatch`, as TDS-001 FR-40 answers `tools/call` (FR-75). The main agent reported that servers on the official TypeScript SDK (server-everything 2.4.1) rejected every task read and cancel of `MCPTasksClient` (7 of 7), so tasks started there could never be read or cancelled, and that the server accepted such requests where the MCP conformance suite expects `-32020`. Both sides read one table of the core (`src/draive/mcp/http.py:114-123`, `816-824`, `1121-1145` at 24bc06a, changed by 4fc4d39), and the server's check is step 8 of TDS-001 FR-138, before the extension's handlers. Applied in TDS-001 as its D-131.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user, 2026-12-18                                                             | 2026-12-18 |
| D-88 | a `taskId` that is no string over HTTP (main agent's brief of 2026-12-18, derived from D-87)                                                 | A `taskId` that is present, not `null` and no string, such as `7`, equals no `Mcp-Name` value, so the endpoint answers it with 400 and `-32020` `Header mismatch` (FR-75), as it answers a `tools/call` whose `name` is no string, and FR-16's `-32602` `Unknown task` no longer reaches it over HTTP, the one transport `MCPServer` serves (its `endpoint`, `src/draive/mcp/server.py:315-316` at 24bc06a); an absent or `null` `taskId` still gets FR-16's error. Tested by `test_unreachable_task_is_unknown` and `test_task_id_no_string_is_header_mismatch` (`tests/test_mcp_tasks_server.py:862-896` at 24bc06a). Applied in TDS-001 as part of its D-132. Amends FR-16.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (brief), 2026-12-18                                               | 2026-12-18 |
| D-89 | a `tools/call` of a task tool cancelled while its job is being stored (0.127.1 follow-up fixes)                                              | The request waits for the store: `Jobs.spawn` and the summary read run in a task of their own that the request waits for, so a cancellation of the request does not interrupt them midway; when `Jobs.spawn` stored a job, the server cancels it with `Jobs.cancel` and then propagates the cancellation. The task ID of that job never reached the client, so nobody could read or cancel it, and its tool would have run to its end (`src/draive/mcp/tasks/server.py:240-255`, `285-321` and `tests/test_mcp_tasks_server.py:1252-1296` at 17f2f2f). Adds FR-76.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (0.127.1 follow-up fixes)                                         | 2026-12-18 |
| D-90 | a failed summary read after a stored task job (0.127.1 follow-up fixes)                                                                      | The server cancels with `Jobs.cancel` the job `Jobs.spawn` stored before the summary read failed, and still answers `-32603` with no task; a failing `Jobs.cancel` is logged with the server name, the job ID and the exception type, never a task ID or the exception's message. Until now that job ran its tool with no task ID delivered (`src/draive/mcp/tasks/server.py:285-321` and `tests/test_mcp_tasks_server.py:1205-1249` at 17f2f2f). Amends FR-55 and [Failure modes](#failure-modes).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | main agent (0.127.1 follow-up fixes)                                         | 2026-12-18 |
| D-91 | task jobs of the Claude Code bridge at the run's exit (0.127.1 follow-up fixes)                                                              | Alongside uvicorn's shutdown and bounded by the same grace, the `grace` of the bridge (the agent's `stop_grace`) that uvicorn takes as `timeout_graceful_shutdown`, the bridge cancels the task jobs pending when it lists them, so those do not start (a task the listing misses can, until the exit of the jobs runtime cancels it, as FR-77 states), and waits for its claimed ones to settle; exiting its jobs runtime then cancels the task runs still running. Until now uvicorn's shutdown gave the grace to the calls in flight only, and the exit of the jobs runtime cancelled every task run at once, while a pending one could start in a place a run freed meanwhile (`src/draive/claude/_bridge.py:111-116`, `197`, `300-358` and `tests/test_claude_tools.py:1001-1045` at 17f2f2f). Adds FR-77; the `_bridge.py` citations of FR-46 and [Unverified](#unverified) are re-pinned at 17f2f2f. Applied in TDS-001 as its D-136.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (0.127.1 follow-up fixes)                                         | 2026-12-18 |
| D-92 | [OQ-22](#oq-22--concurrency-held-by-cancelled-task-runs)                                                                                     | "Keep cooperative, document": FR-28 and D-17 stand; FR-51's guide gains the point that a cancelled task holds its place until its tool ends, up to 3600 s, so task tools are told to check `MCPServerTasks.cancel_requested()`. Documentation only and easy to revisit; a tool that never checks still blocks other tasks. No code changes. Amends FR-51; the tasks guide states it in `docs/guides/MCPTasks.md`, Cancellation and interruption (uncommitted at round 17, so cited by its heading).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user                                                                         | 2026-12-18 |
| D-93 | MCP refactoring round (brief of 2026-12-18: "MCP refactoring round, behavior-preserving", commits 7ba18d54 to f9882999)                      | No requirement changes. `MCPTasksClient.wait` is bounded by the seam's `overall_deadline`, the helper TDS-001 D-126 named `listing_deadline`, renamed as it bounds every read and sleep of a wait as well as the pages of a listing (fc452302; `src/draive/mcp/extensions.py:384-406`, `src/draive/mcp/tasks/client.py:285-286` at f9882999; FR-37). The status and cancel tools route a server name through the seam's `routed`, which replaces the module's `_routed` with the same text and now serves the skills tools too (1dcae1e3; `extensions.py:419-430`, `src/draive/mcp/tasks/client.py:478`, `540` at f9882999; FR-47, TDS-002 D-80). The fields every task answer shares, `taskId`, `createdAt`, `lastUpdatedAt`, `ttlMs` `null` and `pollIntervalMs`, are built by one private function, `_task_fields`, which replaces `_poll_interval_ms` (eb76d996; `src/draive/mcp/tasks/server.py:75-80`, `284-289`, `346`, `432-447` at f9882999; FR-3, FR-19, FR-20, FR-63). TDS-001 D-137 records the seam. Citations added in round 18 name f9882999 and are read there; earlier citations keep their commits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (MCP refactoring round)                                           | 2026-12-18 |
| D-94 | how clients wait for a task (asked 2026-12-18 by the main agent after the MCP refactoring round)                                             | "Keep polling (Recommended)": a client learns that a task ended by polling `tasks/get` at the task's `pollIntervalMs`, `MCPServerTasks.poll_interval` of 1.0 s by default (D-31, FR-20), and `MCPTasksClient.wait` keeps polling as D-32 and FR-39 state. No code changes; D-27, D-31 and D-32 stand. Rejected: a `tasks/get` the server holds open until the task changes (long poll), and task changes pushed through `subscriptions/listen` (D-48 keeps acknowledging and closing such subscriptions). The question rested on haiway 0.74.0's `Job.wait`, which returns once the store sees a job settled ([haiway jobs as found](#haiway-jobs-as-found), Waiting), and on the note of 2026-12-18 on D-27: draive's server runs no polling loop of its own and reads the store once per `tasks/get`, the only poller over the network is `MCPTasksClient.wait`, and Claude Code requests no tasks today, so task tools on its bridge run synchronously (D-77).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                                                         | 2026-12-18 |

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
- Version. The latest tag is `v0.2.3` (`cc9aaac`); `main` is one commit ahead, `09781e8`
    (2026-12-07), which changes one line in `specification/2026-07-28/tasks.md`, the draft and the
    SEP: "The initial `status` may have any valid Task Status value". The schema did not change
    after `cc9aaac` ([R-3](#references), [R-4](#references), fetched 2026-12-11).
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
- Task fields ([R-6](#references)): `Task` holds `taskId` (string), `status: TaskStatus`,
    `statusMessage?` (string), `createdAt` and `lastUpdatedAt` (ISO 8601 strings, both required),
    `ttlMs` (number or `null`, required), `pollIntervalMs?` (number). `TaskStatus` is `"working"`,
    `"input_required"`, `"completed"`, `"failed"` or `"cancelled"`. Detailed variants by status:
    `InputRequiredTask` adds `inputRequests`, `CompletedTask` adds
    `result: { [key: string]:   unknown }`, `FailedTask` adds `error: JSONRPCErrorObject` (`code`,
    `message`, `data?`); `working` and `cancelled` add nothing. `CreateTaskResult` is
    `Result & Task` with `resultType` `"task"`, so it carries no `result` or `error`.
- Methods ([R-4](#references), [R-6](#references)): `tasks/get` (`taskId`) returns the detailed task
    with `resultType: "complete"`; `tasks/update` (`taskId`, `inputResponses`) answers outstanding
    input requests and returns an empty acknowledgement; `tasks/cancel` (`taskId`) returns an empty
    acknowledgement. There is no `tasks/list` and no `tasks/result`.
- Status rules. "`completed`, `failed`, and `cancelled` are terminal — once reached, the task's
    state does not change" ([R-1](#references)). "If the request completed with a result (even if
    `isError: true` for tool results), the task uses `completed` status"; `failed` "MUST NOT be used
    to represent non-JSON-RPC errors" ([R-4](#references)).
- Errors. "Invalid or nonexistent taskId: -32602 (Invalid params)", which servers MUST return for
    `tasks/get` and SHOULD for `tasks/update` and `tasks/cancel`, with the example message "Failed
    to retrieve task: Task has expired"; "Missing required client capabilities: -32021", which
    servers MUST return to a non-declaring client sending `tasks/get`, `tasks/update` or
    `tasks/cancel`, or asking for task notifications on `subscriptions/listen`; `-32603` for
    internal errors ([R-4](#references); [R-7](#references)).
- Non-declaring clients. "A server MUST NOT return CreateTaskResult to a client that did not include
    the extension capability on its request", "regardless of prior declarations"; a server unable to
    serve such a client without a task returns `-32021` ([R-4](#references), Capability
    Negotiation).
- TTL. "Time-to-live duration from creation in integer milliseconds, null for unlimited. The server
    may discard the task after the TTL elapses. This value MAY change over the lifetime of a task.";
    servers "MAY mark a task as `failed` at any point after the TTL elapses, and subsequently delete
    it at any time"; "Servers are not required to retain tasks indefinitely" ([R-4](#references),
    [R-6](#references), [R-7](#references)).
- Polling. `pollIntervalMs`: "Clients SHOULD honor this value to avoid overwhelming the server";
    "Servers MAY rate-limit clients polling more frequently than the recorded `pollIntervalMs`"
    ([R-4](#references), [R-6](#references)).
- Push. "Servers MAY push status updates via `notifications/tasks` notifications in addition to
    servicing client polls"; a `subscriptions/listen` filter gains `taskIds`, whose acknowledgement
    lists "the task IDs it has agreed to send task status notifications for, if any"
    ([R-4](#references)). The base subscriptions page has no `taskIds` ([R-8](#references)).
- Input. A task in `input_required` lists its `inputRequests` in `tasks/get`, answered through
    `tasks/update` ([R-4](#references), [R-7](#references)).
- Cancellation. "On success, the server MUST acknowledge the request with an empty result";
    cancellation is cooperative and "Eventual transition to `cancelled` is not guaranteed"; "The
    `notifications/cancelled` notification MUST NOT be used for task cancellation"; "Servers SHOULD
    return a JSON-RPC error if the `taskId` does not correspond to a known task". What
    `tasks/cancel` does for a task already terminal is not specified ([R-4](#references), fetched at
    `09781e8`).
- Security. "A server MAY use task IDs as bearer tokens for a server's stored state"; "Servers MUST
    generate them with sufficient entropy that a third party cannot enumerate or guess them"; "Auth
    binding. Servers MUST perform authentication and authorization checks on each task-related
    request to ensure that the client has permission to access a task"; "A task is not a
    higher-trust channel." ([R-4](#references)).
- Clients. Clients "SHOULD persist task IDs to durable storage so that polling can resume after a
    crash or restart"; `statusMessage` "MAY be exposed to the end-user or model"
    ([R-4](#references)).
- Implementations. Claude Code's MCP documentation says that on a `2026-07-28` connection each
    request carries `"io.modelcontextprotocol/tasks": {}` under `extensions`, that "Right after the
    task answer, Claude Code sends `tasks/get` ... then repeats it once per poll interval", and that
    `tasks/cancel` is "Not sent on exit" ([R-17](#references), undated); a third-party article says
    "one-shot `claude -p` runs ... don't get MCP tasks" ([R-18](#references), updated 2026-11-04).
    Codex: no statement found ([R-16](#references)).

### The current system

- Tools. `Toolbox.handle` runs the requests of one model turn concurrently and yields a response for
    every request, in request order (`src/draive/tools/toolbox.py:288-322`). The `Tool` protocol has
    `name`, `description`, `parameters`, `specification`, `handling` and `call`
    (`src/draive/tools/types.py:86-135`); its only implementations are the `_ToolFunction`
    subclasses `CoroutineTool` and `GeneratorTool`, which `tool(...)` builds
    (`src/draive/tools/function.py:23-84`, `173-242`, `307-400`); `updating(...)` replaces `name`,
    `description`, `parameters`, `handling` and `meta` (`function.py:129-170`). No tool carries an
    execution mode.
- Tool failures. `ToolError` and `ToolArgumentsException` reach the model with their text, any other
    exception by its type name (`src/draive/tools/toolbox.py:704-714`); the toolbox logs a
    `ToolError` text (`toolbox.py:717-734`).
- Serialization. haiway `State` classes have a JSON specification unless one of their attributes
    cannot be described; `serializable=True` makes that a class-creation error
    (`.venv/lib/python3.15/site-packages/haiway/attributes/state.py:387-388`). `Sensitive` redacts
    `str` and `repr` only: "`to_mapping`, `to_json` and direct attribute access intentionally return
    the actual value" (`haiway/types/sensitive.py:17-22`, `53-56`; D-57). A `State` attribute typed
    `type[State]` is accepted (probed here with haiway 0.73.0; it is not checked at runtime: `int`
    was accepted).
- Context. `ctx.contains_state(T)` tells whether a state of type `T` is bound
    (`haiway/context/access.py:497-517`); `ctx.state(T)` creates a default instance when none is
    bound and `T` allows it (`access.py:519-545`). A root `ctx.scope` without `observability` uses
    "a logger with the scope name" (`access.py:204-205`).
- Integrations. The Claude Code tools bridge serves draive tools from an `MCPServer`, as its own
    host (TDS-001 FR-82, FR-161). Codex receives draive tools through its dynamic-tool API, not
    through `draive.mcp` (`src/draive/codex/runtime.py:277-278`).
- Jobs in draive. draive re-exports haiway's jobs types (`src/draive/__init__.py:52`, `66-68`),
    `PostgresJobStore` and `migrate_postgres_jobs` (`src/draive/postgres/__init__.py:8`, `12`) and
    uses none of them (`rg -n "Jobs\.(scope|spawn|register)" src/draive` finds nothing).
    `pyproject.toml:27` requires `haiway~=0.74.0` at 6d88d83 (`haiway~=0.73.1` at 533d7e1, D-73).
    `draive.mcp` imports only with the `mcp` extra (`src/draive/mcp/__init__.py:1-6`; TDS-001
    FR-81).
- The MCP code at 4fa0d24 is still the SDK-based `src/draive/mcp/client.py` and `server.py`; TDS-001
    is specified, not implemented, so every core interface this document uses is TDS-001's.
- TDS-001 version 0.12. The extension seam is private to `draive.mcp` (TDS-001 D-72):
    `MCPServerExtension` (identifier, settings, `unsupported`, `methods`, `wrapping`,
    `subscription_members`) and `MCPClientExtension` (identifier, settings, `unsupported`,
    `result_types`) ([TDS-001 Extensions](TDS-001-mcp-core.md#extensions)). A wrapper runs only for
    a declaring client; for a client not declaring an extension with `unsupported="reject"`, its
    methods get `-32021` and the core methods it wraps run without the wrapper (TDS-001 FR-70,
    FR-87). The server is a haiway `Disposable` whose entering returns its serving state; its
    endpoint runs in the host context, and the request scope nested in it holds the host's states,
    the principal, the `MCPRequest` and the host's jobs runtime (TDS-001 FR-131, FR-137). One
    `MCPServer` serves per host context (TDS-001 D-76). A completion of a client extension receives
    the session (`identifier`, `request` and the raw-result request of TDS-001 FR-171), the sent
    request and the result (TDS-001 [Extensions](TDS-001-mcp-core.md#extensions)).

### haiway jobs as found

Paths are relative to the `haiway/` package. Unless a citation names 0.74.0, they are of haiway
0.73.1 (`haiway-0.73.1.dist-info/METADATA:3`, whose Python sources are those of 0.73.0, D-73) and
were opened here at 0.73.0; the behavior marked "probed" was run here against 0.73.0. Since 6d88d83
draive requires haiway 0.74.0 (`pyproject.toml:27`), installed in
`.venv/lib/python3.15/site-packages/haiway/` (`haiway-0.74.0.dist-info/METADATA:3`). Against 0.73.1,
0.74.0 changes `context/jobs/` (`__init__.py`, `access.py`, `checks.py`, `executor.py`, `memory.py`,
`runtime.py`, `store.py`, `types.py`), `postgres/jobs.py`, `postgres/client.py`,
`context/__init__.py`, `__init__.py` and the native extension `_native/_nstruct` (`diff -rq` of the
two installs), so the lines cited in those files at 0.73.1 can differ at 0.74.0. The bullets marked
0.74.0 below record what 0.74.0 changes of the behavior this document cites; the other bullets were
not re-read at 0.74.0.

- Runtime. `Jobs.scope(*, store, concurrency_limit=2, observability=None)` opens the store, binds
    the runtime for its duration and claims jobs; `0` makes it spawn only; a negative or `bool`
    limit raises `ValueError` before the store opens (`context/jobs/access.py:28-125`).
    `observability` is a `JobObservabilityPreparing`, a callable taking no argument and returning an
    `Observability` (`context/jobs/types.py:47-57`), called "once for each try, retries included,
    right before its `ctx.scope` is entered"; an exception it raises "is logged with its type and
    fails the try like one the job raises, retried by the same policy", and without it a try
    "records through the backend of the context the scope was entered in, or through logging named
    after the job when there is none" (`access.py:101-108`).
- Hosting. `haiway.starlette.ServerContext(..., jobs_store=None, jobs_concurrency_limit=2)` uses an
    `InMemoryJobsStore` when `jobs_store` is `None`; `jobs_concurrency_limit` `0` makes its runtime
    spawn only, for worker processes sharing a persistent store (`starlette/context.py:95-111`,
    `141-157`). Its lifespan enters the disposables, binds their states with `ctx.updating`, then
    enters `Jobs.scope` and keeps `Jobs.binding()`, so jobs run in a context holding the
    disposables' states (`context.py:194-231`); its middleware enters that binding around every
    request scope (`context.py:268-281`; `starlette/middleware.py:184-192`). The lifespan opens no
    `ctx.scope`; it enters `Jobs.scope` with `observability=self._job_observability`, which resolves
    the context's `observability` for each try as `request_observability` does for each request,
    with `traceparent=None` and `tracestate=None` in place of the request's trace context: an
    `Observability` as it is, a `Logger` as a new `LoggerObservability`, an `ObservabilityPreparing`
    by calling it (`context.py:214-218`, `283-337`). A `JobsBinding` is entered around code outside
    the runtime's context, by many tasks at once; entering it once the scope began to exit raises
    `JobsMissing` (`context/jobs/access.py:454-481`; exported by `context/jobs/__init__.py:5`).
- Registration.
    `Jobs.register(..., name, time_limit=3600.0, retry_limit=0, retry_delay=None,   retry_catching=Exception)`;
    one positional `State` argument and a `State` result, stored as JSON (`access.py:185-292`).
    The registry is global to the process: "Registering a name which is taken raises `ValueError`,
    the registry never replaces a job" (`access.py:219-220`;
    `context/jobs/registration.py:168-178`); probed. No public operation looks a registered job up
    by name: `JobsRegistry.job` is internal and `JobsRegistry` is not exported
    (`registration.py:157-166`; `context/jobs/__init__.py:1-52`). `Jobs.spawn` refuses a
    `JobFunction` that is not the one registered under its name (`runtime.py:153-155`).
- Claims. A runtime claims pending jobs of every name registered in the process, whatever scope
    registered them (`context/jobs/executor.py:280`), so two runtimes of one process sharing a store
    run each other's jobs; with Postgres, "any open runtime claims any pending job of a name it
    runs, so registered names have to be unique per database" (`postgres/jobs.py:653-656`). A name
    registered at import is therefore claimed by every runtime of every process that imports it and
    shares the store.
- Context of a job. A job "runs in a context copied when the runtime was entered, so nothing of the
    spawning scope reaches the job but its argument and ... its position" (`access.py:303-308`;
    `executor.py:116`, `540-552`). Each try runs in `ctx.scope(<job name>, kind="consumer")`, linked
    to the spawning scope, with the observability the runtime's preparer returns, or none of its own
    without a preparer (`executor.py:683-703`); a scope given no observability reuses the current
    backend if one exists, otherwise a logger named after the scope
    (`context/observability.py:965-991`). haiway's logger observability logs a scope's exception
    with its message at error level (`context/observability.py:896-907`).
- Identifiers. Both stores make the job ID with `uuid7()` (`context/jobs/memory.py:161`;
    `postgres/jobs.py:460`): a millisecond timestamp, a counter and 32 random bits (the interpreter
    of `.venv`, Python 3.15.1, `cpython-3.15-macos-aarch64-none/lib/python3.15/uuid.py:845-906`), so
    a job ID is guessable from a neighbour. haiway writes job IDs to error and warning logs (for
    example `executor.py:532-536`) and lists them in `Jobs.query` (D-19).
- Status and times. `JobStatus` is `pending`, `claimed`, `failed`, `finished` or `cancelled`
    (`context/jobs/types.py:44`). `JobSummary` has `name`, `identifier`, `attempts`, `created`,
    `claimable` and `cancelled`, and derives `status` and `updated` ("When the job last changed
    state, by the clock of the store") (`types.py:568-661`). 0.74.0 adds `schedule`, the key of the
    schedule which created the job and `Missing` for a job spawned directly
    (`context/jobs/types.py:696-742` at 0.74.0); draive spawns every task job directly
    (`src/draive/mcp/tasks/server.py:242` at 6d88d83).
    `Jobs.query(identifiers=..., names=...,   statuses=..., pagination=...)` filters by identifier
    (`access.py:483-546`). The `statuses` filter and the summary's `status` may read different
    clocks (`access.py:498-501`). Probed: right after `Jobs.spawn`, the summary is `pending` with
    `updated == created`.
- Outcomes. `Jobs.handle(identifier) -> Job[State] | Missing` (`access.py:346-374`). `Job.result()`
    returns the decoded result, `Missing` while pending, or raises `JobException` (detail: the
    exception's qualified type name, never its message), `JobCancelledException`,
    `JobMissingException` when the store dropped the job, or `JobDecodeFailure`
    (`runtime.py:341-396`; `types.py:60-119`, `134-163`). A settled job never changes outcome: a
    cancel leaves a settled job unchanged (`access.py:390-392`).
- Waiting (0.74.0). In 0.73.1 `Job.wait(*, interval=1.0)` read the job "every `interval` seconds
    until it has an outcome" (`runtime.py:398-415`). In 0.74.0 `Job.wait()` takes no `interval`: it
    returns "once the store sees it settled", and "the runtime reads the job again at least every 60
    seconds" (`context/jobs/runtime.py:456-484`, `executor.py:52` at 0.74.0). A runtime's claimer
    likewise waits until the store tells it a job may be claimable, for 60 seconds at most, and
    after a claim that finds nothing or fails claims again no sooner than 0.05 s later, the delay
    doubling up to 2 s (`context/jobs/access.py:52-60` at 0.74.0). Cancelling the wait still "never
    affects the job" (`runtime.py:464` at 0.74.0). Until 17f2f2f draive's source called no
    `Job.wait`; since 17f2f2f, squashed into 7ba18d54 on `main`, the Claude Code bridge waits for
    its claimed task jobs with it while it shuts down, within its grace (FR-77;
    `src/draive/claude/_bridge.py:350` at f9882999). `MCPTasksClient.wait` sends `tasks/get`
    (FR-39); the test of a task run calls `Job.wait()` (`tests/test_mcp_tasks_job.py:382` at
    6d88d83).
- Cancellation. `Jobs.cancel(identifier) -> JobSummary | Missing` is recorded in and fenced by the
    store: the job is settled as cancelled and never claimed again; "The running attempt is not
    stopped - it runs to its end or its time limit, and a job may call `Jobs.cancel_requested` to
    stop early"; a late result is recorded on the attempt only; idempotent (`access.py:376-415`).
    `Jobs.cancel_requested()` is true when the job being run was cancelled or the store no longer
    holds it; outside a running job it raises `RuntimeError` inside a scope or binding and
    `JobsMissing` outside any (`access.py:417-452`). Probed: a running job saw `True` after
    `Jobs.cancel`, its result was not its outcome, the summary stayed `cancelled`, and a call inside
    a binding outside a job raised `RuntimeError`.
- Execution. A try past `time_limit` fails with `TimeoutError`; a failure is retried while tries are
    left and `retry_catching` accepts it; an argument that fails to decode fails the job at once
    (`access.py:228-255`; `executor.py:507-536`, `630-653`). Claims that pass their deadline without
    a release count as tries (`access.py:238-244`).
- Shutdown. On exit the runtime stops claiming and cancels running tries; a try ending without a
    result before its claim's deadline is given back with `JobReturn`, "not counted as a try and
    claimable at once by another runtime"; "The shutdown waits for the running tries without a
    bound, so a job which ignores its cancellation holds up the exit until it ends"
    (`access.py:51-63`).
- Handles after the scope. A runtime whose scope closed raises `JobsMissing` for every operation
    (`runtime.py:142-144`, `259-263`; D-19).
- Retention. `InMemoryJobsStore` keeps pending jobs and only "the 256 which settled last", and its
    jobs live as long as the store object (`memory.py:43`, `403-409`). `PostgresJobStore` never
    deletes rows: "how long settled jobs are kept is up to the deployment"; it owns its pool, "Use
    one store for each runtime", and its schema is installed with `migrate_postgres_jobs`
    (`postgres/jobs.py:295`, `647-690`). Neither store offers expiry or deletion.
- Postgres store (0.74.0). The schema has no versions: `migrate_postgres_jobs` creates the tables
    when none of them exists, changes nothing when all exist, and raises `PostgresException` naming
    the missing ones when only some exist (`postgres/jobs.py:1126-1146` at 0.74.0), so job tables
    created by haiway before 0.74 are dropped and created again (`docs/guides/Postgres.md:343-346`
    at 6d88d83). `PostgresJobStore(pool, /, *, waking="notifications")` wakes waits through
    `LISTEN`/`NOTIFY` on a connection of its pool it holds from its first wait, so that pool "needs
    a `connection_limit` of at least 2", and a smaller one raises `ValueError`; with
    `waking="polling"`, or while the listening connection is down, a wait reads again after 0.05 s,
    doubling up to 2 s (`postgres/jobs.py:1811-1876`, `1918-1919` at 0.74.0;
    `docs/guides/Postgres.md:349-353` at 6d88d83). The rest of its contract cited above (one shared
    work queue per database, rows never deleted, one store per runtime) is unchanged
    (`postgres/jobs.py:1820-1834` at 0.74.0).

### Gaps between the extension and haiway jobs

Round 1 listed G-1 to G-8 against haiway 0.68.1; their state on 0.73.0, with G-9 to G-11 found
later:

| ID   | The extension needs                                                                          | haiway 0.73.0 offers                                                                                                                                              | State                                                                                                              |
| ---- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| G-1  | `createdAt` and `lastUpdatedAt` of one task on every `tasks/get`                             | `Jobs.query(identifiers=...)` and `JobSummary.created`, `updated` (`access.py:483-546`; `types.py:598-639`)                                                       | Closed: FR-13.                                                                                                     |
| G-2  | Access checks per task request                                                               | No owner field, none needed: D-10 binds no owner                                                                                                                  | Closed by D-10: FR-15.                                                                                             |
| G-3  | Unguessable task IDs                                                                         | `uuid7` job IDs in both stores, logged and listed (`memory.py:161`; `postgres/jobs.py:460`; D-19)                                                                 | Closed in draive by D-10: the task tag (FR-14, FR-16).                                                             |
| G-4  | `tasks/cancel` and the `cancelled` status                                                    | `Jobs.cancel`, `JobStatus` `"cancelled"`, `Jobs.cancel_requested` (`access.py:376-452`; `types.py:44`)                                                            | Closed: FR-18, FR-28.                                                                                              |
| G-5  | `ttlMs` and expiry                                                                           | No retention setting; Postgres keeps rows, memory keeps 256 settled jobs (`memory.py:43`; `postgres/jobs.py:659-661`)                                             | Closed by D-22: `ttlMs` `null` (FR-19).                                                                            |
| G-6  | Spawning and reading from request handlers                                                   | The host binds its runtime around every request scope (`starlette/middleware.py:184-192`; TDS-001 FR-137, FR-161)                                                 | Closed by D-46: FR-3.                                                                                              |
| G-7  | One job per server name, also for two servers of one name in one process                     | Process-global registry, `ValueError` on a taken name, no public lookup (`registration.py:157-178`)                                                               | Closed by D-47: one job registered at import (FR-7, FR-53).                                                        |
| G-8  | The request context of the tool call (`MCPRequest`, principal; TDS-001 FR-67, FR-111)        | Only the argument reaches the job (`access.py:303-308`)                                                                                                           | Closed in draive by D-15: FR-8, FR-11, FR-29.                                                                      |
| G-9  | A server's runtime runs only that server's task jobs                                         | Every runtime claims every name registered in the process (`executor.py:280`)                                                                                     | Closed by D-47 and D-53: a run for another server fails (FR-71); one jobs store per MCP server (FR-51).            |
| G-10 | A lifespan exit bounded by `close_timeout` (TDS-001 D-60)                                    | The shutdown waits for running tries without a bound (`access.py:57-59`)                                                                                          | Closed by D-54: the server claims no bound on the host's exit.                                                     |
| G-11 | Task runs of a `ServerContext` host recording through the application's observability (D-66) | The lifespan enters `Jobs.scope` with a preparer of the context's `observability` for each try (`starlette/context.py:214-218`, `313-318`; `executor.py:683-703`) | Closed by D-69: haiway 0.73.0 provides [RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability) (FR-56). |

### In scope

- Serving flagged draive tools as tasks from an `MCPServer`: declaration, task creation on
    `tools/call`, `tasks/get`, `tasks/update`, `tasks/cancel`, the jobs behind them, task IDs and
    access, failures, restarts and several server instances.
- The tool flag in `src/draive/tools/`.
- On the client: the extension declaration, handing a remote task to the model as handle text, the
    status tool, and the task handle API.
- Tasks on the Claude Code tools bridge (FR-46, FR-61).
- Tests, documentation and public exports of the above.

### Non-goals

- Tasks for requests other than `tools/call`: the extension defines none ([R-4](#references)).
- Input requests inside a task (`input_required`, `tasks/update` with responses): draive declares no
    input kinds (TDS-001 D-7) and its tools raise none.
- Progress notifications (TDS-001 D-19).
- A `tasks/list` method: the extension has none ([R-4](#references)).
- Binding a task to the principal that created it (D-10).
- Interrupting a running task tool on `tasks/cancel` (D-17).
- Persisting task IDs on the client: the caller's (D-12).
- A draive task store beside the job store (D-9).
- Codex: draive tools reach Codex through its dynamic-tool API, not through `draive.mcp`.
- Deleting settled jobs from a Postgres job store: retention of rows stays the deployment's
    (`postgres/jobs.py:659-661`); draive reports tasks as unlimited (D-22).
- Editing TDS-001, TDS-002 or haiway: TDS-001 version 0.12 applies the changes this document needed
    ([Required from TDS-001](#required-from-tds-001)); the one change it required of haiway is
    provided by haiway 0.73.0 ([Required from haiway](#required-from-haiway), D-66, D-69).
- Several `MCPServer`s in one host context, or two MCP servers sharing one jobs store: one server
    per host context and one jobs store per MCP server (D-47, D-53; FR-71).
- Changing how draive launches Claude Code so that it backgrounds MCP calls as tasks
    (`CLAUDE_AUTO_BACKGROUND_TASKS`, input kept open until tasks settle): D-28 decides the bridge's
    server side only; the launch as found sets neither (`src/draive/claude/launch.py:531-535`,
    `src/draive/claude/process.py:855-857`), so task tools on the bridge run synchronously unless
    the live check of FR-61 shows otherwise (A-4, C-4).

### Required from TDS-001

The changes to TDS-001 this design needed, as version 0.4 listed them; TDS-001 version 0.12 applies
or replaces each as the Applied as column names, and the table is kept as the record of what was
required. Bare requirement IDs in it are TDS-001's; this document's are written `TDS-003 FR-n`, and
every decision ID names its document. Nothing is required from TDS-002.

| ID    | TDS-001 text                                                                           | Change                                                                                                                                                                                                                                                         | Applied as                                                                                                                                                              |
| ----- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RQ-1  | FR-87                                                                                  | With `unsupported="reject"`, a core method the extension wraps runs without the wrapper for a non-declaring client, and only the extension's own methods get `-32021` (TDS-003 FR-4, TDS-003 D-35).                                                            | FR-87 (TDS-001 D-65)                                                                                                                                                    |
| RQ-2  | [`MCPServer`](TDS-001-mcp-core.md#mcpserver), [Settings](TDS-001-mcp-core.md#settings) | `MCPServer(tasks: MCPServerTasks \| None = None)` with the key and interval checks (TDS-003 FR-27, FR-63) and the derived tasks extension: settings `{}`, methods `tasks/get`, `tasks/update`, `tasks/cancel`, a `tools/call` wrapper, `unsupported="reject"`. | FR-155, FR-156 (TDS-001 D-65); the concurrency setting and the explicit-extension check dropped by TDS-001 D-69 and TDS-001 D-72                                        |
| RQ-3  | FR-131, FR-132                                                                         | The task job registered and the jobs runtime entered in the server lifespan.                                                                                                                                                                                   | Replaced by TDS-001 D-69 and TDS-001 D-70: the host enters the runtime after binding the serving state (FR-131, FR-161), the job is registered at import (TDS-003 FR-7) |
| RQ-4  | FR-67, FR-137                                                                          | `MCPRequest` and the types it holds round-trip through `to_json` and `from_json`; a task-run tool finds the rebuilt request (TDS-003 FR-11).                                                                                                                   | FR-159, FR-67 (TDS-001 D-65)                                                                                                                                            |
| RQ-5  | FR-82, FR-136                                                                          | Tasks on the Claude Code bridge after the live check of TDS-003 FR-61, in the context captured when the bridge was entered (TDS-003 FR-46).                                                                                                                    | FR-82, FR-160, FR-161 (TDS-001 D-65, TDS-001 D-69, TDS-001 D-85)                                                                                                        |
| RQ-6  | FR-111, FR-137                                                                         | A private accessor for the principal bound for the request, whatever its type.                                                                                                                                                                                 | FR-162 (TDS-001 D-65)                                                                                                                                                   |
| RQ-7  | FR-48 to FR-50, FR-70, FR-147                                                          | Private accessors for a tool of the server by name and for the core `tools/call` handler run for a given `MCPRequest`, letting `asyncio.CancelledError` propagate (TDS-003 FR-69).                                                                             | FR-163, FR-164 (TDS-001 D-65, TDS-001 D-66)                                                                                                                             |
| RQ-8  | [Extensions](TDS-001-mcp-core.md#extensions)                                           | `MCPClientSession.identifier`, so a completion names its client (TDS-003 FR-31).                                                                                                                                                                               | FR-165 (TDS-001 D-65)                                                                                                                                                   |
| RQ-9  | FR-59 to FR-61, FR-145, TDS-001 D-32                                                   | A private conversion of a `tools/call` result object for a named tool of an entered client, as a remote tool call converts it (TDS-003 FR-32).                                                                                                                 | FR-166 (TDS-001 D-65, TDS-001 D-67)                                                                                                                                     |
| RQ-10 | FR-25, FR-26                                                                           | An extension sees the `taskIds` member of a subscription filter, for `-32021` (TDS-003 FR-25) and an acknowledgement agreeing to no task ID (TDS-003 FR-59).                                                                                                   | FR-167 (TDS-001 D-65, TDS-001 D-71); the agreement part withdrawn with FR-168                                                                                           |
| RQ-11 | FR-131, FR-132                                                                         | The private `_MCPTasksServing` bound in the lifespan context.                                                                                                                                                                                                  | Replaced by TDS-001 D-69: the serving state of FR-131 (FR-169 withdrawn)                                                                                                |
| RQ-12 | FR-86                                                                                  | A client result completion runs in the context of the caller of `request` (TDS-003 FR-67).                                                                                                                                                                     | Replaced by TDS-001 D-75: the raw-result request of FR-171 (FR-170 withdrawn)                                                                                           |

TDS-001 FR-70 needed no change: the wrapper runs before the core handler and can return the task
result without running the tool.

### Required from haiway

What this design required of haiway, requested from its maintainers; this document does not edit
haiway (D-1). RQ-H-1 to RQ-H-3 of earlier versions were dropped by D-46 and D-47 and their IDs are
not reused. RQ-H-4 is provided by haiway 0.73.0 (D-69); the item stays as the record of what was
asked. [TDS-001](TDS-001-mcp-core.md#required-from-haiway) holds RQ-H-5, so this document's next
item is RQ-H-6, required by D-74 and provided by none of haiway 0.73.1, 0.74.0 and 0.74.2. Paths are
relative to the `haiway/` package (haiway 0.73.0 for RQ-H-4, 0.73.1 for RQ-H-6 unless a citation
names 0.74.0 or 0.74.2).

#### RQ-H-4 — Job tries within the application's observability

**Status:** provided by haiway 0.73.0 (D-69); required by D-66. FR-51 and FR-56 state the behavior
it gives as normative.

**Behavior before haiway 0.73.0:** `ServerContext(..., observability=...)` used its observability
for request scopes only, and its lifespan entered `Jobs.scope(store=..., concurrency_limit=...)`
without opening a `ctx.scope`, so each try's scope opened without an observability recorded through
the context the runtime was entered in: a Python logger named after the job when the ASGI server ran
the application outside any `ctx.scope`, the observability of that scope otherwise (this document's
version 0.5, grounded at haiway 0.72.0).

**Provided by haiway 0.73.0:** `Jobs.scope` takes
`observability: JobObservabilityPreparing | None = None`, called once for each try, retries
included, right before the try's `ctx.scope` is entered, which then "records through the backend it
returns, still linked to the scope which spawned the job" (`context/jobs/access.py:35`, `101-108`;
`context/jobs/types.py:47-57`); the try's scope keeps the job's name, the kind `consumer` and the
link to the spawning scope (`context/jobs/executor.py:683-703`). `ServerContext`'s lifespan passes
`observability=self._job_observability` (`starlette/context.py:214-218`), which resolves the
context's `observability` with `traceparent=None` and `tracestate=None` through the same code as
`request_observability`: an `Observability` as it is, a `Logger` as a new `LoggerObservability`, an
`ObservabilityPreparing` by calling it (`starlette/context.py:283-337`). The observability given to
the try's scope wins over the one of the context it runs in (`context/observability.py:965-1008`),
so it applies also when the ASGI server runs inside a `ctx.scope`. A preparer that raises fails the
try like an exception of the job, logged with its type (`context/jobs/access.py:105-106`;
`context/jobs/executor.py:684-693`). Each acceptance criterion below follows from these lines;
acceptance 1, 2 and 4 were probed here on 0.73.0 with `Logger` observabilities in place of the test
observabilities, a `ServerContext` lifespan entered directly and the job spawned inside its
`request_jobs_runtime`.

**Required behavior:** The jobs runtime of a `ServerContext` runs each try of every job within the
observability the `ServerContext` was given, so that the try's scope and every log, metric and event
recorded inside it reach that observability: an `Observability` as it is, a `Logger` as the
`LoggerObservability` that `request_observability` builds from it, and for an
`ObservabilityPreparing` a backend it returns when called with `traceparent=None` and
`tracestate=None` (how often it is called is haiway's choice). That observability is used also when
the ASGI server runs inside a `ctx.scope` of its own. The try's scope name (the job's name), its
kind and its link to the scope that spawned the job (`context/jobs/executor.py:697-702`) are
unchanged. The change reaches every `ServerContext` user: the default `observability` is the root
logger (`starlette/context.py:39`, `146`), so the job records of a `ServerContext` given no
`observability` move from the per-job loggers to the root logger, and logging configuration of a
per-job logger stops applying to them.

**Acceptance:**

1. Given
    `haiway.starlette.application(ServerContext(observability=<test Observability T>), routes=...)`
    run by an ASGI server outside any `ctx.scope`, and a registered job that logs through
    `ctx.log_info`, when a request spawns the job, then T receives the job's record and the
    entering and exiting of its try's scope, and no handler of the logger named after the job
    receives the record.
1. Given the same with `ServerContext(observability=getLogger("app"))` and a handler on the logger
    `app`, then that handler receives the job's record.
1. Given the same with
    `ServerContext(observability=<an ObservabilityPreparing returning a test Observability T>)`,
    then T receives the job's record.
1. Given the application of acceptance 1 run by an ASGI server started inside
    `ctx.scope("outer", observability=<test Observability O>)`, then T receives the job's record
    and O does not.

**Why draive needs it:** draive's `MCPServer` runs flagged tools as MCP tasks on haiway jobs of its
host's jobs runtime (FR-3, FR-10; D-46), and the tools record through `ctx` observability
(`AGENTS.md`, Logging & Observability). Before haiway 0.73.0, in a `ServerContext` host each request
recorded through the application's observability while each task run recorded through the Python
logger `draive.mcp.tasks`, so a deployment observing through OpenTelemetry or another backend lost
the logs, metrics and traces of every task run unless it started its ASGI server inside a
`ctx.scope`. draive could not change this on its side: a job runs in the context copied when its
runtime was entered, which the `ServerContext` lifespan enters (`starlette/context.py:194-231`), and
D-46 keeps the observability of task runs the host's. draive pinned haiway 0.73.0 (D-69) and pins
0.73.1 since D-73 (`pyproject.toml:27` at 533d7e1), and FR-56's acceptance 2 replaces the interim
criteria (D-69).

#### RQ-H-6 — Identifier of the running job

**Status:** required by D-74; provided by none of haiway 0.73.1, 0.74.0 and 0.74.2, and outstanding
at 6d88d83 and at 17f2f2f, the only change this catalog still waits on from haiway. FR-26
(acceptance 2) and FR-71 wait on it for the job ID in their log records.

**Behavior in haiway 0.73.1:** The identifier of the job a try runs is set, together with the
runtime running it, in the private `JobsExecutor._current` of the try's context before the try
starts (`context/jobs/executor.py:79-81`, `541`). Its one public reader, `Jobs.cancel_requested`,
returns whether a cancellation was requested, not the identifier (`context/jobs/access.py:418-452`).
A job body has no public way to read its own job ID. haiway 0.74.0 is the same: the identifier is
set only in `JobsExecutor._current` (`context/jobs/executor.py:136`, `623` at 0.74.0), whose one
reader is `Jobs.cancel_requested` (`context/jobs/access.py:428-463` at 0.74.0). haiway 0.74.2,
checked on 2026-12-18 (round 16), is the same (`context/jobs/executor.py:136`, `630`;
`context/jobs/access.py:428-463` at 0.74.2).

**Required behavior:** haiway gives a job body a public accessor that returns, inside a try of a
running job, the identifier of that job: the `UUID` held by `identifier` of the `Job` that
`Jobs.spawn` returned for it, the same in every try of the job, retries included. Its name, its
signature and what it does outside a running job are haiway's choice.

**Acceptance:**

1. Given a registered job whose body returns the accessor's value, when it is spawned and run, then
    its result holds the `identifier` of the `Job` that `Jobs.spawn` returned.
1. Given a registered job with one retry whose first try raises and whose second try returns the
    accessor's value, then that value is the same identifier.

**Why draive needs it:** The error log records of the task job (FR-26 acceptance 2, FR-71) name the
job ID so that an operator can match them with haiway's own records of the job, which name jobs by
their IDs (D-19), while the task ID stays out of every log (FR-26). The job body receives only its
argument (`access.py:303-308`), which holds no job ID (FR-8), and the only other source of the ID is
haiway's private `JobsExecutor._current`. Until a haiway release draive pins provides the accessor,
the records name the server names and, for a failed run, the error type (D-74).

### Assumptions and risks

| ID  | Assumption                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Risk if it fails                                                                                                                                                                                                                                                                                           |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A-1 | The `2026-07-28` schema of `ext-tasks` stays as read at `cc9aaac` (unchanged at `09781e8`); a breaking change adds a `revision` ([R-2](#references), [R-3](#references)).                                                                                                                                                                                                                                                                                                                                                                                                  | An unannounced change breaks interoperability; an announced one disables the extension on the client until updated.                                                                                                                                                                                        |
| A-2 | A process that crashes while running a task's job leaves the task `working` until the claim's deadline, `time_limit` after the claim, and then fails or retries it (`access.py:228-244`).                                                                                                                                                                                                                                                                                                                                                                                  | Clients poll a dead task for up to 3600 s, haiway's default limit (D-21).                                                                                                                                                                                                                                  |
| A-3 | Every host whose jobs runtime shares a job store serves the same `MCPServer`: the same name, the same tools with the same behavior, and the same `authorization.principal` class.                                                                                                                                                                                                                                                                                                                                                                                          | A host claims a job for a tool it does not have: the task fails with `-32602` `Unknown tool` (FR-9); for another server name, a principal on a server without `authorization` or no principal on a server with it, with `-32603` (FR-71); for a principal the server cannot decode, with `-32603` (FR-10). |
| A-4 | Claude Code takes MCP tasks in a `claude -p` run reading `--input-format stream-json` only with `CLAUDE_AUTO_BACKGROUND_TASKS` at `1`, `CLAUDE_CODE_DISABLE_MCP_TASK_BACKGROUND` not `1` and `CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS` not `0`, and "the run doesn't wait for MCP tasks after input closes" ([R-17](#references), per WebExplorer 2026-12-11); draive starts `-p --input-format stream-json` (`src/draive/claude/launch.py:532-536`), sets none of these variables, and ends the input once the turn's result arrives (`src/draive/claude/process.py:855-857`). | Task tools on the bridge run synchronously (FR-4) or, if Claude Code takes a task anyway, the run ends without following it and the exit of the bridge's host drops the task with its in-memory store (FR-46; TDS-001 FR-161); the live check of FR-61 records which.                                      |
| A-5 | `InMemoryJobsStore` is used only by servers running as one process; tasks of several instances need `PostgresJobStore` (`memory.py:403-409`).                                                                                                                                                                                                                                                                                                                                                                                                                              | A poll reaching another instance answers `-32602` for a task that exists.                                                                                                                                                                                                                                  |
| A-6 | The task key has at least 256 bits of entropy (FR-27 checks only its length).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | A low-entropy key lets a third party forge tags for job IDs it guesses or reads from logs (D-19), and read their tasks.                                                                                                                                                                                    |
| A-7 | Each job store holds the task jobs of one MCP server name (D-47): a deployment gives every MCP server its own store.                                                                                                                                                                                                                                                                                                                                                                                                                                                       | A host of another server claims a task job from the shared store and fails it with `-32603` (FR-71); the task is lost to its own server.                                                                                                                                                                   |
| A-8 | Withdrawn by D-69: haiway 0.73.0 provides [RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability) and draive pins it (`pyproject.toml:27`).                                                                                                                                                                                                                                                                                                                                                                                                                     | —                                                                                                                                                                                                                                                                                                          |
| A-9 | Claude Code declares `io.modelcontextprotocol/tasks` in the runs draive starts: 2.1.346 declared it only when it could reach Anthropic, not with `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` or with Anthropic blocked, and `CLAUDE_CODE_DISABLE_MCP_TASK_BACKGROUND=1` did not remove it ([R-22](#references); the cause, likely a remote feature flag, is inferred). draive sets neither variable (`src/draive/claude/launch.py:607-659`).                                                                                                                              | In a run whose Claude Code cannot reach Anthropic, or whose `config.env` or `inherit_env` disables nonessential traffic, Claude Code does not declare the extension and the bridge's task tools run synchronously (FR-4).                                                                                  |

### Conflicts between sources

| ID  | Conflict                                                                                                                                                                                                                                                                                                                                                                                                           | How this document records it                                                                                        |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| C-1 | The extensions overview says "Beta, to Core" ([R-2](#references)); the `ext-tasks` README says the `2026-07-28` schema is "Stable" ([R-3](#references)).                                                                                                                                                                                                                                                           | Both are non-experimental, so the project rule on experimental features does not apply; D-4 binds.                  |
| C-2 | `specification/2026-07-28/tasks.md` was edited after the commit locking the `2026-07-28` specification, the last time on 2026-12-07 (`09781e8`) ([R-3](#references)).                                                                                                                                                                                                                                              | The file at `09781e8` binds; its only change since `cc9aaac` (initial status of any value) agrees with FR-3.        |
| C-3 | SEP-2663 examples show `resultType: "task"` on `tasks/get` responses; the current specification requires `"complete"` ([R-4](#references), [R-7](#references)).                                                                                                                                                                                                                                                    | The specification binds; the SEP is a historical record.                                                            |
| C-4 | Claude Code's documentation says it declares the extension and polls `tasks/get` ([R-17](#references)), and also that "a one-shot `claude -p "<prompt>"` run doesn't get MCP tasks" and that a stream-json session's input has to stay open ([R-17](#references)), which the third-party article agrees with ([R-18](#references)); the client matrix leaves Claude Code's Tasks cell blank ([R-11](#references)). | A-4; launching Claude Code for tasks is a non-goal; the live check of FR-61 before tasks on the bridge ship (D-28). |
| C-5 | TDS-001 FR-67 binds `MCPRequest` for "the tool calls of every request", while a job sees only its argument.                                                                                                                                                                                                                                                                                                        | D-15: the job rebuilds it (FR-11); TDS-001 FR-159.                                                                  |
| C-6 | A job's per-try scope logs a regular exception's message at error level (`executor.py:695-703`; `context/observability.py:896-907`), while TDS-001 FR-72 never logs tool results.                                                                                                                                                                                                                                  | The job body never raises for a handler failure (FR-10).                                                            |
| C-7 | D-12 says "resume by task ID", while TDS-001 D-32 names the artifact of a `structuredContent` result after the tool, and TDS-001 FR-59 validated it against the tool's `outputSchema` until TDS-001 D-105 removed that check; a task's `result` does not name its tool ([R-6](#references)).                                                                                                                       | Resolved by D-20: handles carry the tool's name (FR-32, FR-44).                                                     |
| C-8 | Withdrawn by D-46 and D-54: the server claims no bound on the exit of the host's jobs runtime.                                                                                                                                                                                                                                                                                                                     | —                                                                                                                   |
| C-9 | Withdrawn by D-46: the jobs concurrency is the host's setting, which haiway checks (`access.py:124-125`).                                                                                                                                                                                                                                                                                                          | —                                                                                                                   |

## Components and responsibilities

| Component     | Module                                 | Responsibility                                                                                                                                                       | Requirements                                                                        |
| ------------- | -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Tool flag     | `draive/tools/types.py`, `function.py` | `ToolExecution`, `Tool.execution`, the `tool(...)` and `updating(...)` parameter.                                                                                    | FR-49                                                                               |
| Task protocol | `draive/mcp/tasks/types.py`            | `State` types of the task variants, `MCPTaskCreated`, the requests and results of `tasks/get`, `tasks/update`, `tasks/cancel`, `MCPServerTasks`, `MCPTaskCancelled`. | FR-12, FR-30, FR-40                                                                 |
| Task server   | `draive/mcp/tasks/server.py`           | The derived server extension: the `tools/call` wrapper, the task job registered at import, `tasks/*` methods, task IDs, status mapping, `cancel_requested`.          | FR-1 to FR-29, FR-53, FR-55, FR-56, FR-59, FR-60, FR-63, FR-65, FR-68, FR-69, FR-71 |
| Task client   | `draive/mcp/tasks/client.py`           | `MCPTasksClient`: its private client extension and completion, the handle API with `wait`, the tools provider with the status and cancel tools.                      | FR-30 to FR-47, FR-62, FR-64, FR-66, FR-72, FR-73                                   |
| Claude Code   | `draive/claude/tools.py`               | The bridge's task configuration (TDS-001 FR-160, FR-161) and its live check.                                                                                         | FR-46, FR-61                                                                        |

## Interfaces

All interfaces are asynchronous and bound to the asyncio event loop and haiway context as TDS-001
[Interfaces](TDS-001-mcp-core.md#interfaces) states; none is thread-safe. Names in `code` are public
exports of `draive.mcp` unless marked private; `ToolExecution` is exported from `draive` (FR-52).

### Tool flag

```python
type ToolExecution = Literal["inline", "task"]  # src/draive/tools/types.py


class Tool(Protocol):
    ...  # name, description, parameters, specification, handling, call as today

    @property
    def execution(self) -> ToolExecution: ...
```

- `tool(..., execution: ToolExecution = "inline")`: the new keyword of every overload of
    `src/draive/tools/function.py:268-316` and of its implementation at `317-328`, kept by
    `_ToolFunction` and replaced by `updating(..., execution: ToolExecution | None = None)` (FR-49).
- `"inline"` runs the tool in the caller's request; `"task"` marks a task tool for an `MCPServer`
    with tasks (FR-2). `Toolbox` and every other caller run both the same way.

### `MCPServerTasks`

```python
@final
class MCPServerTasks(State):
    key: Annotated[bytes, Sensitive]
    poll_interval: float = 1.0

    @staticmethod
    async def cancel_requested() -> bool: ...  # FR-60
```

| Field           | Type and unit        | Range                          | Default        | Owner and lifetime                                                                                                                                           |
| --------------- | -------------------- | ------------------------------ | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `key`           | `bytes`, `Sensitive` | at least 32 bytes (FR-27)      | none, required | The application supplies it, from an environment variable or a secret store; the server only reads it. Changing it invalidates every open task's ID (FR-16). |
| `poll_interval` | `float`, seconds     | finite, at least 0.001 (FR-63) | 1.0 (D-31)     | Sent as `pollIntervalMs`, its milliseconds rounded to the nearest integer (FR-20).                                                                           |

`MCPServer(..., tasks: MCPServerTasks | None = None)`
([TDS-001 `MCPServer`](TDS-001-mcp-core.md#mcpserver)): `None` serves no tasks. With it, the server
derives the tasks extension (TDS-001 FR-156) and checks the key and the interval at construction
(TDS-001 FR-155). What `MCPServerTasks` no longer holds comes from elsewhere (D-46, D-51):

- the job store and the concurrency are those of the host's jobs runtime: the
    `ServerContext(jobs_store=..., jobs_concurrency_limit=...)` of a host mounting
    `MCPServer.endpoint`, or `MCPServer.asgi(jobs_store=...)` (D-67), haiway's `InMemoryJobsStore`
    and a limit of 2 by default (`starlette/context.py:95-111`, `141-157`; TDS-001 FR-133); the
    tools bridge's own (TDS-001 FR-161);
- the principal class is `authorization.principal` of the server (FR-11, FR-29);
- task runs record through the observability of the try's scope (FR-56): for a `ServerContext` host,
    the observability it was given; for the tools bridge, the agent's.

The task job is registered once, at import, with haiway's defaults: 3600 s per try, no retry (D-21,
FR-7, FR-22). `MCPServerTasks.cancel_requested()` answers, inside a tool run by a task job, whether
the task was cancelled (`Jobs.cancel_requested()`, `True` once the runtime running it closed), and
`False` anywhere else (FR-60, D-29, D-42).

### `MCPTasksClient`

```python
@final
class MCPTasksClient:
    def __init__(self, client: MCPClient, /) -> None: ...  # FR-72
```

| Member      | Signature                                                                                          | Behavior                                                                                                                                                                                      |
| ----------- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| constructor | `(client: MCPClient, /)`                                                                           | Wraps a client built with `extensions=(MCPTasksClient, ...)` (TDS-001 FR-173); raises `ValueError` for any other client (FR-72); sends nothing; the caller owns, enters and exits the client. |
| `start`     | `async (tool: str, /, arguments: Mapping[str, BasicValue]) -> MCPTaskCreated \| MultimodalContent` | At most one listing, then one `tools/call` with the tool's headers (FR-73) through the raw-result request (TDS-001 FR-171): the task or the converted result; `ToolError` for `isError`.      |
| `get`       | `async (task_id: str, /) -> MCPTask`                                                               | One `tasks/get` (FR-40); `MCPInvalidMessage` for `input_required` (FR-35); `MCPProtocolError` for a JSON-RPC error, `-32602` for an unknown task.                                             |
| `wait`      | `async (task_id: str, /, tool: str, *, timeout: float = 3600.0) -> MultimodalContent`              | Polls `tasks/get` until the task is terminal (FR-37, FR-38, FR-39, FR-62, FR-64).                                                                                                             |
| `cancel`    | `async (task_id: str, /) -> None`                                                                  | One `tasks/cancel` (FR-40).                                                                                                                                                                   |
| `tools`     | `staticmethod (*clients: MCPTasksClient) -> ToolsProvider`                                         | The status and cancel tools for the clients (FR-42 to FR-44, FR-47); `ValueError` for no client or two clients with one identifier.                                                           |

The class carries its private `MCPClientExtension` (FR-30), which `MCPClient.streamable_http` reads
from it (TDS-001 FR-173). Every member except the constructor and `tools` raises `MCPException` when
the client is not entered, and the `MCPClient` exceptions of `request` otherwise (TDS-001 FR-71,
FR-146). The handle API keeps no state: a caller persists the server, the tool's name and the task
ID (D-12, D-20) and resumes the task after a restart by calling `get`, `wait` or `cancel` through a
new client of the same server built with the extension (TDS-001 FR-172).

### Exceptions

| Exception          | Base                     | Attributes | Raised when                                                                              |
| ------------------ | ------------------------ | ---------- | ---------------------------------------------------------------------------------------- |
| `MCPTaskCancelled` | `MCPException` (TDS-001) | —          | `wait` reads a task in status `cancelled` (FR-62). Its message holds no task ID (FR-41). |

Other failures surface as TDS-001's `MCPException` family, `ToolError` for model-visible failures of
the status and cancel tools (FR-33, FR-34, FR-47), and `ValueError` for configuration and arguments
(FR-27, FR-44, FR-63, FR-64, FR-72). The new exception follows from TDS-001 FR-71, under which every
client failure is an instance of the exception table, none of which means a cancelled task
(derived).

## Data model

### Wire types

Each type mirrors [R-6](#references) under the rules of
[TDS-001](TDS-001-mcp-core.md#rules-for-every-protocol-type).

| draive type           | Schema interface    | Fields                                                                                                                                                                                    |
| --------------------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPTaskStatus`       | `TaskStatus`        | `Literal["working", "input_required", "completed", "failed", "cancelled"]`                                                                                                                |
| `MCPTaskCreated`      | `CreateTaskResult`  | `task_id: str`, `status: MCPTaskStatus`, `status_message: str \| Missing`, `created_at: datetime`, `last_updated_at: datetime`, `ttl_ms: int \| None`, `poll_interval_ms: int \| Missing` |
| `MCPWorkingTask`      | `WorkingTask`       | `task_id`, `status: Literal["working"]`, `status_message`, `created_at`, `last_updated_at`, `ttl_ms`, `poll_interval_ms`                                                                  |
| private, decoded only | `InputRequiredTask` | as above with `status: Literal["input_required"]` and `input_requests`; recognized to raise FR-35                                                                                         |
| `MCPCompletedTask`    | `CompletedTask`     | as above with `status: Literal["completed"]` and `result: Mapping[str, BasicValue]`                                                                                                       |
| `MCPFailedTask`       | `FailedTask`        | as above with `status: Literal["failed"]` and `error: MCPError` (TDS-001)                                                                                                                 |
| `MCPCancelledTask`    | `CancelledTask`     | as above with `status: Literal["cancelled"]`                                                                                                                                              |
| `MCPTask`             | `DetailedTask`      | `MCPWorkingTask \| MCPCompletedTask \| MCPFailedTask \| MCPCancelledTask`, tagged by `status`                                                                                             |

`created_at` and `last_updated_at` are ISO 8601 strings on the wire and `datetime` in draive; a
draive server writes them in UTC with the offset `+00:00` (FR-13). `ttl_ms` is `None` exactly for an
unlimited TTL, whose wire value is `null`. `status_message` and `poll_interval_ms` are `Missing`
exactly when absent on the wire, so encoding omits them (D-56). The client decodes every received
task with `from_json(..., ignore_extra=True)` (or the mapping form), ignoring unknown fields
([TDS-001 Rules](TDS-001-mcp-core.md#rules-for-every-protocol-type)). `MCPTaskCreated` keeps any
status because the initial status may be any value ([R-4](#references) at `09781e8`).

### Task IDs

| Part     | Bytes         | Content                                                                                                                                                                          |
| -------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Job ID   | 16            | `UUID.bytes` of the job's identifier (big-endian, as `uuid` defines it)                                                                                                          |
| Task tag | 32            | `hmac.digest(key, b"draive.mcp.tasks.id\x00" + server_name.encode("utf-8") + b"\x00" + job_id_bytes, "sha256")` ([R-19](#references); D-47)                                      |
| Task ID  | 64 characters | base64url of the 48 bytes, RFC 4648 §5 alphabet `A-Z a-z 0-9 - _`, no padding ([R-20](#references)); 48 bytes encode to exactly 64 characters, so each 48 bytes have one task ID |

The label and the job ID have fixed lengths, so each (server name, job ID) pair has one tag input.
Verification decodes a task ID of exactly 64 characters of that alphabet into 48 bytes and compares
the tag with the one recomputed for the server's name by `hmac.compare_digest` (FR-16).

### Job argument and result (private)

| Type         | Fields                                                                                                                                                                                                                                                                                                     | Invariant                                                                                                                                                                                                       |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Job argument | `server: str` (the server name); `request: MCPRequest`; `principal: str \| None` (the principal's `to_json` text)                                                                                                                                                                                          | `principal` is `None` exactly when no principal was bound for the request, that is when the server has no `authorization` (FR-8, FR-29).                                                                        |
| Job result   | `_MCPTaskOutcome`: `outcome: _MCPTaskCompleted \| _MCPTaskError`; `_MCPTaskCompleted` has `kind: Literal["completed"]` and `result: Mapping[str, BasicValue]` (the core handler's result object); `_MCPTaskError` has `kind: Literal["error"]`, `code: int`, `message: str`, `data: BasicValue \| Missing` | One `State` subclass, as haiway requires (`registration.py:124-137`); exactly one variant, tagged by `kind` (FR-9, D-36); a `to_json` and `from_json` round trip of each variant was probed with haiway 0.73.0. |

### Private context states

| State              | Fields                                                                        | Bound by                                                                                                                            | Read by                                                                                                                            |
| ------------------ | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| serving state      | the server it belongs to and its skill entries (TDS-001 FR-131)               | the host, before it enters its jobs runtime, so it is in the context every task job runs in (TDS-001 FR-131)                        | the task job, on every run (FR-68, FR-71)                                                                                          |
| `MCPTaskRun`       | `request: MCPRequest`, the very request object the run binds (D-84)           | the job body's per-run scope (FR-11)                                                                                                | `MCPServerTasks.cancel_requested()` (FR-60)                                                                                        |
| `MCPTasksJobs`     | `binding: JobsBinding`, of the jobs runtime holding the server's tasks (D-85) | the Claude Code bridge, around each request it serves (FR-46; TDS-001 FR-136)                                                       | the tasks extension, to spawn, query, read and cancel task jobs; without it, the runtime bound in the context (FR-3, FR-12, FR-18) |
| `MCPTaskToolsJobs` | `binding: JobsBinding`, of the jobs runtime of the agent's caller (D-85)      | the Claude Code bridge, in the context it enters its own jobs runtime in, when the agent has a jobs runtime (FR-46; TDS-001 FR-161) | the job body, entered around the tool of each run (FR-11, FR-46)                                                                   |

### Task state on the server

Read from one `JobSummary` (status, `created`, `updated`) and, for `finished`, the job result read
after it; a settled job never changes outcome (`access.py:390-392`), so the pair is consistent.

| Job status                                     | Task status | Variant fields                             |
| ---------------------------------------------- | ----------- | ------------------------------------------ |
| `pending`, `claimed`                           | `working`   | —                                          |
| `finished`, result variant completed           | `completed` | `result`: the core handler's result object |
| `finished`, result variant error               | `failed`    | `error`: its `code`, `message`, `data`     |
| `failed`                                       | `failed`    | `error`: `-32603` `Internal error`         |
| `cancelled`                                    | `cancelled` | —                                          |
| tag not verifying, or job unknown to the store | —           | `-32602` `Unknown task` (FR-16)            |

The server never produces `input_required` (FR-6) and sends `statusMessage` only on `failed`, equal
to `error.message` (FR-65). Every task it reports carries `ttlMs` `null` (FR-19) and
`pollIntervalMs` from `poll_interval` (FR-20).

### Handle text

The text block FR-31 returns, with `<server>` the client identifier, `<tool>` the called tool's name
as sent, `<task>` the task ID and `<status>` the created task's status:

```text
Task <task> of tool <tool> on MCP server <server> is <status>. Call mcp_task_status with server "<server>", tool "<tool>" and task_id "<task>" to read its status and result, or mcp_task_cancel with server "<server>" and task_id "<task>" to cancel it.
```

### Lifecycle of the resources

| Resource                         | Created by                                       | Owner                                                        | Released                                                                                                                             |
| -------------------------------- | ------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| Jobs runtime and its store       | the host (TDS-001 FR-131, FR-133, FR-161)        | the host                                                     | on the host's exit, without a bound claimed by draive (D-54)                                                                         |
| Job (task data)                  | `Jobs.spawn` in the wrapper (FR-3)               | the job store (D-9)                                          | never by draive; memory store eviction, deployment deletion in Postgres (D-22)                                                       |
| Registered task job              | the import of `draive.mcp`'s tasks module (FR-7) | haiway's process registry                                    | never (haiway has no unregistration)                                                                                                 |
| Task ID on the client            | the server's answer                              | the caller, with the server and the tool's name (D-12, D-20) | the caller's choice                                                                                                                  |
| Task configuration of the bridge | each bridge run (FR-46; TDS-001 FR-160)          | the bridge's server                                          | with the run: its pending task jobs cancelled and its running ones given the grace (FR-77), then its in-memory store and key dropped |

## Behavior requirements

### FR-1 — Server declaration

**Statement:** An `MCPServer` MUST declare `"io.modelcontextprotocol/tasks": {}` in
`server/discover` `capabilities.extensions` exactly when it is constructed with `tasks` not `None`.

**Rationale:** Serving is opt-in on the server side (D-4); the configuration is
`MCPServer(tasks=...)` (TDS-001 FR-156).

**Acceptance:**

1. Given `MCPServer(name="s", tasks=MCPServerTasks(...))`, when a client sends `server/discover`,
    then `capabilities.extensions` maps `io.modelcontextprotocol/tasks` to `{}`.
1. Given `MCPServer(name="s")`, then `capabilities.extensions` has no such key.

**Source:** D-4; [R-1](#references); [R-6](#references); TDS-001 FR-66, FR-156.

**Depends on:** TDS-001 FR-156

### FR-2 — Task tools

**Statement:** A server with `tasks` MUST run as a task exactly the `tools/call` requests of a
declaring client that name a tool whose `execution` is `"task"`, and pass every other `tools/call`
to the core handler.

**Rationale:** D-16 flags task tools on the tool; the server alone decides ([R-4](#references)).
Unknown tool names reach the core, which answers them (TDS-001 FR-50).

**Acceptance:**

1. Given a task tool `t`, when a declaring client calls `t`, then the result has `resultType`
    `"task"`.
1. Given a tool `i` with `execution` `"inline"`, when a declaring client calls `i`, then the result
    is complete and `Jobs.query` on the store lists no job.
1. Given no tool `x`, when a declaring client calls `x`, then the error is `-32602`
    `Unknown tool: x` and no job is stored.

**Source:** D-16; [R-4](#references), Creation; TDS-001 FR-50, FR-70.

**Depends on:** FR-49, TDS-001 FR-163

### FR-3 — Task creation

**Statement:** For a `tools/call` FR-2 runs as a task, the server MUST answer, only after
`Jobs.spawn` returned, with `resultType` `"task"`, the task ID of FR-14, status `working`, and
`createdAt` and `lastUpdatedAt` both equal to the job summary's `created` read after spawning.

**Rationale:** The wrapper spawns on the host's jobs runtime, bound around the request scope (D-46;
TDS-001 FR-137). `Jobs.spawn` stores the job before returning (`access.py:303`), which meets the
durability rule ([R-4](#references)); `created` is the store's clock, the one `tasks/get` reports
(FR-13). A `CreateTaskResult` carries no `result` or `error` ([R-6](#references)), so the created
task is reported `working` whatever the job did meanwhile, which the initial-status rule allows
([R-4](#references) at `09781e8`); derived. A request cancelled before that answer is FR-76, a
failed spawn or summary read FR-55.

**Acceptance:**

1. Given a task tool, when a declaring client calls it, then the result has status `working` and
    `createdAt` equal to `lastUpdatedAt`, and a `tasks/get` sent right after it answers without
    error.
1. Given a task tool sleeping 1 s, then the `tools/call` answer arrives within 0.5 s.

**Source:** [R-4](#references), Durability; [R-6](#references); `access.py:294-344`; D-9.

**Depends on:** FR-14, FR-19, FR-20, TDS-001 FR-137

### FR-76 — Task creation of a cancelled request

**Statement:** When the `tools/call` of FR-3 is cancelled after the server called `Jobs.spawn`, the
server MUST let `Jobs.spawn` and the summary read after it run to their end, cancel with
`Jobs.cancel` the job `Jobs.spawn` stored, if it stored one, and only then propagate the
cancellation, answering no task.

**Rationale:** D-89. The task ID of such a job never reaches the client, so nobody could read or
cancel the task, and its tool would run to its end in a place of the jobs runtime. The spawn and the
summary read run in a task of their own, which the request waits for and which propagates the
request's cancellation only once that task is done (`src/draive/mcp/tasks/server.py:240-255` and
`src/draive/utils/_tasks.py:23-57` at 17f2f2f), so the store is not interrupted midway and the
stored job is known. `Jobs.cancel` settles the job as cancelled and a pending job is never claimed
(haiway `context/jobs/access.py:394-400` at 0.74.2); a job claimed before it keeps running its tool
as FR-28 states. A failed summary read has cancelled the job already (FR-55); a failed `Jobs.spawn`
leaves no job and is logged by its exception type (`_tasks.py:33-36` at 17f2f2f); a failing
`Jobs.cancel` is logged as FR-55 states (`server.py:306-321` at 17f2f2f).

**Acceptance:**

1. Given a jobs runtime that claims nothing (`concurrency_limit=0`) over a store whose `record`
    stores the job and then waits until released, when the `tools/call` of a task tool from a
    declaring client is cancelled while `record` waits and the store is then released, then the
    call ends with `CancelledError` and the store holds one job, whose status is `cancelled`.
1. Given the same runtime over a store whose `query` waits until released, when the `tools/call` is
    cancelled while `query` waits and the store is then released, then the call ends with
    `CancelledError` and the store holds one job, whose status is `cancelled`.

**Source:** D-89; `src/draive/mcp/tasks/server.py:240-255`, `285-321`,
`src/draive/utils/_tasks.py:23-57` and `tests/test_mcp_tasks_server.py:1252-1296` at 17f2f2f; haiway
`context/jobs/access.py:394-400` at 0.74.2.

**Depends on:** FR-3, FR-55

### FR-4 — Non-declaring clients

**Statement:** A server with `tasks` MUST run a task tool called by a non-declaring client through
the core handler within the request, and answer that client's `tasks/get`, `tasks/update` and
`tasks/cancel` with `-32021`.

**Rationale:** D-18 runs task tools synchronously for such clients; the extension forbids a task
result to them and requires `-32021` for its methods ([R-4](#references)). The derived extension's
`unsupported="reject"` gives both (TDS-001 FR-87).

**Acceptance:**

1. Given a task tool returning `"ok"`, when a non-declaring client calls it, then the result is
    complete with the text `ok` and no job is stored.
1. Given the same client, when it sends `tasks/get`, then the error is `-32021` with
    `data.requiredCapabilities` `{"extensions": {"io.modelcontextprotocol/tasks": {}}}`.

**Source:** D-18; [R-4](#references), Capability Negotiation, Protocol Errors; TDS-001 FR-14, FR-70,
FR-87.

**Depends on:** TDS-001 FR-87

### FR-5 — Legacy `task` parameter

**Statement:** The server MUST decide whether a `tools/call` runs as a task without reading a `task`
member of its params.

**Rationale:** "servers MUST ignore it" ([R-7](#references)).

**Acceptance:**

1. Given an inline tool, when a declaring client calls it with params holding
    `"task": {"ttl": 1000}`, then the result is complete.
1. Given a task tool, when called with the same member, then the result is a task as without it.

**Source:** [R-7](#references); [R-4](#references), Creation.

### FR-6 — No input requests in tasks

**Statement:** The server MUST NOT report the task status `input_required`.

**Rationale:** draive declares no input kinds (D-2, TDS-001 D-7) and its server answers no
`tools/call` with input requests (TDS-001 FR-30 withdrawn).

**Acceptance:**

1. Given task tools that return, raise, run past `time_limit` and are cancelled, then every
    `tasks/get` answer has status `working`, `completed`, `failed` or `cancelled`.

**Source:** D-2; [R-4](#references), Input.

### FR-7 — Job registration and names

**Statement:** Importing the tasks module of `draive.mcp` MUST register exactly one haiway job,
named `draive.mcp.tasks`, whose function runs task tools for the server whose serving state its
runtime's context holds.

**Rationale:** D-47: one static job, with the server name in its argument (FR-8) instead of one job
name per server; the registry is global to the process and raises `ValueError` for a taken name
(`access.py:219-220`, `264-270`), which then propagates from the import (code rule 3; derived: the
import cannot serve tasks without its job). Every runtime that shares a store claims the name
(`executor.py:280`; `postgres/jobs.py:653-656`), hence one jobs store per MCP server (A-7, FR-71).
The name is the document's choice of form.

**Acceptance:**

1. Given a server with `tasks` in a host, when a declaring client creates a task, then
    `Jobs.query(names={"draive.mcp.tasks"}, ...)` lists that job.
1. Given `draive.mcp` imported, when a test registers another function under `draive.mcp.tasks`,
    then haiway raises `ValueError`.
1. Given a fresh interpreter that registers a job named `draive.mcp.tasks` and then imports
    `draive.mcp`, then the import raises `ValueError`.

**Source:** D-47; `access.py:203-220`, `264-270`; `executor.py:280`; `postgres/jobs.py:653-656`.

### FR-53 — Same-name servers in one process

**Statement:** Two hosts in one process, each with its own `MCPServer` and its own job store, MUST
each run the tasks of their own server, whatever the two servers' names.

**Rationale:** D-47 registers one job for the process, so no registration conflicts (tests, one
bridge per run); each runtime runs the job in the context its host entered it in, which holds that
host's serving state (FR-68; TDS-001 FR-131).

**Acceptance:**

1. Given two hosts in one process with servers both named `s`, each with its own `InMemoryJobsStore`
    and a tool `t` returning `"1"` in the first and `"2"` in the second, when a task of `t` is
    created on each, then the first completes with `1` and the second with `2`.

**Source:** D-47; TDS-001 FR-131, FR-161.

**Depends on:** FR-7, FR-68

### FR-71 — Mismatched task runs

**Statement:** A run of the task job MUST return `_MCPTaskError` `-32603` `Internal error` without
running a tool, and log at error level the job ID, the server name of its argument and the name of
the serving server or the absence of one, when its runtime's context holds no serving state or the
serving state of a server whose name differs from the argument's, when the argument holds a
principal and the serving server has no `authorization`, or when the argument holds no principal and
the serving server has `authorization`.

**Rationale:** D-47 and D-53: the static job is claimed by every runtime that shares the store
(`executor.py:280`; `postgres/jobs.py:653-656`), including a host of another MCP server or one
without a server, which then runs no tool of its own server for a foreign request. The fixed error
is a server failure, so it takes the code and the message D-40 allows (TDS-001 FR-147; derived), and
the log tells the deployer which stores are shared (FR-26 keeps task IDs out of it). A principal the
serving server has no `authorization` for means the hosts sharing the store differ (A-3); failing
the run keeps the tool from running without the principal its creator had (derived, as FR-29 refuses
such a principal). The converse, an argument without a principal on a serving server with
`authorization`, fails the same way (derived choice, D-65, for symmetry): the server's own requests
always carry a principal (TDS-001 FR-111), so such a run comes from a host of another configuration
sharing the store, and running it would run the tool without any principal on a server that requires
one. A job body cannot read its job ID through the public interface of haiway 0.73.1 or 0.74.0, so
until [RQ-H-6](#rq-h-6--identifier-of-the-running-job) ships in a haiway release draive pins, the
records name the server names without the job ID (`src/draive/mcp/tasks/server.py:80-117` at
a222775), the interim state of D-74, and acceptance 5 waits on RQ-H-6.

**Acceptance:**

1. Given hosts of servers `s` and `t` sharing a store, where the host of `s` spawns only, when a
    client creates a task on `s` and the host of `t` runs it, then `tasks/get` on `s` reports
    `failed` with `-32603` `Internal error`, no tool of `t` ran, and a log record names `s` and
    `t`.
1. Given a job of `draive.mcp.tasks` spawned with server `s` into the store of a jobs runtime whose
    context holds no serving state, when the runtime runs it, then its result is the error variant
    `-32603`.
1. Given a job argument with principal text spawned into the store of a host whose server `s` has no
    `authorization`, then the task is `failed` with `-32603` and the tool does not run.
1. Given a job argument without principal text spawned into the store of a host whose server `s` has
    `authorization`, then the task is `failed` with `-32603`, the tool does not run, and a log
    record names `s`.
1. Given a haiway release providing RQ-H-6 pinned by draive, when a run of acceptance 1 to 4 fails,
    then its error log record names the run's job ID.

**Source:** D-40; D-47; D-53; D-65; TDS-001 FR-111, FR-147, TDS-001 D-76; `executor.py:280`;
`postgres/jobs.py:653-656`. D-74.

**Depends on:** FR-7, FR-8, FR-68, [RQ-H-6](#rq-h-6--identifier-of-the-running-job)

### FR-8 — Job argument

**Statement:** The job argument MUST hold exactly the server's name, the `MCPRequest` of the
`tools/call` and, when a principal is bound for the request, that principal's `to_json` text.

**Rationale:** D-15 rebuilds the request and the principal from the argument; only the argument
reaches the job (`access.py:303-308`). The server name lets a run check that it runs for the server
it was spawned for (D-47, FR-71). Holding the principal as text keeps the argument type fixed while
the principal's class varies with the server's `authorization` (FR-29).

**Acceptance:**

1. Given a store recording `JobSpawn.argument` and a server `s` without `authorization`, when a
    declaring client calls a task tool, then the argument decodes into server `s`, an `MCPRequest`
    equal to the request's and a principal of `None`.
1. Given `authorization` whose `authorizing` returns `P(user="a")` with `principal=P`, then the
    recorded principal text is `{"user":"a"}`.

**Source:** D-15; D-47; `access.py:316-319`.

**Depends on:** TDS-001 FR-159, FR-162

### FR-29 — Principal of a task

**Statement:** For a `tools/call` of a task tool on a server with `authorization`, the server MUST
answer with `-32603` `Internal error`, store no job and log the principal's class name, and no value
of the principal, at error level when the bound principal's `to_json` raises, when decoding that
text with the principal's class through `from_json` raises, or when the decoded principal is not
equal (`State` equality) to the bound principal (D-83); a principal whose type is not exactly
`authorization.principal`, a subclass included, never reaches the tasks code, as the endpoint
answers its request with HTTP 500 and no body before dispatch (D-75).

**Rationale:** The job decodes the principal with `authorization.principal` (FR-11), which D-51 ties
to `authorizing` at construction, so a missing or mismatched configured class cannot occur (TDS-001
D-74); the constructor cannot see what `authorizing` returns, so the endpoint refuses an instance of
another class as an authorization failure, logging its class name, before a job could be stored that
could never decode it (`src/draive/mcp/http.py:407-410`, `414-421` at e006f4a; TDS-001 FR-111,
D-75). Whether a class serializes is found where haiway reports it (`state.py:387-388`; code rule
3). A principal that encodes but decodes to another value, such as a union field decoded as its
first member that fits, would run the task as another principal, possibly a more privileged one, so
the server decodes it once more as the job will (FR-11) and refuses the task when the two differ
(D-83; `src/draive/mcp/tasks/server.py:210-237` at 909456b).

**Acceptance:**

1. Given `principal=P` and `authorizing` returning `Q(...)`, when a declaring client calls a task
    tool, then the response is HTTP 500 with no body, no job is stored and a log record at error
    level names `Q`.
1. Given `principal=P` and `authorizing` returning `P(user="a")`, then a task is created.
1. Given `principal=Membership` with the field `who: Admin | Member`, `Admin` first in the union,
    `Admin` having the fields `tenant: str` and `admin: bool = True` and `Member` the field
    `tenant: str`, and `authorizing` returning `Membership(who=Member(tenant="t-secret"))` for one
    token and `Membership(who=Admin(tenant="t"))` for another, when a declaring client calls a task
    tool with the first token, then the answer is HTTP 200 with the JSON-RPC error
    `{"code": -32603, "message": "Internal error"}`, the store holds no job, a log record at error
    level names `Membership` and no log record contains `t-secret`; when it calls the tool with the
    second token, then a task is created and completes with the tool reading an `Admin`.

**Source:** D-15; D-51; TDS-001 D-74, FR-111, FR-147. D-75; `src/draive/mcp/http.py:407-410`,
`414-421` at e006f4a. D-83; `src/draive/mcp/tasks/server.py:210-237` at 909456b.

**Depends on:** TDS-001 FR-111, FR-162

### FR-9 — Job result

**Statement:** The task job MUST return an `_MCPTaskOutcome` holding either `_MCPTaskCompleted` with
the result object of the core `tools/call` handler or `_MCPTaskError` with the code, message and
data of the JSON-RPC error it raised, as defined in
[Job argument and result](#job-argument-and-result-private).

**Rationale:** A tool result, `isError` included, makes a `completed` task, and only a JSON-RPC
error makes a `failed` one ([R-4](#references)); haiway registers a job only with one `State`
subclass as its result (`registration.py:124-137`; D-36).

**Acceptance:**

1. Given a tool returning `"ok"`, then `tasks/get` reports `completed` with `result.content`
    `[{"type": "text", "text": "ok"}]` and `result.isError` `false`.
1. Given a tool raising `ToolError("bad")`, then `completed` with `isError` `true` and the text
    `bad`.
1. Given a worker whose server lacks the tool named in the job, then `failed` with `error.code`
    `-32602` and `error.message` `Unknown tool: <name>`.
1. Given a store recording the stored result, then it decodes with `_MCPTaskOutcome.from_json` into
    the variant whose `kind` matches the task's status.

**Source:** [R-4](#references), Status rules; TDS-001 FR-49, FR-50; D-36; `registration.py:124-137`.

**Depends on:** FR-10

### FR-10 — Job body

**Statement:** The task job MUST run the core `tools/call` handler of its server for the rebuilt
request and return an `MCPProtocolError` the handler raises as `_MCPTaskError` with its code,
message and data, and any other `Exception` of the run, a failed decoding of the argument's
principal included, as `_MCPTaskError` `-32603` `Internal error`, logged by type.

**Rationale:** Raising would make haiway log the exception's message (C-6) and fail the job with a
type name only; the core already reduces tool failures to `isError` results (TDS-001 FR-49) and
handler exceptions to `-32603` (TDS-001 FR-147). Only `Exception` is caught: cancellation follows
FR-69.

**Acceptance:**

1. Given a tool raising `RuntimeError("secret")`, then the task is `completed` with `isError` `true`
    and the text `Tool exploding call failed with RuntimeError`, and no log record contains
    `secret`.
1. Given a core handler raising `MCPProtocolError(-32602, "Unknown tool: x")` in the job, then the
    task is `failed` with that code and message.

**Source:** TDS-001 FR-49, FR-147; `executor.py:695-703`.

**Depends on:** FR-11, FR-68, TDS-001 FR-164

### FR-11 — Request context in a task

**Statement:** Each run of the task job MUST run the core handler inside one scope, nested in the
context of the host's jobs runtime, that binds an `MCPRequest` equal to that of the `tools/call`
that created the task, the principal decoded with the serving server's `authorization.principal`
when the argument holds one, and `MCPTaskRun` holding that very `MCPRequest` object (D-84).

**Rationale:** D-15 and D-38; TDS-001 FR-67 and FR-137 give tools these states in a request, while a
job sees only its argument and the context its runtime was entered in (`access.py:303-308`), which
already holds the host's states (D-46; `starlette/context.py:206-218`; TDS-001 FR-131, FR-161) and
needs them bound no further. A principal the serving server cannot decode is FR-10's; a principal on
a serving server without `authorization`, and a missing principal on one with it, are FR-71's. The
marker lets FR-60 tell a task run apart; it holds the run's own `MCPRequest` object, so a request
served within the run's context, such as one through the Claude Code bridge of an agent the tool
runs, binds another `MCPRequest` and is no part of the run (D-84;
`src/draive/mcp/tasks/types.py:159-166`, `src/draive/mcp/tasks/server.py:124-131` at 909456b).

**Acceptance:**

1. Given a task tool returning `ctx.state(MCPRequest).client_capabilities.extensions` as text, then
    the completed result holds the key `io.modelcontextprotocol/tasks`.
1. Given `principal=P` and `authorizing` returning `P(user="a")`, then a task tool reads
    `ctx.state(P) == P(user="a")`.
1. Given a host whose `ServerContext` lists a disposable providing state `X`, then a task tool reads
    that `X` through `ctx.state(X)`.

**Source:** D-15; D-38; D-46; TDS-001 FR-67, FR-111, FR-131, FR-137; `access.py:303-308`;
`starlette/context.py:206-218`. D-84; `src/draive/mcp/tasks/types.py:159-166`,
`src/draive/mcp/tasks/server.py:124-131` at 909456b.

**Depends on:** FR-8, FR-68, TDS-001 FR-131, FR-159

### FR-12 — `tasks/get`

**Statement:** The server MUST answer `tasks/get` for a task FR-16 finds with `resultType`
`"complete"` and the fields of [Task state on the server](#task-state-on-the-server), taken from one
job summary and, for a `finished` job, the job result read after that summary.

**Rationale:** [R-4](#references), Methods; reading the outcome after the summary only for a settled
job keeps the pair consistent (`access.py:390-392`). haiway's failure detail is an exception type
name, not meant for clients (`types.py:134-163`), so the status message is FR-65's fixed text.

**Acceptance:**

1. Given a running task tool, then `tasks/get` reports `working`.
1. Given a finished one, then `completed` with its `result`.
1. Given a cancelled one, then `cancelled` with no `result`.
1. Given a job that failed past its time limit, then `failed` with `-32603` `Internal error`.

**Source:** [R-4](#references); [R-6](#references); `access.py:346-374`, `483-546`.

**Depends on:** FR-13, FR-16, FR-21

### FR-13 — Task times

**Statement:** The server MUST report `createdAt` as the job summary's `created` and `lastUpdatedAt`
as its `updated`, as ISO 8601 text in UTC with the offset `+00:00`.

**Rationale:** Both are the store's clock (`types.py:581-582`, `598-604`); G-1 closed.

**Acceptance:**

1. Given a completed task, then `createdAt` and `lastUpdatedAt` end with `+00:00`, parse as ISO
    8601, and equal the summary's `created` and `updated`.

**Source:** [R-6](#references); `types.py:568-639`.

### FR-14 — Task IDs

**Statement:** The server MUST make the task ID of a job as defined in [Task IDs](#task-ids): the
unpadded base64url encoding of the job ID's 16 bytes followed by the HMAC-SHA256 under the task key
of `draive.mcp.tasks.id`, a zero byte, the server name in UTF-8, a zero byte and the job ID's 16
bytes.

**Rationale:** D-10 and D-47. The 32-byte tag makes the ID unguessable while job IDs are guessable
and logged (`memory.py:161`; `postgres/jobs.py:460`; `executor.py:532-536`; D-19); the label and the
server name in the tag input make a tag valid for one server and for this purpose only, now that
every server shares one job name; RFC 4648 §3.2 allows omitting padding when the referring
specification says so ([R-20](#references)).

**Acceptance:**

1. Given key `k`, server name `n` and job ID `u`, then the task ID equals the unpadded base64url of
    `u.bytes + hmac.digest(k, b"draive.mcp.tasks.id\x00" + n.encode() + b"\x00" + u.bytes, "sha256")`
    and has 64 characters.

**Source:** D-10; D-47; [R-19](#references); [R-20](#references); [R-4](#references), Security.

### FR-15 — Task access

**Statement:** The server MUST give a task request that passes the application's authorization
(TDS-001 FR-111) and presents a task ID FR-16 finds access to that task, whichever principal created
it.

**Rationale:** D-10 makes task IDs bearer tokens with no owner binding; the authorization check of
every request is TDS-001 FR-111 ([R-4](#references), Auth binding).

**Acceptance:**

1. Given `authorizing` mapping token `a` to principal `A` and `b` to `B`, when `A` creates a task
    and `B` sends `tasks/get` with its ID, then `B` reads the task.
1. Given the same, when `tasks/get` carries no token, then the response is 401.

**Source:** D-10; [R-4](#references), Security; TDS-001 FR-111.

**Depends on:** FR-16

### FR-16 — Unknown tasks

**Statement:** The server MUST answer `tasks/get`, `tasks/update` and `tasks/cancel` with the same
error, `-32602` and message `Unknown task`, whenever `taskId` is absent, not a string, not 64
base64url characters, carries a tag unequal by `hmac.compare_digest` to the tag FR-14 makes for its
job ID and the server's name, or names a job the store does not hold, each for a request that passed
the checks of TDS-001 FR-138 up to its dispatch.

**Rationale:** D-10: a bad or foreign tag answers like an unknown task; one message for all cases
reveals nothing about which check failed. `compare_digest` avoids "content-based short circuiting"
([R-19](#references)). The server name inside the tag keeps a task ID made for one server from
reaching another server's job, also under a shared key (D-47). Tasks do not expire (D-22). Over
HTTP, the only transport of `MCPServer`, a `taskId` that is present, not `null` and no string never
passes the header check of FR-75, so it gets FR-75's `-32020` instead (D-88); an absent or `null`
`taskId` reaches this check.

**Acceptance:**

1. Given `taskId` `"x"`, then `-32602` `Unknown task`.
1. Given a valid task ID with its last character changed, then the same error.
1. Given a task ID sealed under another key, then the same error.
1. Given the ID of a job an `InMemoryJobsStore` evicted after 256 later jobs settled, then the same
    error.
1. Given a job in the same store and a task ID made for it under the server's key with another
    server name, then `tasks/cancel` answers the same error and the job is not cancelled.
1. Given a `tasks/get`, `tasks/update` or `tasks/cancel` POST whose `taskId` is `null` and which
    carries no `Mcp-Name`, then the response is `-32602` `Unknown task`.
1. Given a `tasks/get`, `tasks/update` or `tasks/cancel` POST whose `taskId` is `7`, then the
    response is FR-75's 400 with `-32020` `Header mismatch`, not `Unknown task`.

**Source:** D-10; D-47; [R-4](#references), Protocol Errors; [R-19](#references);
`memory.py:403-409`. D-88; `tests/test_mcp_tasks_server.py:862-896` at 24bc06a.

### FR-75 — Task requests not named by their task

**Statement:** The server's endpoint MUST answer a `tasks/get`, `tasks/update` or `tasks/cancel`
POST whose body carries a `taskId` that is not `null` and whose `Mcp-Name` header is missing or,
after Base64 decoding, unequal to that `taskId` with status 400 and
`{"code": -32020, "message": "Header mismatch"}`, at step 8 of TDS-001 FR-138, before FR-16 and
without reading or changing the task.

**Rationale:** D-87: the extension has the client set `Mcp-Name` to `params.taskId`
([R-4](#references), `tasks.md:511`), and the core answers a missing or mismatching standard header
with 400 and `-32020` (TDS-001 FR-40, D-131); the check is the core's, from one table for both sides
(`src/draive/mcp/http.py:114-123`, `816-824` at 24bc06a), so it applies to these methods whether or
not the server serves this extension (TDS-001 FR-138). A `taskId` that is no string equals no header
value (D-88).

**Acceptance:**

1. Given a created task `T`, when a `tasks/get`, `tasks/update` or `tasks/cancel` POST with `taskId`
    `T` carries no `Mcp-Name`, or `Mcp-Name: another-task`, then the response is 400 with
    `{"code": -32020, "message": "Header mismatch"}`.
1. Given a working task `T`, when a `tasks/cancel` POST with `taskId` `T` carries
    `Mcp-Name: another-task`, then a following `tasks/get` of `T` carrying `Mcp-Name` `T` reports
    `working`.
1. Given the same task, when the POST carries `Mcp-Name` `T`, then the request is answered as FR-12,
    FR-17 or FR-18 state.
1. Given a `taskId` of `7`, then the response is the same 400 with `-32020`.

**Source:** D-87; D-88; [R-4](#references), Streamable HTTP: Routing Headers; TDS-001 FR-40, FR-138;
`src/draive/mcp/http.py:114-123`, `694-705`, `816-824` and `tests/test_mcp_tasks_server.py:889-921`
at 24bc06a.

**Depends on:** TDS-001 FR-40, FR-138

### FR-27 — Task key

**Statement:** Constructing an `MCPServer` MUST raise `ValueError`, without the key in its message,
when `tasks.key` holds fewer than 32 bytes.

**Rationale:** RFC 2104: a key of "less than L bytes is strongly discouraged as it would decrease
the security strength of the function", and L is 32 bytes for SHA-256 ([R-21](#references)); a
security policy haiway does not enforce, so code rule 3 allows the check. Entropy is A-6.

**Acceptance:**

1. Given a 31-byte key, then the constructor raises `ValueError` whose message does not contain the
    key.
1. Given a 32-byte key, then the server is constructed and `repr(tasks)` shows the key as
    `<redacted>`.

**Source:** D-10; D-57; [R-21](#references); `haiway/types/sensitive.py:17-22`, `53-56`.

**Depends on:** TDS-001 FR-155

### FR-17 — `tasks/update`

**Statement:** The server MUST answer a `tasks/update` for a task FR-16 finds with an empty result,
ignoring its `inputResponses` and leaving the task unchanged.

**Rationale:** D-39. "On success, the server MUST acknowledge the request with an empty result", and
a server "SHOULD ignore any `inputResponses` responses mapped to a key that is not currently
outstanding for the task" ([R-4](#references), per WebExplorer at `09781e8`); a draive task never
has an outstanding key (FR-6).

**Acceptance:**

1. Given a working task, when `tasks/update` carries its ID and any `inputResponses`, then the
    result is `{"resultType": "complete"}` with `_meta` only, and the next `tasks/get` reports the
    same status and `lastUpdatedAt` as before.
1. Given an unknown task ID, then the answer is FR-16's error.

**Source:** D-39; [R-4](#references), `tasks/update`; FR-6.

**Depends on:** FR-16

### FR-18 — `tasks/cancel`

**Statement:** For a task FR-16 finds, the server MUST call `Jobs.cancel` for its job and answer
with an empty result, whatever the job's status.

**Rationale:** D-17; the extension requires an empty acknowledgement ([R-4](#references)); haiway
leaves a settled job unchanged and is idempotent (`access.py:376-415`), and the extension leaves a
terminal task's cancellation unspecified.

**Acceptance:**

1. Given a working task, when `tasks/cancel` is sent, then the result is empty and the next
    `tasks/get` reports `cancelled`.
1. Given a completed task, then the result is empty and `tasks/get` still reports `completed` with
    its result.
1. Given a task cancelled already, then a second `tasks/cancel` gets an empty result.

**Source:** D-17; [R-4](#references), Cancellation; `access.py:376-415`.

**Depends on:** FR-16

### FR-28 — Cooperative cancellation

**Statement:** The server MUST leave the running tool of a cancelled task to run to its end or its
time limit, without cancelling its asyncio task.

**Rationale:** D-17. haiway does not stop the running attempt, discards its late result and lets the
job read `Jobs.cancel_requested()` through FR-60 (`access.py:384-389`, `417-443`); the documentation
tells tool authors so (FR-51). Until the tool ends, its run holds a place of the jobs runtime's
`concurrency_limit`, a known limitation the user kept and had documented (D-92, resolving
[OQ-22](#oq-22--concurrency-held-by-cancelled-task-runs); FR-51).

**Acceptance:**

1. Given a task tool that records each of 20 ticks of 10 ms, when its task is cancelled after the
    5th, then it records all 20 and `tasks/get` reports `cancelled`.
1. Given a task tool polling `MCPServerTasks.cancel_requested()` every 10 ms, when its task is
    cancelled with `tasks/cancel`, then it reads `True` within 3 s of the `tasks/cancel` being
    sent, while it still runs.

**Source:** D-17; `access.py:376-452`; `test_task_tool_reads_its_cancellation_while_it_runs`
(`tests/test_mcp_tasks_server.py:1077-1102` at d5c48ac), whose 3 s bound replaced 100 ms
(2026-12-18, round 16).

### FR-19 — Task TTL

**Statement:** The server MUST send `ttlMs` `null` on every task it reports.

**Rationale:** D-22: tasks are unlimited; a task is answered as long as the store holds its job, and
an evicted or deleted job answers as unknown (FR-16).

**Acceptance:**

1. Every `CreateTaskResult` and `tasks/get` result of a draive server carries `"ttlMs": null`.

**Source:** D-22; [R-6](#references).

### FR-20 — Poll interval

**Statement:** The server MUST send on every task it reports `pollIntervalMs` equal to
`tasks.poll_interval` in milliseconds, rounded to the nearest integer.

**Rationale:** D-26 sends the hint on every task; D-31 sets its default to 1.0 s.

**Acceptance:**

1. Given the default configuration, then every `CreateTaskResult` and `tasks/get` result carries
    `"pollIntervalMs": 1000`.
1. Given `poll_interval=2.5`, then they carry `2500`.

**Source:** D-26; D-31; [R-6](#references).

### FR-63 — Poll interval range

**Statement:** Constructing an `MCPServer` MUST raise `ValueError` when `tasks.poll_interval` is not
finite or is below 0.001 seconds.

**Rationale:** `pollIntervalMs` is an integer number of milliseconds ([R-6](#references)), so a
shorter interval rounds to 0 and tells clients to poll without pause; a draive setting, so the
constructor checks it as TDS-001's settings are checked (derived).

**Acceptance:**

1. Given `poll_interval` `0.0005`, `-1.0` or `float("inf")`, then the constructor raises
    `ValueError`; given `0.001`, it constructs and sends `pollIntervalMs` `1`.

**Source:** [R-6](#references); TDS-001 [Settings](TDS-001-mcp-core.md#settings).

**Depends on:** TDS-001 FR-155

### FR-21 — Failed jobs

**Statement:** The server MUST report a job whose status is `failed` as a task with status `failed`
and `error` `{"code": -32603, "message": "Internal error"}`.

**Rationale:** haiway keeps only an exception type name for a failed job (`types.py:134-163`); the
failure is a server failure (TDS-001 FR-147).

**Acceptance:**

1. Given a task tool running past the job's time limit, then `tasks/get` reports `failed` with
    `-32603` `Internal error`.

**Source:** D-3; TDS-001 FR-147; `access.py:228-235`.

### FR-22 — Time limit and retries

**Statement:** The task job MUST be registered without `time_limit`, `retry_limit`, `retry_delay` or
`retry_catching`, so that haiway's defaults apply: 3600 s per try and no retry.

**Rationale:** D-21. The job body never raises for a handler failure (FR-10), so only a try past its
time limit, an undecodable argument, a crash or an exception raised by the host's job observability
preparer fails the job (`access.py:105-106`, `228-255`; `executor.py:684-693`), and FR-21 reports
it.

**Acceptance:**

1. The `Jobs.register` call of the tasks module passes `name="draive.mcp.tasks"` and no other
    keyword argument (code inspection).

**Source:** D-21; `access.py:185-292`; A-2. D-70.

### FR-23 — Restarts and several instances

**Statement:** A host of a server with `tasks` whose jobs runtime has a concurrency limit above 0
MUST run the pending task jobs of its server from its store, whichever host or earlier process
created them.

**Rationale:** Workers are hosts of the same server sharing a store (A-3); haiway runs any pending
job of a registered name from the shared store, and gives back tries a stopping runtime interrupted
(`access.py:51-63`, `98-100`), and the job finds the serving state in the worker's context (FR-68).
A host spawning only takes `jobs_concurrency_limit=0` (`starlette/context.py:108-111`).

**Acceptance:**

1. Given two hosts of servers `s` sharing a store, a web host with `jobs_concurrency_limit=0` and a
    worker host with `1` whose lifespan is entered without serving requests, when a client creates
    a task through the web host, then the worker runs it and `tasks/get` through the web host
    reports `completed`.
1. Given a `PostgresJobStore`, when a host's lifespan exits while a task tool runs and a new host of
    the server is entered on that store, then the tool runs again from the start and the task
    completes.

**Source:** D-46; `access.py:51-63`, `98-100`; `postgres/jobs.py:647-690`;
`starlette/context.py:108-111`.

**Depends on:** FR-68, TDS-001 FR-131

### FR-24 — Jobs runtime (withdrawn)

Withdrawn by D-46: the host provides the jobs runtime and binds it around every request (TDS-001
FR-131, FR-137, FR-161); FR-3 spawns on it.

### FR-58 — Lifespan exit with tasks (withdrawn)

Withdrawn by D-46 and D-54: the host exits its own jobs runtime, and the server claims no bound on
it (TDS-001 FR-158 withdrawn).

### FR-54 — Claims limited to the server's job name (withdrawn)

Withdrawn by D-46 and D-47: the host's runtime claims every job of its store, and a task run for
another server fails (FR-71); one jobs store per MCP server (FR-51).

### FR-55 — Task creation failures

**Statement:** When `Jobs.spawn` or the summary read after it fails, the server MUST answer the
`tools/call` with `-32603` `Internal error`, return no task, cancel with `Jobs.cancel` the job
`Jobs.spawn` stored before a failed summary read, and log each failure with the server name and the
exception type only, adding the job ID and never a task ID when that `Jobs.cancel` fails.

**Rationale:** TDS-001 FR-147 and FR-72; `Jobs.spawn` raises `JobContentRejected`, `ValidationError`
or a store error, and `JobsMissing` when no runtime is bound (`access.py:326-342`), as in a host
without a jobs runtime or a request whose binding was entered after the runtime began to exit
(`access.py:468-470`). A job stored before a failed summary read would run its tool with no task ID
delivered, so nobody could read or cancel it; the server cancels it (D-90), and a pending job is
then never claimed (haiway `context/jobs/access.py:394-400` at 0.74.2). A failing `Jobs.cancel`
leaves that job to run (see [Failure modes](#failure-modes)); its log record names the job ID, which
reaches no task without its tag (D-10, D-19), and not the exception's message
(`src/draive/mcp/tasks/server.py:257-265`, `285-321` at 17f2f2f).

**Acceptance:**

1. Given a store whose `record` raises `JobContentRejected`, when a declaring client calls a task
    tool with argument `"secret-value"`, then the error is `-32603` and no log record contains
    `secret-value`.
1. Given a store whose `query` raises `RuntimeError`, then the error is `-32603`.
1. Given a host context without a jobs runtime, when a declaring client calls a task tool, then the
    error is `-32603`.
1. Given a jobs runtime that claims nothing (`concurrency_limit=0`) over a store whose `query`
    raises `RuntimeError`, when a declaring client calls a task tool, then the error is `-32603`
    and the store holds one job, whose status is `cancelled`.
1. Given the same runtime over a store whose `query` raises `RuntimeError` and whose `cancel` raises
    `RuntimeError("cancel failed")`, when a declaring client calls a task tool, then the error is
    `-32603`, a log record contains `failed cancelling the unanswered job`, and no log record
    contains `cancel failed`.

**Source:** TDS-001 FR-72, FR-147; `access.py:326-342`, `468-470`. D-90;
`src/draive/mcp/tasks/server.py:257-265`, `285-321` and `tests/test_mcp_tasks_server.py:1205-1249`
at 17f2f2f; haiway `context/jobs/access.py:394-400` at 0.74.2.

### FR-25 — Task subscriptions from non-declaring clients

**Statement:** The derived tasks extension MUST list `taskIds` in its `subscription_members`, so
that a `subscriptions/listen` whose filter holds `taskIds` from a non-declaring client is answered
with `-32021`.

**Rationale:** The extension requires `-32021` for such a request ([R-4](#references), Protocol
Errors), which D-48 keeps; the core answers it for a member an extension with `unsupported="reject"`
lists (TDS-001 FR-167). A declaring client's subscription is FR-59.

**Acceptance:**

1. Given a non-declaring client, when it sends `subscriptions/listen` with `notifications`
    `{"taskIds": ["T"]}`, then the error is `-32021`.

**Source:** [R-4](#references); D-48; TDS-001 FR-167.

**Depends on:** TDS-001 FR-167

### FR-59 — Task status notifications

**Statement:** The server MUST acknowledge a declaring client's `subscriptions/listen` whose filter
holds `taskIds` with `notifications` `{}`, end it at once as TDS-001 FR-25 ends every subscription,
and send no `notifications/tasks`.

**Rationale:** D-27, polling only, and D-48: the acknowledgement lists the notification types the
server agrees to honor and omits the others ([R-8](#references), `subscriptions.mdx:61-62`), and a
server ending a subscription on its own initiative answers it with a completion result before
closing the stream (`subscriptions.mdx:130-132`; TDS-001 FR-25, FR-26).

**Acceptance:**

1. Given a declaring client subscribing with the `taskIds` of a working task, then the
    acknowledgement carries `notifications` `{}`, the completion result and
    `notifications/cancelled` follow and the stream ends, and no `notifications/tasks` is sent.

**Source:** D-27; D-48; [R-4](#references), Push; [R-8](#references), `subscriptions.mdx:61-62`,
`130-132`; TDS-001 FR-25, FR-26.

**Depends on:** TDS-001 FR-25, FR-26, FR-167

### FR-26 — Server logs

**Statement:** The server's tasks code MUST NOT put a task ID, a task tag, the task key, a tool
argument, a tool result or a principal into a log record, a metric attribute or an exception
message, naming a task by its job ID where it names one.

**Rationale:** D-10 and D-19: job IDs appear in haiway's logs and are harmless without the tag; a
task ID is a bearer token. TDS-001 FR-72 keeps payloads out of logs; FR-73 records `tasks/*` as any
method (D-22), so no task metric is added. A job body cannot read its job ID through the public
interface of haiway 0.73.1 or 0.74.0, so until [RQ-H-6](#rq-h-6--identifier-of-the-running-job)
ships in a haiway release draive pins, a failed task run's record names the server name and the
error type without the job ID (`src/draive/mcp/tasks/server.py:145-151` at a222775), the interim
state of D-74, and acceptance 2 waits on RQ-H-6.

**Acceptance:**

1. Given a task created with argument `"secret-value"`, a failing tool, a `tasks/get` and a
    `tasks/cancel`, then no log record contains the task ID, `secret-value` or the key in hex or
    base64.
1. Given a job body logging a failure, then the record names the job ID.

**Source:** D-10; D-19; TDS-001 FR-72, FR-73. D-74.

**Depends on:** [RQ-H-6](#rq-h-6--identifier-of-the-running-job)

### FR-56 — Observability of task runs

**Statement:** Each run of the task job MUST open the scope its tool runs in without an
observability of its own, so that the tool records through the observability of the try's scope: for
a `ServerContext` host the observability that `ServerContext` was given, for the tools bridge the
observability of the agent's captured context.

**Rationale:** D-46: task observability comes from the host. haiway runs each try in
`ctx.scope(<job name>, kind="consumer")` linked to the scope that spawned the job
(`executor.py:701`), with the observability its runtime's preparer returns, or without one of its
own when the runtime has no preparer (`executor.py:683-703`; `context/jobs/access.py:101-108`); a
scope opened without an observability reuses the current backend
(`context/observability.py:965-991`), so the scope of this requirement records through the try's. A
`ServerContext` host's lifespan enters its runtime with a preparer of the observability it was
given, resolved for each try with `traceparent=None` and `tracestate=None`
(`starlette/context.py:214-218`, `283-337`), so task runs record through that observability whether
or not the ASGI server runs inside a `ctx.scope` (haiway 0.73.0,
[RQ-H-4](#rq-h-4--job-tries-within-the-applications-observability), D-69). The tools bridge enters
its runtime without a preparer in the agent's captured context (TDS-001 FR-161), so its tries record
through the agent's observability. The documentation says so (FR-51).

**Acceptance:**

1. Given an agent run under a test observability and a task tool logging through `ctx.log_info` on
    the bridge, then the test observability receives the record.
1. Given a `ServerContext(observability=<a test observability T>)` host run by an ASGI server
    outside any haiway scope or inside
    `ctx.scope("app", observability=<another test observability>)`, when a task tool logs through
    `ctx.log_info`, then T receives the record.

**Source:** D-46; D-65; TDS-001 FR-161; `context/observability.py:965-991`;
`context/jobs/access.py:101-108`; `executor.py:683-703`; `starlette/context.py:214-218`, `283-337`.
D-66; D-68; D-69.

**Depends on:** FR-11

### FR-57 — Explicit tasks extension (withdrawn)

Withdrawn by D-49: `MCPServer` takes no explicit extensions (TDS-001 D-72), so it derives the only
tasks extension (TDS-001 FR-156).

### FR-30 — Client declaration

**Statement:** The private `MCPClientExtension` that `MCPTasksClient` carries MUST have identifier
`io.modelcontextprotocol/tasks`, settings `{}`, `unsupported="core"` and the completion of FR-31 for
`resultType` `"task"`.

**Rationale:** Declaring is opt-in (D-4): a client declares the extension only when built with
`extensions=(MCPTasksClient,)` (TDS-001 FR-173; D-55), and the extension type is private (D-49). A
server not declaring the extension never answers with a task, so the client falls back to the core
and stops declaring the extension after discovery (TDS-001 FR-150).

**Acceptance:**

1. Given `MCPClient.streamable_http(url=u, extensions=(MCPTasksClient,))` and a server declaring the
    extension, then every request's `clientCapabilities.extensions` maps
    `io.modelcontextprotocol/tasks` to `{}`.
1. Given the same client and a server not declaring the extension, then entering succeeds and the
    requests after `server/discover` do not declare it.

**Source:** D-4; D-49; D-55; TDS-001 FR-68, FR-86, FR-150, FR-173.

**Depends on:** TDS-001 FR-150, FR-173

### FR-72 — Client wrapper construction

**Statement:** `MCPTasksClient(client)` MUST raise `ValueError`, sending nothing, when `client` was
not built with `MCPTasksClient` among its `extensions`.

**Rationale:** D-50 and D-55: the wrapper owns its extension declaration, so a wrapper over a client
lacking it cannot be built; TDS-001 FR-173 gives the wrapper the private check.

**Acceptance:**

1. Given `MCPClient.streamable_http(url=u)`, then `MCPTasksClient(client)` raises `ValueError` and
    the server receives no request.
1. Given `MCPClient.streamable_http(url=u, extensions=(MCPTasksClient,))`, then
    `MCPTasksClient(client)` is built.

**Source:** D-50; D-55; TDS-001 FR-173.

**Depends on:** TDS-001 FR-173

### FR-31 — Completing a task result

**Statement:** The completion of `resultType` `"task"` MUST return, sending no request, a complete
`tools/call` result with `isError` `false` and one text block holding the
[Handle text](#handle-text) for the client, the called tool and the task.

**Rationale:** D-11 returns the handle to the model at once; derived from TDS-001 FR-86 and FR-146,
which route every task result of `MCPClient.request` through the completion. `start` reads the
created task through the raw-result request instead (FR-73).

**Acceptance:**

1. Given client `srv` and a server answering a call of tool `t` with task `T` `working`, when the
    remote tool is called, then it returns
    `Task T of tool t on MCP server srv is working. Call mcp_task_status with server "srv", tool "t" and task_id "T" to read its status and result, or mcp_task_cancel with server "srv" and task_id "T" to cancel it.`
    and the server receives no `tasks/get`.

**Source:** D-11; TDS-001 FR-86.

**Depends on:** TDS-001 FR-86, FR-165

### FR-45 — Tasks and the model

**Statement:** A remote tool whose call the server answers with a task MUST end with a tool response
of status `"success"` holding the handle text of FR-31.

**Rationale:** D-11; the model continues its turn with the handle and polls the status tool.

**Acceptance:**

1. Given an agent with a remote task tool and the status tool, when the model calls the task tool,
    then the `ModelToolResponse` has status `success` and the handle text as content.

**Source:** D-11.

**Depends on:** FR-31

### FR-40 — Task handle API

**Statement:** `MCPTasksClient.start`, `get` and `cancel` MUST each send exactly one request through
the wrapped client (`tools/call`, `tasks/get`, `tasks/cancel`), besides the `tools/list` listing of
FR-73 that `start` sends before it and the retries of input-required results that TDS-001 FR-28
makes, and keep no task state between calls.

**Rationale:** D-12: callers start, read and cancel tasks and resume them by the task ID they
persisted, through any entered client of the same server.

**Acceptance:**

1. Given a server answering a call of `t` with a task, when `start("t", {})` is awaited, then it
    returns an `MCPTaskCreated` with that task's ID.
1. Given that ID and a new `MCPClient` built with the extension and entered on the same server, when
    `get(ID)` is awaited, then it returns the task's current `MCPTask`.
1. When `cancel(ID)` is awaited, then the server receives one `tasks/cancel` with that ID.

**Source:** D-12; D-81; [R-4](#references), Clients.

**Depends on:** FR-73

### FR-74 — Task requests named by their task

**Statement:** Each `tasks/get` and `tasks/cancel` that `MCPTasksClient` sends, those of `get`,
`wait`, `cancel` and of the status and cancel tools included, MUST carry `Mcp-Name` equal to its
`taskId`, encoded as TDS-001 FR-37 states.

**Rationale:** D-87: the extension requires the header ("the client MUST set the `Mcp-Name` header
to the value of `params.taskId`", [R-4](#references), `tasks.md:511`), and servers that enforce it
reject task requests without it. The tasks client sends both methods through the wrapped client's
`request` (`src/draive/mcp/tasks/client.py:340`, `392-399` at 24bc06a), whose HTTP transport names
every request by the table of TDS-001 FR-37 (`src/draive/mcp/http.py:114-123`, `1121-1145` at
24bc06a, TDS-001 D-131). The tasks client sends no `tasks/update` (`src/draive/mcp/tasks/` at
24bc06a has no such request).

**Acceptance:**

1. Given an entered client with the extension and a task ID `T`, when `get(T)` is awaited, then the
    `tasks/get` POST carries `Mcp-Name` `T`.
1. When `cancel(T)` is awaited, then the `tasks/cancel` POST carries `Mcp-Name` `T`.
1. Given a server answering the first `tasks/get` of `T` with `working` and the second with
    `completed`, when `wait(T, tool="t", timeout=5)` is awaited, then both `tasks/get` POSTs carry
    `Mcp-Name` `T`.

**Source:** D-87; [R-4](#references), Streamable HTTP: Routing Headers; TDS-001 FR-37;
`src/draive/mcp/tasks/client.py:340`, `392-399`, `src/draive/mcp/http.py:114-123`, `1121-1145` and
`tests/test_mcp_transport.py:430-463` at 24bc06a.

**Depends on:** TDS-001 FR-37

### FR-73 — Result of `start`

**Statement:** `MCPTasksClient.start` MUST send at most one `tools/list` listing, with its pages,
and then one `tools/call` through the raw-result request of TDS-001 FR-171, the listing only when
the client's cached tool listing (TDS-001 FR-17) is empty or expired, the `tools/call` with the
`Mcp-Param-<name>` headers of TDS-001 FR-38 for the called tool as that listing describes it and
with no such header when the tool is absent from the listing, a tool the server lists but the client
leaves out under TDS-001 FR-38 or FR-59 counting as absent, and return an `MCPTaskCreated` for
`resultType` `"task"`, the output of TDS-001 FR-166's conversion for `"complete"` or an absent
`resultType`, and raise `MCPInvalidMessage` for any other `resultType`.

**Rationale:** D-52: `start` decodes `resultType` itself, without the completion of FR-31, which
would return the handle text. An unrecognized `resultType` is invalid as TDS-001 FR-11 treats it
(derived); input-required results are retried inside the raw-result request (TDS-001 FR-171). D-81:
the headers need the tool's `inputSchema`, which only the listing carries; a tool absent from it,
one TDS-001 FR-38 leaves out included, gets no header. D-82: a tool left out because its
`inputSchema` can not be translated (TDS-001 FR-59) counts as not listed; a tool FR-59 leaves out
for a limit of TDS-001 FR-75 or FR-186 is skipped by the same rule (derived from D-82: the client
keeps no schema of any skipped tool, `src/draive/mcp/client.py:808-825` at 2601347). The raw-result
request takes the headers through its private `headers` keyword (TDS-001 FR-171, TDS-001 D-128).

**Acceptance:**

1. Given a server answering a call of `t` with task `T` `working`, then `start("t", {})` returns an
    `MCPTaskCreated` with ID `T`, and the server receives no `tasks/get`.
1. Given a server answering at once with text `ok`, then `start` returns content with the text `ok`;
    with `isError: true` and text `bad`, it raises the `ToolError` of TDS-001 FR-60.
1. Given a server answering with `resultType` `"other"`, then `start` raises `MCPInvalidMessage`.
1. Given two concurrent `start` calls on one client answered with tasks `T1` and `T2`, then each
    returns its own task.
1. Given a server listing tool `t` with property `region` annotated `"x-mcp-header": "Region"`, when
    `start("t", {"region": "us-west1"})` is awaited, then the `tools/call` POST has
    `Mcp-Param-Region: us-west1`.
1. Given an entered client with no cached tool listing, when `start("t", {})` is awaited, then the
    server receives at most one `tools/list` listing, its pages included, before the `tools/call`;
    given a listing that `tools_fetch` received and whose `ttlMs` has not passed, then the server
    receives no `tools/list`.
1. Given a server whose listing has no tool `u`, when `start("u", {"region": "us-west1"})` is
    awaited, then the server receives the `tools/call` with no header starting with `Mcp-Param-`.
1. Given a server listing tool `v` whose `inputSchema` has property `region` annotated
    `"x-mcp-header": "Region"` and property `p` with `"$ref": "https://example.com/s"`, which the
    client can not translate (TDS-001 FR-59), when `start("v", {"region": "us-west1"})` is awaited,
    then the server receives the `tools/call` with no header starting with `Mcp-Param-`.

**Source:** D-52; D-81; D-82; TDS-001 FR-11, FR-17, FR-38, FR-59, FR-166, FR-171.

**Depends on:** TDS-001 FR-38, FR-166, FR-171

### FR-48 — Reading a task's result (withdrawn)

Withdrawn by D-52: `MCPTasksClient.result` is dropped; `get` returns the task with its raw `result`
(FR-40) and `wait` the converted one (FR-62).

### FR-32 — Completed tasks

**Statement:** The status tool and `MCPTasksClient.wait` MUST convert the `result` of a completed
task with the result conversion of TDS-001 FR-166 for the tool they are given.

**Rationale:** The task's `result` is the result of the underlying `tools/call`
([R-6](#references)); D-20 gives the tool's name with every read, so the result behaves as a direct
call's (D-3): no `outputSchema` check (TDS-001 D-105), `isError` to `ToolError`, artifacts of the
tool's category (TDS-001 FR-59, FR-60, FR-61, FR-145, TDS-001 D-67).

**Acceptance:**

1. Given a completed task of tool `t` with text `ok`, when the status tool reads it with tool `t`,
    then it returns `ok`.
1. Given `isError: true` with text `bad`, then it raises `ToolError` with text
    `Remote tool t failed: bad`.
1. Given `t` listed with an `outputSchema` requiring `a` and a result whose `structuredContent` is
    `{}`, then the output is an artifact of category `t` and no error is raised (TDS-001 D-105).
1. Given `structuredContent` `{"a": 1}`, then the output is an artifact of category `t`.

**Source:** [R-6](#references); D-3; D-20; TDS-001 FR-59, FR-60, FR-166, TDS-001 D-67.

**Depends on:** TDS-001 FR-166

### FR-33 — Failed tasks

**Statement:** The status tool MUST raise `ToolError` with text
`Remote task failed with error <code>` for a task in status `failed`.

**Rationale:** The failure reaches the model (D-3); a JSON-RPC error's message is not shown, as
TDS-001 FR-60 keeps protocol errors to their type (derived).

**Acceptance:**

1. Given a failed task with error `-32603`, then the status tool raises `ToolError` with text
    `Remote task failed with error -32603`.

**Source:** D-3; TDS-001 FR-60.

### FR-34 — Cancelled tasks

**Statement:** The status tool MUST raise `ToolError` with text `Remote task was cancelled` for a
task in status `cancelled`.

**Rationale:** A cancelled task has no result ([R-6](#references)); the model sees why (D-3).

**Acceptance:**

1. Given a cancelled task, then the status tool raises `ToolError` with that text.

**Source:** D-3; [R-6](#references).

### FR-35 — Input-required tasks

**Statement:** `MCPTasksClient.get` MUST raise `MCPInvalidMessage`, sending nothing further, for a
task in status `input_required`.

**Rationale:** The client declares no input kinds (D-2), as TDS-001 FR-29 treats undeclared input
requests.

**Acceptance:**

1. Given a server answering `tasks/get` with `input_required`, then `get` raises `MCPInvalidMessage`
    and the server receives no further request.

**Source:** D-2; TDS-001 FR-29.

### FR-36 — Caller cancellation (withdrawn)

Withdrawn in round 2: under D-11 the client never polls on its own, so cancelling a caller cancels
one request, which TDS-001 FR-21 covers; `tasks/cancel` is sent only by `cancel` (FR-40).

### FR-37 — Wait bound

**Statement:** `MCPTasksClient.wait` MUST raise `MCPTimeout` with method `tasks/get` and the given
`timeout` once `timeout` seconds passed without a terminal status, sending no `tasks/cancel`.

**Rationale:** D-24 adds the helper; D-33 sets the default 3600 s and leaves the task running, as
haiway's own wait does.

**Acceptance:**

1. Given a task that stays working and `timeout=0.3`, then `wait` raises `MCPTimeout` within 0.3 s
    plus one poll, and the server receives no `tasks/cancel`.
1. Given no `timeout`, then the bound is 3600 s (signature).

**Source:** D-24; D-33; `runtime.py:398-447`; D-93 (`src/draive/mcp/extensions.py:384-406`,
`src/draive/mcp/tasks/client.py:285-286` at f9882999).

### FR-38 — Failed polls

**Statement:** `MCPTasksClient.wait` MUST end at the first failed `tasks/get` by raising that
failure, without retrying it and without sending `tasks/cancel`.

**Rationale:** D-34: each request already has its timeout and authentication retry (TDS-001 FR-20,
FR-123).

**Acceptance:**

1. Given a server answering the second `tasks/get` with HTTP 503, then `wait` raises the
    `MCPHTTPError` of that answer and sends no third request.
1. Given a server answering `-32602`, then `wait` raises `MCPProtocolError` with code `-32602`.

**Source:** D-34; TDS-001 FR-20, FR-89, FR-123.

### FR-39 — Poll cadence

**Statement:** Between two `tasks/get` of one task, `MCPTasksClient.wait` MUST sleep the task's last
`pollIntervalMs` when it is above 0, and 1.0 s otherwise.

**Rationale:** Clients SHOULD honor `pollIntervalMs` ([R-4](#references)); D-32 sets the interval
without a usable one. The first `tasks/get` is sent at once.

**Acceptance:**

1. Given a task reporting `pollIntervalMs` `200` that completes on the third read, then the reads
    arrive at about 0 ms, 200 ms and 400 ms (± 50 ms).
1. Given a task without `pollIntervalMs`, or with `0`, then consecutive reads are 1.0 s (± 0.05 s)
    apart.

**Source:** D-32; [R-4](#references), Polling.

### FR-62 — Wait outcomes

**Statement:** `MCPTasksClient.wait` MUST end at the first terminal status by returning the result
FR-32 converts for `completed`, raising `MCPProtocolError` with the task's error code, message and
data for `failed`, and raising `MCPTaskCancelled` for `cancelled`.

**Rationale:** D-24 and D-12; failures stay typed for applications (TDS-001 FR-71), and no exception
of TDS-001 means a cancelled task. The mapping lived in `MCPTasksClient.result` until D-52.

**Acceptance:**

1. Given a task completing with text `ok` on the second read, then `wait(ID, tool="t")` returns
    content with `ok` after two reads.
1. Given a task failing with error `-32603`, then `wait` raises `MCPProtocolError` with code
    `-32603`.
1. Given a task cancelled while waited for, then `wait` raises `MCPTaskCancelled`.
1. Given `input_required`, then `wait` raises `MCPInvalidMessage` (FR-35).

**Source:** D-12; D-24; D-52; TDS-001 FR-71.

**Depends on:** FR-32, FR-35

### FR-64 — Wait arguments

**Statement:** `MCPTasksClient.wait` MUST raise `ValueError` before sending any request when
`timeout` is not finite or not above 0.

**Rationale:** A non-positive timeout cannot bound a wait; haiway refuses such intervals in its own
wait the same way (`runtime.py:436-440`); derived.

**Acceptance:**

1. Given `timeout` `0`, `-1.0` or `float("nan")`, then `ValueError` is raised and nothing is sent.

**Source:** `runtime.py:436-440`.

### FR-66 — Input-required tasks in the status tool

**Statement:** For a task in status `input_required`, the status tool MUST raise `ToolError` with
text `Remote task is waiting for input this client cannot provide`.

**Rationale:** The model sees why the task cannot go on (D-3, D-44); the client declares no input
kinds (D-2, FR-35).

**Acceptance:**

1. Given a server answering `tasks/get` with `input_required`, then the status tool raises
    `ToolError` with that text and sends no further request.

**Source:** D-2; D-3; D-44.

**Depends on:** FR-44

### FR-67 — Created task for `start` (withdrawn)

Withdrawn by D-52: `start` reads the created task through the raw-result request of TDS-001 FR-171
(FR-73), so neither `_MCPTaskStarting` nor a completion takes part.

### FR-41 — Client logs

**Statement:** The client's tasks code MUST NOT put a task ID, a tool argument or a task result into
a log record, a metric attribute, an exception message or a `ToolError` text.

**Rationale:** A task ID is a bearer token (D-10); `ToolError` texts are logged by the toolbox
(`src/draive/tools/toolbox.py:717`). The handle text is a tool result, which is not logged (TDS-001
FR-72).

**Acceptance:**

1. Given the status tool reading an unknown, a failed and a cancelled task, then no log record and
    no `ToolError` text contains the task ID.

**Source:** D-10; TDS-001 FR-72.

### FR-42 — Status tool

**Statement:** For a task in status `working`, the status tool MUST return the text
`Task is working`, followed by ` (<statusMessage>)` when the task has one, then `.`, then
` Check again in <pollIntervalMs> ms.` when it has that field, after one `tasks/get` through the
client its `server` argument names.

**Rationale:** D-11: the model polls with this tool; `statusMessage` "MAY be exposed to the end-user
or model" and clients SHOULD honor `pollIntervalMs` ([R-4](#references)); the parentheses keep a
status message apart from the sentences around it (D-44).

**Acceptance:**

1. Given a working task without either field, then the tool returns `Task is working.`.
1. Given `statusMessage` `Indexing` and `pollIntervalMs` `2000`, then it returns
    `Task is working (Indexing). Check again in 2000 ms.`.

**Source:** D-11; D-44; [R-4](#references), Clients, Polling.

**Depends on:** FR-44

### FR-44 — Tasks tools provider

**Statement:** `MCPTasksClient.tools(*clients)` MUST return a `ToolsProvider` loading the tool
`mcp_task_status` with the required string parameters `server`, `tool` and `task_id`, and the tool
`mcp_task_cancel` with the required string parameters `server` and `task_id`, and raise `ValueError`
for no client or two clients with one identifier.

**Rationale:** D-11, D-20 and D-25; the parameters are those the handle text names (FR-31); routing
by client identifier keeps a task ID from reaching another server (D-10). Cancelling needs no tool
name.

**Acceptance:**

1. Given clients `a` and `b`, then the provider loads exactly `mcp_task_status` (parameters
    `server`, `tool`, `task_id`) and `mcp_task_cancel` (parameters `server`, `task_id`), all
    required strings.
1. Given no client, or two clients named `a`, then `tools` raises `ValueError`.

**Source:** D-10; D-11; D-20; D-25.

### FR-47 — Failures of the tasks tools

**Statement:** The status and cancel tools MUST raise `ToolError` with text
`Unknown MCP server: <server>` for a `server` naming none of their clients, and with text
`Task is unknown or expired on MCP server <server>` when the server answers `-32602`, letting other
failures propagate.

**Rationale:** Model-visible failures (D-3) without the task ID (FR-41); `-32602` means an unknown
task ([R-4](#references)), which an evicted job also is (FR-16).

**Acceptance:**

1. Given `server` `z` and clients `a`, `b`, then each tool raises `ToolError`
    `Unknown MCP server: z` and nothing is sent.
1. Given server `a` answering `-32602`, then each tool raises `ToolError`
    `Task is unknown or expired on MCP server a`.

**Source:** D-3; [R-4](#references), Protocol Errors; D-93 (`src/draive/mcp/extensions.py:409-430`
at f9882999).

**Depends on:** FR-41

### FR-43 — Cancel tool

**Statement:** The cancel tool MUST send one `tasks/cancel` through the client its `server` argument
names and return the text `Cancellation requested.`.

**Rationale:** D-25. The extension does not guarantee a transition to `cancelled`
([R-4](#references)), so the text claims only the request; a draive server reports `cancelled` at
once (FR-18).

**Acceptance:**

1. Given clients `a` and `b`, when the model calls `mcp_task_cancel` with server `a` and a task ID,
    then server `a` receives one `tasks/cancel` with that ID, `b` receives nothing, and the tool
    returns `Cancellation requested.`.

**Source:** D-25; [R-4](#references), Cancellation.

**Depends on:** FR-44

### FR-46 — Claude Code bridge

**Statement:** Once the live check of FR-61 has passed, the tools bridge MUST serve tasks as TDS-001
FR-160 and FR-161 construct them: a new `MCPServerTasks(key=secrets.token_bytes(32))` for each run,
task jobs on the run's own jobs runtime over an `InMemoryJobsStore` entered in the context captured
when the bridge was entered, and `_ClaudeCodeBridgePrincipal` of TDS-001 FR-115 as the principal
class every task run decodes. The run's jobs runtime MUST serve only the bridge's own task handling:
the tasks extension spawns, reads and cancels the run's tasks on it through `MCPTasksJobs`, while a
tool served through the bridge sees the jobs runtime bound in the context the bridge was entered in,
in a request directly and in a task run through `MCPTaskToolsJobs` entered around the tool, and sees
none in a request when that context binds none (D-85). A task run when that context binds none is
outside this requirement: it sees the run's jobs runtime, a limitation D-86 documents (FR-51)
instead of fixing.

**Rationale:** D-28: an in-memory store and a random key per run, so task IDs die with the run; the
key meets FR-27. The bridge is its own host (D-46): its runtime's context holds the agent's state
and observability and the serving state, so task tools see them as the bridge's requests do (TDS-001
FR-136, FR-161). Its jobs runtime is the bridge's to hold its tasks, not the application's: a tool
that starts or reads the application's durable jobs inside a Claude Code run reaches the agent's
store (D-85). The bridge copies its request context before it enters its runtime and binds
`MCPTasksJobs` per request; it binds `MCPTaskToolsJobs` in the context its runtime is entered in,
which every task run copies (`src/draive/claude/_bridge.py:164-201`, `365-376`, `442`;
`src/draive/mcp/tasks/server.py:136`, `481-487`; `src/draive/mcp/tasks/types.py:170-190` at 17f2f2f;
haiway `context/jobs/access.py:454-481`, `runtime.py:267-317`, `executor.py:113-117`). Neither
haiway 0.73.1 nor 0.74.0 (`context/jobs/access.py:465-492` at 0.74.0) has a public way to bind the
absence of a runtime, so a task run of an agent without one sees the bridge's runtime, and the jobs
its tool starts end with the run; the user chose to document this (D-86). The principal class is
D-59's. Where Claude Code does not declare the extension, task tools run synchronously (FR-4). The
run's exit settles its task jobs as FR-77 states.

**Acceptance:**

1. Given an agent with a task tool, when a run starts, then the bridge's `server/discover` declares
    `io.modelcontextprotocol/tasks`.
1. Given a task tool reading a state bound around the agent, when a declaring client calls it
    through the bridge, then the completed task's result holds that state's value.
1. Given a task tool reading `ctx.state(_ClaudeCodeBridgePrincipal)`, when a declaring client calls
    it through the bridge, then the completed task's result shows the principal was read.
1. Given two runs, then a task ID of the first answers `-32602` on the second.
1. Given an agent inside a spawn-only `Jobs.scope` (`concurrency_limit=0`) holding one job, when a
    declaring client calls through the bridge a tool listing the jobs of the runtime it sees, and
    starts a task tool listing them with `MCPTasksClient.start` and waits for it, then both list
    exactly that job, and `start` returns `MCPTaskCreated`.
1. Given an agent bound to no jobs runtime, when a client calls through the bridge a tool listing
    the jobs of the runtime it sees, then the tool finds no jobs runtime (`Jobs.query` raises
    `JobsMissing`).

**Source:** D-28; D-46; D-59; TDS-001 FR-82, FR-115, FR-136, FR-160, FR-161. D-85;
`src/draive/claude/_bridge.py:164-201`, `365-376`, `442` at 17f2f2f. D-86. D-91.

**Depends on:** FR-61, TDS-001 FR-136, FR-160, FR-161

### FR-77 — Task jobs at the bridge's exit

**Statement:** On the run's exit, the tools bridge MUST, within the run's jobs runtime, alongside
the shutdown of uvicorn of TDS-001 FR-117 and for at most the `grace` that bounds that shutdown,
cancel with `Jobs.cancel` each task job of the run that is `pending` and wait for each one that is
`claimed` to settle, logging a failure of this settling with its exception type only.

**Rationale:** D-91. A pending task would otherwise start in a place a run frees during the grace,
only to be cancelled by the exit of the jobs runtime, and nothing reads the outcome of a task once
the run ends, its in-memory store and key going with it (FR-46, D-28). A claimed task gets the time
the calls in flight get, so a task tool ending within the grace completes as a tool call does
(TDS-001 FR-117). The bridge's `grace` is the agent's `stop_grace` (10 s by default), which uvicorn
takes as `timeout_graceful_shutdown`; the settling starts with uvicorn's shutdown and lists the
pending and claimed jobs with `Jobs.query` in pages of 100, cancels the pending ones and waits for
the claimed ones with `Job.wait`, within `asyncio.timeout(grace)`, and uvicorn's shutdown completes
only once the settling has ended (`src/draive/claude/_bridge.py:111-116`, `197`, `300-358`,
`src/draive/claude/agent.py:456`, `563`, `src/draive/claude/config.py:792` at 17f2f2f). A task job
still running when the grace ends is cancelled by the exit of the run's jobs runtime, which cancels
its running jobs at once and waits for them without a bound (haiway `context/jobs/access.py:62-70`
at 0.74.2; TDS-001 FR-161); a task tool that ignores that cancellation holds up the exit until it
ends ([Failure modes](#failure-modes)). The jobs are listed once, when the shutdown starts: a task a
call in flight creates after that listing, and a pending task the listing has not reached when the
grace ends or the settling fails, is not cancelled by it and can start in a freed place, until the
exit of the jobs runtime cancels it.

**Acceptance:**

1. Given a bridge with `grace=30` running two task tools that wait until released, both places of
    its jobs runtime taken, and holding a third task `pending`, when the run exits, then neither
    running tool is cancelled within 1 s; when the first is released, the pending task does not
    start within 1 s; when the second is released, the exit completes, both tools having finished
    and the pending one never started.
1. Given a bridge with `grace=0.1` running a task tool that waits without end, when the run exits,
    then the exit completes within 10 s and the tool receives `CancelledError`.

**Source:** D-91; TDS-001 FR-117, FR-161; `src/draive/claude/_bridge.py:111-116`, `197`, `300-358`
and `tests/test_claude_tools.py:1001-1045` at 17f2f2f; haiway `context/jobs/access.py:62-70`,
`394-400` at 0.74.2.

**Depends on:** FR-46, TDS-001 FR-117, TDS-001 FR-161

### FR-61 — Live check of tasks on the bridge

**Statement:** Before the tasks of FR-46 ship, a live check MUST pass in which a Claude Code run of
the pinned version, launched as draive launches it, calls a draive task tool through the bridge and
the model's answer uses the tool's output, with the version, the flags, the environment variables of
A-4, the path taken (task with `tasks/get` polls, or a synchronous call), whether the input stayed
open until the task settled, what the bridge did with tasks unsettled at the run's end, and how many
`subscriptions/listen` requests the bridge received during the run recorded in this document's
Unverified section.

**Rationale:** D-28, as TDS-002 FR-61; Claude Code takes tasks in draive's
`-p --input-format stream-json` runs only under conditions draive does not set, and does not follow
them once input closes ([R-17](#references); A-4, C-4). A draive server ends every subscription at
once (D-48; TDS-001 FR-25), and a client can resubscribe after a subscription ends, so the check
watches for Claude Code resubscribing in a loop. In the live probe of 2026-12-14 Claude Code 2.1.346
subscribed only to a server declaring `tools.listChanged`, which the bridge never declares (TDS-001
FR-26), and against one that acknowledged and closed it resubscribed three times within about 9
seconds and then stopped; it declared the extension only when it could reach Anthropic (A-9;
[R-22](#references)).

**Acceptance:**

1. The probe's transcript shows the `tools/call` arriving at the bridge, then either `tasks/get`
    reads up to `completed` or a complete result, and the model's answer holds the tool's output.
1. The recorded result names the path, the input's state when the task settled, the end of every
    task left unsettled, and the number of `subscriptions/listen` requests with the run's length in
    seconds.

**Source:** D-28; D-48; TDS-002 FR-61; A-4; [R-17](#references). D-72; A-9; [R-22](#references).

### FR-60 — Cancellation check for tools

**Statement:** `MCPServerTasks.cancel_requested()` MUST return `False` when `MCPTaskRun` is not
bound, when no `MCPRequest` is bound, or when the bound `MCPRequest` is not the very object the
bound `MCPTaskRun` holds, and otherwise the value of `Jobs.cancel_requested()`, or `True` when that
raises `JobsMissing`.

**Rationale:** D-29: one check for task tools that also run synchronously (FR-4), where haiway's
call raises (`access.py:417-452`); the job body binds `MCPTaskRun` (FR-11), so the helper tells the
two apart without catching haiway's errors outside a task (code rule 3). A request served within a
task run's context, such as an ordinary call a Claude Code agent run by a task tool makes back
through its bridge, inherits the marker but binds its own `MCPRequest`, so the identity check keeps
it outside the run (D-84; `src/draive/mcp/tasks/types.py:226-231` at 909456b). Inside a task run
haiway raises `JobsMissing` only once the runtime running the job closed (`access.py:438-440`,
`444-452`), when nothing takes the result (D-42).

**Acceptance:**

1. Given a task tool calling it after its task was cancelled, then it returns `True`.
1. Given the same tool called by a non-declaring client, then it returns `False`.
1. Given a call outside any scope, then it returns `False`.
1. Given a task run in which `Jobs.cancel_requested` is replaced by a test double raising
    `JobsMissing`, then it returns `True`.
1. Given a task run in which `Jobs.cancel_requested` is replaced by a test double returning `True`,
    when it is called in a scope nested in the run that binds another `MCPRequest`, then it returns
    `False`, and called in the run's own scope it returns `True`.
1. Given a scope binding `MCPTaskRun` and no `MCPRequest`, then it returns `False` without calling
    `Jobs.cancel_requested`.
1. Given a task tool that serves a Claude Code tools bridge and is cancelled through `tasks/cancel`,
    when a tool calling it is called through that bridge, then that call returns `False` while the
    task tool's own call returns `True`.

**Source:** D-29; D-42; `access.py:417-452`. D-84; `src/draive/mcp/tasks/types.py:226-231` at
909456b.

**Depends on:** FR-11

### FR-65 — Status message of failed tasks

**Statement:** For a task in status `failed`, the server MUST send `statusMessage` equal to the
task's `error.message`.

**Rationale:** "The `tasks/get` response SHOULD include a `statusMessage` field with diagnostic
information about the failure" ([R-4](#references), per WebExplorer at `09781e8`). `error.message`
is always a fixed text of draive: `Internal error` (FR-10, FR-21) or a message of the core handler
(TDS-001 FR-50), never exception text (D-40).

**Acceptance:**

1. Given a job failed past its time limit, then `tasks/get` reports `statusMessage`
    `Internal error`.
1. Given a worker without the tool, then `statusMessage` `Unknown tool: <name>`.
1. Given a tool raising `RuntimeError("secret")`, then the task is `completed` without
    `statusMessage`.

**Source:** D-40; [R-4](#references), Task Execution Errors; TDS-001 FR-50, FR-147.

**Depends on:** FR-10, FR-21

### FR-68 — Serving state for the task job

**Statement:** The task job MUST find the server whose tools it runs, its `authorization.principal`
and its core `tools/call` handler through the serving state that its runtime's context holds
(TDS-001 FR-131), and never through a closure or a process-wide registry.

**Rationale:** D-46 and D-47: one job function serves every server of the process (FR-7, FR-53), and
a host binds its serving state before it enters its jobs runtime, whose jobs run in the context
copied then (`access.py:303-308`; `starlette/context.py:206-218`; TDS-001 FR-131, FR-161); a
process-wide map would be shared mutable state (code rule 5).

**Acceptance:**

1. Given a server with tasks in a host, when a declaring client creates a task, then the task job
    reads the serving state of that server and the task completes (TDS-001 FR-131).
1. Given FR-53's two hosts, then each task completes with its own server's tool output.

**Source:** D-46; D-47; `access.py:303-308`; `starlette/context.py:206-218`; TDS-001 FR-131.

**Depends on:** TDS-001 FR-131, FR-161, FR-164

### FR-69 — Interrupted runs

**Statement:** The task job body MUST let `asyncio.CancelledError` propagate, catching only
`Exception`.

**Rationale:** haiway gives back a try cancelled by a stopping runtime, uncounted, for another
runtime to run (`access.py:51-55`); a body or core handler catching the cancellation would store a
result for an interrupted run (TDS-001 FR-164).

**Acceptance:**

1. Given a test store recording writes and a task tool sleeping 10 s, when the host's jobs runtime
    exits while it runs, then the store records no outcome for the job, its status is `pending`,
    and a `tasks/get` through a host of the server entered again on that store reports `working`.

**Source:** `access.py:51-63`; `executor.py:695-703`.

**Depends on:** TDS-001 FR-164

### FR-70 — Task jobs only in server runtimes (withdrawn)

Withdrawn by D-46: an application's jobs share the host's runtime with the task jobs, and a runtime
whose context holds no serving state of the job's server fails the task (FR-71).

### FR-49 — Tool execution flag

**Statement:** Every draive tool MUST expose `execution: ToolExecution`, set by
`tool(..., execution=...)` with the default `"inline"` and replaced by `updating(execution=...)`,
without changing how `Toolbox` runs it.

**Rationale:** D-16; a `Literal` rather than a `bool`, as code rule 1 asks. The default keeps every
existing tool inline, since serving tasks is opt-in (D-4; derived). `_ToolFunction` is the only
implementation of `Tool` (`src/draive/tools/function.py:23-242`).

**Acceptance:**

1. Given `@tool async def f() -> str`, then `f.execution == "inline"`.
1. Given `@tool(execution="task")`, then `execution == "task"` and `Toolbox.call` returns the same
    output as for the inline tool.
1. Given `f.updating(description="d")`, then `execution` is kept; given
    `f.updating(execution="task")`, then it is `"task"`.

**Source:** D-16; D-4; `src/draive/tools/function.py:129-170`, `268-328`.

### FR-50 — Tests

**Statement:** The change MUST add offline unit tests in flat `tests/test_mcp_tasks_*.py` modules
and `tests/test_tools_*.py` covering every acceptance criterion of this document except FR-61's live
check, with server names unique to each test, on `InMemoryJobsStore`, and a Postgres test of FR-23
where the repository runs one.

**Rationale:** `AGENTS.md`, Testing & CI; TDS-001 NFR-4.

**Acceptance:**

1. `make test` passes; every acceptance criterion except FR-61's maps to a named test.

**Source:** `AGENTS.md`, Testing & CI; D-66; D-69.

### FR-51 — Documentation

**Statement:** The change MUST document, in a guide registered in `mkdocs.yml` and in docstrings,
how to serve and consume tasks, including that task IDs are bearer tokens, that rotating the task
key or renaming the server invalidates every open task, that principals and tool arguments are kept
in clear text in the job store, that a principal has to decode back through `from_json` to a value
equal to itself, or the server refuses its task calls with `-32603` (FR-29), that a cancelled task's
tool keeps running unless it checks `MCPServerTasks.cancel_requested()`, that a task tool which
never checks it keeps its place of the jobs runtime's `concurrency_limit` until it ends, up to the
task's time limit of 3600 s, so on the Claude Code bridge, which runs at most 2 task runs at once,
two such tools block the run's other tasks (D-92), that a try interrupted by a runtime stop runs
again, that handles hold the server, the tool's name and the task ID, that a task keeps the
principal captured when it was created so a revoked token still acts through the tasks it started,
that tasks run on the host's jobs runtime with the host's store, concurrency and observability (a
`ServerContext` host records its task runs through the observability it was given, also when its
ASGI server runs inside a `ctx.scope`, and the tools bridge through the agent's), that a worker host
lists the server among its disposables, that every MCP server needs a jobs store of its own because
a host of another server fails the tasks it claims, that a process not hosting the MCP server whose
jobs runtime (`Jobs.scope` with `concurrency_limit` above 0) uses a store an MCP host uses claims
that host's tasks, as every process importing `draive.mcp` registers `draive.mcp.tasks`, and fails
them, that one `MCPServer` serves per host context, that each client can queue any number of tasks,
as only the runtime's `concurrency_limit` bounds how many run at once, that `InMemoryJobsStore`
suits only servers with a single client, the Claude Code bridge among them, as it keeps a bounded
number of settled jobs and one client's tasks can remove other clients' unread results, that
`MCPServerTasks` is not to be serialized, as `to_json` and `to_mapping` emit its key in clear, and,
in the Claude Code guide, that task tools run synchronously with Claude Code 2.1.349 because it does
not declare the extension on tool calls, and that a tool run as a task through the bridge of an
agent without a jobs runtime sees the run's jobs runtime, so the jobs it starts end with the run
(D-86).

**Rationale:** `AGENTS.md`, Documentation; D-10, D-15, D-17, D-20, D-29, D-46, D-47, D-53;
`access.py:51-55`; `executor.py:280`. The observability text is the behavior of haiway 0.73.0
(FR-56; D-66, D-69). The points on queued tasks and the in-memory store are D-76's
(`context/jobs/access.py:34`; `context/jobs/memory.py:43`, `186-191`), the Claude Code outcome
D-77's (FR-4, FR-61), the runtimes of other processes D-78's (FR-7, FR-71) and serialization D-79's
(D-57); the revoked token point stands as D-80 accepts it; the round trip of principals is D-83's
(FR-29), the bridge's jobs runtime in task runs D-86's (FR-46; `docs/guides/ClaudeCode.md:853-859`
at 61d6e42), and the place a cancelled task's tool holds D-92's (FR-28; `docs/guides/MCPTasks.md`,
Cancellation and interruption, cited by heading as its lines are uncommitted at round 17).

**Acceptance:**

1. `make docs` builds with `--strict` and the guide holds each listed point.

**Source:** `AGENTS.md`, Documentation; D-10; D-15; D-17; D-20; D-29; D-46; D-47; D-53; D-66; D-69.
D-76; D-77; D-78; D-79; D-80. D-83. D-86. D-92; `docs/guides/MCPTasks.md`, Cancellation and
interruption.

**Depends on:** FR-56

### FR-52 — Public exports

**Statement:** The public exports of this change MUST be `MCPServerTasks`, `MCPTasksClient`,
`MCPTaskStatus`, `MCPTaskCreated`, `MCPTask`, `MCPWorkingTask`, `MCPCompletedTask`, `MCPFailedTask`,
`MCPCancelledTask` and `MCPTaskCancelled` from `draive.mcp` only, and `ToolExecution` from `draive`.

**Rationale:** D-58: `draive.mcp` imports only with the `mcp` extra (TDS-001 FR-81;
`src/draive/mcp/__init__.py:1-6`), so `draive` cannot re-export its types; `ToolExecution` belongs
to the tools, which `draive` exports (`AGENTS.md`, Project Layout). The private job argument and
result stay unexported (code rule 4).

**Acceptance:**

1. `from draive.mcp import MCPServerTasks, MCPTasksClient, MCPTask` succeeds and
    `draive.mcp.__all__` lists the ten names.
1. `from draive import ToolExecution` succeeds, and `draive.__all__` lists none of the ten names.

**Source:** D-58; `AGENTS.md`, Project Layout, Contribution Checklist; TDS-001 FR-81.

### NFR-1 — Strict typing and `State` rules

**Statement:** The new and changed modules MUST pass `make lint` (Ruff, Bandit, Pyright strict) with
no ignore added and without `from __future__ import annotations` in any module defining `State`.

**Rationale:** D-7; postponed annotations empty `State` fields (TDS-001 NFR-2).

**Acceptance:**

1. `make lint` passes; `rg -n "from __future__ import annotations" src/draive/mcp src/draive/tools`
    finds nothing.

**Source:** D-7; TDS-001 NFR-1, NFR-2.

### NFR-2 — Type-specific helpers on the class

**Statement:** Public helpers of the task types MUST be class or static methods of those types, with
private helpers as module functions.

**Rationale:** D-7.

**Acceptance:**

1. `MCPTasksClient.tools` is a static method; no public module-level function is added to
    `draive.mcp`.

**Source:** D-7; TDS-001 NFR-7.

### NFR-3 — No blocking of the event loop

**Statement:** The tasks code MUST await every store, network and timer operation, and never sleep
or wait synchronously.

**Rationale:** D-7; `AGENTS.md`, Concurrency & Async. HMAC of 16 bytes is computed inline.

**Acceptance:**

1. `rg -n "time\.sleep|to_thread" src/draive/mcp/tasks` finds nothing.

**Source:** D-7; `AGENTS.md`, Concurrency & Async.

## Security and failure modes

### Trust boundaries

| Boundary                   | Trusted side | Rule                                                                                                                                                                                                                                                                             |
| -------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Client → `MCPServer` tasks | the server   | Every task request passes `authorizing` (TDS-001 FR-111) and presents a task ID whose tag verifies under the task key for the server's name (FR-14, FR-15, FR-16). A task ID is a bearer token: whoever holds it and passes authorization reads and cancels the task.            |
| Logs and job queries       | the server   | Job IDs appear in haiway's logs and query results (D-19) and reach no task without the tag; draive never logs task IDs, tags or the key (FR-26, FR-41).                                                                                                                          |
| Job store                  | the server   | Holds tool arguments, results and principals in clear text, `Sensitive` fields included: `Sensitive` redacts `str` and `repr` only (`sensitive.py:17-22`, `53-56`; D-15, D-57); access to the database and its backups is the deployment's (FR-51).                              |
| Shared job store           | the server   | Every runtime sharing a store claims task jobs (`executor.py:280`); a host of another server, or of none, fails them without running a tool (FR-71); one jobs store per MCP server (A-7, FR-51).                                                                                 |
| Task key                   | the server   | Supplied by the application as `Sensitive` bytes of at least 32 bytes (FR-27) and high entropy (A-6); its leak lets anyone who reads job IDs forge task IDs; rotating it invalidates every open task (FR-51). Serializing `MCPServerTasks` emits the key in clear (D-79, FR-51). |
| Remote task → `MCPClient`  | the client   | A task is not a higher-trust channel ([R-4](#references)); its `result` is converted as any `tools/call` result (FR-32).                                                                                                                                                         |
| Model context              | the client   | The handle text puts a bearer task ID into the conversation (FR-31); whoever can read the conversation and call the server can reach the task (FR-51).                                                                                                                           |

### Failure modes

| Failure                                                                                                                                         | What happens                                                                                                                                                                                                                                                                               | Requirement                |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------- |
| Tool raises inside a task                                                                                                                       | `completed` task whose `result` has `isError: true`.                                                                                                                                                                                                                                       | FR-9, FR-10                |
| Core handler raises a JSON-RPC error inside the job (unknown tool on a worker)                                                                  | `failed` task with that error.                                                                                                                                                                                                                                                             | FR-9, FR-10                |
| Job fails (time limit, argument decode, result rejected by the store)                                                                           | `failed` task, `-32603` `Internal error`.                                                                                                                                                                                                                                                  | FR-21                      |
| A host of another server, or one without a serving state, runs the job, or the argument's principal does not match the server's `authorization` | `failed` task, `-32603` `Internal error`, no tool run, the server names logged.                                                                                                                                                                                                            | FR-71                      |
| Server crashes while the job runs                                                                                                               | Task `working` until the claim's deadline, then retried or failed (A-2).                                                                                                                                                                                                                   | FR-22, FR-23               |
| The host's jobs runtime exits while the job runs                                                                                                | The try is cancelled and given back uncounted, the task stays `working`, and another runtime runs the tool again from the start (`access.py:51-55`).                                                                                                                                       | FR-23, FR-69               |
| A task tool ignores cancellation when the host exits                                                                                            | The host's exit waits for it without a bound (`access.py:57-59`); draive claims no bound (D-54).                                                                                                                                                                                           | FR-28                      |
| The Claude Code bridge's run exits with task jobs pending or running                                                                            | Those pending when the settling lists them are cancelled and do not start, the others FR-77 names can start until the exit of the run's jobs runtime cancels them; running ones get the grace of the calls in flight, then the exit of the run's jobs runtime cancels those still running. | FR-77                      |
| Job store unavailable, no jobs runtime bound, or argument rejected, when creating                                                               | `tools/call` answers `-32603`; no task is returned.                                                                                                                                                                                                                                        | FR-55                      |
| Summary read fails after the job was stored                                                                                                     | `-32603`; the stored job is cancelled with `Jobs.cancel`, and a pending one never runs; a failing cancel is logged with the job ID and leaves the job to run with no task ID delivered.                                                                                                    | FR-55                      |
| The `tools/call` is cancelled while the job is being stored or its summary read                                                                 | No answer; the spawn and the read run to their end, then the stored job is cancelled with `Jobs.cancel` before the cancellation propagates.                                                                                                                                                | FR-76                      |
| Principal of another class than `authorization.principal`, a subclass included                                                                  | HTTP 500 and no body from the endpoint before dispatch (TDS-001 FR-111); no job.                                                                                                                                                                                                           | FR-29                      |
| Principal whose `to_json` raises                                                                                                                | `-32603`; no job.                                                                                                                                                                                                                                                                          | FR-29                      |
| Principal whose `to_json` text decodes to a different value or whose decoding raises, such as a union field decoded as its first fitting member | `-32603`; no job; the class name logged, no value (D-83).                                                                                                                                                                                                                                  | FR-29                      |
| Unknown, malformed, foreign-key, evicted or other-server task ID                                                                                | `-32602` `Unknown task`.                                                                                                                                                                                                                                                                   | FR-16                      |
| Task key rotated or server renamed                                                                                                              | Every open task answers `-32602`; their jobs run on, their results unreachable.                                                                                                                                                                                                            | FR-16, FR-51               |
| Task cancelled while its tool runs                                                                                                              | Task `cancelled` at once; the tool runs on unless it checks `MCPServerTasks.cancel_requested()`; its late result is discarded; until the tool ends, up to its 3600 s time limit, its run holds one place of the jobs runtime's `concurrency_limit`, as the tasks guide states (D-92).      | FR-18, FR-28, FR-51, FR-60 |
| Two `MCPServer`s in one host context                                                                                                            | The shadowed server's endpoint answers 503 (TDS-001 FR-114); the other serves its tasks.                                                                                                                                                                                                   | FR-51                      |
| Remote task `failed` or `cancelled`                                                                                                             | The status tool raises a model-visible `ToolError`; `get` returns the variant; `wait` raises.                                                                                                                                                                                              | FR-33, FR-34, FR-40, FR-62 |
| Remote task `input_required`                                                                                                                    | `get` raises `MCPInvalidMessage`; the status tool raises a model-visible `ToolError`.                                                                                                                                                                                                      | FR-35, FR-66               |
| `wait` reaches its timeout                                                                                                                      | `MCPTimeout`; the task keeps running (D-33).                                                                                                                                                                                                                                               | FR-37                      |
| A `tasks/get` fails inside `wait`                                                                                                               | The failure is raised at once; the task keeps running (D-34).                                                                                                                                                                                                                              | FR-38                      |
| Status tool names an unknown server or task                                                                                                     | Model-visible `ToolError` without the task ID.                                                                                                                                                                                                                                             | FR-47                      |
| `MCPTasksClient` over a client built without the extension                                                                                      | `ValueError` at construction.                                                                                                                                                                                                                                                              | FR-72                      |

## Compatibility and migration

The project is pre-release (D-6): no compatibility guard.

- Public surface added: `ToolExecution`, `Tool.execution`, the `execution` parameter of `tool(...)`
    and `updating(...)` (FR-49); `MCPServerTasks` and `MCPServer(tasks=...)` (TDS-001 FR-155,
    FR-156); `MCPTasksClient` and the task types, from `draive.mcp` only (FR-52). Adding `execution`
    to the `Tool` protocol breaks a `Tool` implemented outside draive; inside draive `_ToolFunction`
    is the only one (`src/draive/tools/function.py:23-242`), so no caller migrates.
- No draive code uses haiway jobs at 4fa0d24 (see [The current system](#the-current-system)), so no
    job data migrates. A Postgres deployment installs the job schema with `migrate_postgres_jobs`
    (`postgres/jobs.py:295`); haiway 0.70.0 made custom job stores implement `cancel` (D-19), which
    draive has none of. With haiway 0.74.0, which draive requires since 6d88d83, job tables created
    by an earlier haiway are dropped and created again, and the pool of a `PostgresJobStore` with
    the default `waking="notifications"` needs a `connection_limit` of at least 2
    ([haiway jobs as found](#haiway-jobs-as-found), Postgres store).
- Importing `draive.mcp` registers the job `draive.mcp.tasks` in the process (FR-7); an application
    registering that name itself fails at the import.
- A deployment serving tasks from two MCP servers gives each its own jobs store (A-7, FR-71).
- The Claude Code bridge serves tasks with an in-memory store and a key per run (FR-46); nothing of
    a run's tasks survives it.
- Rotating `MCPServerTasks.key` or renaming the server invalidates every open task (FR-16): a
    deployment drains tasks before either.
- Rollback is reverting the change; settled jobs left in a Postgres store are inert rows, and
    pending ones of `draive.mcp.tasks` are claimed by no runtime.

## Coverage

Columns as in [TDS-001 Coverage](TDS-001-mcp-core.md#coverage): **N** normal path; **In** input
classes; **Err** errors; **Conc** concurrency; **Int** interruption and restart; **St** states;
**Lim** limits; **Sec** security; **Cfg** configuration; **Obs** observability; **Mig**
compatibility and migration; **Life** resource lifecycle. "DM" refers to [Data model](#data-model).

| Row                    | N                                    | In                                                 | Err                                                                                             | Conc                                      | Int                                                                                      | St                                                               | Lim                                                                                                                             | Sec                                                                                                                                              | Cfg                                         | Obs                                        | Mig                                           | Life                                            |
| ---------------------- | ------------------------------------ | -------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------- | ------------------------------------------ | --------------------------------------------- | ----------------------------------------------- |
| Server declaration     | FR-1                                 | N/A: no input; derived from `tasks` (D-49)         | N/A: no explicit extension to reject (FR-57 withdrawn)                                          | N/A: fixed at construction                | N/A: stateless per request                                                               | N/A: no state                                                    | N/A: constant `{}`                                                                                                              | FR-1 (opt-in, D-4)                                                                                                                               | FR-1                                        | FR-26                                      | FR-51                                         | N/A: allocates nothing                          |
| Tool flag              | FR-49                                | FR-49 (both values, default)                       | N/A: a `Literal` Pyright checks (NFR-1)                                                         | N/A: immutable tool                       | N/A: no state                                                                            | N/A: no state                                                    | N/A: two values                                                                                                                 | N/A: no trust boundary                                                                                                                           | FR-49                                       | N/A: nothing to report                     | FR-49 (default keeps behavior)                | N/A: attribute of the tool                      |
| Task creation          | FR-2, FR-3                           | FR-5, FR-8                                         | FR-29, FR-55, FR-76                                                                             | FR-3 (one job per call)                   | FR-55, FR-76 (a stored job whose task is not answered is cancelled)                      | DM server state                                                  | FR-55 (store content limits); no cap on tasks per client, documented (D-76, FR-51)                                              | FR-14, FR-15, FR-29                                                                                                                              | FR-27, FR-63                                | FR-26                                      | N/A: new                                      | DM lifecycle (the store owns the job)           |
| Non-declaring client   | FR-4                                 | FR-4                                               | FR-4                                                                                            | N/A: no task                              | TDS-001 FR-22                                                                            | N/A: no task                                                     | N/A: no task                                                                                                                    | FR-4                                                                                                                                             | N/A: no setting                             | FR-26                                      | N/A: new                                      | N/A: no job                                     |
| Job registration       | FR-7                                 | N/A: no caller input; registered at import         | FR-7 (name taken)                                                                               | FR-53 (two hosts in one process)          | N/A: registered for the process                                                          | N/A: registered or not                                           | N/A: one job for the process                                                                                                    | N/A: no caller input                                                                                                                             | FR-22                                       | N/A: nothing to report                     | FR-7 (taken name at import), FR-51            | FR-7 (never unregistered, DM lifecycle)         |
| Job argument           | FR-8                                 | FR-8, FR-29                                        | FR-29, FR-55, FR-71                                                                             | N/A: immutable once stored                | FR-23                                                                                    | N/A: immutable                                                   | FR-55                                                                                                                           | FR-26, FR-51 (clear text)                                                                                                                        | FR-29                                       | FR-26                                      | TDS-001 FR-159                                | DM lifecycle (the store owns it)                |
| Job result             | FR-9, FR-65                          | FR-9                                               | FR-10, FR-21                                                                                    | N/A: written once by the claiming runner  | FR-23                                                                                    | DM server state, D-36                                            | FR-21 (result rejected)                                                                                                         | FR-26                                                                                                                                            | N/A: no setting                             | FR-26                                      | N/A: new                                      | DM lifecycle (store retention, D-22)            |
| Job execution          | FR-10, FR-11, FR-68                  | FR-11, FR-71                                       | FR-10, FR-21, FR-71                                                                             | FR-23, FR-53, FR-71                       | FR-23, FR-28, FR-69                                                                      | DM server state                                                  | FR-22; a cancelled run holds its place of `concurrency_limit` until its tool ends (FR-28, FR-51, D-92)                          | FR-11, FR-71                                                                                                                                     | FR-22                                       | FR-56; FR-26, FR-71 (job ID: RQ-H-6, D-74) | N/A: new                                      | DM lifecycle (runtime and store are the host's) |
| Host jobs runtime      | FR-3, FR-68 (TDS-001 FR-131, FR-137) | N/A: settings of the host, checked by haiway (C-9) | FR-55 (no runtime bound)                                                                        | FR-23 (shared store), FR-71               | FR-23, FR-60, FR-69                                                                      | DM private context states (serving state)                        | N/A: concurrency is the host's (D-46)                                                                                           | FR-71 (shared store)                                                                                                                             | N/A: the host's settings (TDS-001 Settings) | FR-56 (RQ-H-4 for a `ServerContext` host)  | FR-51 (Postgres schema, one store per server) | DM lifecycle (TDS-001 FR-131, FR-161)           |
| Task key               | FR-27                                | FR-27 (31 and 32 bytes)                            | FR-27                                                                                           | N/A: read-only                            | N/A: draive persists no key                                                              | N/A: no state                                                    | FR-27                                                                                                                           | FR-27, FR-26, A-6                                                                                                                                | FR-27                                       | FR-26                                      | FR-51 (rotation)                              | DM `MCPServerTasks` (application owns)          |
| Task IDs and access    | FR-14, FR-15                         | FR-16                                              | FR-16                                                                                           | N/A: computed per call                    | FR-23 (valid across restarts)                                                            | N/A: no state of their own                                       | N/A: fixed 64 characters                                                                                                        | FR-15, FR-16, FR-14 (D-47)                                                                                                                       | FR-27                                       | FR-26                                      | FR-51 (rotation, renaming)                    | N/A: derived per call                           |
| `tasks/get`            | FR-12, FR-13                         | FR-16, FR-75                                       | FR-16, FR-75                                                                                    | FR-12 (consistent read)                   | FR-23                                                                                    | FR-12                                                            | FR-20                                                                                                                           | FR-15                                                                                                                                            | FR-20 (D-31)                                | FR-26                                      | N/A: new                                      | N/A: reads only                                 |
| `tasks/update`         | FR-17                                | FR-17 (`inputResponses` ignored), FR-75            | FR-16, FR-75                                                                                    | N/A: changes nothing                      | N/A: changes nothing                                                                     | FR-17 (task unchanged), FR-6                                     | N/A: `inputResponses` ignored; message size is TDS-001's                                                                        | FR-15                                                                                                                                            | N/A: no setting                             | FR-26                                      | N/A: new                                      | N/A: allocates nothing                          |
| `tasks/cancel`         | FR-18                                | FR-16, FR-75                                       | FR-16, FR-75                                                                                    | FR-18 (idempotent, fenced by the store)   | FR-28                                                                                    | FR-18                                                            | N/A: one task per call                                                                                                          | FR-15, FR-16 (server name in the tag)                                                                                                            | N/A: no setting                             | FR-26                                      | N/A: new                                      | FR-18                                           |
| TTL and expiry         | FR-19                                | N/A: server value                                  | FR-16 (evicted job)                                                                             | N/A: constant                             | N/A: constant                                                                            | N/A: constant `null`                                             | N/A: unlimited (D-22)                                                                                                           | N/A: no caller input                                                                                                                             | N/A: no setting (D-22)                      | N/A: nothing to report                     | N/A: new                                      | DM lifecycle (store retention)                  |
| Task subscriptions     | FR-59                                | FR-59 (`taskIds`)                                  | FR-25                                                                                           | N/A: nothing pushed, ended at once (D-48) | FR-61 (resubscribing client)                                                             | N/A: no notification state (TDS-001 FR-25)                       | N/A: no agreed task ID                                                                                                          | FR-25                                                                                                                                            | N/A: no setting (D-27)                      | FR-26                                      | N/A: new                                      | N/A: no stream held (TDS-001 FR-25)             |
| Client declaration     | FR-30                                | N/A: no input                                      | FR-30 (server without the extension)                                                            | N/A: constant                             | N/A: per request                                                                         | N/A: no state                                                    | N/A: constant `{}`                                                                                                              | FR-30 (opt-in, D-4)                                                                                                                              | FR-30                                       | N/A: nothing to report                     | FR-51                                         | N/A: allocates nothing                          |
| Client wrapper         | FR-72                                | FR-72 (client with or without the extension)       | FR-72                                                                                           | N/A: immutable wrapper                    | N/A: keeps nothing                                                                       | N/A: no state of its own (TDS-001 Client state)                  | N/A: one client                                                                                                                 | N/A: no trust boundary                                                                                                                           | FR-72 (`extensions`)                        | N/A: nothing to report                     | FR-51                                         | FR-72 (the caller owns the client)              |
| Task completion        | FR-31, FR-45                         | FR-31 (any initial status)                         | TDS-001 FR-11                                                                                   | N/A: sends no request                     | N/A: keeps nothing                                                                       | DM wire types                                                    | N/A: one text block                                                                                                             | FR-41, FR-51                                                                                                                                     | FR-30                                       | FR-41                                      | N/A: new                                      | N/A: allocates nothing                          |
| Handle API             | FR-40, FR-73, FR-74                  | FR-35, FR-40, FR-73                                | FR-35, FR-40, FR-73                                                                             | TDS-001 NFR-5, FR-73 (concurrent starts)  | FR-40 (stateless resume)                                                                 | DM wire types                                                    | FR-37 (`wait`)                                                                                                                  | FR-41                                                                                                                                            | N/A: no setting                             | FR-41                                      | N/A: new                                      | FR-40 (caller owns client and IDs)              |
| Result conversion      | FR-32                                | FR-32 (listed tool or not)                         | FR-32, FR-62                                                                                    | N/A: one conversion per read              | FR-40 (stateless resume)                                                                 | DM wire types                                                    | N/A: result as received                                                                                                         | FR-32                                                                                                                                            | N/A: no setting                             | FR-41                                      | N/A: new                                      | N/A: allocates nothing                          |
| Status tool            | FR-42, FR-44                         | FR-44, FR-47                                       | FR-33, FR-34, FR-47, FR-66                                                                      | TDS-001 NFR-5                             | N/A: one request per call                                                                | DM wire types                                                    | N/A: one tool                                                                                                                   | FR-41, FR-44 (routing)                                                                                                                           | N/A: no setting                             | FR-41                                      | N/A: new                                      | N/A: the provider holds clients only            |
| Cancel tool            | FR-43                                | FR-44, FR-47                                       | FR-47                                                                                           | TDS-001 NFR-5                             | N/A: one request per call                                                                | FR-18 (server side)                                              | N/A: one tool                                                                                                                   | FR-41, FR-44 (routing)                                                                                                                           | N/A: no setting                             | FR-41                                      | N/A: new                                      | N/A: the provider holds clients only            |
| Wait helper            | FR-62                                | FR-64                                              | FR-38, FR-62                                                                                    | TDS-001 NFR-5                             | FR-37 (caller's cancellation ends only the wait), FR-38                                  | FR-62                                                            | FR-37, FR-39                                                                                                                    | FR-41                                                                                                                                            | FR-37, FR-39 (D-32, D-33)                   | FR-41                                      | N/A: new                                      | N/A: holds nothing between reads                |
| Claude Code bridge     | FR-46                                | N/A: the agent's tools                             | FR-4 (no declaration), FR-61                                                                    | N/A: one host per run (TDS-001 FR-161)    | FR-46 (tasks end with the run), FR-77 (exit: pending cancelled, running given the grace) | FR-46                                                            | N/A: haiway defaults of the bridge's runtime (TDS-001 FR-161), D-31; 2 places held up to 3600 s by cancelled runs (FR-51, D-92) | FR-46 (key per run; the bridge's runtime only for its tasks, tools on the agent's, D-85; an agent without one, documented, D-86), TDS-001 FR-115 | FR-46                                       | FR-46, FR-56 (agent's observability)       | FR-61 (live check)                            | FR-46, FR-77, DM lifecycle                      |
| Poll interval          | FR-20                                | FR-63                                              | FR-63                                                                                           | N/A: constant per server                  | N/A: constant                                                                            | N/A: no state                                                    | FR-63                                                                                                                           | N/A: no caller input                                                                                                                             | FR-20, FR-63 (D-31)                         | N/A: nothing to report                     | N/A: new                                      | N/A: allocates nothing                          |
| Task run observability | FR-56                                | N/A: no setting (D-46)                             | FR-10 (failures logged by type); FR-22, FR-21 (a host preparer that raises fails the try, D-70) | N/A: one backend per host                 | N/A: per run                                                                             | N/A: no state                                                    | N/A: no limit                                                                                                                   | FR-26                                                                                                                                            | N/A: the host's (D-46)                      | FR-56                                      | FR-51 (haiway 0.73.0 pinned, D-69)            | N/A: allocates nothing                          |
| Early-stop helper      | FR-60                                | N/A: no input                                      | FR-60 (outside a task, `JobsMissing`)                                                           | N/A: one read                             | FR-60 (closed runtime raises `JobsMissing`)                                              | FR-28; FR-60 (a request served within a run is outside it, D-84) | N/A: one read                                                                                                                   | N/A: no caller input                                                                                                                             | N/A: no setting                             | N/A: nothing to report                     | N/A: new                                      | N/A: allocates nothing                          |

## Open questions

No question is open. [OQ-22](#oq-22--concurrency-held-by-cancelled-task-runs), raised in round 16 on
a known limitation of D-17 and FR-28, is resolved by D-92 (round 17). OQ-1 to OQ-9 and OQ-16 are
resolved by D-9 to D-18 (round 1), OQ-10 to OQ-15 and OQ-17 to OQ-21 by D-20 to D-30 (round 2), with
the defaults the user left open set by the main agent as D-31 to D-34. The decisions of 2026-12-14
(D-46 to D-64) raised no new question. The questions of D-66, D-74 to D-77, D-81, D-82, D-83 to D-86
and D-94 were asked by the main agent outside this section and are kept with their answers in
[Decisions](#decisions). Each question is kept below as asked, as the record of the decision; their
"Why it matters" lines name the requirements as they stood when asked.

### OQ-1 — Closing the gaps of haiway jobs

**Resolved:** [D-9](#decisions).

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
- **Recommendation:** Extend haiway first: every gap is a missing capability of the job store, and
    draive task records would keep a second copy of each task's lifecycle beside the job it
    describes.

### OQ-2 — How a task reaches the model

**Resolved:** [D-11](#decisions).

- **Header:** Model view
- **Question:** When a model calls a remote MCP tool whose server answers with a task, should the
    tool call block until the task ends, return a handle the model polls with a tool, or deliver the
    result on a later turn?
- **Why it matters:** Blocking. Decides FR-40, FR-45 and whether `src/draive/tools/` changes. Today
    every tool request is answered within the same `Toolbox.handle` call and generation iteration.
- **Options:**
    - **Block until done** — the remote tool awaits the task inside its call; the model sees one tool
        response as for a synchronous tool; no tools-layer change; the turn waits up to the bound of
        OQ-13.
    - **Handle and status tool** — the tool returns at once with the task ID; a draive tools provider
        of the client adds a tool reading a task's status and result by ID; the model spends turns
        polling; handles live per client entering (OQ-9).
    - **Deferred result** — the tool answers "started" and the result is added to the context on a
        later turn; needs a new pending state of tool responses, storage of pending results per
        conversation and changes to every generation loop that calls `Toolbox.handle`.
- **Recommendation:** none; the choice is a product decision.

### OQ-3 — Jobs runtime and job names

**Resolved:** [D-13](#decisions).

- **Header:** Runtime
- **Question:** Who enters haiway's `Jobs.scope` for a server's task tools, and how are job names
    chosen, given the process-wide registry and names unique per database?
- **Why it matters:** Blocking. Decides RQ-2, RQ-3, FR-7, FR-23, FR-24. A name registered twice
    raises `ValueError`, so two `MCPServer`s of one name in one process cannot each register; a job
    runs in the context copied when `Jobs.scope` was entered.
- **Options:**
    - **Server lifespan owns it** — `MCPServer` takes the job store and a concurrency limit; entering
        its lifespan enters the disposables, then `Jobs.scope` with the tools in context; the job name
        is derived from the server name and registered once per process; `concurrency_limit=0` makes a
        web instance spawn only, for worker instances constructed with the same server.
    - **Application owns it** — the application enters `Jobs.scope` itself around its host and
        registers the server's job function, which `MCPServer` exposes; the server only spawns and
        reads.
- **Recommendation:** none; both are sound and differ in who owns the runtime.

### OQ-4 — Which tools run as tasks

**Resolved:** [D-16](#decisions).

- **Header:** Task tools
- **Question:** Which tools of a tasks-enabled `MCPServer` run as tasks for a declaring client:
    every tool, tools named in the server's task configuration, or tools flagged on the tool itself?
- **Why it matters:** Blocking. Decides FR-2, RQ-2 and the tool interface. The extension has no
    per-tool `taskSupport`, so the server alone decides.
- **Options:**
    - **Every tool** — enabling tasks makes every tool a task tool for a declaring client; short tools
        pay a job store write and at least one poll.
    - **Named in the server** — the task configuration lists tool names; an unknown name raises
        `ValueError` at construction; tools stay unchanged.
    - **Flag on the tool** — a tool declares itself a task tool (a new `tool(...)` parameter or a
        reserved `meta` key); the tools layer gains the flag and every tool provider carries it.
- **Recommendation:** none.

### OQ-5 — Reaching the jobs runtime from requests

**Resolved:** [D-14](#decisions).

- **Header:** Spawn path
- **Question:** If the server lifespan enters `Jobs.scope` (OQ-3), request handlers do not run in
    the context where it bound the runtime; how should the `tools/call` wrapper spawn and read jobs?
- **Why it matters:** Blocking (feasibility of FR-3, FR-12, FR-24) when OQ-3 picks "Server lifespan
    owns it". haiway 0.68.1 bound the runtime as a context variable and did not export a way to bind
    it elsewhere.
- **Options:**
    - **Public haiway binding** — haiway exports a way to bind an entered runtime in another scope
        (with OQ-1 "Extend haiway first"); the request scope binds it.
    - **haiway internal** — draive imports `JobsRuntime` from `haiway.context.jobs.runtime` and uses
        `current()` and `binding()`; breaks silently when haiway changes them.
    - **Lifespan spawner task** — a task started in the runtime's context serves spawn and read
        requests from handlers through a bounded queue; one extra hop per request.
- **Recommendation:** none until OQ-1 is answered; with "Extend haiway first", the first option.

### OQ-6 — Request context inside a task

**Resolved:** [D-15](#decisions).

- **Header:** Task context
- **Question:** A task-run tool runs in a job and sees neither `ctx.state(MCPRequest)` (TDS-001
    FR-67) nor the principal (TDS-001 FR-111); should the job rebuild them from its argument?
- **Why it matters:** Blocking. Decides FR-8, FR-11, RQ-4 and whether the principal must be
    serializable (C-5).
- **Options:**
    - **Rebuild both** — the argument carries the `MCPRequest` and the principal; `authorizing` must
        return a serializable `State` when tasks are enabled; a principal holding secrets puts them in
        the job store in clear text.
    - **Request only** — the argument carries the `MCPRequest`; the principal is not available to
        task-run tools.
    - **Neither** — task-run tools see neither; tools that need them are not task tools.
- **Recommendation:** none.

### OQ-7 — Access to a task

**Resolved:** [D-10](#decisions) (re-asked on 2026-12-11 after the haiway maintainer's note, D-19).

- **Header:** Task access
- **Question:** Should a draive server let only the principal that created a task read and cancel
    it, and if so, how should it derive that principal's key, given that the principal is any
    `State` returned by `authorizing`?
- **Why it matters:** Blocking. Decides FR-14, FR-15 and the server configuration. The extension
    requires "authentication and authorization checks on each task-related request" and allows task
    IDs as bearer tokens, without binding a task to its creator.
- **Options:**
    - **Bearer task IDs** — any request that passes `authorizing` and holds the unguessable task ID
        reaches the task; a leaked task ID exposes the task's result to any authorized caller.
    - **Owner by application function** — the task configuration takes a function from the principal
        to a string key, kept with the task and compared on every task request; a foreign task answers
        as unknown (`-32602`).
    - **Owner by principal JSON** — the key is the SHA-256 of the principal's JSON; a principal with a
        field that changes between requests locks its creator out of the task.
- **Recommendation:** none.

### OQ-8 — Cancellation

**Resolved:** [D-17](#decisions).

- **Header:** Cancel
- **Question:** What should `tasks/cancel` do to the job of a task: only acknowledge, or stop the
    work and make the task `cancelled`?
- **Why it matters:** Blocking. Decides FR-18 and the `cancelled` row of the state mapping. The
    extension requires only an acknowledgement.
- **Options:**
    - **Acknowledge only** — the task runs on to `completed` or `failed`; `cancelled` is never
        reported by a draive server.
    - **Stop the work** — a pending job never runs and a running one is cancelled, the task becomes
        `cancelled`; needs the cancel capability of OQ-1.
- **Recommendation:** none.

### OQ-9 — Task handles on the client

**Resolved:** [D-12](#decisions).

- **Header:** Handles
- **Question:** Should `MCPClient` expose task handles to callers (start a task tool call, read its
    status, cancel it, resume it by task ID after a restart), or only the final result of a tool
    call?
- **Why it matters:** Blocking for the client interface (FR-40). Clients "SHOULD persist task IDs to
    durable storage so that polling can resume after a crash or restart".
- **Options:**
    - **No handles** — a tool call returns its final result; task IDs live in memory and are lost when
        the process ends.
    - **Handle API** — `MCPClient` gains calls to start a tool call as a task, read and cancel it by
        task ID, and resume it after a restart; persisting task IDs is the caller's.
- **Recommendation:** none.

### OQ-10 — Task TTL and expiry

**Resolved:** [D-22](#decisions).

- **Header:** Task TTL
- **Question:** When a draive MCP server runs a tool as a background task, every task report must
    say how long the server keeps the task (`ttlMs`). haiway 0.72's job stores still never expire
    jobs: Postgres keeps every row until the deployment deletes it, and the in-memory store forgets
    all but the 256 most recently finished jobs. What lifetime should a draive server report, and
    what should it answer for an older task?
- **Why it matters:** Not blocking. Decides FR-19 and the expired case of FR-16 (`memory.py:43`,
    `399-409`; `postgres/jobs.py:659-661`).
- **Options:**
    - **Unlimited** — report `ttlMs: null`; a task is answered as long as the store holds its job;
        with the in-memory store an old task disappears after 256 later ones finish and is answered as
        unknown; no new setting.
    - **Server setting** — a TTL setting of the task configuration, default to choose; past it every
        task request answers "unknown" (`-32602`) although the row stays; the cutoff compares the
        store's creation time with the server's clock, so clock skew moves it; rows still need the
        deployment's cleanup.
    - **Setting plus haiway deletion** — as the server setting, and haiway gains deletion of settled
        jobs older than a bound (a new "Required from haiway" item), so deployments stop deleting rows
        themselves; ships after that haiway release.
- **Recommendation:** none; a trade-off between retention and storage.
- **Blocks:** FR-16 (expired case), FR-19.

### OQ-11 — Execution limits

**Resolved:** [D-21](#decisions).

- **Header:** Limits
- **Question:** A task tool runs as a haiway job with a time limit per try (default one hour) and a
    number of retries (default none). The limits belong to one job per server, so they cannot differ
    per tool. A crashed run keeps the task "working" until its limit passes, and each retry, like
    each run a server restart interrupts, repeats the tool's side effects. Which limits should a
    task job get?
- **Why it matters:** Not blocking. Decides FR-22 and A-2 (`access.py:228-255`,
    `registration.py:44-82`).
- **Options:**
    - **haiway defaults** — 3600 s per try, no retry, no setting; a crashed task stays `working` up to
        an hour.
    - **Server settings** — `time_limit` and `retry_limit` of the task configuration, with defaults to
        choose; two same-name servers in one process have to agree, since the first registration of
        the job wins and the second lifespan entering raises `ValueError` when they differ.
- **Recommendation:** none.
- **Blocks:** FR-22.

### OQ-12 — Poll interval of the server

**Resolved:** [D-26 and D-31](#decisions).

- **Header:** Poll hint
- **Question:** A task report may suggest how often the client should check it again
    (`pollIntervalMs`), and Claude Code polls once per interval. Should a draive server send this
    hint, and with which value?
- **Why it matters:** Not blocking. Decides FR-20 and the hint in the status tool's text (FR-42).
- **Options:**
    - **Omit** — clients choose their own cadence; the model gets no hint when to check again.
    - **Server setting** — a setting of the task configuration with a default to choose, sent on every
        task.
- **Recommendation:** none.
- **Blocks:** FR-20.

### OQ-13 — Waiting for a task on the client

**Resolved:** [D-24 and D-32 to D-34](#decisions).

- **Header:** Client wait
- **Question:** With the answer "handle and status tool", draive's MCP client never waits for a task
    on its own: the model polls through the status tool and applications call `get`. Should the
    client's task API also offer a helper that waits until a task ends, and with which bounds?
- **Why it matters:** Not blocking. Decides FR-37 to FR-39 (re-evaluated in round 2; round 1 asked
    for polling bounds of a blocking call).
- **Options:**
    - **No wait helper** — applications loop over `get` themselves; FR-37 to FR-39 are withdrawn.
    - **Wait helper** — `wait(task_id, *, timeout)` polls `tasks/get` at the server's `pollIntervalMs`
        or a default interval to choose, fails at a timeout to choose, and handles a failed poll by a
        rule to choose (fail at once or retry a number of times).
- **Recommendation:** none.
- **Blocks:** FR-37, FR-38, FR-39.

### OQ-14 — Pushed task notifications

**Resolved:** [D-27](#decisions).

- **Header:** Push
- **Question:** A server may push task status changes over a subscription instead of only answering
    polls. haiway jobs offer no change notification, so a push would itself poll the job store per
    subscribed task. Should a draive server push, or should both sides rely on polling?
- **Why it matters:** Not blocking. Decides FR-59 and the scope of RQ-10.
- **Options:**
    - **Polling only** — the server acknowledges a `taskIds` subscription with an empty list of agreed
        task IDs and pushes nothing; clients poll.
    - **Server push** — the server reads its store per subscribed task at an interval and pushes
        changes; one store read per task per interval; the status tool still polls.
- **Recommendation:** Polling only: haiway 0.72 has no change notification ("Nothing polls the store
    for it", `access.py:390`; `Job.wait` polls, `runtime.py:398-447`), so a push adds store reads
    without beating polling at the same interval.
- **Blocks:** FR-59.

### OQ-15 — Tasks over the Claude Code bridge

**Resolved:** [D-28](#decisions).

- **Header:** Bridge
- **Question:** When draive runs Claude Code, draive tools reach it through a local MCP server, the
    tools bridge. Claude Code's documentation says it declares task support and polls tasks, but a
    third-party source says non-interactive runs, the way draive runs it, get no MCP tasks. Should
    the bridge run task tools as tasks for Claude Code?
- **Why it matters:** Not blocking. Decides FR-46 and RQ-5 (A-4, C-4).
- **Options:**
    - **Not on the bridge** — the bridge serves no tasks; Claude Code waits on every tool call as
        today; no live check.
    - **Serve tasks** — the bridge's server gets a task configuration with an in-memory store and a
        random key per run; a live check of the pinned Claude Code passes before this ships, as for
        skills (TDS-002 FR-61); where Claude Code does not declare tasks, task tools run synchronously
        (D-18).
- **Recommendation:** none.
- **Blocks:** FR-46, RQ-5.

### OQ-16 — Task tools called by non-declaring clients

**Resolved:** [D-18](#decisions).

- **Header:** Fallback
- **Question:** When a client that does not declare the Tasks extension calls a task tool, should
    the server run it synchronously or reject the call?
- **Why it matters:** Not blocking. Decides FR-4. The server "MUST NOT return CreateTaskResult" to
    such a client, and returns `-32021` when it is "unable to service" the request without a task;
    both options comply.
- **Options:**
    - **Run synchronously** — the tool runs in the request as without tasks.
    - **Reject** — `-32021` naming the extension; a task tool is only for declaring clients.
- **Recommendation:** none.

### OQ-17 — Stopping early outside a task

**Resolved:** [D-29](#decisions).

- **Header:** Early stop
- **Question:** A cancelled task's tool keeps running unless it asks haiway whether it was cancelled
    (`Jobs.cancel_requested()`). The same tool also runs directly for clients without task support,
    and there that call raises an error instead of answering. Should draive offer its own check that
    answers "not cancelled" outside a task?
- **Why it matters:** Not blocking. Decides what FR-51 documents and whether the public surface
    grows (`access.py:417-452`).
- **Options:**
    - **Document only** — tool authors call `Jobs.cancel_requested()` and catch `JobsMissing` and
        `RuntimeError`; no new API.
    - **draive helper** — a static method of `MCPServerTasks` returning `False` outside a task and
        haiway's answer inside; one more public member to keep.
- **Recommendation:** none.
- **Blocks:** FR-51 (cancellation paragraph).

### OQ-18 — Observability of task runs

**Resolved:** [D-23](#decisions).

- **Header:** Task logs
- **Question:** A task tool runs in a background job, not inside the HTTP request, so it does not
    record through the observability given to the server's web application (each application may
    have its own). Left as is, its logs go to a Python logger named after the job. Where should task
    runs record their logs and metrics?
- **Why it matters:** Not blocking. Decides FR-56 (`access.py:202-205`; `executor.py:672-703`;
    TDS-001 D-55).
- **Options:**
    - **Default logger** — no setting; logs go to the logger `draive.mcp.tasks/<server name>`; traces
        link to the request that created the task, which haiway does already.
    - **Server setting** — the task configuration takes an observability, in the forms `asgi(...)`
        takes, used for every task run of the server.
- **Recommendation:** none.
- **Blocks:** FR-56.

### OQ-19 — Default concurrency limit

**Resolved:** [D-30](#decisions).

- **Header:** Concurrency
- **Question:** The task configuration says how many task jobs one server instance runs at once,
    where 0 means the instance only creates tasks and separate workers run them. Should the setting
    have a default?
- **Why it matters:** Not blocking. Decides the signature of `MCPServerTasks`.
- **Options:**
    - **Required** — every server states it; no silent choice.
    - **Default 2** — haiway's own default (`access.py:34`); servers run two tasks at once unless told
        otherwise.
- **Recommendation:** none.
- **Blocks:** `MCPServerTasks.concurrency_limit`.

### OQ-20 — Cancel tool for the model

**Resolved:** [D-25](#decisions).

- **Header:** Cancel tool
- **Question:** The model checks remote tasks with a status tool. Should it also get a tool that
    cancels a remote task? Cancelling cannot be undone: the task reports "cancelled" at once and its
    result is discarded, though the remote tool may still finish its side effects.
- **Why it matters:** Not blocking. Decides FR-43 (D-11 leaves it to a question if it is a product
    call).
- **Options:**
    - **No cancel tool** — only applications cancel, through `MCPTasksClient.cancel`.
    - **Cancel tool** — `mcp_task_cancel` with `server` and `task_id` in the same provider; the model
        can stop work it started, or any task whose ID it saw.
- **Recommendation:** none.
- **Blocks:** FR-43.

### OQ-21 — Tool of a resumed task

**Resolved:** [D-20](#decisions).

- **Header:** Task tool
- **Question:** When a remote task finishes, its result has to become model content the way a direct
    remote tool result does: checked against the tool's declared output format and, for structured
    output, labelled with the tool's name. A task's result does not say which tool made it, and
    resuming a task "by task ID" alone loses the tool's name. Should a task handle carry the tool's
    name besides the task ID?
- **Why it matters:** Blocking for the client's result conversion: decides the parameters of the
    status tool (FR-44), the handle text, `MCPTasksClient.result` (FR-48) and FR-32 (C-7).
- **Options:**
    - **Task ID and tool name (Recommended)** — the handle text names the tool, the status tool takes
        `server`, `tool` and `task_id`, `result` takes the tool's name, and persisted handles keep
        both; task results are checked and labelled exactly like direct results.
    - **Task ID only** — task results skip the output-format check and structured output gets a fixed
        label; handles stay one ID, but a tool's result behaves differently when it came through a
        task.
- **Recommendation:** Task ID and tool name: TDS-001 FR-59 and TDS-001 D-32 then apply unchanged,
    and the completion already receives the tool's name in the sent request (TDS-001
    [Extensions](TDS-001-mcp-core.md#extensions), `MCPSentRequest`).
- **Blocks:** FR-32, FR-48, FR-44 (parameters), [Handle text](#handle-text).

### OQ-22 — Concurrency held by cancelled task runs

**Resolved:** [D-92](#decisions). Raised in round 16 (0.127.1 follow-up fixes, D-89 to D-91), not
blocking, and asked as follows:

- **Header:** Held slots
- **Question:** An MCP server built with draive runs long tool calls as tasks on a haiway jobs
    runtime, which runs at most `concurrency_limit` of them at once (2 by default, the limit the
    Claude Code tools bridge uses). Cancelling a task marks it cancelled at once, but its tool keeps
    running unless the tool itself checks for the cancellation, as decided earlier. Such a tool
    holds its place until it ends, up to the one-hour time limit of a task, so on the bridge two
    cancelled tasks whose tools never check block every other task for up to an hour. Should draive
    keep this behavior, or change it?
- **Why it matters:** A cancelled task looks finished to the client while its tool still uses one of
    the few places, delaying every task queued behind it. The task job is registered with haiway's
    default time limit of 3600 s per try (D-21; `src/draive/mcp/tasks/server.py:86` at 17f2f2f;
    haiway `context/jobs/access.py:203` at 0.74.2); `Jobs.cancel` does not stop the running attempt
    (`access.py:394-400` at 0.74.2), and the claimer runs a job only while fewer than
    `concurrency_limit` tries run (`access.py:39`, `51` at 0.74.2); the bridge enters
    `Jobs.scope(store=InMemoryJobsStore())` with that default (`src/draive/claude/_bridge.py:178` at
    17f2f2f). Not blocking: FR-28 and D-17 stand as implemented until it is answered.
- **Options:**
    - **Keep cooperative, document** — FR-28 and D-17 stand; FR-51's guide gains the point that a
        cancelled task holds its place until its tool ends, up to 3600 s, so task tools are told to
        check `MCPServerTasks.cancel_requested()`. Documentation only and easy to revisit; a tool that
        never checks still blocks other tasks.
    - **Interrupt after a deadline** — once a cancelled task's tool has run on for a set time, draive
        cancels the tool's asyncio task, freeing its place; supersedes D-17 in part and amends FR-28
        and its acceptance 1, the deadline's value and whether it is a setting become new questions,
        and tools that ignore asyncio cancellation still hold their place. Whether the task job can
        watch its own cancellation and cancel the tool within its run was not checked.
    - **Detach the tool** — on cancellation the task run ends at once and leaves the tool running
        outside the jobs runtime, freeing its place at once; supersedes D-17 in part and amends FR-28,
        and the tool then runs with no bound from the runtime's concurrency and no owner waiting for
        it, against the project's structured-concurrency rules (`AGENTS.md`, Concurrency & Async).
    - **More places on the bridge** — the bridge enters its jobs runtime with a `concurrency_limit`
        above 2, its value a new question; FR-28 and D-17 stand, amends FR-46 and TDS-001 FR-161, only
        delays the blocking on the bridge, and servers hosted elsewhere keep their host's limit.
- **Recommendation:** none: it weighs the burden on tool authors against the risk of interrupting or
    orphaning running tools, which only the user can judge.
- **Blocks:** no requirement; an answer other than "Keep cooperative, document" amends FR-28 and
    D-17, or FR-46 and TDS-001 FR-161; "Keep cooperative, document" amends FR-51.

## Unverified

- Round 16 (D-89 to D-91): the tests cited by FR-55, FR-76 and FR-77
    (`tests/test_mcp_tasks_server.py:1205-1296`, `tests/test_claude_tools.py:1001-1045` at 17f2f2f)
    and by FR-28 (`tests/test_mcp_tasks_server.py:1077-1102` at d5c48ac) were read, not run, for
    this document. No test covers a task created by a call in flight after the bridge listed its
    task jobs (FR-77's rationale), the case of `Jobs.spawn` failing while the request is cancelled
    (FR-76's rationale), or the log record's job ID of FR-55. The feasibility of the options of
    OQ-22 was not checked.
- Round 15 (D-87, D-88): the interop findings behind D-87 (servers on the official TypeScript SDK,
    server-everything 2.4.1, rejecting 7 of 7 task reads and cancels; the conformance suite
    expecting `-32020`) are the main agent's report of 2026-12-18 and were not reproduced here. The
    tests cited at 24bc06a were run here at 24bc06a (`tests/test_mcp_transport.py`,
    `test_mcp_tasks_server.py` and the other test modules the commit changed: 506 passed). No test
    sends `get`, `wait` or `cancel` of `MCPTasksClient` and checks its `Mcp-Name`: FR-74 rests on
    `tests/test_mcp_transport.py:430-463`, which checks the header on requests sent through the
    transport, and on the client's sending both methods through `request`, read in
    `src/draive/mcp/tasks/client.py:340`, `392-399` at 24bc06a.
- Statements attributed to [R-1](#references) to [R-12](#references), [R-16](#references) to
    [R-18](#references) are per WebExplorer; quotes came from fetches through a summarizer that caps
    quotes at about 125 characters, so no section was copied byte for byte, and the schema fields of
    `Task` and `CreateTaskResult` were summarized, not quoted. They are re-checked against the raw
    files at `09781e8` before code is written.
- RFC 2104, RFC 4648 and the Python `hmac` documentation ([R-19](#references) to
    [R-21](#references)) were read through WebExplorer on 2026-12-11; the RFC 4648 alphabet change
    (`-` for `+`, `_` for `/`) was read from its Table 2 as summarized, not verbatim.
- Claude Code's behavior with tasks in the runs draive starts (A-4, C-4): the live check of FR-61
    has not run; its result is recorded here when it does. The conditions of A-4 and the quotes of
    C-4 are from `https://code.claude.com/docs/en/mcp` and
    `https://code.claude.com/docs/en/headless` as summarized by WebExplorer on 2026-12-11 (only the
    first 100 000 of about 191 000 characters of the MCP page were read). The date Claude Code's
    documentation added tasks, and its changelog between 2026-11-06 and 2026-11-24, were not read.
- The live probe of Claude Code 2.1.346 of 2026-12-14 ([R-22](#references)) was run by the
    coordinator and reported to this document, not repeated here; that the declaration of the
    extension depends on a remote feature flag is inferred, and task polling (`tasks/get`) was not
    tested.
- The `taskIds` member of the `subscriptions/listen` filter (FR-25, FR-59) was read only as
    summarized ([R-4](#references), per WebExplorer on 2026-12-11), not from the schema. The lines
    of the subscriptions page cited in FR-59 were read from a copy of the raw file at
    `modelcontextprotocol/modelcontextprotocol` commit e913a6032fb7dcb9862ddf25953f07cbc6f2c563
    fetched by the SubtaskManager on 2026-12-14.
- The `tasks/update` rules of FR-17 and the `statusMessage` rule of FR-65 were read from
    `specification/2026-07-28/tasks.md` at `09781e8` as summarized by WebExplorer on 2026-12-11.
- That the stored job result of a `tools/call` is the object the core handler returns, without
    `resultType`, is the form this document chooses for `CompletedTask.result`; whether peers expect
    `resultType` inside `result` was not found in the sources read.
- Every draive citation was opened at 7bc4353 in round 5 (D-60) and found unchanged at its new lines
    at 4fa0d24 in round 7 (D-71). Every haiway citation was re-grounded at haiway 0.73.0 in round 6
    (D-70) by a diff against 0.72.0: the lines of files the diff shows unchanged were carried over,
    and the moved and changed lines were opened. That they hold at haiway 0.73.1 (D-73) rests on the
    brief's `diff -rq` of the two installs, not repeated here, as 0.73.0 is no longer installed.
- That a runtime claims the task jobs of its store whatever its context holds (FR-71) is read from
    `executor.py:280`, not run; the main agent's probe for D-47 ran one module-level job for two
    concurrent servers on haiway 0.72.0, and its record was not read here.
- That task runs of a `ServerContext` host record through the observability it was given, also
    inside a `ctx.scope` (FR-56, RQ-H-4), is read from `starlette/context.py:214-218`, `283-337`,
    `context/jobs/access.py:101-108`, `executor.py:683-703` and `context/observability.py:965-1008`,
    and probed on haiway 0.73.0 with `Logger` observabilities only; an `Observability` instance and
    an `ObservabilityPreparing` were not run.
- Real-store run of 2026-12-16 (plan step 5.4; the user's answer to the plan's Q-4 of 2026-12-14:
    one run, no live test file): FR-23 (1), FR-23 (2), FR-71 (1) and FR-69 (1) passed on haiway's
    `PostgresJobStore` (haiway 0.73.1, asyncpg 0.32.0) at draive commit 4b7351f, three runs, each
    check passing in all three. It was run on haiway 0.73.1 only and not re-run on haiway 0.74.0,
    whose Postgres store has a schema without versions and wakes waits through `LISTEN`/`NOTIFY` by
    default ([haiway jobs as found](#haiway-jobs-as-found), Postgres store). The server was
    PostgreSQL 17.12 (`postgres:17` image), not 16, the version haiway names as its verified
    minimum, because only that image was present locally; 16 was not run. Hosts were `ServerContext`
    applications under uvicorn on loopback, each with its own store and pool on one database, all in
    one process; separate OS processes and a process crash, as opposed to a lifespan exit, were not
    run. Observed: (1) the worker host ran the task created through the spawn-only web host and
    `tasks/get` on the web host reported `completed`; (2) the try cut by the host's exit was given
    back (row `pending`, attempt `returned`) and a new host ran the tool again from the start to
    `completed`; (3) a host of another server failed the task with `-32603` `Internal error`, ran no
    tool and logged both server names; (4) after the runtime exited during a 10 s tool the row
    stayed `pending` without a result and `tasks/get` through a re-entered spawn-only host reported
    `working`. FR-69's "no outcome" was read from the `haiway_jobs.result` column and the attempts
    table, not from recorded store writes.
- Live check of FR-61 of 2026-12-16 (plan step 5.5), run on the working tree at 1b49bb2 with the
    bridge's per-run `MCPServerTasks` (FR-46), three runs: Claude Code 2.1.349 on macOS with the
    local login, model `sonnet`, launched by draive with `-p`, `--input-format stream-json`,
    `--output-format stream-json`, `--setting-sources ''`, `--await-initialize`,
    `--initialize-fields=settings,disallowedTools,additionalDirectories`, `--strict-mcp-config`,
    `--no-chrome`, `--permission-prompt-tool stdio`, `--model sonnet`, `--tools ''`,
    `--disable-slash-commands` and `--no-session-persistence`; the three variables of A-4 were unset
    in the launched process. Path: a synchronous call. Claude Code declared
    `io.modelcontextprotocol/tasks` in the client capabilities of `server/discover` and `tools/list`
    but sent `tools/call` with capabilities holding only `elicitation` and `roots`, so the server
    ran the task tool within the request (FR-4): a complete result after about 4 s, no `resultType`
    `task`, no `tasks/*` request. The input was still open when the call settled (tool end 6.50 s,
    result and end of input 7.90 s in the third run); no task was created, so none was left
    unsettled. The bridge received no `subscriptions/listen` request; runs lasted 8.9 s, 10.0 s and
    9.9 s. The model's answer held the tool's output exactly in the second run and its digits
    without the leading letter in the third; the first run did not separate the answer from the tool
    result. The task path itself (`tasks/get` polls, unsettled tasks at the run's end) was not
    reached, and runs with the A-4 variables set were not run.
- That haiway 0.74.0 still has no public reader of the running job's identifier (RQ-H-6) and no
    public way to bind the absence of a jobs runtime (D-86) was found by searching its installed
    `context/jobs/` for `_current`, which only `executor.py:136`, `623` and `access.py:455` use, and
    by reading `Jobs.binding` (`access.py:465-492`); the changes of 0.74.0 recorded in
    [haiway jobs as found](#haiway-jobs-as-found) were read from its sources and draive's
    `docs/guides/Postgres.md` at 6d88d83, not run.
- Round 10 (D-74 to D-80): that haiway 0.73.1 has no public reader of the running job's identifier
    (RQ-H-6) was found by searching its installed `context/jobs/` for `_current`, which only
    `executor.py:81`, `541` and `access.py:444` use; that one client's tasks evict other clients'
    settled results from `InMemoryJobsStore` (D-76) is read from `memory.py:43`, `186-191`, and the
    count of about 257 tasks is the main agent's, not run here; that a runtime with
    `concurrency_limit` 0 claims no job (D-78) is read from the docstring of `Jobs.scope`
    (`context/jobs/access.py:41-43`), not run; the HTTP 500 of FR-29 acceptance 1 rests on
    `src/draive/mcp/http.py:407-421` at e006f4a and the test
    `test_principal_of_another_class_stores_no_job` (`tests/test_mcp_tasks_server.py:681-697` at
    a222775), which was read, not run.
- Round 13 (D-83 to D-85): the code and the tests cited at 909456b were read at that commit; the
    tests named below were read, not run, for this document.
    `test_principal_not_round_tripping_stores_no_job` (`tests/test_mcp_tasks_server.py:742-784`)
    backs FR-29 acceptance 3; `test_cancel_requested_in_a_request_served_within_a_task_run_is_false`
    and `test_cancel_requested_with_a_marker_but_no_request_is_false`
    (`tests/test_mcp_tasks_types.py:211-237`) and
    `test_a_call_through_the_bridge_of_a_task_run_is_outside_that_run`
    (`tests/test_claude_tools.py:375-409`) back FR-60 acceptance 5 to 7;
    `test_tools_see_the_jobs_runtime_of_the_agent_in_calls_and_tasks` and
    `test_tools_of_an_agent_without_jobs_runtime_see_none` (`tests/test_claude_tools.py:432-464` at
    909456b, `432-451` and `483-493` at 61d6e42) back FR-46 acceptance 5 and 6;
    `test_a_task_of_an_agent_with_jobs_runtime_is_cancelled_on_the_bridge`, added by 61d6e42
    (`tests/test_claude_tools.py:454-480` at 61d6e42), cancels a task of the bridge's runtime while
    the agent has a jobs runtime, and was read, not run. The reproduction of a union principal
    decoding as `Admin` (D-83) is the review's, reported by the main agent, and was not repeated
    here.
- Documented limitation (D-85, settled by D-86): a task tool run through the Claude Code bridge of
    an agent bound to no jobs runtime sees the bridge's per-run runtime, not none. The job body
    enters `MCPTaskToolsJobs` only when the bridge bound it (`src/draive/mcp/tasks/server.py:136`,
    `481-487` at 17f2f2f), which it does only when `Jobs.binding()` finds a runtime around the agent
    (`src/draive/claude/_bridge.py:170-177` at 17f2f2f), and every task run copies the context of
    the bridge's own `Jobs.scope`, where its executor starts (haiway
    `context/jobs/executor.py:113-117`). haiway 0.73.1, and 0.74.0 alike
    (`context/jobs/access.py:465-492` at 0.74.0), offers `Jobs.binding()` only inside an open
    `Jobs.scope`, raising `JobsMissing` outside one (`context/jobs/access.py:454-481`), and
    `JobsBinding` binds only a runtime (`runtime.py:267-317`), so draive has no public way to bind
    the absence of a runtime. FR-46 states the case as outside it and FR-51 has the guide state it
    (`docs/guides/ClaudeCode.md:853-859` at 61d6e42); no test covers it.

## Traceability

Each requirement with its source, the number of its acceptance criteria and what it depends on. D-1
to D-8 trace to the brief, D-9 to D-30 to the user's answers and notes of 2026-12-07 and 2026-12-11,
D-31 to D-34 to the main agent's defaults, D-35 to its record of implied choices, D-36 to D-45 to
its triage of the review of version 0.3, D-46 to D-65 to the decisions of 2026-12-14 (the user's,
the SubtaskManager's and the main agent's review triage), D-66 to the user's answer of 2026-12-14,
D-67 to the main agent's triage of the user's answer to TDS-001 OQ-35, D-68 to the main agent's
review triage of 2026-12-14, D-69 and D-70 to the main agent's brief of 2026-12-14 (haiway 0.73.0),
and D-71 and D-72 to the main agent's brief of 2026-12-14 (plan step 0.4), D-73 to the main agent's
brief of 2026-12-16 (haiway 0.73.1 and the landed MCP swap), D-74 to D-77 to the user's answers of
2026-12-17 to the escalation of phase 5, and D-78 to D-80 to the main agent's brief of 2026-12-17
(plan step 6.1), and D-81 to the user's answer of 2026-12-17 to Q-5, and D-82 to the user's answer
of 2026-12-17 on tools the listing skips, and D-83 to D-85 to the user's answers of 2026-12-17 to
the review of the implementation, and D-86 to the user's answer of 2026-12-17 on the bridge's jobs
runtime in task runs, and D-87 to the user's answer of 2026-12-18 after the interop testing, and
D-88 to the main agent's brief of 2026-12-18, and D-89 to D-91 to the main agent's 0.127.1 follow-up
fixes of 2026-12-18, and D-92 to the user's answer of 2026-12-18 to OQ-22, and D-93 to the main
agent's MCP refactoring round of 2026-12-18, and D-94 to the user's answer of 2026-12-18 on how
clients wait for a task.

| ID                                                                | Title                                               | Source                                                                                                                                                                                                                         | Acceptance | Depends on                            |
| ----------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- | ------------------------------------- |
| [FR-1](#fr-1--server-declaration)                                 | Server declaration                                  | D-4; [R-1](#references); [R-6](#references); TDS-001 FR-66, FR-156.                                                                                                                                                            | 2          | TDS-001 FR-156                        |
| [FR-2](#fr-2--task-tools)                                         | Task tools                                          | D-16; [R-4](#references), Creation; TDS-001 FR-50, FR-70.                                                                                                                                                                      | 3          | FR-49, TDS-001 FR-163                 |
| [FR-3](#fr-3--task-creation)                                      | Task creation                                       | [R-4](#references), Durability; [R-6](#references); `access.py:294-344`; D-9.                                                                                                                                                  | 2          | FR-14, FR-19, FR-20, TDS-001 FR-137   |
| [FR-4](#fr-4--non-declaring-clients)                              | Non-declaring clients                               | D-18; [R-4](#references), Capability Negotiation, Protocol Errors; TDS-001 FR-14, FR-70, FR-87.                                                                                                                                | 2          | TDS-001 FR-87                         |
| [FR-5](#fr-5--legacy-task-parameter)                              | Legacy `task` parameter                             | [R-7](#references); [R-4](#references), Creation.                                                                                                                                                                              | 2          | —                                     |
| [FR-6](#fr-6--no-input-requests-in-tasks)                         | No input requests in tasks                          | D-2; [R-4](#references), Input.                                                                                                                                                                                                | 1          | —                                     |
| [FR-7](#fr-7--job-registration-and-names)                         | Job registration and names                          | D-47; `access.py:203-220`, `264-270`; `executor.py:280`; `postgres/jobs.py:653-656`.                                                                                                                                           | 3          | —                                     |
| [FR-8](#fr-8--job-argument)                                       | Job argument                                        | D-15; D-47; `access.py:316-319`.                                                                                                                                                                                               | 2          | TDS-001 FR-159, FR-162                |
| [FR-9](#fr-9--job-result)                                         | Job result                                          | [R-4](#references), Status rules; TDS-001 FR-49, FR-50; D-36; `registration.py:124-137`.                                                                                                                                       | 4          | FR-10                                 |
| [FR-10](#fr-10--job-body)                                         | Job body                                            | TDS-001 FR-49, FR-147; `executor.py:695-703`.                                                                                                                                                                                  | 2          | FR-11, FR-68, TDS-001 FR-164          |
| [FR-11](#fr-11--request-context-in-a-task)                        | Request context in a task                           | D-15; D-38; D-46; TDS-001 FR-67, FR-111, FR-131, FR-137; `access.py:303-308`; `starlette/context.py:206-218`. D-84; `src/draive/mcp/tasks/types.py:159-166`, `src/draive/mcp/tasks/server.py:124-131` at 909456b.              | 3          | FR-8, FR-68, TDS-001 FR-131, FR-159   |
| [FR-12](#fr-12--tasksget)                                         | `tasks/get`                                         | [R-4](#references); [R-6](#references); `access.py:346-374`, `483-546`.                                                                                                                                                        | 4          | FR-13, FR-16, FR-21                   |
| [FR-13](#fr-13--task-times)                                       | Task times                                          | [R-6](#references); `types.py:568-639`.                                                                                                                                                                                        | 1          | —                                     |
| [FR-14](#fr-14--task-ids)                                         | Task IDs                                            | D-10; D-47; [R-19](#references); [R-20](#references); [R-4](#references), Security.                                                                                                                                            | 1          | —                                     |
| [FR-15](#fr-15--task-access)                                      | Task access                                         | D-10; [R-4](#references), Security; TDS-001 FR-111.                                                                                                                                                                            | 2          | FR-16                                 |
| [FR-16](#fr-16--unknown-tasks)                                    | Unknown tasks                                       | D-10; D-47; [R-4](#references), Protocol Errors; [R-19](#references); `memory.py:403-409`. D-88; `tests/test_mcp_tasks_server.py:862-896` at 24bc06a.                                                                          | 7          | —                                     |
| [FR-17](#fr-17--tasksupdate)                                      | `tasks/update`                                      | D-39; [R-4](#references), `tasks/update`; FR-6.                                                                                                                                                                                | 2          | FR-16                                 |
| [FR-18](#fr-18--taskscancel)                                      | `tasks/cancel`                                      | D-17; [R-4](#references), Cancellation; `access.py:376-415`.                                                                                                                                                                   | 3          | FR-16                                 |
| [FR-19](#fr-19--task-ttl)                                         | Task TTL                                            | D-22; [R-6](#references).                                                                                                                                                                                                      | 1          | —                                     |
| [FR-20](#fr-20--poll-interval)                                    | Poll interval                                       | D-26; D-31; [R-6](#references).                                                                                                                                                                                                | 2          | —                                     |
| [FR-21](#fr-21--failed-jobs)                                      | Failed jobs                                         | D-3; TDS-001 FR-147; `access.py:228-235`.                                                                                                                                                                                      | 1          | —                                     |
| [FR-22](#fr-22--time-limit-and-retries)                           | Time limit and retries                              | D-21; `access.py:185-292`; A-2. D-70.                                                                                                                                                                                          | 1          | —                                     |
| [FR-23](#fr-23--restarts-and-several-instances)                   | Restarts and several instances                      | D-46; `access.py:51-63`, `98-100`; `postgres/jobs.py:647-690`; `starlette/context.py:108-111`.                                                                                                                                 | 2          | FR-68, TDS-001 FR-131                 |
| [FR-24](#fr-24--jobs-runtime-withdrawn)                           | Jobs runtime (withdrawn)                            | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-25](#fr-25--task-subscriptions-from-non-declaring-clients)    | Task subscriptions from non-declaring clients       | [R-4](#references); D-48; TDS-001 FR-167.                                                                                                                                                                                      | 1          | TDS-001 FR-167                        |
| [FR-26](#fr-26--server-logs)                                      | Server logs                                         | D-10; D-19; TDS-001 FR-72, FR-73. D-74.                                                                                                                                                                                        | 2          | RQ-H-6                                |
| [FR-27](#fr-27--task-key)                                         | Task key                                            | D-10; D-57; [R-21](#references); `haiway/types/sensitive.py:17-22`, `53-56`.                                                                                                                                                   | 2          | TDS-001 FR-155                        |
| [FR-28](#fr-28--cooperative-cancellation)                         | Cooperative cancellation                            | D-17; `access.py:376-452`; `tests/test_mcp_tasks_server.py:1077-1102` at d5c48ac.                                                                                                                                              | 2          | —                                     |
| [FR-29](#fr-29--principal-of-a-task)                              | Principal of a task                                 | D-15; D-51; TDS-001 D-74, FR-111, FR-147. D-75; `src/draive/mcp/http.py:407-410`, `414-421` at e006f4a. D-83; `src/draive/mcp/tasks/server.py:210-237` at 909456b.                                                             | 3          | TDS-001 FR-111, FR-162                |
| [FR-30](#fr-30--client-declaration)                               | Client declaration                                  | D-4; D-49; D-55; TDS-001 FR-68, FR-86, FR-150, FR-173.                                                                                                                                                                         | 2          | TDS-001 FR-150, FR-173                |
| [FR-31](#fr-31--completing-a-task-result)                         | Completing a task result                            | D-11; TDS-001 FR-86.                                                                                                                                                                                                           | 1          | TDS-001 FR-86, FR-165                 |
| [FR-32](#fr-32--completed-tasks)                                  | Completed tasks                                     | [R-6](#references); D-3; D-20; TDS-001 FR-59, FR-60, FR-166, TDS-001 D-67.                                                                                                                                                     | 4          | TDS-001 FR-166                        |
| [FR-33](#fr-33--failed-tasks)                                     | Failed tasks                                        | D-3; TDS-001 FR-60.                                                                                                                                                                                                            | 1          | —                                     |
| [FR-34](#fr-34--cancelled-tasks)                                  | Cancelled tasks                                     | D-3; [R-6](#references).                                                                                                                                                                                                       | 1          | —                                     |
| [FR-35](#fr-35--input-required-tasks)                             | Input-required tasks                                | D-2; TDS-001 FR-29.                                                                                                                                                                                                            | 1          | —                                     |
| [FR-36](#fr-36--caller-cancellation-withdrawn)                    | Caller cancellation (withdrawn)                     | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-37](#fr-37--wait-bound)                                       | Wait bound                                          | D-24; D-33; `runtime.py:398-447`; D-93 (`src/draive/mcp/extensions.py:384-406`, `src/draive/mcp/tasks/client.py:285-286` at f9882999).                                                                                         | 2          | —                                     |
| [FR-38](#fr-38--failed-polls)                                     | Failed polls                                        | D-34; TDS-001 FR-20, FR-89, FR-123.                                                                                                                                                                                            | 2          | —                                     |
| [FR-39](#fr-39--poll-cadence)                                     | Poll cadence                                        | D-32; [R-4](#references), Polling.                                                                                                                                                                                             | 2          | —                                     |
| [FR-40](#fr-40--task-handle-api)                                  | Task handle API                                     | D-12; D-81; [R-4](#references), Clients.                                                                                                                                                                                       | 3          | FR-73                                 |
| [FR-41](#fr-41--client-logs)                                      | Client logs                                         | D-10; TDS-001 FR-72.                                                                                                                                                                                                           | 1          | —                                     |
| [FR-42](#fr-42--status-tool)                                      | Status tool                                         | D-11; D-44; [R-4](#references), Clients, Polling.                                                                                                                                                                              | 2          | FR-44                                 |
| [FR-43](#fr-43--cancel-tool)                                      | Cancel tool                                         | D-25; [R-4](#references), Cancellation.                                                                                                                                                                                        | 1          | FR-44                                 |
| [FR-44](#fr-44--tasks-tools-provider)                             | Tasks tools provider                                | D-10; D-11; D-20; D-25.                                                                                                                                                                                                        | 2          | —                                     |
| [FR-45](#fr-45--tasks-and-the-model)                              | Tasks and the model                                 | D-11.                                                                                                                                                                                                                          | 1          | FR-31                                 |
| [FR-46](#fr-46--claude-code-bridge)                               | Claude Code bridge                                  | D-28; D-46; D-59; TDS-001 FR-82, FR-115, FR-136, FR-160, FR-161. D-85; `src/draive/claude/_bridge.py:164-201`, `365-376`, `442` at 17f2f2f. D-86. D-91.                                                                        | 6          | FR-61, TDS-001 FR-136, FR-160, FR-161 |
| [FR-47](#fr-47--failures-of-the-tasks-tools)                      | Failures of the tasks tools                         | D-3; [R-4](#references), Protocol Errors; D-93 (`src/draive/mcp/extensions.py:409-430` at f9882999).                                                                                                                           | 2          | FR-41                                 |
| [FR-48](#fr-48--reading-a-tasks-result-withdrawn)                 | Reading a task's result (withdrawn)                 | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-49](#fr-49--tool-execution-flag)                              | Tool execution flag                                 | D-16; D-4; `src/draive/tools/function.py:129-170`, `268-328`.                                                                                                                                                                  | 3          | —                                     |
| [FR-50](#fr-50--tests)                                            | Tests                                               | `AGENTS.md`, Testing & CI; D-66; D-69.                                                                                                                                                                                         | 1          | —                                     |
| [FR-51](#fr-51--documentation)                                    | Documentation                                       | `AGENTS.md`, Documentation; D-10; D-15; D-17; D-20; D-29; D-46; D-47; D-53; D-66; D-69. D-76; D-77; D-78; D-79; D-80. D-83. D-86. D-92.                                                                                        | 1          | FR-56                                 |
| [FR-52](#fr-52--public-exports)                                   | Public exports                                      | D-58; `AGENTS.md`, Project Layout, Contribution Checklist; TDS-001 FR-81.                                                                                                                                                      | 2          | —                                     |
| [FR-53](#fr-53--same-name-servers-in-one-process)                 | Same-name servers in one process                    | D-47; TDS-001 FR-131, FR-161.                                                                                                                                                                                                  | 1          | FR-7, FR-68                           |
| [FR-54](#fr-54--claims-limited-to-the-servers-job-name-withdrawn) | Claims limited to the server's job name (withdrawn) | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-55](#fr-55--task-creation-failures)                           | Task creation failures                              | TDS-001 FR-72, FR-147; `access.py:326-342`, `468-470`. D-90; `src/draive/mcp/tasks/server.py:257-265`, `285-321` and `tests/test_mcp_tasks_server.py:1205-1249` at 17f2f2f; haiway `context/jobs/access.py:394-400` at 0.74.2. | 5          | —                                     |
| [FR-56](#fr-56--observability-of-task-runs)                       | Observability of task runs                          | D-46; D-65; TDS-001 FR-161; `context/observability.py:965-991`; `context/jobs/access.py:101-108`; `executor.py:683-703`; `starlette/context.py:214-218`, `283-337`. D-66; D-68; D-69.                                          | 2          | FR-11                                 |
| [FR-57](#fr-57--explicit-tasks-extension-withdrawn)               | Explicit tasks extension (withdrawn)                | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-58](#fr-58--lifespan-exit-with-tasks-withdrawn)               | Lifespan exit with tasks (withdrawn)                | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-59](#fr-59--task-status-notifications)                        | Task status notifications                           | D-27; D-48; [R-4](#references), Push; [R-8](#references), `subscriptions.mdx:61-62`, `130-132`; TDS-001 FR-25, FR-26.                                                                                                          | 1          | TDS-001 FR-25, FR-26, FR-167          |
| [FR-60](#fr-60--cancellation-check-for-tools)                     | Cancellation check for tools                        | D-29; D-42; `access.py:417-452`. D-84; `src/draive/mcp/tasks/types.py:226-231` at 909456b.                                                                                                                                     | 7          | FR-11                                 |
| [FR-61](#fr-61--live-check-of-tasks-on-the-bridge)                | Live check of tasks on the bridge                   | D-28; D-48; TDS-002 FR-61; A-4; [R-17](#references). D-72; A-9; [R-22](#references).                                                                                                                                           | 2          | —                                     |
| [FR-62](#fr-62--wait-outcomes)                                    | Wait outcomes                                       | D-12; D-24; D-52; TDS-001 FR-71.                                                                                                                                                                                               | 4          | FR-32, FR-35                          |
| [FR-63](#fr-63--poll-interval-range)                              | Poll interval range                                 | [R-6](#references); TDS-001 [Settings](TDS-001-mcp-core.md#settings).                                                                                                                                                          | 1          | TDS-001 FR-155                        |
| [FR-64](#fr-64--wait-arguments)                                   | Wait arguments                                      | `runtime.py:436-440`.                                                                                                                                                                                                          | 1          | —                                     |
| [FR-65](#fr-65--status-message-of-failed-tasks)                   | Status message of failed tasks                      | D-40; [R-4](#references), Task Execution Errors; TDS-001 FR-50, FR-147.                                                                                                                                                        | 3          | FR-10, FR-21                          |
| [FR-66](#fr-66--input-required-tasks-in-the-status-tool)          | Input-required tasks in the status tool             | D-2; D-3; D-44.                                                                                                                                                                                                                | 1          | FR-44                                 |
| [FR-67](#fr-67--created-task-for-start-withdrawn)                 | Created task for `start` (withdrawn)                | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-68](#fr-68--serving-state-for-the-task-job)                   | Serving state for the task job                      | D-46; D-47; `access.py:303-308`; `starlette/context.py:206-218`; TDS-001 FR-131.                                                                                                                                               | 2          | TDS-001 FR-131, FR-161, FR-164        |
| [FR-69](#fr-69--interrupted-runs)                                 | Interrupted runs                                    | `access.py:51-63`; `executor.py:695-703`.                                                                                                                                                                                      | 1          | TDS-001 FR-164                        |
| [FR-70](#fr-70--task-jobs-only-in-server-runtimes-withdrawn)      | Task jobs only in server runtimes (withdrawn)       | —                                                                                                                                                                                                                              | —          | —                                     |
| [FR-71](#fr-71--mismatched-task-runs)                             | Mismatched task runs                                | D-40; D-47; D-53; D-65; TDS-001 FR-111, FR-147, TDS-001 D-76; `executor.py:280`; `postgres/jobs.py:653-656`. D-74.                                                                                                             | 5          | FR-7, FR-8, FR-68, RQ-H-6             |
| [FR-72](#fr-72--client-wrapper-construction)                      | Client wrapper construction                         | D-50; D-55; TDS-001 FR-173.                                                                                                                                                                                                    | 2          | TDS-001 FR-173                        |
| [FR-73](#fr-73--result-of-start)                                  | Result of `start`                                   | D-52; D-81; D-82; TDS-001 FR-11, FR-17, FR-38, FR-59, FR-166, FR-171.                                                                                                                                                          | 8          | TDS-001 FR-38, FR-166, FR-171         |
| [FR-74](#fr-74--task-requests-named-by-their-task)                | Task requests named by their task                   | D-87; [R-4](#references), Routing Headers; TDS-001 FR-37; `src/draive/mcp/tasks/client.py:340`, `392-399`, `src/draive/mcp/http.py:114-123`, `1121-1145` and `tests/test_mcp_transport.py:430-463` at 24bc06a.                 | 3          | TDS-001 FR-37                         |
| [FR-75](#fr-75--task-requests-not-named-by-their-task)            | Task requests not named by their task               | D-87; D-88; [R-4](#references), Streamable HTTP: Routing Headers; TDS-001 FR-40, FR-138; `src/draive/mcp/http.py:114-123`, `694-705`, `816-824` and `tests/test_mcp_tasks_server.py:889-921` at 24bc06a.                       | 4          | TDS-001 FR-40, FR-138                 |
| [FR-76](#fr-76--task-creation-of-a-cancelled-request)             | Task creation of a cancelled request                | D-89; `src/draive/mcp/tasks/server.py:240-255`, `285-321`, `src/draive/utils/_tasks.py:23-57` and `tests/test_mcp_tasks_server.py:1252-1296` at 17f2f2f; haiway `context/jobs/access.py:394-400` at 0.74.2.                    | 2          | FR-3, FR-55                           |
| [FR-77](#fr-77--task-jobs-at-the-bridges-exit)                    | Task jobs at the bridge's exit                      | D-91; TDS-001 FR-117, FR-161; `src/draive/claude/_bridge.py:111-116`, `197`, `300-358` and `tests/test_claude_tools.py:1001-1045` at 17f2f2f; haiway `context/jobs/access.py:62-70`, `394-400` at 0.74.2.                      | 2          | FR-46, TDS-001 FR-117, TDS-001 FR-161 |
| [NFR-1](#nfr-1--strict-typing-and-state-rules)                    | Strict typing and `State` rules                     | D-7; TDS-001 NFR-1, NFR-2.                                                                                                                                                                                                     | 1          | —                                     |
| [NFR-2](#nfr-2--type-specific-helpers-on-the-class)               | Type-specific helpers on the class                  | D-7; TDS-001 NFR-7.                                                                                                                                                                                                            | 1          | —                                     |
| [NFR-3](#nfr-3--no-blocking-of-the-event-loop)                    | No blocking of the event loop                       | D-7; `AGENTS.md`, Concurrency & Async.                                                                                                                                                                                         | 1          | —                                     |

## References

Web sources were fetched on 2026-12-07 and, for R-3, R-4, R-17 to R-21, on 2026-12-11 (per
WebExplorer). `ext-tasks` files were read at tag `v0.2.3`, commit
`cc9aaac1047a9440b07486e38f37060bbebeef4c` (2026-11-04), and the specification at `main`, commit
`09781e83a0ff0367b7df591ceb21ad9562d0e229` (2026-12-07).

| ID   | Source                                                                                                                                                                                                                                                                       |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-1  | MCP Tasks extension overview, `https://modelcontextprotocol.io/extensions/tasks/overview.md` (TDS-001 R-13)                                                                                                                                                                  |
| R-2  | MCP extensions overview, `https://modelcontextprotocol.io/extensions/overview.md`                                                                                                                                                                                            |
| R-3  | `ext-tasks` README and history, `github.com/modelcontextprotocol/ext-tasks`, commits `cc9aaac` and `09781e8`                                                                                                                                                                 |
| R-4  | `ext-tasks` specification, `specification/2026-07-28/tasks.md` and `specification/draft/tasks.md`, commits `cc9aaac` and `09781e8`                                                                                                                                           |
| R-5  | Reserved.                                                                                                                                                                                                                                                                    |
| R-6  | `ext-tasks` schema, `schema/2026-07-28/schema.ts` and `schema.json`, commit `cc9aaac` (unchanged at `09781e8`)                                                                                                                                                               |
| R-7  | SEP-2663 Tasks Extension, `https://modelcontextprotocol.io/seps/2663-tasks-extension.md` (Final, created 2026-04-27)                                                                                                                                                         |
| R-8  | MCP 2026-07-28 Subscriptions, `https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions.md`; line numbers from `docs/specification/2026-07-28/basic/patterns/subscriptions.mdx` at `modelcontextprotocol/modelcontextprotocol` commit `e913a60` |
| R-9  | MCP 2026-07-28 Multi round-trip requests, `https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr.md`                                                                                                                                                  |
| R-10 | Claude Code MCP tasks announcement, `https://claude.com/changelog/claude-code-mcp-tasks` (2026-11-06)                                                                                                                                                                        |
| R-11 | MCP extensions client matrix, `https://modelcontextprotocol.io/extensions/client-matrix.md` (undated)                                                                                                                                                                        |
| R-12 | MCP conformance suite, `src/scenarios/server/tasks/`, `github.com/modelcontextprotocol/conformance`, commit `96a6f94` (2026-11-10)                                                                                                                                           |
| R-13 | [TDS-001](TDS-001-mcp-core.md), version 0.12                                                                                                                                                                                                                                 |
| R-14 | [TDS-002](TDS-002-mcp-skills.md)                                                                                                                                                                                                                                             |
| R-15 | haiway 0.73.0, and 0.74.0 where a citation names it, `haiway/context/jobs/`, `haiway/starlette/`, `haiway/postgres/jobs.py`, `haiway/types/sensitive.py`                                                                                                                     |
| R-16 | Codex MCP documentation, `https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli` (undated; no mention of tasks)                                                                                                                                                           |
| R-17 | Claude Code MCP documentation, `https://code.claude.com/docs/en/mcp` (undated, fetched 2026-12-11)                                                                                                                                                                           |
| R-18 | "Claude Code MCP tasks and elicitations", `https://flaviocopes.com/claude-code-mcp-tasks-elicitations.md` (updated 2026-11-04)                                                                                                                                               |
| R-19 | Python `hmac` documentation, `https://docs.python.org/3/library/hmac.html` (Python 3.15.3), `compare_digest` and `digest`                                                                                                                                                    |
| R-20 | RFC 4648, The Base16, Base32, and Base64 Data Encodings, §3.2 and §5, `https://www.rfc-editor.org/rfc/rfc4648` (October 2006)                                                                                                                                                |
| R-21 | RFC 2104, HMAC: Keyed-Hashing for Message Authentication, §3, `https://www.rfc-editor.org/rfc/rfc2104` (February 1997)                                                                                                                                                       |
| R-22 | Live probe of Claude Code 2.1.346, launched as draive launches it with an `http` entry in the `initialize` control request, against a logging Streamable HTTP stub, macOS, reported by the coordinator on 2026-12-14 (live probe 2026-12-14; TDS-001 R-42)                   |
