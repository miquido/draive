# TDS-001 — MCP core

- Status: implemented
- Version: 0.27 (round 27: the user's decisions of 2026-12-18 after the interop testing applied as
    D-131 and D-133, with the main agent's derived D-132 and D-134: `Mcp-Name` is sent and checked
    for `prompts/get`, `tasks/get`, `tasks/update` and `tasks/cancel` as for `tools/call` and
    `resources/read` (FR-37, FR-40, FR-138), and a tool whose `inputSchema` holds
    `patternProperties`, an `unevaluatedProperties` schema, or `unevaluatedProperties: false` next
    to a subschema the translation drops is skipped with a warning (FR-59); the grounding moved to
    the code commit 24bc06a; round 26: the grounding moved to 6d88d83, which requires haiway 0.74.0,
    with no change of requirement or decision; the user's decision of 2026-12-17 in TDS-003 (its
    D-86) applied as D-130: a task run on the tools bridge of an agent without a jobs runtime seeing
    the bridge's runtime is a documented limitation (FR-161); FR-161 states that the bridge enters
    its server in the task entering the bridge, as the code does, and the
    [`MCPClientSession`](#extensions) bullet names the raw-result request's signature and the
    private `tool_headers`, cited at 61d6e42; the status set to `implemented` at the final code
    commit 61d6e42 and the grounding stated against it; round 25: the user's decision of 2026-12-17
    in TDS-003 (its D-85) applied as D-129: the tools bridge's jobs runtime holds only its tasks,
    and the tools it serves see the agent's jobs runtime (FR-136, FR-161, FR-137), cited at 909456b;
    round 24: the user's decision of 2026-12-17 in TDS-003 (its D-82) applied as D-128: FR-171 records
    the private keyword-only `headers` argument of the raw-result request, cited at 2601347; round
    23: the attribute `request_timeout` of `MCPClientSession` (D-126) made normative and tested as
    FR-194 and D-127, cited at fae116f; round 22: TDS-002 D-66, the user's decision of 2026-12-16 on
    TDS-002 OQ-23, applied to the private extension seam as D-126: `MCPClientSession` gains
    `request_timeout`, and the listing deadline helper of FR-19 moves from `client.py` into
    `extensions.py` as `listing_deadline`, the core's behavior unchanged; its citation in
    [Unverified](#unverified) re-pinned at db2445b; round 21: the user's decision of 2026-12-16 on
    OQ-37 applied as D-124: haiway 0.73.1's refusal of JSON values nested about 35,000 levels or
    more accepted, C-17 resolved and OQ-37 closed; the citations of the haiway 0.73.1 pin re-pinned
    at 533d7e1 as D-125; the responsibilities of the Claude Code integration in
    [Components and responsibilities](#components-and-responsibilities) no longer name the
    connection cap D-120 removed; round 20: haiway 0.73.1 provides RQ-H-5 and draive pins it,
    applied as D-122: A-10 closed, the exposure of decoding cost removed from
    [Failure modes](#failure-modes), the refusal of very deep nesting recorded as C-17 with OQ-37
    open; the citations of the `mcp-swap` commits re-pinned at the landed e006f4a as D-123; round
    19: the user's decisions of 2026-12-15 on Q-4 and Q-5 of the R2 re-check applied as D-120 and
    D-121: the connection cap of the tools bridge removed, with the exposure that remains accepted
    in [Failure modes](#failure-modes) and FR-193 stating that open connections never refuse a
    request (FR-117, FR-190), and malformed request metadata answered `-32602` after the version
    check (FR-7, FR-138 step 9); round 18: the decisions of 2026-12-15 on the R2 review applied: the
    user's answers to Q-1 to Q-3 as D-114 to D-116, the main agent's triage as D-117 and the
    SubtaskManager's choices within Q-1 as D-118 and D-119: the endpoint decides authorization from
    the headers before it reads the body (FR-138, FR-111, FR-88, C-5 moot), the tools bridge caps
    its connections at 64 and bounds the headers and the body of a request by deadlines of 10 s with
    `Connection: close` on answers that leave the body unread (FR-117, FR-190 to FR-192), `NO_PROXY`
    and `no_proxy` seeded from each other (FR-128), the process' logging configuration left
    untouched by the bridge (FR-120, C-6 moot), and the pins and the proxy bypass applied to the
    settings' `env` (FR-90, FR-128, FR-84); round 17: the user's decisions of 2026-12-15 on Q-9,
    Q-11 and Q-12 applied as D-110 to D-112, with the coordinator's D-113: configured headers named
    like a header of the transport refused at construction with `ValidationError` as FR-189, the
    deadline of FR-20 started before the authentication hook, `MCP_DEFAULT_MESSAGE_LIMIT` lowered to
    16 MiB with its remaining linear cost in [Failure modes](#failure-modes), and `const`,
    `default`, `enum`, `examples` values and property names no longer read as references in FR-59;
    round 16: the user's decisions of 2026-12-15 on Q-5 to Q-8 applied as D-105 to D-107 and D-109,
    with the coordinator's D-108: the client checks no call arguments and no `structuredContent`
    against the server's schemas, which withdraws FR-74 and FR-176 to FR-183, the translated
    parameters are held to `MCP_SCHEMA_VALUE_LIMIT` as FR-186, and methods a server does not handle
    are recorded as `unknown` as FR-187 and FR-188; round 15: the user's decisions of 2026-12-15
    applied as D-101 to D-104: the cost of decoding before authorization requested from haiway as
    RQ-H-5, costly schema shapes refused and `pattern` not evaluated as FR-176 to FR-183, one deadline
    over the pages of a listing in FR-19 and the resource page cache bounded as FR-184, and the
    server of `MCPProtocolError` optional as FR-185; round 14: plan step 0.4 of 2026-12-14: the
    trust boundary of the bridge token corrected, the citations re-grounded at 4fa0d24 as D-98, the
    live probes of Claude Code 2.1.346 and codex-cli 0.177.0 recorded as D-99, and the bridge token
    kept out of reported output as FR-175 and D-100; round 13: haiway 0.73.0 provides TDS-003
    RQ-H-4, applied as D-96, and every haiway citation is re-grounded at 0.73.0 as D-97; round 12:
    the user's decisions of 2026-12-14 applied as D-69 to D-75, the SubtaskManager's as D-76 to
    D-78, the main agent's review triage as D-79 to D-91 and D-95, the user's answers of 2026-12-14
    as D-92 and D-94 and the main agent's triage of D-92 as D-93; round 11: TDS-003 v0.4 applied as
    D-66, the answers of 2026-12-12 as D-67 and D-68)
- Date: 2026-12-18
- Author: not given by the brief
- Grounded at: 24bc06a (branch `feature/mcp-rewrite`, clean), the final code commit of this
    document: the last commit changing `src/` or `tests/`; the citations that name 24bc06a are read
    there. Against 6d88d83, 24bc06a and its parent 4fc4d39 change only `src/draive/mcp/http.py`,
    `src/draive/mcp/_schema.py`, `tests/test_mcp_endpoint.py`, `tests/test_mcp_schema.py`,
    `tests/test_mcp_tasks_server.py`, `tests/test_mcp_tools.py` and `tests/test_mcp_transport.py`
    besides `specs/` and `CHANGELOG.md` (D-131 to D-134), and no citation that names 6d88d83 or
    61d6e42 names one of those files, so every such citation also holds at 24bc06a. 6d88d83 updates
    haiway from 0.73.1 to 0.74.0 and the other dependencies: against 61d6e42, the implementation's
    final commit, it changes `pyproject.toml`, `uv.lock`, `docs/guides/Postgres.md` and one line of
    `tests/test_mcp_tasks_job.py`, which no citation names, and no line of `src/`, so every citation
    that holds at 61d6e42 also holds at 6d88d83; the citations that name 61d6e42 are read there
    (D-130). Citations of draive name the commit they were read at and hold at that commit, each an
    ancestor of 61d6e42 on the same branch: e006f4a (the landed MCP swap; haiway 0.73.1, uvicorn
    0.56.0 and h11 0.16.0 as installed in `.venv`); 533d7e1, the child of e006f4a that pins haiway
    0.73.1 (D-122): it changes only `pyproject.toml`, `uv.lock`, `tests/test_mcp_types.py` and
    `specs/`, and no citation at e006f4a names those three files, so every citation at e006f4a also
    holds at 533d7e1 (D-125); db2445b (D-126); fae116f (D-127); 2601347 (D-128); and 909456b
    (D-129). Between 909456b and 61d6e42, `src/` is unchanged and `tests/` differs only in
    `tests/test_claude_tools.py`, which no citation at 909456b names, so every citation at 909456b
    also holds at 61d6e42; citations at the earlier commits were not re-read at 61d6e42, and files
    they cite changed since (`git diff --stat <commit> 61d6e42`). Citations that name no commit are
    read at 4fa0d24 (main at 6dcecab with the specification commits), an ancestor of e006f4a on the
    same branch, and describe the system before the rewrite (D-123). Commits between 6d88d83 and
    4fc4d39 change only this catalog's documents and `CHANGELOG.md`. Citations of haiway under
    `.venv/lib/python3.15/site-packages/haiway/` are of haiway 0.73.1 unless they name 0.74.0, which
    `.venv` holds since 6d88d83; 0.74.0 changes `__init__.py`, `context/__init__.py`,
    `context/jobs/`, `postgres/client.py`, `postgres/jobs.py` and the native extension
    `_native/_nstruct` against 0.73.1 (`diff -rq` of the two installs), so lines cited in those
    files can differ at 0.74.0. 7bc4353, which D-83, D-87, D-98 and OQ-24 name, is "Add MCP rewrite
    design specs" as committed before the branch was rebased, on main's 328ce70; it is on no branch
    now. Its rebased counterpart b2675c3 carries the same patch on main's dbd60c1, but the trees of
    the two differ in 22 files of `src/`, so the citations read at 7bc4353 are not rewritten to
    b2675c3. MCP pages quoted for D-71 are cited at `modelcontextprotocol/modelcontextprotocol`
    commit e913a6032fb7dcb9862ddf25953f07cbc6f2c563
- Related: [TDS-002](TDS-002-mcp-skills.md) (MCP skills, built on this core; its "Required from
    TDS-001" table is applied here as D-64); [TDS-003](TDS-003-mcp-tasks.md) (MCP tasks, built on
    this core; its "Required from TDS-001" table of version 0.4 is applied here as D-65 and D-66)

## Purpose

This specification defines a from-scratch implementation of the Model Context Protocol (MCP)
revision `2026-07-28` in `src/draive/mcp/`: protocol types, the HTTP transport, client and server,
with a client authentication hook, written in draive and haiway idioms. It replaces the `mcp` Python
SDK dependency entirely, specifies the migration of every current consumer, and defines the private
extension seam the MCP Tasks and Skills extensions plug into (D-72), with the core changes the
skills specification (D-64) and the tasks specification (D-65) require. Its audience are the draive
maintainers who implement it.

The document is `implemented`: every question is resolved (see [Open questions](#open-questions)),
and the implementation is complete at 61d6e42. Nothing of this document waits on haiway: haiway
0.73.0 provides [TDS-003 RQ-H-4](TDS-003-mcp-tasks.md#required-from-haiway) (D-94, D-96), and haiway
0.73.1, which draive pinned, provides the linear validation of JSON values this document asked for
([RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values), D-101, D-122). draive requires
haiway 0.74.0 since 6d88d83 (`pyproject.toml:27`), on which RQ-H-5 was not measured again
([Unverified](#unverified)). The live check of Claude Code that the tasks of the tools bridge waited
on (FR-160) passed on 2026-12-16, with task tools run synchronously ([TDS-003](TDS-003-mcp-tasks.md)
D-77). The one change the catalog still waits on from haiway is TDS-003's
[RQ-H-6](TDS-003-mcp-tasks.md#rq-h-6--identifier-of-the-running-job), for the job ID in the log
records of task runs.

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals. Quotations of the MCP specification and of RFCs keep their own capitalised keywords; they
bind the protocol, not this document.

## Glossary

| Term                  | Definition                                                                                                                                                                                                                                                                                |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MCP                   | Model Context Protocol, revision `2026-07-28` unless a revision is named ([R-1](#references)).                                                                                                                                                                                            |
| Supported version     | The only protocol version this implementation speaks: `2026-07-28` (D-6).                                                                                                                                                                                                                 |
| Modern revision       | An MCP revision that carries version, identity and capabilities in per-request `_meta` (`2026-07-28` and later), per [R-3](#references).                                                                                                                                                  |
| Legacy revision       | An MCP revision that establishes a session with an `initialize` handshake (`2025-11-25` and earlier), per [R-3](#references).                                                                                                                                                             |
| Legacy peer           | A client or server that speaks only legacy revisions. Unsupported (D-6).                                                                                                                                                                                                                  |
| Message               | One JSON-RPC 2.0 request, notification, result response or error response.                                                                                                                                                                                                                |
| Peer                  | The client end or the server end of one transport.                                                                                                                                                                                                                                        |
| Transport             | The component moving messages between two peers; `draive.mcp` has only the HTTP transport (D-20).                                                                                                                                                                                         |
| HTTP transport        | Streamable HTTP: each client message is its own POST to the MCP endpoint, answered with one JSON body or an SSE stream ([R-5](#references)).                                                                                                                                              |
| MCP endpoint          | The single URL of a server's HTTP transport ([R-5](#references)).                                                                                                                                                                                                                         |
| Request metadata      | The `_meta` keys `io.modelcontextprotocol/protocolVersion`, `io.modelcontextprotocol/clientCapabilities` and `io.modelcontextprotocol/clientInfo` carried by every client request ([R-2](#references)).                                                                                   |
| Input-required result | A result with `resultType: "input_required"` of the multi round-trip request pattern (MRTR), carrying `inputRequests`, `requestState` or both ([R-6](#references)).                                                                                                                       |
| Subscription          | One `subscriptions/listen` request and the notifications delivered for it, identified by the request's JSON-RPC ID ([R-7](#references)).                                                                                                                                                  |
| Extension             | An optional protocol addition identified by a prefixed name such as `io.modelcontextprotocol/tasks`, negotiated through the `extensions` field of capabilities ([R-3](#references)).                                                                                                      |
| `MCPClient`           | The draive client of one MCP server. Name kept from the current API (`src/draive/mcp/client.py:162`).                                                                                                                                                                                     |
| `MCPClients`          | The draive aggregate of several `MCPClient`s (`src/draive/mcp/client.py:1311`).                                                                                                                                                                                                           |
| `MCPServer`           | The draive server exposing draive tools and resources over MCP (`src/draive/mcp/server.py:77`).                                                                                                                                                                                           |
| Model-visible failure | A tool failure whose text the model sees: `ToolError`, `ToolArgumentsException` and MCP `isError` results; any other exception is shown by its type name only (`src/draive/tools/toolbox.py:704-714`).                                                                                    |
| Tools bridge          | `ClaudeCodeToolsBridge`, which serves draive tools to one Claude Code run; today over a Unix socket and a stdio relay (`src/draive/claude/tools.py:41-173`), after this change over a loopback HTTP listener (FR-82).                                                                     |
| Host context          | The haiway context an `MCPServer` endpoint runs in: a request scope that haiway's `ContextMiddleware` opens for a `ServerContext` that lists the server among its disposables, or the context the tools bridge builds (FR-161); it carries the serving state and a jobs runtime (FR-131). |
| Serving state         | The private `State` entering an `MCPServer` returns: the server it belongs to and its prepared skill entries; bound in the host context (FR-131).                                                                                                                                         |
| Endpoint              | `MCPServer.endpoint`, the ASGI application answering the MCP endpoint inside a host context (FR-134, FR-137).                                                                                                                                                                             |
| Skill file            | A file of a skill an `MCPServer` serves, at `skill://<name>/<path>` (TDS-002 FR-3); readable through `resources/read`, never listed (FR-53).                                                                                                                                              |
| Bridge token          | The per-run bearer token that authenticates Claude Code to the tools bridge (FR-115).                                                                                                                                                                                                     |
| Authentication hook   | `MCPClientAuthentication`, the application-supplied functions that add headers to each request of an HTTP client and decide on retries after 401 and 403 (FR-122, FR-123).                                                                                                                |
| Jobs runtime          | What haiway's `Jobs.scope(store=..., concurrency_limit=...)` binds while it is entered: it claims and runs the jobs of its store. The host provides it: a `ServerContext` enters one in its lifespan, the tools bridge its own (FR-161; TDS-003 Glossary).                                |
| Task job              | The one haiway job `draive.mcp` registers at import to run task tools; the server name travels in its argument (D-70, TDS-003 FR-7).                                                                                                                                                      |
| Listing               | All the pages one call of `tools_fetch` or one call of `resources_list` of an `MCPClient` requests, following `nextCursor` (FR-19).                                                                                                                                                       |

## Decisions

| ID    | Question                                                                                                                                                                                       | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Source                                                                                                                                     | Date       |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| D-1   | brief                                                                                                                                                                                          | MCP is implemented from scratch without the `mcp` SDK, in draive and haiway idioms: `State` for protocol messages and configuration, `ctx` scoping and disposables for connection lifecycles, `ctx.spawn` for concurrency, `ctx.log_*` and `ctx.record_*` for observability, typed exceptions, async everywhere.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | brief                                                                                                                                      | 2026-12-07 |
| D-2   | brief                                                                                                                                                                                          | The target is the latest stable MCP revision, verified from the official sources: `2026-07-28` ([R-1](#references), [R-11](#references)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | brief                                                                                                                                      | 2026-12-07 |
| D-3   | brief                                                                                                                                                                                          | The MCP Tasks extension (on haiway durable jobs) and the MCP Skills extension (`io.modelcontextprotocol/skills`) are specified separately; this core defines how extensions plug in.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | brief                                                                                                                                      | 2026-12-07 |
| D-4   | brief                                                                                                                                                                                          | The project is pre-release: no backward-compatibility guards or opt-in gating, new features on by default; consumers are migrated, the old API is not kept.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | brief                                                                                                                                      | 2026-12-07 |
| D-5   | brief                                                                                                                                                                                          | Project rules bind: model-visible failures stay visible and other exception messages are redacted to their type; public type-specific helpers are class or static methods; each layer releases its streams in an inline `try`/`finally`; no `from __future__ import annotations` in modules defining `State`; experimental protocol features stay off and are documented.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | brief                                                                                                                                      | 2026-12-07 |
| D-6   | [OQ-1](#oq-1--protocol-eras-per-side)                                                                                                                                                          | Modern only, both sides: one protocol engine for `2026-07-28`; no `initialize` or legacy fallback on client or server, and no HTTP+SSE; legacy peers (MCP TypeScript SDK 1.x servers, legacy clients) are unsupported. The consequences for the Claude Code and Codex integrations are specified; if Codex cannot speak `2026-07-28` that is an open question.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                                                                                       | 2026-12-07 |
| D-7   | [OQ-2](#oq-2--elicitation-and-server-input-requests)                                                                                                                                           | Neither side: no elicitation capability; the MRTR mechanics are kept only as far as the protocol requires.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                                                                                                                       | 2026-12-07 |
| D-8   | [OQ-3](#oq-3--prompts-and-completions)                                                                                                                                                         | Neither: prompts and completions are out of scope.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                                                                                       | 2026-12-07 |
| D-9   | [OQ-4](#oq-4--deprecated-client-features)                                                                                                                                                      | None of them: no Roots, Sampling or Logging.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                                                                                       | 2026-12-07 |
| D-10  | [OQ-5](#oq-5--authorization)                                                                                                                                                                   | Superseded by D-34. Client OAuth in this spec: discovery (protected resource metadata, authorization server metadata), the authorization-code flow with PKCE, resource indicators, client ID metadata documents and token refresh, through an application-supplied redirect handler and pluggable token storage (a `State` or protocol in `ctx`; no secrets logged; the `Sensitive` serialization caveat noted). Server-side authorization is not asked for; its scope is stated and a question raised if one is needed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-11  | [OQ-6](#oq-6--http-stack)                                                                                                                                                                      | Partly superseded by D-69 (request scopes come from the host). HTTPClient and Starlette: the `mcp` extra pulls `haiway[httpx]` and Starlette; `asgi()` returns a Starlette application with request scopes from haiway's `ContextMiddleware`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                                                                                       | 2026-12-07 |
| D-12  | [OQ-7](#oq-7--json-schema-2020-12-validation)                                                                                                                                                  | Superseded by D-105. Translate and validate: `jsonschema` joins the `mcp` extra; the client validates arguments before sending and `structuredContent` on receipt; translation still feeds the model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                                                                                       | 2026-12-07 |
| D-13  | [OQ-8](#oq-8--tool-name-collisions-across-servers)                                                                                                                                             | Prefixed on collision: only colliding names become `<identifier>_<name>`; others keep their names.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                                                                                       | 2026-12-07 |
| D-14  | [OQ-9](#oq-9--client-caching-and-change-notifications)                                                                                                                                         | Cache by `ttlMs`, no subscription: reuse a fresh result.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-15  | [OQ-10](#oq-10--server-cache-fields)                                                                                                                                                           | 0 and private, as constants: always stale, never shared.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-16  | [OQ-11](#oq-11--limits-and-default-durations)                                                                                                                                                  | Partly superseded by D-71 (no server keep-alive), D-75 (the MRTR and schema limits become constants) and D-112 (`message_limit` 16 MiB). Accept as proposed; the stdio-only limits are dropped per D-20.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-17  | [OQ-12](#oq-12--http-server-response-mode)                                                                                                                                                     | JSON except subscriptions: one JSON body per request; SSE only for `subscriptions/listen`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                                                                                                                       | 2026-12-07 |
| D-18  | [OQ-13](#oq-13--structured-content)                                                                                                                                                            | Map to artifacts: `structuredContent` maps to `ArtifactContent` on the client, and `ArtifactContent` returned by a served tool becomes `structuredContent` with its JSON text kept as a text block, with `outputSchema` left out.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                                                                                       | 2026-12-07 |
| D-19  | [OQ-14](#oq-14--progress)                                                                                                                                                                      | None: no progress tokens sent, no progress emitted.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                                                                                                                       | 2026-12-07 |
| D-20  | [OQ-15](#oq-15--stdio-standard-error-and-restarts)                                                                                                                                             | "remove stdio support, use only HTTP": `draive.mcp` ships only the Streamable HTTP transport, on both client and server, with no stdio transport at all; the stdio requirements are withdrawn.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                                                                                       | 2026-12-07 |
| D-21  | [OQ-16](#oq-16--server-page-size)                                                                                                                                                              | Single page: every list whole, no `nextCursor`; every cursor is invalid.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-22  | [OQ-17](#oq-17--metrics)                                                                                                                                                                       | Per method and outcome: `mcp.requests` (count) and `mcp.request.duration` (ms), attributes `mcp.method`, `mcp.outcome`, `mcp.server`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                                                                                       | 2026-12-07 |
| D-23  | [OQ-18](#oq-18--claude-code-prerequisites)                                                                                                                                                     | Override, no version check: the pins are applied after `config.env`; an older Claude Code fails at run start with FR-92.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-24  | [OQ-19](#oq-19--server-side-authorization)                                                                                                                                                     | Partly superseded by D-74 (the hook moves to the constructor with its principal class). Validation hook: `MCPServer.asgi(authorizing=...)` takes a function from the token to a principal `State` bound in the context; a rejected token gets 401 with `resource_metadata`; the metadata document is served from configuration. Partly superseded by D-34: bare `Bearer` challenge, no metadata document.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                                                                                       | 2026-12-07 |
| D-25  | [OQ-20](#oq-20--missing-token-store)                                                                                                                                                           | Superseded by D-34. In memory per client: tokens live in the `MCPClient` instance and are dropped on exit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                                                                                                                       | 2026-12-07 |
| D-26  | [OQ-21](#oq-21--codex-live-fixture)                                                                                                                                                            | Verify first: a live probe of the pinned Codex decides; the probe runs against a Streamable HTTP MCP server since stdio is gone, and OQ-21 stays open until its result. Applied 2026-12-07 with the probe result ([R-39](#references)): keep the fixture.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                                                                                       | 2026-12-07 |
| D-27  | [OQ-27](#oq-27--native-stdio-mcp-servers-of-the-agent-integrations)                                                                                                                            | Also native entries: `CodexStdioMCPServer` and the stdio (command) entries of `ClaudeCodeConfig.mcp_servers` are removed with their tests and docs; `DRAIVE_MCP_*` stays for HTTP bearer tokens.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | user                                                                                                                                       | 2026-12-07 |
| D-28  | [OQ-24](#oq-24--http-server-for-the-tools-bridge)                                                                                                                                              | Partly superseded by D-80 (`Server.serve` with a subclass). uvicorn, in the `mcp` extra, driven without `Server.serve`: pre-bound sockets and `log_config=None`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | user                                                                                                                                       | 2026-12-07 |
| D-29  | [OQ-26](#oq-26--authentication-of-the-tools-bridge)                                                                                                                                            | Static bearer header in the run's `mcp.json`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                                                                                       | 2026-12-07 |
| D-30  | [OQ-28](#oq-28--ending-subscriptions-before-the-host-drains-connections)                                                                                                                       | Superseded by D-71. Explicit close method: `MCPServer.close_subscriptions()`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                                                                                       | 2026-12-07 |
| D-31  | [OQ-22](#oq-22--several-artifacts-in-one-tool-result)                                                                                                                                          | Only a single artifact: `structuredContent` only when exactly one artifact is returned; otherwise every artifact becomes a text block of its JSON.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                                                                                       | 2026-12-07 |
| D-32  | [OQ-23](#oq-23--structured-content-on-the-client)                                                                                                                                              | Artifact only, tool name: content blocks dropped when `structuredContent` is present; the artifact's category is the tool's name.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                                                                                       | 2026-12-07 |
| D-33  | [OQ-25](#oq-25--where-the-server-publishes-protected-resource-metadata)                                                                                                                        | Superseded by D-34. Under the mount path: `asgi(resource_metadata=...)` answers GET `<mount>/.well-known/oauth-protected-resource` and names that URL in the 401; required whenever `authorizing` is given.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                                                                                       | 2026-12-07 |
| D-34  | change from the user, overriding D-10, D-25 and D-33                                                                                                                                           | "postpone OAuth support": the core lets OAuth be applied later as a separate follow-up without changing the core. The client gets a pluggable authentication hook called per request to add headers and told about 401 and 403 responses so it can refresh and the client can retry a bounded number of times; static headers keep working. The server keeps the bearer validation hook of D-24 with a bare `Bearer` challenge and an optional extension point to announce `resource_metadata`; protected resource metadata is postponed. The OAuth limits of D-16 are dropped.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user                                                                                                                                       | 2026-12-07 |
| D-35  | [OQ-29](#oq-29--authentication-retry-limit)                                                                                                                                                    | 1: one refresh per request; a second rejection fails it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-36  | [OQ-30](#oq-30--subscriptions-requested-after-closing)                                                                                                                                         | Superseded by D-71. Refuse with 503: no acknowledgement; the client sees the endpoint as temporarily unavailable, as for requests outside the lifespan (FR-114).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | user                                                                                                                                       | 2026-12-07 |
| D-37  | uvicorn version range (risk A-7)                                                                                                                                                               | Superseded by D-80. `uvicorn~=0.55.0` (patch releases only).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                                                                                       | 2026-12-07 |
| D-38  | native stdio servers outside the agents' own config (conflict raised in round 4)                                                                                                               | Scope accepted: plugin, subagent and project-settings stdio servers are out of scope; FR-127 checks user entries only; kept stated in [Compatibility and migration](#compatibility-and-migration).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                                                                                       | 2026-12-07 |
| D-39  | finding 1 of the review: lifespan of a mounted application                                                                                                                                     | Partly superseded by D-69 (the server is a disposable of its host; no lifespan of its own). `MCPServer` exposes its lifespan publicly, as an async context manager usable as a Starlette `lifespan`, for a host to compose into its own lifespan when mounting; an application of `asgi()` run on its own runs it itself; without it entered the application answers 503 (FR-114). The bridge's routing serves `POST /mcp` with no redirect, and the documentation gives the same guidance for mounting.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-40  | finding 2: 4xx statuses on the discovery probe                                                                                                                                                 | FR-89 excludes 401, 403, 413 and 429; FR-123 and the failure modes table govern them.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-41  | finding 3: order of the endpoint's checks                                                                                                                                                      | Partly superseded by D-69 and D-71 (the serving check replaces the lifespan check; no subscriptions-after-closing check) and by D-114 (authorization moves before the body, after the method check). One requirement gives the full order: `Origin`; legacy `initialize` detected from the body (`-32022`); required headers (`-32020`); protocol version; authorization (FR-111); lifespan (503, FR-114); subscriptions after closing (503); method routing.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-42  | finding 4: names of removed members in the documentation                                                                                                                                       | A named migration section is exempt from the documentation check, and that section names the removed members.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-43  | finding 7: `url` validation                                                                                                                                                                    | Rejecting a `url` that is not an absolute `http` or `https` URL is new behavior with its own requirement and test.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-44  | finding 8: HTTP client, timeouts and redirects                                                                                                                                                 | The HTTP client owns its own haiway `HTTPXClient` built from its settings; tests inject an `HTTPRequesting`-compatible client through an explicit parameter, never through a context lookup. `request_timeout` (60 s) applies to normal requests. `subscriptions/listen` uses a finite read timeout derived from the keep-alive interval (3× in the brief's example) and treats its expiry as a dead stream. Redirects are not followed and a 3xx raises `MCPHTTPError`, so hook headers never cross origins.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-45  | finding 9: context of the bridge's requests                                                                                                                                                    | Each ASGI call of the bridge runs in the context captured when the bridge was entered, through an explicit wrapper as today's bridge does, not through `ContextMiddleware` with its default observability; the context and observability of a general `asgi()` application are specified.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-46  | finding 15: proxies and the loopback bridge                                                                                                                                                    | Partly superseded by D-115 (a variable unset or empty starts from the value of the other) and extended by D-117 (the settings' `env`). The launch environment of FR-90 adds `127.0.0.1` and `localhost` to `NO_PROXY` and `no_proxy`, merged with any inherited value.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-47  | finding 16: `SystemExit` from uvicorn startup                                                                                                                                                  | The bridge converts any startup failure, `SystemExit` included, into `ClaudeCodeUnavailable`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-48  | finding 17: ID of a resend after 401 or 403                                                                                                                                                    | A resend of FR-123 keeps the JSON-RPC ID of the request it resends.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-49  | finding 17: graceful end of a subscription on the client                                                                                                                                       | The client's subscription iterator ends normally on a graceful server end (empty result, then `notifications/cancelled`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-50  | finding 17: bound of `close_subscriptions`                                                                                                                                                     | Superseded by D-56. The wait for closing messages is bounded by `request_timeout`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-51  | finding 17: disposables and several applications                                                                                                                                               | Superseded by D-69. Disposables are entered once per `MCPServer` lifespan, and the applications of one server share that single lifespan, with no concurrent re-entry.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-52  | finding 21: uvicorn access log of the bridge                                                                                                                                                   | Partly superseded by D-116 and D-119 (the logging configuration of the process is left untouched; the access records are turned off in the bridge's HTTP protocol, not through `Config`). The bridge sets `access_log=False`; the library log lines that remain are listed, as acceptable or suppressed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-53  | finding 25: requirements stronger than the MCP text                                                                                                                                            | Partly superseded by D-105 (FR-59 reads no `outputSchema` and raises on none). FR-21, FR-39 (no `notifications/cancelled`) and FR-59 (raise on an `outputSchema` failure) keep their choices, labelled derived design choices in their rationales.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-54  | [OQ-31](#oq-31--keep-alive-interval-of-the-client)                                                                                                                                             | Client setting: `streamable_http(keep_alive_interval: float = 15.0)`, with a listen read timeout of 3× that.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                                                                                       | 2026-12-07 |
| D-55  | [OQ-32](#oq-32--observability-of-a-general-application)                                                                                                                                        | Partly superseded by D-69 and D-74 (the parameter moves to the constructor and feeds the `ServerContext` of `asgi()`). `observability` parameter: `asgi(observability: Observability \| Logger \| ObservabilityPreparing \| None = None)`, passed to the `ServerContext`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                                                                                       | 2026-12-07 |
| D-56  | [OQ-33](#oq-33--bound-of-the-wait-of-close_subscriptions), superseding D-50                                                                                                                    | Superseded by D-77. Server setting: `MCPServer(close_timeout: float = 60.0)`; streams still open at the bound are closed without their closing messages.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-57  | FR-89 reading of 413 and 429 (round 6 report)                                                                                                                                                  | Confirmed: 413 and 429 always raise `MCPHTTPError` with their status, whatever the body.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                                                                                                                       | 2026-12-07 |
| D-58  | second review 1 and 2: request scopes of a general application                                                                                                                                 | Superseded by D-69. General `asgi()` applications use neither haiway's `ContextMiddleware` nor its `ServerContext` for request scopes. `MCPServer` owns its lifespan state (the disposables' states, entered once per D-51). Each application runs steps 1 to 10 of FR-138 outside any request scope, then opens its own `ctx.scope(...)` for routing and dispatch with the lifespan's states and that application's `observability` (D-55; the root logger when `None`), mirroring D-45's explicit wrapper for the bridge.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-59  | second review 3: timeout and redirects of an injected client                                                                                                                                   | Every HTTP request passes `follow_redirects=False` and a `timeout` explicitly (`request_timeout`, or 3× `keep_alive_interval` for `subscriptions/listen`), whichever client is used.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-60  | second review 5: teardown order                                                                                                                                                                | Superseded by D-77. On exit, `MCPServer.lifespan` cancels in-flight handlers and awaits them bounded by `close_timeout`, then exits the disposables. The bridge constructs its `MCPServer` with `close_timeout` equal to the bridge `grace` and drops the separate post-shutdown grace wait.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-61  | second review 7: library log records of the bridge                                                                                                                                             | The uvicorn records that remain on the pre-bound-socket path are accepted rather than suppressed, since suppressing them would change global logging configuration; FR-120 lists them.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-62  | second review 8: HTTP methods other than POST                                                                                                                                                  | Every HTTP method other than POST is answered with 405, as the protocol says for GET and DELETE.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-63  | second review 8: POSTed JSON-RPC responses                                                                                                                                                     | A POSTed JSON-RPC result or error is answered with 400 and an unaddressed `-32600`, since the client MUST NOT send responses.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                                                                                                                 | 2026-12-07 |
| D-64  | [TDS-002](TDS-002-mcp-skills.md), Required from TDS-001, RQ-1 to RQ-12                                                                                                                         | Partly superseded by D-69 (skill entries prepared on entering the server). Apply the core changes TDS-002 requires: `MCPServer(skills: Iterable[Skill] = ())` with its validation (TDS-002 D-11); skill entries prepared on entering the server lifespan (TDS-002 D-12); skill files sent as UTF-8 text, else as blobs (TDS-002 D-13); the derived skills extension with core fallback (TDS-002 D-14) and directory reads (TDS-002 D-23); skill files readable but not listed (TDS-002 D-18); the Claude Code bridge serving skills (TDS-002 D-26); and `MCPClient.identifier` kept in the interface table (TDS-002 D-27, the main agent's).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user, via TDS-002 (RQ-8: main agent, TDS-002 D-27)                                                                                         | 2026-12-07 |
| D-65  | [TDS-003](TDS-003-mcp-tasks.md), Required from TDS-001, RQ-1 to RQ-10                                                                                                                          | Partly superseded by D-69 (no `concurrency_limit`; the jobs runtime is the host's), D-70 (one static task job) and D-71 (no `subscription_filters` agreement). Apply the core changes TDS-003 requires: a wrapped core method runs without its wrapper for a client not declaring the extension, also with `unsupported="reject"` (RQ-1, TDS-003 D-18, D-35); `MCPServer(tasks: MCPServerTasks \| None = None)` with its validation and the derived tasks extension, `concurrency_limit` 2 (TDS-003 D-13, D-16, D-30) and `poll_interval` 1.0 s (TDS-003 D-31) (RQ-2); the task job registered or reused and the jobs runtime entered in the server lifespan after the disposables and the skill entries, and exited before them (RQ-3, TDS-003 D-13, D-14); `MCPRequest` serializable and rebuilt for task-run tools (RQ-4, TDS-003 D-15); tasks on the Claude Code bridge after a live check (RQ-5, TDS-003 D-28); private accessors for the principal, the server's tools, the core `tools/call` handler and the client-side result conversion (RQ-6, RQ-7, RQ-9, TDS-003 D-15, D-20); `MCPClientSession.identifier` (RQ-8, TDS-003 D-11, D-20); extension members of a `subscriptions/listen` filter and of its acknowledgement, in the per-member form `subscription_filters` derived here (RQ-10, TDS-003 D-27; FR-167).                                                                                                                                                                                             | user, via TDS-003 (RQ-1 and the derived extension's form: main agent, TDS-003 D-35; the `poll_interval` default: main agent, TDS-003 D-31) | 2026-12-11 |
| D-66  | [TDS-003](TDS-003-mcp-tasks.md) version 0.4, Required from TDS-001, RQ-7 amended, RQ-11 and RQ-12 new                                                                                          | Partly superseded by D-69 (no `_MCPTasksServing`, no bound of a lifespan exit) and D-75 (RQ-12 dropped). Apply the review triage of TDS-003: the core `tools/call` handler run for extensions catches only `Exception` and lets `asyncio.CancelledError` propagate (RQ-7, TDS-003 FR-69); with `tasks`, the lifespan binds the private `_MCPTasksServing` (TDS-003 FR-68) in the context where it then enters `Jobs.scope` and gives extension code the lifespan's states (RQ-11, TDS-003 D-37); a client result completion runs in the context of the caller of `request` (RQ-12, TDS-003 FR-67, D-41); the bound of the lifespan exit covers the whole shutdown of `Jobs.scope` (TDS-003 FR-58 as amended).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent, via TDS-003 v0.4 (its review triage, TDS-003 D-36 to D-45)                                                                     | 2026-12-12 |
| D-67  | [OQ-34](#oq-34--listing-of-the-result-conversion)                                                                                                                                              | Superseded by D-105 as far as it concerns the schema check: the conversion of FR-166 checks no schema and reads no listing; that it sends no request stays. Listing at hand: the conversion of FR-166 uses the last complete tool listing the client received in its current connection, whatever its freshness, and sends no request; a result read before any listing is converted without the schema check.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                                                                                       | 2026-12-12 |
| D-68  | launching Claude Code for tasks (TDS-003 Non-goals, C-4)                                                                                                                                       | Kept a non-goal: the bridge serves tasks, and how draive launches Claude Code is unchanged.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                                                                                       | 2026-12-12 |
| D-69  | U1: haiway-native hosting                                                                                                                                                                      | `MCPServer` becomes a haiway `Disposable` whose entering prepares the skill entries and returns a private serving `State`; it provides an endpoint that runs inside the host's ambient request scope, which haiway's `ServerContext` and `haiway.starlette.application` open; tasks spawn on the host's jobs runtime; `asgi()` stays as a convenience building `application(ServerContext(disposables=(*disposables, server), observability=..., jobs_store=...), routes=[...])` and returns `ASGIApp`; the tools bridge is its own small host: the agent's captured context plus its own `Jobs.scope` with an in-memory store. Removes or rewrites FR-131 to FR-133, FR-137, FR-157, FR-158, FR-169, step 10 of FR-138 (FR-114), C-8 and C-10. Supersedes D-51, D-58, parts of D-11, D-39, D-41, D-55, D-64, D-65 and D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-70  | U2: one static task job                                                                                                                                                                        | One task job is registered at import in `draive.mcp`; the server name travels in the job argument and the task-ID HMAC label; a run naming a server that is not the one serving in the runtime's context fails the task with a fixed error; trade-off documented: one jobs store per MCP server. Tasks on the bridge are gated only by the live check of TDS-003 FR-61. Supersedes the registered-or-reused job of D-65 (C-11).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-71  | U3: ack and close subscriptions (allowed by the verified MCP text)                                                                                                                             | `subscriptions/listen` is answered with the acknowledgement notification carrying an empty `notifications` object, then the completion result, then `notifications/cancelled`, then the end of the stream, all at once. Removes the open-stream registry, the server keep-alive, `close_subscriptions`, FR-151 and the agreement part of `subscription_filters` (FR-167, FR-168); `-32021` for `taskIds` from clients not declaring the extension stays; the client-side `listen`, its read timeout and `keep_alive_interval` stay. Supersedes D-30, D-36 and parts of D-16, D-41 and D-65.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-72  | U4: private extension seam                                                                                                                                                                     | `MCPServerExtension`, `MCPClientExtension`, `MCPDispatchWrapping`, `MCPSubscriptionMember`, `MCPResultCompletion`, `MCPClientSession`, `MCPSentRequest` and `unsupported` become private to `draive.mcp`; the public surface is `MCPServer(skills=, tasks=)`, `MCPClient.request` and the skills and tasks client wrappers. FR-162 to FR-168 and FR-170 become internal contracts.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-73  | U5: single-use client                                                                                                                                                                          | `MCPClient` cannot be entered again; the re-entry sentence under the `MCPClient` table goes. Each wrapper owns its extension declaration, so a wrapper over a client lacking the extension cannot be built (form: D-78).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-74  | U6: one endpoint configuration                                                                                                                                                                 | Partly superseded by D-92 and D-93 (`disposables` and `jobs_store` move to `asgi()`; a mounted endpoint honors `observability`). The `asgi()` settings (`authorizing` with the principal class, `allowed_origins`, `observability`, `challenge`) move to the server's construction or one config `State`, so a principal mismatch of TDS-003 FR-29 fails at construction; behavior unchanged otherwise; the shared-lifespan cases of D-51 go. Form taken: constructor parameters, with `authorizing`, the principal class and `challenge` in `MCPServerAuthorization` ([Interfaces](#mcpserver)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-75  | U7: smaller cuts                                                                                                                                                                               | `mrtr_retry_limit`, `schema_depth_limit` and `schema_subschema_limit` become constants; `MCPTasksClient.start` reads the created task through a private raw-result request that skips result completions and decodes `resultType` itself, which drops FR-170 and the RQ-12 part of D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-76  | S1: two MCP servers in one host context                                                                                                                                                        | At most one `MCPServer` per host context (per `ServerContext`, per jobs runtime): one MCP server per haiway application. A shadowed server is detected: its endpoint finds a serving state that is not its own and refuses every request with a fixed error, logged; a task run naming another server fails per D-70. A keyed serving state was rejected (it needs one disposable for several servers or shared mutable state).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14                                                               | 2026-12-14 |
| D-77  | S2: `close_timeout`                                                                                                                                                                            | The server holds no long-lived streams or handlers of its own; the host's graceful shutdown bounds in-flight requests. `MCPServer(close_timeout=...)` is removed and the bridge passes its `grace` to its uvicorn server. Supersedes D-56 and D-60.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14                                                               | 2026-12-14 |
| D-78  | S3: client wrapper form                                                                                                                                                                        | `MCPSkillsClient(client)` and `MCPTasksClient(client)` raise `ValueError` when the client was not built with that wrapper's extension; the client declares extensions by taking the wrapper classes, `MCPClient.streamable_http(..., extensions: Collection[type[MCPSkillsClient] \| type[MCPTasksClient]] = ())`, the annotation possibly through a private protocol; each wrapper class carries its private extension declaration.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14                                                               | 2026-12-14 |
| D-79  | T1: optional wire fields                                                                                                                                                                       | Optional wire fields are `T \| Missing = Missing`, because `State.to_json` writes `null` for `None`; `T \| None` only where the wire value is `null`; every decode that ignores unknown fields names `from_json(..., ignore_extra=True)`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-80  | T2: uvicorn                                                                                                                                                                                    | Pin `uvicorn~=0.56.0`; the bridge uses a `Server` subclass whose `capture_signals` does nothing, with `serve(sockets=[sock])`, instead of the manual startup, main loop and shutdown sequence; FR-136's explicit per-request context wrapper stays. Supersedes D-37 and part of D-28.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-81  | T4: `Sensitive`                                                                                                                                                                                | haiway 0.72.0's `Sensitive` redacts `str` and `repr`, while `to_json` still emits the raw value; the stale "only repr hidden" text is fixed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-82  | M2: principal of the bridge                                                                                                                                                                    | The bridge's principal class is a private serializable `State` specified in FR-115 and named in FR-160.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-83  | M4: citations                                                                                                                                                                                  | Every draive and library citation is re-grounded at 7bc4353 (haiway 0.72.0, uvicorn 0.56.0).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-84  | M6: haiway dependencies                                                                                                                                                                        | Partly superseded by D-94 (TDS-003 FR-51 and FR-56 depend on the haiway change TDS-003 RQ-H-4), which D-96 closes. Nothing waits on haiway any more; the Purpose and A-9 say so.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-85  | m7: bridge constructor                                                                                                                                                                         | FR-82 gives one full constructor call of the bridge's server, with `tasks=` marked as gated by TDS-003 FR-61.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-86  | m8: serving entry order                                                                                                                                                                        | One entry order of the serving state and the jobs runtime, stated once (FR-131).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-87  | m10: C-2                                                                                                                                                                                       | C-2 (`AGENTS.md:59`) is resolved at 7bc4353.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-88  | m11: inactive client extensions                                                                                                                                                                | FR-150 says whether an inactive `unsupported="core"` client extension is still declared in `clientCapabilities.extensions`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-89  | m12: rationale of FR-160                                                                                                                                                                       | The realistic risk on the bridge is that Claude Code declares tasks while a `-p` run does not follow them, so a task can go unpolled; the synchronous fallback rarely applies.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-90  | m13: moved library citations                                                                                                                                                                   | The moved haiway citations are corrected (`executor.py:532-536`, `Job` at `runtime.py:320`, `ConfigurationRepository` at `configuration.py:266`, the jobs `__init__.py` imports at 1-51) wherever a specification cites them; of these, TDS-001 cites only the jobs `__init__.py` imports.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-91  | cross-spec review of 2026-12-14                                                                                                                                                                | `MCPServer.endpoint` is a callable object that is neither a function nor a method, so a Starlette `Route` serves it as ASGI for every method (FR-134); `asgi()` omits the `observability` argument when the setting is `None` (FR-133); FR-124 states `Sensitive` per D-81; FR-80 cites D-80; FR-141 and FR-173 lose pointers to removed behavior; D-74 names the form taken; R-41 records the probe command actually run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-92  | [OQ-35](#oq-35--settings-only-the-convenience-application-uses)                                                                                                                                | Mounted endpoint honors `observability`: a mounted endpoint logs through the server's `observability`, when given, in a scope nested inside the host's request scope; when `None`, it logs through the host's. The documentation says that requests may then log to two places when the server's and the host's observabilities differ. Applied as FR-174 and in FR-84, FR-111, FR-137 and FR-138.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-93  | triage of the answer to OQ-35 (D-92)                                                                                                                                                           | `disposables` and `jobs_store` do nothing when the server is mounted, so they move off the constructor to `asgi(*, disposables: Collection[Disposable] = (), jobs_store: JobsStore \| None = None)` and no setting can be given without effect; `observability` stays on the constructor, used by the mounted endpoint (D-92) and by `asgi()` (FR-133). Partly supersedes D-74.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (triage of the user's answer), 2026-12-14                                                                                       | 2026-12-14 |
| D-94  | task logs of a `ServerContext` host ([TDS-003](TDS-003-mcp-tasks.md) D-66)                                                                                                                     | Partly superseded by D-96 (haiway 0.73.0 provides TDS-003 RQ-H-4). Change haiway: the `ServerContext` jobs runtime runs each job try within the application's observability ([TDS-003 RQ-H-4](TDS-003-mcp-tasks.md#required-from-haiway)); until it ships, TDS-003 FR-51 and FR-56 state the current behavior as the interim one. No requirement of this document depends on it. Partly supersedes D-84.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user, 2026-12-14                                                                                                                           | 2026-12-14 |
| D-95  | review of 2026-12-14 (endpoint trace and scope names)                                                                                                                                          | The claim that the server's `observability` means the same mounted and under `asgi()` is dropped: the scope of FR-174 is nested in the host's request scope, so haiway's OpenTelemetry backend does not continue the caller's remote trace there (its spans fall under an OpenTelemetry host's current span, otherwise they start a new trace), while the root request scope of `asgi()` continues it; documentation only, no new behavior. The scopes of FR-174 and FR-137 get the fixed names `draive.mcp.endpoint` and `draive.mcp.request`, because haiway applies a host preset registered under a scope's name to it, which the documentation states. Applied in FR-84, FR-137 and FR-174.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage), 2026-12-14                                                                                                     | 2026-12-14 |
| D-96  | haiway 0.73.0 ([TDS-003](TDS-003-mcp-tasks.md) D-69)                                                                                                                                           | haiway 0.73.0 provides [TDS-003 RQ-H-4](TDS-003-mcp-tasks.md#required-from-haiway) and `pyproject.toml:27` pins `haiway~=0.73.0`, so the Purpose and A-9 no longer name a dependency on haiway. The tools bridge keeps entering its jobs runtime without `observability` (FR-161): derived from D-46 of TDS-003 and D-69, because haiway runs a try without a preparer in the backend of the context `Jobs.scope` was entered in (`.venv/lib/python3.15/site-packages/haiway/context/jobs/access.py:101-108`; `haiway/context/observability.py:965-991`), which for the bridge is the agent's captured context, so its task runs already record through the agent's observability (probed on 0.73.0), and a preparer would have to return that same backend, for which haiway has no public accessor. Partly supersedes D-94.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (brief), 2026-12-14                                                                                                             | 2026-12-14 |
| D-97  | haiway 0.73.0 citations (brief of 2026-12-14)                                                                                                                                                  | Every haiway citation is re-grounded at haiway 0.73.0, diffed against 0.72.0: lines moved in `context/jobs/access.py`, `context/jobs/__init__.py`, `context/jobs/runtime.py`, `starlette/context.py`, `attributes/state.py` and `haiway/__init__.py`; `opentelemetry/observability.py` changed only its imports (the OpenTelemetry logs API from public modules) and `context/access.py` one docstring, with no line moved; `context/scope.py`, `context/observability.py`, `context/presets.py`, `context/identifier.py`, `starlette/middleware.py`, `starlette/trace.py`, `starlette/application.py`, `types/sensitive.py` and the other cited files are unchanged, so the trace continuation of FR-84 and FR-174 holds as read at 0.72.0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (brief), 2026-12-14                                                                                                             | 2026-12-14 |
| D-98  | citations after the Claude Code login change (brief of 2026-12-14, plan step 0.4)                                                                                                              | Every citation of the current system is re-grounded at 4fa0d24, where 6dcecab rewrote `src/draive/claude/login.py` and `launch.py` and touched `agent.py`: each cited block of 7bc4353 was found unchanged at its new lines in `src/draive/claude/launch.py`, `agent.py`, `process.py`, `workspace.py` and `_settings.py`, `src/draive/codex/runtime.py`, `docs/guides/ClaudeCode.md`, `docs/guides/Codex.md` and the Claude and Codex tests; `prepare_environment` changed and is cited at its new range (`src/draive/claude/launch.py:574-659`). No statement about the current system changed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (brief), 2026-12-14                                                                                                             | 2026-12-14 |
| D-99  | live probes of 2026-12-14 (brief of 2026-12-14)                                                                                                                                                | The live probes of Claude Code 2.1.346 ([R-42](#references)) and codex-cli 0.177.0 ([R-43](#references)) are recorded as evidence ([MCP clients as probed](#mcp-clients-as-probed); A-1; FR-26, FR-84, FR-90, FR-128, FR-138; [Unverified](#unverified)), FR-84's sentence on Codex names 0.177.0, and FR-40 gains an acceptance criterion for header names in lower case (derived: HTTP field names are case-insensitive, [R-44](#references)). No decision changes: the pins of FR-90 stay (D-23) and draive enables no under-development Codex feature.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | main agent (brief), 2026-12-14                                                                                                             | 2026-12-14 |
| D-100 | bridge token in echoed output (brief of 2026-12-14)                                                                                                                                            | Claude Code's `mcp_status` control response echoes the configured `headers.Authorization` ([R-42](#references)): the bridge token never reaches a log record, an event, an exception message or a reported `stderr`, including through output Claude Code echoes, with an acceptance test (FR-175).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (brief), 2026-12-14                                                                                                             | 2026-12-14 |
| D-101 | parse cost: decoding before authorization                                                                                                                                                      | Partly superseded by D-114: the endpoint builds `MCPRequest` after authorization (step 9 of FR-138, authorization step 3), so a client without an accepted token no longer reaches it when the server has `authorization`; the request to haiway stands. Fix it in haiway: building `MCPRequest` at step 8 of FR-138, before authorization, runs haiway's validation of `Mapping[str, BasicValue]`, which in haiway 0.73.0 is quadratic in nesting depth and costs about 0.25 s per MB of flat data, and the client pays the same for `MCPNotificationMessage` and for protocol objects decoded from results. draive's code stays as it is until a haiway release provides linear-time, non-recursive validation of `BasicValue`, `Mapping[str, BasicValue]` and `Sequence[BasicValue]`, or a way to construct a `State` without re-validating trusted values, or both: requested as [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values). The exposure until then and its mitigation for deployments are listed in [Failure modes](#failure-modes) (A-10).                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-102 | schema cost: costly schema shapes and `pattern`                                                                                                                                                | Superseded by D-105: the client validates nothing against the server's schemas, so the refused shapes, their constants and the `pattern` rules are moot (FR-176 to FR-183 withdrawn). At listing time the client skips, with the warning of FR-75, a remote tool whose `inputSchema` or `outputSchema` holds a nested `unevaluatedProperties` or `unevaluatedItems` (FR-176), a branching reference cycle (FR-177), any `uniqueItems: true` (FR-178), an `enum` of more than `MCP_SCHEMA_ENUM_LIMIT` = 512 members (FR-179), a `type` or `disallow` array of more than `MCP_SCHEMA_TYPE_LIMIT` = 16 entries (FR-180), or a subschema of more than `MCP_SCHEMA_MEMBER_LIMIT` = 512 members (FR-181); the limits are constants of `draive.mcp` beside the schema depth and subschema limits. The client does not evaluate `pattern` (FR-182) or `patternProperties` (FR-183) when it validates arguments or `structuredContent`; the schema the model sees keeps `pattern`. Why `pattern` is not evaluated: a hostile server could otherwise stall the event loop with a backtracking regular expression, and the server checks its own arguments. Accepted residuals are listed in [Failure modes](#failure-modes).                                                                                                                                                                                                                                                                                                         | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-103 | paging cap                                                                                                                                                                                     | FR-19 changes: the client still follows `nextCursor` until it is absent or repeats, and the pages of one listing take at most `request_timeout` together, else `MCPTimeout` with the method and `request_timeout`; cached `resources/list` results are capped at `MCP_RESOURCE_PAGE_CACHE_LIMIT` = 8 per client, keeping the most recently stored (FR-184). Residual: the deadline bounds time, not memory.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-104 | error owner of `MCPProtocolError`                                                                                                                                                              | `MCPProtocolError(code, message, data=None, *, server="")`: `server` is optional on `MCPProtocolError` only, the base `MCPException.server: str` stays and an empty string means not given; a server's dispatch that catches an `MCPProtocolError` raised without a server fills in its own name before re-raising it (FR-185). The short form `MCPProtocolError(-32602, "Unknown tool: x")` of [Extensions](#extensions) and TDS-003 is valid.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-105 | Q-5 of 2026-12-15: client checks of remote tool schemas                                                                                                                                        | "drop client checks": the client validates neither call arguments nor `structuredContent` against the remote server's JSON Schemas: no `jsonschema`, no shape rules, no metaschema or dialect checks; `outputSchema` is not read; arguments go to the server as the model produced them; `structuredContent` passes through unchecked, and an absent `structuredContent` with an `outputSchema` is no error. The server validates its own input and the model sees the server's error. This deviates from the protocol's SHOULD that clients validate structured results against `outputSchema` ([R-18](#references), `tools.mdx:515`), recorded as C-16; the reason: hostile schemas could stall the event loop, and three review and fix rounds kept finding bypasses of the listing-time rules. Withdraws FR-74 and FR-176 to FR-183 and the constants `MCP_SCHEMA_ENUM_LIMIT`, `MCP_SCHEMA_TYPE_LIMIT` and `MCP_SCHEMA_MEMBER_LIMIT`; amends FR-59, FR-71, FR-75 and FR-166, and, derived, FR-80 and FR-81 (no `jsonschema` in the extra); closes OQ-36 as moot; C-3 and C-15 become moot. Supersedes D-12 and D-102, and D-53 and D-67 in part.                                                                                                                                                                                                                                                                                                                                                                       | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-106 | Q-6 of 2026-12-15: cost of schemas that remains                                                                                                                                                | "accept and document, as far as anything still applies": after D-105 the cost of validating data against a schema is moot; [Failure modes](#failure-modes) records only the cost that remains: the translation of an `inputSchema` is bounded (FR-75, FR-186), and the known residual is the merge of root `anyOf` branches, a deep comparison bounded at about the number of branches times the value limit, about 0.19 s measured at the limits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-107 | Q-7 of 2026-12-15: costly shapes of the translation                                                                                                                                            | "refuse both shapes, only if the remaining translation makes them costly": measured, in-place self loops and wide `$defs` are cheap and already refused or linear, so no rule is added for them; inlining amplified the data definitions carry (`enum`, `default`, texts) to seconds per listing and hundreds of MB of tool parameters, so the client holds the translated parameters to a new public constant `MCP_SCHEMA_VALUE_LIMIT` and skips a tool exceeding it with the warning of FR-75 (FR-186). Measured: 500 properties referencing a 100,000-member `enum` took 3.09 s and were kept before, 0.11 s and refused after; a chain of 2^6 inlinings with a 50k `default` took 0.28 s before, 0.09 s and refused after; 500 properties with a 1 MB description were kept before (500 M characters to the model), refused after.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-108 | value and text weight of the limit of D-107                                                                                                                                                    | `MCP_SCHEMA_VALUE_LIMIT` = 65,536: object members and array elements of the translated parameters, values included, counted wherever inlined definitions repeat them; every 64 characters of a text, key or value, count as one more (FR-186).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | coordinator, within the user's answer to Q-7 (D-107)                                                                                       | 2026-12-15 |
| D-109 | Q-8 of 2026-12-15: metric label of methods a server does not handle                                                                                                                            | "collapse unknown": the server records the `mcp.method` attribute of FR-73 as `unknown` for a method it does not handle (not `subscriptions/listen`, not a core handler, not a method of a registered extension); the exact name, cut to 64 characters, appears only in an info log (FR-187, FR-188).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-110 | Q-9 of 2026-12-15: configured headers named like a header of the transport                                                                                                                     | "refuse at construction": `MCPClient.streamable_http` raises haiway's `ValidationError` with path `.headers[<name>]`, whose message names the header and never its value, when a name in `headers` equals, ignoring case, `Content-Type`, `Accept`, `MCP-Protocol-Version`, `Mcp-Method` or `Mcp-Name`, or starts with `Mcp-Param-` (FR-189). The client's other setting checks raise `ValueError`; this one raises `ValidationError` as decided. Amends FR-37.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-111 | Q-11 of 2026-12-15: what the deadline of a request covers                                                                                                                                      | "clock covers authentication": `request_timeout` runs from the start of the request, before the authentication hook is first called, and covers every call of the hook and every POST and resend of the request (FR-20). The code already did this when the question was asked, and does at e006f4a (`src/draive/mcp/peer.py:280-307`, `src/draive/mcp/http.py:1054-1057`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-112 | Q-12 of 2026-12-15: default `message_limit`                                                                                                                                                    | "16 MiB": `MCP_DEFAULT_MESSAGE_LIMIT` is 16,777,216 bytes, the default `message_limit` of `MCPClient.streamable_http` and `MCPServer` (FR-40, FR-76, [Settings](#settings)); supersedes D-16 for this default. A message at the limit still costs linear work on the event loop, recorded in [Failure modes](#failure-modes) with its mitigation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-15                                                                                                                           | 2026-12-15 |
| D-113 | references read by the translation of FR-59 and FR-75                                                                                                                                          | The check that every reference of the translated parameters has its definition reads no reference inside a `const`, `default`, `enum` or `examples` value and reads property names as names, not keywords, so a value holding a `"$ref"` key, or a property named `$ref` or `$anchor`, no longer skips the tool (FR-59).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | coordinator                                                                                                                                | 2026-12-15 |
| D-114 | Q-1 of 2026-12-15 (R2 review): unauthenticated requests that hold the endpoint and the bridge                                                                                                  | Partly superseded by D-120 (the tools bridge has no connection cap). "both": the endpoint of every `MCPServer` decides authorization from the request headers before it reads the body: the checks that need no body keep their place before it (`Origin`, method), and the checks that need the body move after it; a request without an accepted token gets 401 without its body being read. The tools bridge also gets a connection cap and a deadline for receiving a request (their values: D-118). Amends D-41, FR-111, FR-117 and FR-138; C-5 becomes moot, and so does the part of D-101 about decoding before authorization for clients without an accepted token.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                                                                                       | 2026-12-15 |
| D-115 | Q-2 of 2026-12-15 (R2 review): `NO_PROXY` and `no_proxy`                                                                                                                                       | "seed from the other": for a run with the bridge, when one of `NO_PROXY` and `no_proxy` is unset or empty it starts from the value of the other, then `127.0.0.1` and `localhost` are appended when missing; both unset gives `127.0.0.1,localhost` to both; both set, each keeps its own value with the loopback entries. Amends D-46 and FR-128 (acceptance 2: an inherited `NO_PROXY=corp.example` and no `no_proxy` give both `corp.example,127.0.0.1,localhost`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user                                                                                                                                       | 2026-12-15 |
| D-116 | Q-3 of 2026-12-15 (R2 review): uvicorn and the logging configuration of the process                                                                                                            | "avoid the change": the bridge leaves the logging configuration of the process entirely untouched: no `TRACE` level name registered, and the handlers, level and propagation of `uvicorn.access` unchanged; the bridge writes no access records. Amends D-52, C-6 and FR-120, which keeps no exception.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                                                                                                                       | 2026-12-15 |
| D-117 | R2 review, minor finding 4: the settings' `env` undoing the pins or the proxy bypass                                                                                                           | When the `env` of the settings draive generates for Claude Code defines any of `MCP_SDK_GENERATION`, `MCP_PROTOCOL_NEGOTIATION`, `NO_PROXY` and `no_proxy`, all four are written into it, with the values computed as for the process environment (FR-90, FR-128) over the launch environment before the pins and the bypass, updated with that `env`. Settings files Claude Code loads through `setting_sources` are outside draive's control: a limit stated in FR-90 and in the guide (FR-84). Amends FR-84, FR-90 and FR-128.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (R2 review triage)                                                                                                              | 2026-12-15 |
| D-118 | values of the bridge's limits (within D-114)                                                                                                                                                   | Partly superseded by D-120 (the connection cap removed; the deadlines, `Connection: close` and `ws="none"` kept). Connection cap 64 (uvicorn's `limit_concurrency`: a request arriving while 64 connections are open, its own included, gets 503 with `connection: close`, and uvicorn logs `Exceeded concurrency limit.` to `uvicorn.error`); body deadline 10 s from the start of the application call to the last `http.request` message, answered 408 with `Connection: close` on expiry, not bounding the tool call; header deadline 10 s per request, armed when the connection is made and again when a response completes, not extended by arriving data, closing the connection on expiry; every bridge answer sent before the request body was fully received (401, 403, 404, 405, 408, 413 and any other) carries `Connection: close` and the connection closes after it; WebSocket upgrades are not served (`ws="none"`), so an upgrade request is handled as plain HTTP. Applied as FR-117 and FR-190 to FR-192.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | SubtaskManager, within the user's answer to Q-1 (D-114)                                                                                    | 2026-12-15 |
| D-119 | uvicorn integration of D-116 and D-118                                                                                                                                                         | A `Config` subclass whose `configure_logging` does nothing; an `H11Protocol` subclass that sets `access_log = False` (uvicorn 0.56.0 decides access logging from `logging.getLogger("uvicorn.access").hasHandlers()`, `uvicorn/protocols/http/h11_impl.py:59`) and implements the header deadline from h11's connection state; `http=` that protocol, so the bridge pins uvicorn's h11 implementation; the bridge module imports `h11` directly, a dependency of uvicorn (`Requires-Dist: h11>=0.8` of uvicorn 0.56.0) not declared in the `mcp` extra, which stays as FR-80 gives it. Partly supersedes D-52.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | SubtaskManager, within the user's answer to Q-1 (D-114)                                                                                    | 2026-12-15 |
| D-120 | Q-4 of 2026-12-15 (R2 re-check): connection cap starvation                                                                                                                                     | "remove the cap": the tools bridge passes no `limit_concurrency` to uvicorn and refuses no request for the number of open connections (FR-117, FR-193), since uvicorn's cap counts every open connection, those that sent nothing included, so a local process without the token holding 64 idle connections, renewed at each header deadline, made every authorized tool call get 503. Kept: authorization before the body (D-114, FR-138), the 10 s header and body deadlines (FR-190, FR-191), `Connection: close` on answers sent before the body was received (FR-192) and `ws="none"`. The remaining exposure is accepted by the user and recorded in [Failure modes](#failure-modes): connections are bounded in time, not in count, and a renewed flood can exhaust the descriptors of the host process. Supersedes the connection cap of D-114 and D-118; amends FR-117, FR-120 and FR-190.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                                                                                                                       | 2026-12-15 |
| D-121 | Q-5 of 2026-12-15 (R2 re-check): malformed request metadata                                                                                                                                    | "specify it as the code does": step 9 of FR-138 checks the presence of the request metadata (`-32602`), then the protocol version (`-32022`, FR-8), then the shape of the client capabilities and of the client implementation (`-32602`); no error message echoes a received value. Amends FR-7 and FR-138.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                                                                                       | 2026-12-15 |
| D-122 | haiway 0.73.1 (brief of 2026-12-16)                                                                                                                                                            | haiway 0.73.1 provides [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values) through (a): its commit 8b7c519 validates JSON-shaped values in one walk, in time linear in their size, and `pyproject.toml:27` pins `haiway~=0.73.1` (at 533d7e1), with `uv.lock` moving haiway from 0.73.0 to 0.73.1 and nothing else. draive's code is unchanged; the regression test `test_deeply_nested_request_decodes_in_linear_time` (`tests/test_mcp_types.py:121-138` at 533d7e1) requires the decoding of a `tools/call` request nested 8,000 levels deep to take under 1 s. Consequences: the request of D-101 is fulfilled and A-10 is closed; the Purpose and the non-goals no longer wait on haiway; [Failure modes](#failure-modes), the trust boundaries and the coverage no longer list stalls by nesting depth, and the advice to lower `MCPServer(message_limit=...)` and to authenticate in front of the endpoint because of the cost of decoding is dropped; the linear cost of a message within `message_limit` and its mitigation stay (D-112); a value nested about 35,000 levels or more is refused in about 2 ms as an invalid message, below the depth `json.loads` accepts (C-17, [OQ-37](#oq-37--nesting-depth-haiway-refuses), accepted by D-124).                                                                                                                                                                                                                                                    | main agent (brief), 2026-12-16                                                                                                             | 2026-12-16 |
| D-123 | citations after the MCP swap landed (brief of 2026-12-16)                                                                                                                                      | The commits of branch `mcp-swap` that rounds 15 to 19 cited are squashed into e006f4a on `feature/mcp-rewrite`, whose tree equals the last of them, and are on no branch any more: every citation that named one of them, or code uncommitted on one of them, is re-pinned at e006f4a by finding each cited block at its lines there, with `src/draive/mcp/_new_client.py`, `_new_server.py` and `tests/test_mcpnew_*.py` cited by their names at e006f4a (`client.py`, `server.py`, `tests/test_mcp_*.py`). Citations that name no commit stay read at 4fa0d24, the system before the rewrite, which the current-behavior and migration statements describe. haiway citations hold at 0.73.1, whose Python sources are those of 0.73.0 (per the brief, see [Unverified](#unverified)). No statement about the system changed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (brief), 2026-12-16                                                                                                             | 2026-12-16 |
| D-124 | [OQ-37](#oq-37--nesting-depth-haiway-refuses)                                                                                                                                                  | "Accept the limit": [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values) stays recorded as provided by haiway 0.73.1 (D-122); a JSON value nested about 35,000 levels or more, below the depth `json.loads` accepts, stays refused quickly (about 2 ms) as an invalid message (`-32600` from the endpoint, `MCPInvalidMessage` in the client, FR-138), with no work in haiway or draive; nothing further is asked of haiway, and the request can be reopened later. Consequences: C-17 is resolved, [OQ-37](#oq-37--nesting-depth-haiway-refuses) is closed, [Required from haiway](#required-from-haiway) gains no item, and no requirement changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user, 2026-12-16                                                                                                                           | 2026-12-16 |
| D-125 | citations of the haiway 0.73.1 pin (brief of 2026-12-16)                                                                                                                                       | haiway 0.73.1 is pinned by commit 533d7e1 on `feature/mcp-rewrite`, the child of e006f4a, which changes only `pyproject.toml`, `uv.lock`, `tests/test_mcp_types.py` and `specs/` (`git show --stat 533d7e1`): the two citations D-122 gave as uncommitted on e006f4a, `pyproject.toml:27` and `tests/test_mcp_types.py:121-138`, are re-pinned at 533d7e1, where each cited block was found at its lines (`git show 533d7e1:<path>`); every citation at e006f4a stays, as none names those files. No statement about the system changed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (brief), 2026-12-16                                                                                                             | 2026-12-16 |
| D-126 | TDS-002 [OQ-23](TDS-002-mcp-skills.md#oq-23--overall-deadline-of-paged-skills-listings): seam for the skills listing deadline                                                                  | TDS-002 D-66 ("Core's deadline") applied to the private extension seam (D-72): `MCPClientSession` gains the attribute `request_timeout: float`, equal to the client's `request_timeout` setting and readable from the session `__mcp_session__()` returns before the client is entered, and the helper of the listing deadline of FR-19 (D-103) moves from `src/draive/mcp/client.py` (`_listing_deadline`) into `src/draive/mcp/extensions.py` as `listing_deadline`, so that `MCPSkillsClient` bounds its paged listings by it (TDS-002 FR-23, FR-64). Implemented by db2445b (`extensions.py:209-212`, `359-380`; `client.py:637`, `1218`, `1438-1440`). The core's behavior is unchanged: no requirement changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user, 2026-12-16 (TDS-002 D-66)                                                                                                            | 2026-12-16 |
| D-127 | `request_timeout` of `MCPClientSession` (brief of 2026-12-16)                                                                                                                                  | The attribute of D-126 becomes the requirement FR-194, checked by the test `test_session_holds_the_request_timeout_of_its_client` (`tests/test_mcp_client_extensions.py:348-352` at fae116f); D-126's "no requirement changes" stays true of the core's behavior, which FR-194 states without changing.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent (brief), 2026-12-16                                                                                                             | 2026-12-16 |
| D-128 | the `headers` keyword of the raw-result request, and tools the listing skips (TDS-003 D-82, escalated by the main agent)                                                                       | "Spec: skipped = unlisted": FR-171 records that the raw-result request takes a private keyword-only argument `headers: Mapping[str, str]`, no headers by default, which `MCPTasksClient.start` uses to send the `Mcp-Param-<name>` headers of FR-38 that the called tool's listed `inputSchema` defines with `x-mcp-header` (TDS-003 D-81, FR-73). The request is `MCPClientSession.raw_request(method, params, /, *, timeout: float \| None = None, headers: Mapping[str, str] = NO_HEADERS)` (`src/draive/mcp/extensions.py:233-244` at 2601347), private to `draive.mcp` as the session `MCPClient.__mcp_session__()` returns (`client.py:1235-1251` at 2601347) is, and neither `MCPClientSession` nor `NO_HEADERS` is exported (`src/draive/mcp/__init__.py` at 2601347); the headers go with every POST of the request, its input-required retries included (`client.py:1253-1295` at 2601347); the caller is `src/draive/mcp/tasks/client.py:170-174` at 2601347. A tool the client leaves out of its listing under FR-59 counts as not listed for those headers (TDS-003 D-82). Amends FR-171.                                                                                                                                                                                                                                                                                                                                                                                                                     | user, 2026-12-17 (TDS-003 D-82)                                                                                                            | 2026-12-17 |
| D-129 | jobs runtime of the tools the bridge serves ([TDS-003](TDS-003-mcp-tasks.md) D-85, escalated by the main agent)                                                                                | Partly superseded by D-130 (the case of an agent without a jobs runtime is documented, not awaited). "Fix: scope tasks only": the bridge's per-run jobs runtime serves only the bridge's own MCP task handling, and tools served through the bridge see the jobs runtime bound in the context the bridge was entered in, the agent's, or none. Since the MCP swap the request context of FR-136 held the bridge's runtime, so a tool using the application's durable jobs inside a Claude Code run reached the bridge's in-memory store. The bridge now takes the context of its requests after binding the serving state and before it enters its jobs runtime, and binds around each request the private state `MCPTasksJobs`, holding a haiway `JobsBinding` of its runtime, which the tasks extension enters to spawn, query, read and cancel its tasks; it binds `MCPTaskToolsJobs`, holding a binding of the agent's runtime when there is one, in the context it enters its runtime in, and a task run enters it around the tool (`src/draive/claude/_bridge.py:150-187`, `291-302`, `368`; `src/draive/mcp/tasks/server.py:134`, `434-440`; `src/draive/mcp/tasks/types.py:170-190` at 909456b). A task run of an agent without a jobs runtime still sees the bridge's runtime, as haiway 0.73.1 has no public way to bind the absence of one; that case awaits the user's decision and is recorded in TDS-003's [Unverified](TDS-003-mcp-tasks.md#unverified). Amends FR-136, FR-161 and the rationale of FR-137. | user, 2026-12-17 (TDS-003 D-85)                                                                                                            | 2026-12-17 |
| D-130 | what a task run on the tools bridge of an agent without a jobs runtime sees ([TDS-003](TDS-003-mcp-tasks.md) D-86, escalated by the main agent); FR-161 against the code (brief of 2026-12-17) | "Document the gap", with no change of haiway for it: when the agent's context binds no jobs runtime, a tool run as a task through the bridge sees the bridge's per-run jobs runtime, and the jobs it starts are lost when the run ends; FR-161 states the case and TDS-003 FR-51 has the Claude Code guide state it. FR-161's statement also names where the server is entered as the code does: in the task entering the bridge, before the host task starts in a copy of that task's context, so that the run's cancellation and budget reach the skills' loaders (TDS-002 D-61; `src/draive/claude/_bridge.py:76-102`, `142-187` at 61d6e42). The [`MCPClientSession`](#extensions) bullet names the signature of the raw-result request of FR-171 and the private method `tool_headers` (`src/draive/mcp/extensions.py:233-255`; `src/draive/mcp/client.py:745-774`, `1494-1511`; `src/draive/mcp/tasks/client.py:170-174` at 61d6e42). Amends FR-161 and the [Interfaces](#interfaces).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user, 2026-12-17 (TDS-003 D-86); main agent (brief of 2026-12-17)                                                                          | 2026-12-17 |
| D-131 | `Mcp-Name` on task requests (interop testing of 2026-12-18; [TDS-003](TDS-003-mcp-tasks.md) D-87, escalated by the main agent)                                                                 | "Fix both sides": the HTTP client sends `Mcp-Name` equal to `params.taskId` on `tasks/get`, `tasks/update` and `tasks/cancel`, as the tasks extension requires ("the client MUST set the `Mcp-Name` header to the value of `params.taskId`", TDS-003 [R-4](TDS-003-mcp-tasks.md#references), `specification/2026-07-28/tasks.md:511` at `cc9aaac` and `09781e8`), and the endpoint answers such a request whose `Mcp-Name` is missing or, after Base64 decoding, unequal to its `taskId` with 400 and `-32020`, as it answers `tools/call`. The main agent reported that servers on the official TypeScript SDK (server-everything 2.4.1) rejected every task read and cancel `MCPTasksClient` sent without the header (7 of 7), and that the endpoint accepted such requests where the MCP conformance suite expects `-32020`. One table, `_NAMED_PARAMETERS`, maps each named method to its parameter for both the client's request headers and the endpoint's check (`src/draive/mcp/http.py:114-123`, `816-824`, `1121-1145` at 24bc06a, changed by 4fc4d39). Amends FR-37, FR-40 and FR-138.                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-18 (TDS-003 D-87)                                                                                                            | 2026-12-18 |
| D-132 | `prompts/get` and named parameters that are no strings (main agent's brief of 2026-12-18, derived from D-131)                                                                                  | `prompts/get` is named by `params.name` on both sides like the task methods of D-131, because the core's header table requires `Mcp-Name` for `tools/call`, `resources/read` and `prompts/get` ([R-5](#references), `streamable-http.mdx:286-291`) and a server MUST reject a request whose required standard header is missing (`streamable-http.mdx:580`, `624-625`); the core serves no prompts, so its endpoint answers a `prompts/get` whose `Mcp-Name` matches with the `-32601` of FR-138 step 11. A named parameter that is present, not `null` and no string equals no header value, so the endpoint answers it with 400 and `-32020` `Header mismatch` at step 8 of FR-138 for every named method, as it did for a `tools/call` `name` before (`src/draive/mcp/http.py:821-824` at 24bc06a); for a `taskId` such as `7` this answer comes before TDS-003 FR-16's `-32602` `Unknown task` (TDS-003 D-88). A named parameter that is absent or `null` is left to the method's own check, as before. Amends FR-37, FR-40 and FR-138.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (brief), 2026-12-18                                                                                                             | 2026-12-18 |
| D-133 | `patternProperties` in a remote tool's `inputSchema` (interop testing of 2026-12-18, escalated by the main agent)                                                                              | "Skip with a warning", as FR-59 states for an `inputSchema` that cannot be translated: the translation dropped `patternProperties` and kept the object closed, so a tool whose arguments are named only by patterns became, without a warning, a tool accepting no arguments. The translation raises `SchemaRejected` for `patternProperties` in every subschema it translates, and `tools_fetch` skips the tool with a warning naming it (`src/draive/mcp/_schema.py:531`, `730-751` and `tests/test_mcp_tools.py:447-468` at 24bc06a). Amends FR-59.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user, 2026-12-18                                                                                                                           | 2026-12-18 |
| D-134 | keywords dropped with the same effect as `patternProperties` (main agent's brief of 2026-12-18, derived from D-133)                                                                            | Treated as D-133 treats `patternProperties`, because the translation would likewise accept fewer argument names than the server: `unevaluatedProperties` holding a schema other than `true` or `false`, and `unevaluatedProperties: false` in a subschema that holds, itself or in one of its direct `allOf`, `anyOf` or `oneOf` branches, one of `if`, `then`, `else`, `dependentSchemas`, `dependencies`, `$dynamicRef` or `$recursiveRef`, which the translation drops. In JSON Schema 2020-12 the names that adjacent in-place applicators evaluate, conditionals and `dependentSchemas` included, count as evaluated for `unevaluatedProperties` ([R-45](#references), §10.2, §11.3), so such a schema accepts names the closed translation refuses; `dependencies` and `$recursiveRef`, forms of earlier dialects, are treated alike. Conditionals, dependent schemas, dynamic references, `unevaluatedItems` (arrays are translated open) and `unevaluatedProperties` `true`, or `false` without such a subschema, only constrain what is accepted and stay dropped (`src/draive/mcp/_schema.py:70-74`, `531`, `730-767` and `tests/test_mcp_schema.py:379-428`, `442-445`, `835-922` at 24bc06a). Known limits: such a keyword deeper than the direct branches, inside a `$ref` target or a nested `allOf`, is not seen (FR-59's rationale); two `allOf` branches with different `if` values stay refused as "declared differently" (`_schema.py:863`, `876` at 24bc06a). Amends FR-59.                            | main agent (brief), 2026-12-18                                                                                                             | 2026-12-18 |

## Context and scope

### The target revision

- The latest stable revision is `2026-07-28`: the GitHub release of that tag has
    `prerelease: false`, published 2026-07-28 ([R-11](#references)); the schema at the tag declares
    `LATEST_PROTOCOL_VERSION = "2026-07-28"` ([R-12](#references), `schema.ts:30`).
- `2026-07-28` is a breaking, stateless revision ([R-1](#references), Major changes 1-9): no
    `initialize` handshake and no `Mcp-Session-Id`; per-request request metadata; a mandatory
    `server/discover`; `subscriptions/listen` replaces the HTTP GET stream and
    `resources/subscribe`; `ping` and `logging/setLevel` are removed; server-initiated requests are
    replaced by MRTR; every result carries `resultType`; SSE resumability is removed; tasks moved to
    the `io.modelcontextprotocol/tasks` extension.
- "All implementations **MUST** support the base protocol, versioning, and the message patterns"
    ([R-2](#references), Overview); the message patterns are request and response, MRTR, and
    subscribe and notify ([R-2](#references), Message Patterns).
- Roots, Sampling and Logging are deprecated, and "new implementations should not add support for
    them"; the HTTP+SSE transport and Dynamic Client Registration are deprecated too
    ([R-1](#references), Deprecated 1-4).
- Extensions are negotiated as a map from identifier to settings object in the `extensions` field of
    client and server capabilities ([R-3](#references), Extension Negotiation; [R-12](#references),
    `schema.ts:716-890`). The Tasks extension adds `resultType: "task"` and the methods `tasks/get`,
    `tasks/update`, `tasks/cancel`, and its task "must be durably created before sending the
    response" ([R-13](#references)); the Skills extension requires the `resources` capability and
    adds `skills/list` and `skills/get`, plus `resources/directory/read` when its `directoryRead`
    setting is true ([R-14](#references)).
- Authorization is OPTIONAL; implementations on HTTP SHOULD conform to it and stdio implementations
    SHOULD NOT ([R-15](#references), Protocol Requirements).

### The current system

- `draive.mcp` exports `MCPClient`, `MCPClients` and `MCPServer`, built on the `mcp` SDK, and fails
    import without the `mcp` extra (`src/draive/mcp/__init__.py:1-15`). The extra is
    `mcp = ["mcp~=2.3", "httpx2~=2.18"]` (`pyproject.toml:46`).
- `MCPClient` offers the `stdio`, `sse` and `streamable_http` constructors
    (`src/draive/mcp/client.py:164-277`); entering it initializes the SDK session in a dedicated
    owner task and yields a `ResourcesRepository` and a `ToolsProvider`
    (`src/draive/mcp/client.py:636-698`). Tool schemas are translated into
    `ModelToolParametersSpecification`, and a tool whose schema cannot be translated is skipped with
    a warning (`src/draive/mcp/client.py:500-519`, `856-883`). An `isError` result raises
    `ToolError` carrying the reported content (`src/draive/mcp/client.py:531-541`). Resource URIs
    are scoped by the client identifier (`src/draive/mcp/client.py:552-613`). The stdio child gets
    the SDK's default environment subset (`HOME`, `LOGNAME`, `PATH`, `SHELL`, `TERM`, `USER` on
    POSIX) merged with `env` (`.venv/lib/python3.15/site-packages/mcp/client/stdio.py:41-91`, `129`),
    and is stopped by closing standard input, waiting 2 s, then `SIGTERM` and 2 s more before
    `SIGKILL` (same file, `61-64`).
- `MCPServer` serves a `Toolbox` and draive `Resource`/`ResourceTemplate` values over stdio
    (`run_stdio`), Streamable HTTP (`prepare_streamable_http_asgi`), the deprecated SSE transport
    (`prepare_asgi`), and caller-provided SDK streams (`run`) (`src/draive/mcp/server.py:80-229`). A
    failing tool returns `isError` with the `ToolException` text or the fixed text
    `Tool execution failed` (`src/draive/mcp/server.py:413-438`). Lists are returned whole, without
    `nextCursor` (`src/draive/mcp/server.py:301`, `367-376`).
- `Toolbox.call` raises `ToolException` for an unknown tool (`src/draive/tools/toolbox.py:223-236`)
    and turns any other failure into a `ToolException` whose text is the `ToolError` message or
    `Tool <name> call failed with <Type>` (`src/draive/tools/toolbox.py:743-749`).
- The only consumer outside `draive.mcp` is the tools bridge: it serves an `MCPServer` on a private
    Unix socket and lets Claude Code start `_mcp_relay.py`, which copies the relay's standard
    streams to the socket (`src/draive/claude/tools.py:105-173`,
    `src/draive/claude/_mcp_relay.py:25-55`). The bridge frames messages itself with SDK types
    (`src/draive/claude/tools.py:263-318`). When the `draive` server does not connect, the agent
    raises `ClaudeCodeUnavailable` (`src/draive/claude/agent.py:984-991`). Claude Code's environment
    is an allowlist of the parent's variables plus `inherit_env`, then fixed values, then
    `config.env` (`src/draive/claude/launch.py:82-99`, `607-659`).
- Claude Code negotiates `2026-07-28` with stdio servers by default since 2.1.292, and
    `MCP_PROTOCOL_NEGOTIATION=legacy` opts out ([R-26](#references), 2.1.292). Its v2 runtime asks
    servers whether they speak `2026-07-28` and connects to every other server as v1, which is built
    on MCP TypeScript SDK 1.x; `MCP_SDK_GENERATION` pins `v1` or `v2`, `MCP_PROTOCOL_NEGOTIATION`
    takes `auto` or `legacy`, and Anthropic can keep a specific server on the earlier protocol with
    a feature flag ([R-23](#references), MCP client runtimes; [R-27](#references)).
- The Codex integration does not use `draive.mcp`; it passes MCP server entries to the Codex
    app-server as configuration (`src/draive/codex/config.py:393-560`). Its live tests start
    `tests/_codex_mcp_server.py`, a standard-library server that answers `initialize`
    (`tests/_codex_mcp_server.py:16-18`, `tests/test_codex_live.py:582`, `609`).
- haiway 0.74.0, which draive requires since 6d88d83 (`pyproject.toml:27`), provides `ctx.spawn` and
    durable work through `haiway.context.jobs.Jobs`
    (`.venv/lib/python3.15/site-packages/haiway/context/jobs/__init__.py:1-127` at 0.74.0), and
    `AGENTS.md:59` names exactly these. haiway's `HTTPRequesting` streams response bodies on request
    (`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:358-411`). Its `HTTPXClient`
    applies one timeout to each of the connect, read, write and pool phases, 5 s by default and
    never disabled, and follows no redirect by default
    (`.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`, `134-140`); today's
    `MCPClient` follows redirects (`src/draive/mcp/client.py:255-257`). `HTTPRequesting` treats a
    request's `timeout` or `follow_redirects` of `None` as the client's default
    (`haiway/helpers/http_client.py:379-382`).
- haiway's `ServerContext` lifespan enters its disposables, binds their states with
    `ctx.updating(...)`, enters `Jobs.scope(store=jobs_store, concurrency_limit=...)` inside that
    context and keeps its binding
    (`.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-231`); `jobs_store`
    defaults to an `InMemoryJobsStore` and `jobs_concurrency_limit` to 2 (`context.py:141-157`). Its
    `ContextMiddleware` opens, for every HTTP request, a `ctx.scope` holding those states and the
    request's observability with the jobs runtime bound around it
    (`haiway/starlette/middleware.py:184-193`); reading the states before the lifespan started
    raises `ContextMissing` (`context.py:233-266`), so such a request fails with 500 before any
    route runs. `haiway.starlette.application(context, routes=...)` builds a Starlette application
    with that middleware and the context's lifespan (`haiway/starlette/application.py:16-106`). A
    `ServerContext` serves one run: its lifespan is not entered twice (`context.py:122-128`, `196`).
- haiway's `Disposables` enters its disposables concurrently and returns their states in the order
    of the disposables (`.venv/lib/python3.15/site-packages/haiway/context/disposables.py:107-171`);
    `ctx.updating` lets a later state override an earlier one of the same concrete type
    (`haiway/context/state.py:80-92`), and `ctx.contains_state` tells whether a state is bound
    (`haiway/context/access.py:497-517`). A probe of this revision ([R-41](#references)) confirmed
    that a Starlette route of an application built by
    `application(ServerContext(disposables=(a, b)))` runs with the disposables' states and the jobs
    runtime bound (`Jobs.spawn` succeeds), and that of two disposables returning a state of one type
    the later one is the one bound.
- Starlette's `Router` answers the ASGI lifespan itself and never passes it to a `Mount`ed
    application, and a `Mount` at `/mcp` matches only `/mcp/...`, so `POST /mcp` gets a 307 redirect
    to `/mcp/` (`.venv/lib/python3.15/site-packages/starlette/routing.py:372-410`, `652-692`,
    `718-733`); a `Route` whose endpoint is an ASGI callable that is neither a function nor a method
    matches the exact path for every method, while a function or bound method endpoint, after
    unwrapping `functools.partial`, is wrapped as `func(request) -> response` and allows only GET
    (`starlette/routing.py:206-249`, `224-234`).
- uvicorn creates each request task without an explicit context unless `reset_contextvars` is set
    (`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:256-262`).
    `Server.serve` installs signal handlers through `capture_signals` and runs `_serve`, which loads
    the configuration, starts, runs the main loop until `should_exit` and shuts down
    (`.venv/lib/python3.15/site-packages/uvicorn/server.py:88-113`, `328-346`); `startup` with
    sockets given serves them and sets `started` (`server.py:115-205`); `shutdown` closes the
    listeners and the given sockets, pauses 0.1 s, waits for requests at most
    `timeout_graceful_shutdown` and then cancels them without awaiting them (`server.py:281-308`).
    Its HTTP `send` waits only while the transport's writes are paused (`h11_impl.py:459-461`).

### MCP clients as probed

Live probes of 2026-12-14 on macOS against a logging stub, reported by the coordinator and not
repeated here ([Unverified](#unverified)):

- Claude Code 2.1.346, launched as draive launches it with an `http` entry in the `initialize`
    control request ([R-42](#references)):
    - Its first request is `server/discover` with `MCP-Protocol-Version: 2026-07-28` in 10 of 10 runs,
        with and without the pins of FR-90.
    - Its requests carry the header names `mcp-protocol-version` and `mcp-method` in lower case,
        `Accept: application/json, text/event-stream` and the configured `Authorization` unchanged;
        its request IDs are strings or integers counting from 0, both forms FR-1 admits.
    - With `MCP_PROTOCOL_NEGOTIATION=legacy` it sends `initialize` with `2025-11-25`, receives
        `-32022` and reports the server failed, with no retry.
    - Answered with 401 and a bare `Bearer` challenge, it sends one more `initialize` without `mcp-*`
        headers, then reports the server failed with "Server rejected the configured Authorization
        header (HTTP 401)…", with no OAuth attempt.
    - It declares `io.modelcontextprotocol/tasks` only when it can reach Anthropic: the declaration is
        absent with `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` or with Anthropic blocked, and
        `CLAUDE_CODE_DISABLE_MCP_TASK_BACKGROUND=1` does not remove it
        ([TDS-003](TDS-003-mcp-tasks.md)).
    - It never declares `io.modelcontextprotocol/skills` and never sends `skills/list`, also to a
        server declaring skills and `resources` ([TDS-002](TDS-002-mcp-skills.md)).
    - It sends `subscriptions/listen` only to a server declaring `tools.listChanged`; a server that
        acknowledges and closes the subscription gets `tools/list` and three resubscriptions, about 6,
        7 and 9 seconds later, and then none.
    - Without `NO_PROXY` naming `127.0.0.1` it sends loopback MCP requests through `HTTP_PROXY` or
        `HTTPS_PROXY` and fails; with it, it connects directly.
    - Its `mcp_status` control response echoes each server's configured `headers.Authorization`, the
        bridge token included, on its standard output. draive sends only the `initialize` and
        `interrupt` control requests (`src/draive/claude/launch.py:218`,
        `src/draive/claude/process.py:233`); the values of `ClaudeCodeLaunch.redactions` (the
        credential and the sensitive environment variables, `src/draive/claude/launch.py:246-254`) are
        hidden from the server and plugin error messages of the start event
        (`src/draive/claude/process.py:1090-1113`) and from the `stderr` tail of the process
        (`src/draive/claude/process.py:966`; `src/draive/utils/_processes.py:155-173`).
- codex-cli 0.177.0, as `codex exec` and as `codex app-server` ([R-43](#references)):
    - By default it sends only `initialize` with `2025-06-18`, with no retry, and marks the server
        failed.
    - Only `features.mcp_2026_07_28=true` makes it send `server/discover`, with the warning
        "Under-development features enabled"; it then declares no extension, never subscribes and
        never lists resources.
    - Answered with 401, it fails with "authentication required", with no OAuth attempt.
    - Loopback requests take the proxy as with Claude Code.

### In scope

- Protocol types for every message of revision `2026-07-28` the implemented features exchange.
- The HTTP transport, client and Starlette server, as the only transport (D-20).
- The client and the server engines: request correlation, cancellation, timeouts, MRTR as far as
    required, subscriptions, `server/discover`, version checks, pagination, caching and metrics.
- The draive integration: `MCPClient`, `MCPClients`, `MCPServer`, tool and resource conversion,
    translation of tool schemas and structured content.
- The client authentication hook (D-34) and the server authorization hook (D-24).
- The private extension seam for both peers (D-72), and the core's part of serving draive skills:
    `MCPServer(skills=...)`, its derived extension and skill files (D-64; the extension's behavior
    is TDS-002's); and the core's part of serving tasks: `MCPServer(tasks=...)`, its derived
    extension and the private accessors the tasks extension uses (D-65; the extension's behavior,
    its job and its use of the host's jobs runtime are TDS-003's).
- `MCPServer` as a haiway disposable with an endpoint served inside a host context, and the
    convenience application of `asgi()` (D-69).
- The tools bridge of the Claude Code integration over loopback HTTP, and its prerequisites.
- The migration of every consumer, test, document and packaging entry.

### Non-goals

- The stdio transport, in either direction, and any stream transport (D-20); a shim for stdio
    servers (D-4).
- Legacy revisions, the `initialize` handshake, sessions, server-initiated requests and the HTTP+SSE
    transport (D-6).
- Elicitation on either side (D-7, [R-22](#references)); prompts and completions (D-8,
    [R-20](#references), [R-21](#references)); Roots, Sampling and Logging (D-9); progress (D-19).
- Future work: OAuth 2.1 authorization (client flow, protected resource metadata), postponed by D-34
    and to be built on the client authentication hook and the server's `challenge` parameters.
- Issuing tokens: the server authorization hook validates tokens; issuing them is left to the
    application, except the bridge's own token (FR-115) (D-24).
- The MCP Tasks and Skills extensions themselves (D-3); the core carries only the skills plug-in of
    D-64 and the tasks plug-in of D-65.
- Changing how draive launches Claude Code so that it takes MCP calls as tasks: the bridge serves
    tasks (FR-160), and the launch of FR-90 and FR-116 stays as it is (D-68).
- Experimental protocol features: the `experimental` capabilities stay empty (D-5).
- A public extension interface: extensions other than the derived skills and tasks extensions cannot
    be plugged in from outside `draive.mcp` (D-72).
- Several `MCPServer`s in one host context (D-76), and a jobs concurrency limit or presets for the
    application of `asgi()`, which runs haiway's defaults (`context.py:141-157`); a deployment
    needing them builds its own `application(ServerContext(...))` (D-69).
- Server-side notifications: a draive server ends every subscription at once and emits no
    notification on it (D-71).
- Keeping the current API or the `mcp` SDK alongside the new implementation (D-4).
- Changing how draive tools reach Codex, which uses dynamic tools and not `draive.mcp`
    ([Inventory and migration](#inventory-and-migration)).
- Icons: the server emits none and the client neither fetches nor exposes them.
- Opt-in fetching of network `$ref` schemas, which the protocol requires to be off by default
    ([R-2](#references), `$ref` Resolution).
- Changing how draive decodes requests, notifications and results for the cost of validating JSON
    values: haiway 0.73.1 provides [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values)
    under the calls draive already makes, and draive adopts it through its pin alone (D-122).
- Validating call arguments or `structuredContent` against a remote server's schemas on the client,
    and checking their dialect (D-105, C-16): the server validates its own input.
- Keeping the settings files Claude Code loads through `setting_sources` from undoing the pins of
    FR-90 or the proxy bypass of FR-128: draive adjusts only the settings it generates (D-117), and
    the guide states the limit (FR-84).
- Connection limits and request deadlines for a general `MCPServer` host: the endpoint answers a
    client without an accepted token before reading its body (D-114), and only the tools bridge,
    which is its own host, bounds the receipt of a request (FR-190 to FR-192).
- A cap on the number of connections to the tools bridge: removed by D-120 (FR-193), with the
    exposure that remains accepted in [Failure modes](#failure-modes).

### Required from haiway

What this design required of haiway, requested from its maintainers; this document does not edit
haiway. Items are numbered `RQ-H-n` across the specifications of this catalog:
[TDS-003](TDS-003-mcp-tasks.md#required-from-haiway) holds RQ-H-1 to RQ-H-4, so this document's
first item is RQ-H-5. RQ-H-5 is provided by haiway 0.73.1 (D-122), so nothing is required from
haiway any more; the item stays as the record of what was asked. draive requires haiway 0.74.0 since
6d88d83, whose native extension differs from 0.73.1's; the measurements below were made on 0.73.1
and not repeated on 0.74.0 ([Unverified](#unverified)). Paths are under
`.venv/lib/python3.15/site-packages/haiway/` (haiway 0.73.1, whose Python sources are those of
0.73.0, D-123); draive paths are at e006f4a.

#### RQ-H-5 — Linear or skipped validation of JSON values

**Status:** provided by haiway 0.73.1 (D-122) through (a); requested by D-101. (b) was not provided
and is not needed. draive adopts the release through its pin alone (`pyproject.toml:27` at 533d7e1),
with no change to its code. The refusal of values nested about 35,000 levels or more, which
`json.loads` accepts (C-17), is accepted by D-124, and nothing further is asked of haiway.

**Behavior before haiway 0.73.1:** constructing a `State` validates every field value against its
annotation through the native validator (`attributes/native.py:402-432`, which calls
`_native/_nstruct`), also a value that `json.loads` has just produced and that can only hold JSON
values. Measured in the brief of D-101 (not run here, see [Unverified](#unverified)), haiway 0.73.0
validated `BasicValue`, `Mapping[str, BasicValue]` and `Sequence[BasicValue]` in time quadratic in
the nesting depth (1,000 levels 0.04 s, 8,000 levels 3.3 s, 20,000 levels about 7.7 s and then a
failure) and about 0.25 s per MB of flat data, where `json.loads` takes 0.018 s per MB.

**Provided by haiway 0.73.1:** haiway commit 8b7c519 validates JSON-shaped values in one walk that
checks and builds a value accepted as it is, so the cost is linear in the size of the value (per the
brief of D-122, not read here, see [Unverified](#unverified)). Measured in that brief for
`State(params=<json.loads output>)` with a `Mapping[str, BasicValue]` field: 0.45 ms at 8,000 levels
against 1.6 s with 0.73.0; about 2 times the time per doubling of the depth, against 4 times with
0.73.0; 1 to 5 ms for every depth up to 30,000 levels; flat 2 MB arrays in 61 ms against 127 ms with
0.73.0. A value nested 35,000 levels or more is refused in about 2 ms by a type-mismatch
`ValidationError`, not a `RecursionError`, as 0.73.0 refused the depths it failed on; draive's
decoders turn it into their invalid-message error (FR-138: `-32600` from the endpoint;
`MCPInvalidMessage` in the client). `json.loads` of the same interpreter (CPython 3.15.1 in `.venv`)
parses arrays nested 35,000 and 50,000 levels deep and raises `RecursionError` at 100,000 (probed
here), so haiway's limit lies below the parser's (C-17). Through draive's decoder,
`MCPMessages.decoded` of a `tools/call` request whose arguments nest lists 8,000 levels deep takes
1.6 ms with 0.73.1 (2.2 ms at 10,000 levels) against 7.2 to 8.4 s with 0.73.0, which at 10,000
levels took 11.5 s and then refused the message; the regression test
`test_deeply_nested_request_decodes_in_linear_time` asserts under 1 s at 8,000 levels
(`tests/test_mcp_types.py:121-138` at 533d7e1; times per the brief of D-122).

**Required behavior:** a haiway release provides (a), (b) or both:

- (a) validation of `BasicValue`, `Mapping[str, BasicValue]` and `Sequence[BasicValue]` in time
    linear in the size of the value, without recursion on the Python or the native stack, so that
    its time per element does not grow with nesting depth and it does not fail on a nesting depth
    that `json.loads` of the same interpreter accepts;
- (b) a way to construct a `State` without re-validating values the caller vouches for, such as a
    trusted constructor or a marker of unchecked fields, whose cost does not depend on the size or
    nesting of those values.

**Acceptance:**

1. For (a): given values nested 5,000, 10,000 and 20,000 levels deep (an object holding one member
    per level), when a `State` with a `Mapping[str, BasicValue]` field is constructed from each,
    then each construction succeeds, with no `RecursionError`, and the time of each is less than 3
    times the time of the one before (a quadratic cost gives about 4 times, a linear one about 2;
    derived: the bound separates the two costs D-101 names).
1. For (a): given flat objects of 1 MB and 2 MB of string members, then the time for 2 MB is less
    than 3 times the time for 1 MB.
1. For (b): given the value nested 20,000 levels deep of acceptance 1, when a `State` is constructed
    through the trusted way, then it succeeds with no `RecursionError` and the field holds that
    value unchanged.
1. For (b): given a value holding a member that is not a `BasicValue` (a Python `set`), when a
    `State` is constructed through the trusted way, then no validation error is raised, which shows
    that no element was visited.

Against haiway 0.73.1, acceptance 1 holds by the measurements above (every depth up to 30,000 levels
passes, about 2 times per doubling); acceptance 2 was not measured with a 1 MB and a 2 MB object
(see [Unverified](#unverified)); acceptance 3 and 4 concern (b) and do not apply. The clause of (a)
on the depths `json.loads` accepts is not met between about 35,000 levels and the parser's own limit
(C-17), which D-124 accepts.

**Why draive needed it:** each of these draive call sites validates data a peer sent, as large as
`message_limit` (16 MiB by default, D-112) and nested as deep as `json.loads` accepts:

| Side   | Call site (e006f4a)                                                                                                                                                                                | When                                                                                                                                                                                                                                    |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| server | `MCPRequest(...)` in `_mcp_request` (`src/draive/mcp/http.py:748-755`), with `MCPClientCapabilities.from_mapping` and `MCPImplementation.from_mapping` next to it (`http.py:736-742`)              | every POSTed request that passes authorization, at step 9 of FR-138 since D-114 (step 8 before it), after authorization (step 3) when the server has `authorization`; a nesting haiway refuses is answered `-32600` (`http.py:759-760`) |
| server | `MCPRequest` itself (`src/draive/mcp/extensions.py:42`): `params` and `meta` are `Mapping[str, BasicValue]`                                                                                        | the type the server builds for every request ([Extensions](#extensions))                                                                                                                                                                |
| client | `MCPNotificationMessage(method=..., params=...)` in the transport (`src/draive/mcp/http.py:1293`) and in message decoding (`src/draive/mcp/types.py:584`)                                          | every notification a server streams, also on a subscription (with haiway 0.73.0, 16 KB nested 8,000 levels deep took 5.5 s, per the brief of D-101)                                                                                     |
| client | protocol objects decoded with `from_mapping` (`src/draive/mcp/types.py:376`, `680`; results through `src/draive/mcp/client.py:1709`), such as `MCPTool` with a deeply nested `const` in its schema | every result and notification the client decodes, `tools/list` and `resources/list` listings included                                                                                                                                   |

With haiway 0.73.0, a client holding an accepted token, or any client of a server without
`authorization`, could stall the event loop of a draive MCP server, and a hostile MCP server the
event loop of a draive client, for seconds; since D-114 a client without an accepted token could
not, as the endpoint answers it before reading the body. With haiway 0.73.1 these call sites cost
work linear in the size of the data (D-122); what remains is listed in
[Failure modes](#failure-modes).

### Assumptions and risks

| ID   | Assumption                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Risk if it fails                                                                                                                                                                                              |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A-1  | Claude Code 2.1.292 or later with `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` sends modern requests to an HTTP server, probing with `server/discover` ([R-23](#references), [R-26](#references); observed for 2.1.346 in 10 of 10 runs with and without the pins, [R-42](#references); other versions, see [Unverified](#unverified)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Claude Code sends `initialize`, the bridge rejects it (FR-88), and the agent fails with `ClaudeCodeUnavailable` (FR-92).                                                                                      |
| A-2  | Anthropic does not pin the `draive` server to the earlier protocol with a feature flag ([R-23](#references)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Same failure as A-1, outside draive's control.                                                                                                                                                                |
| A-3  | The MCP servers users connect to speak `2026-07-28` over HTTP.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Entering `MCPClient` fails with `MCPIncompatiblePeer` (FR-89); stdio servers cannot be connected at all (D-20).                                                                                               |
| A-4  | Withdrawn by D-34 (it concerned OAuth).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | —                                                                                                                                                                                                             |
| A-5  | Claude Code makes its MCP connections outside the command sandbox, so the bridge needs no sandbox allowance ([R-35](#references), per WebExplorer).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Claude Code cannot reach the bridge and the run fails with `ClaudeCodeUnavailable` (FR-92).                                                                                                                   |
| A-6  | The processes the bridge token (FR-115) has to keep out are other users' processes and sandboxed commands: processes of the same user outside the sandbox are not kept out by it, as they are not kept out of today's 0700 socket directory (`src/draive/claude/_storage.py:194-210`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | A same-user process outside the sandbox calls draive tools; the token does not prevent it.                                                                                                                    |
| A-7  | uvicorn releases admitted by FR-80 (`~=0.56.0`, that is `>=0.56.0, <0.57`, D-80) keep `Server.serve(sockets=...)`, a `capture_signals` a subclass can override, `started`, `should_exit`, and `Config`'s `lifespan="off"` and `timeout_graceful_shutdown` as found in 0.56.0 (`uvicorn/server.py:88-113`, `115-205`, `281-308`, `328-346`), and, since D-119, a `Config.configure_logging` that `Config.__init__` calls and a subclass can override (`uvicorn/config.py:304`, `388`), `http=` taking a protocol class and `ws="none"` (`config.py:58-60`, `450-454`, `504-508`), no request refused for the number of open connections while `limit_concurrency` is left at its default `None` (`uvicorn/config.py:229`, `uvicorn/protocols/http/h11_impl.py:233-239`), and an `H11Protocol` whose constructor, `access_log`, `conn`, `loop`, `transport`, `connection_made`, `data_received`, `on_response_complete` and `connection_lost` a subclass can use as in 0.56.0 (`h11_impl.py:43-113`, `178-182`, `321-335`). | A release that changes them breaks the bridge (FR-117) at startup or teardown, or its limits and logging (FR-120, FR-190 to FR-192); the bridge tests of FR-117, FR-120 and FR-190 to FR-192 fail on upgrade. |
| A-8  | The MCP servers clients subscribe to send an SSE comment or event at least once per read timeout of FR-141; the protocol only encourages keep-alive comments ([R-5](#references), `streamable-http.mdx:148`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | A quiet subscription of a server sending no keep-alive ends with `MCPConnectionError` (FR-141) and the application resubscribes or raises `keep_alive_interval` (D-54).                                       |
| A-9  | Withdrawn by D-84: no requirement of this document waits on a haiway change (D-69, D-70); haiway 0.73.0 provides [TDS-003 RQ-H-4](TDS-003-mcp-tasks.md#required-from-haiway), on which TDS-003 FR-51 and FR-56 depended (D-94, D-96).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | —                                                                                                                                                                                                             |
| A-10 | Closed by D-122: haiway 0.73.1 provides [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values) through (a) and draive pins it (`pyproject.toml:27` at 533d7e1), as this assumption expected (D-101).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | —                                                                                                                                                                                                             |

### Conflicts between sources

| ID   | Conflict                                                                                                                                                                                                                                                                                                                                                                      | How this document records it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| C-1  | On server teardown of a subscription, the Subscriptions page says the server SHOULD send the empty `subscriptions/listen` result and then close the stream ([R-7](#references), Graceful Closure), while the Cancellation page says it MUST send `notifications/cancelled` for that request ID ([R-16](#references)).                                                         | Both are sent, the result first (FR-25); the two rules do not exclude each other.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| C-2  | `AGENTS.md:59` at commit `d1e0390` named `ctx.spawn_background`, which haiway does not provide.                                                                                                                                                                                                                                                                               | Resolved at 7bc4353 (D-87): `AGENTS.md:59` reads "Use `ctx.spawn` for concurrent work and haiway `Jobs` for durable or detached work"; this document uses only `ctx.spawn` and `Jobs`.                                                                                                                                                                                                                                                                                                                                                                                                     |
| C-3  | `jsonschema` is a dev dependency only (`pyproject.toml:69`) while the schema validation rule is a MUST ([R-2](#references)).                                                                                                                                                                                                                                                  | Resolved by D-12, moot since D-105: the client validates nothing against remote schemas, and `jsonschema` stays a dev dependency (FR-80).                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| C-4  | D-6 asks to rewrite the usage of `tests/_codex_mcp_server.py` and to raise a question only if Codex cannot speak 2026-07-28; whether it does by default is unverified.                                                                                                                                                                                                        | D-26 chose to verify first; the probe ([R-39](#references)) found codex-cli 0.173.0 sending legacy `initialize` by default, so the fixture stays (FR-113), then deleted under D-27.                                                                                                                                                                                                                                                                                                                                                                                                        |
| C-5  | D-41 places authorization (FR-111) after the body is read and parsed and before the serving check.                                                                                                                                                                                                                                                                            | Moot since D-114, which places authorization at step 3 of FR-138, after the `Origin` and method checks and before the body is read: a client without an accepted token makes the endpoint read and parse nothing. Recorded until then: kept as decided, an unauthenticated client could make the endpoint read and parse a body of up to `message_limit` bytes. Unchanged: `authorizing` runs inside the host context (D-69) and sees its states; a request with a valid token to an endpoint whose server is not serving gets 503 after authorization, and one with an invalid token 401. |
| C-6  | D-52 sets uvicorn's `access_log=False`, which clears the handlers of the `uvicorn.access` logger and turns off its propagation (`uvicorn/config.py:428-430`), while FR-120 forbade any change to the process' `logging` configuration.                                                                                                                                        | Moot since D-116 and D-119: the bridge's `Config` subclass skips uvicorn's logging configuration and its HTTP protocol turns the access records off, so FR-120 allows no change. Recorded until then: FR-120 listed the changes uvicorn makes as the only allowed ones.                                                                                                                                                                                                                                                                                                                    |
| C-7  | D-50 bounded `close_subscriptions` by `request_timeout`, a setting of `MCPClient.streamable_http` that the server does not have.                                                                                                                                                                                                                                              | Moot: `close_subscriptions` is removed (D-71); D-56, which resolved it, is superseded by D-77.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| C-8  | D-44 derived the subscription read timeout from the keep-alive interval, a setting of `MCPServer.asgi` that the client cannot observe.                                                                                                                                                                                                                                        | Resolved by D-54 (the client's own `keep_alive_interval`, FR-141); the server keep-alive is removed (D-69, D-71).                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| C-9  | The review placed `-32601` at `schema.ts:316`; at the `2026-07-28` tag line 314 is `METHOD_NOT_FOUND = -32601` and line 316 is `INTERNAL_ERROR = -32603` ([R-12](#references), read from the raw file).                                                                                                                                                                       | FR-5 keeps `schema.ts:314`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| C-10 | D-60 bounded the exit of the server lifespan by `close_timeout`, while haiway's `Jobs.scope` shutdown (0.72.0, unchanged in 0.73.0) "waits for the running tries without a bound, so a job which ignores its cancellation holds up the exit until it ends" (`.venv/lib/python3.15/site-packages/haiway/context/jobs/access.py:57-59`).                                        | Moot (D-69, D-77): the server has no lifespan and no `close_timeout`; the jobs runtime is the host's, and an unbounded exit of the bridge's runtime is listed in [Failure modes](#failure-modes).                                                                                                                                                                                                                                                                                                                                                                                          |
| C-11 | A per-run server named `draive` registered one job name per server, and haiway raises `ValueError` when a job name is registered twice in a process.                                                                                                                                                                                                                          | Moot (D-70): one task job is registered once, at import.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| C-12 | [Settings](#settings) had constructors raise `ValueError` for a value out of range, while haiway checks `concurrency_limit` when `Jobs.scope` is entered.                                                                                                                                                                                                                     | Moot (D-69): the core has no `concurrency_limit`; the host's `Jobs.scope` checks its own.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| C-13 | FR-67 binds the `MCPRequest` for "the tool calls of every request", while a tool a task job runs sees only the job's argument and the lifespan's context (TDS-003 C-5).                                                                                                                                                                                                       | Resolved by D-65: `MCPRequest` round-trips through JSON (FR-159) and the job rebuilds it (TDS-003 FR-11); FR-67 names that case.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| C-14 | D-29 places the static bearer header in "the run's `mcp.json`", while at 4fa0d24 draive hands the server entries to Claude Code in the `initialize` control request and writes no `mcp.json` (`src/draive/claude/launch.py:224-225`, `869-881`).                                                                                                                              | FR-116 applies D-29 to the entries of the `initialize` control request: the decision (a static header) is unchanged, only the place it travels in follows the current code.                                                                                                                                                                                                                                                                                                                                                                                                                |
| C-15 | D-12 has the client validate arguments and `structuredContent` against the raw schema by its declared dialect, reading the protocol's rule that schemas are validated by their declared or default dialect ([OQ-7](#oq-7--json-schema-2020-12-validation), [R-2](#references), JSON Schema Usage), while D-102 has the client not evaluate `pattern` and `patternProperties`. | Moot (D-105): the client validates no keyword, so FR-182 and FR-183 are withdrawn; the deviation from the protocol is C-16.                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| C-16 | The protocol says clients SHOULD validate structured results against `outputSchema` ([R-18](#references), `tools.mdx:515`) and that clients and servers MUST validate schemas according to their declared or default dialect ([R-2](#references), JSON Schema Usage), while D-105 has the client validate neither arguments nor `structuredContent` and check no dialect.     | Kept as decided (D-105, FR-59, FR-166), a deliberate deviation: hostile schemas could stall the event loop, and three review and fix rounds kept finding bypasses of the listing-time rules. The server validates its own input and the model sees its error (FR-60; FR-51 for a draive server); `structuredContent` reaches the application unchecked as an artifact (FR-145).                                                                                                                                                                                                            |
| C-17 | [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values) (a) asks that validation not fail on a nesting depth `json.loads` of the same interpreter accepts, while haiway 0.73.1 refuses values nested about 35,000 levels or more (per the brief of D-122) and `json.loads` of CPython 3.15.1 parses 50,000 levels (probed here).                                       | RQ-H-5 is recorded as provided (D-122): the refusal costs about 2 ms and is answered as an invalid message (`-32600`, `MCPInvalidMessage`), no requirement depends on the clause, and acceptance 1 of RQ-H-5 holds. Resolved by D-124: the limit is accepted and nothing further is asked of haiway ([OQ-37](#oq-37--nesting-depth-haiway-refuses), closed).                                                                                                                                                                                                                               |

## Components and responsibilities

| Component               | Module                                                                          | Responsibility                                                                                                                                                         | Requirements                                                                                                                                                                                            |
| ----------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Protocol types          | `draive/mcp/types.py`                                                           | `State` types of every message, capability, result and content block; JSON encoding and decoding; the exceptions.                                                      | FR-1 to FR-5, FR-71                                                                                                                                                                                     |
| Peer engine             | `draive/mcp/peer.py`                                                            | Request IDs, correlation, timeouts, cancellation, dispatch of incoming requests, metrics.                                                                              | FR-3, FR-20, FR-21, FR-73, FR-141, NFR-5                                                                                                                                                                |
| HTTP transport          | `draive/mcp/http.py`                                                            | Client POST and SSE handling with request headers; the endpoint with validation, the serving check and the authorization hook.                                         | FR-2, FR-4, FR-22 to FR-25, FR-37 to FR-42, FR-76, FR-111, FR-114, FR-138 to FR-140, NFR-6                                                                                                              |
| Client                  | `draive/mcp/client.py`                                                          | `MCPClient`, `MCPClients`, discovery, MRTR retry, caching, subscriptions, conversion of tools and resources.                                                           | FR-6, FR-9, FR-11, FR-13, FR-17, FR-19, FR-27 to FR-29, FR-58 to FR-63, FR-75, FR-89, FR-130, FR-142, FR-143, FR-145, FR-152, FR-166, FR-171, FR-172, FR-186                                            |
| Server                  | `draive/mcp/server.py`                                                          | `MCPServer` as a disposable, its endpoint and `asgi()`, handlers of the core methods, conversion from draive tools and resources.                                      | FR-7, FR-8, FR-10, FR-12, FR-14 to FR-16, FR-18, FR-25, FR-26, FR-48 to FR-54, FR-57, FR-88, FR-131, FR-133, FR-134, FR-137, FR-144, FR-147, FR-148, FR-153 to FR-156, FR-162 to FR-164, FR-187, FR-188 |
| Extensions              | `draive/mcp/extensions.py`                                                      | The private extension types and their registration on both peers (D-72).                                                                                               | FR-65 to FR-70, FR-86, FR-87, FR-146, FR-150, FR-159, FR-165, FR-167, FR-173                                                                                                                            |
| Client authentication   | `draive/mcp/http.py`                                                            | Calling the authentication hook per request and on 401 and 403, retries.                                                                                               | FR-122 to FR-124                                                                                                                                                                                        |
| Claude Code integration | `draive/claude/tools.py`, `draive/claude/_bridge.py`, `draive/claude/launch.py` | The HTTP tools bridge: its host context, loopback listener, per-run token and principal, server entry, lifecycle and request deadlines; the environment prerequisites. | FR-82, FR-90 to FR-92, FR-115 to FR-120, FR-128, FR-129, FR-135, FR-136, FR-149, FR-160, FR-161, FR-190 to FR-193                                                                                       |

Every module defining `State` omits `from __future__ import annotations` (NFR-2); every layer
releases its streams itself (NFR-6); public type-specific helpers are class or static methods
(NFR-7).

## Interfaces

All interfaces are asynchronous and bound to the asyncio event loop and the haiway context that
entered or created them; none is thread-safe, and calling them from another thread or loop is
unsupported. Names in `code` are public exports of `draive.mcp` unless marked private.

### `MCPClient`

| Member            | Signature                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Behavior                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `streamable_http` | `classmethod (identifier: str \| None = None, *, url: str, headers: Mapping[str, str] = {}, authentication: MCPClientAuthentication \| None = None, authentication_retry_limit: int = 1, request_timeout: float = 60.0, message_limit: int = 16_777_216, features: Collection[type[ResourcesRepository] \| type[ToolsProvider]] = (ResourcesRepository, ToolsProvider), keep_alive_interval: float = 15.0, extensions: Collection[type[MCPSkillsClient] \| type[MCPTasksClient]] = (), tags: MetaTags = (), http_client: HTTPRequesting \| None = None) -> Self` | Prepares an HTTP client of the MCP endpoint `url` (FR-37). Raises `ValueError` when `url` is not an absolute `http` or `https` URL (FR-130), a setting is out of its range ([Settings](#settings)) or two `extensions` classes declare one extension (FR-173), and haiway's `ValidationError` when `headers` names a header the transport sets itself (FR-189, D-110); authentication per FR-122 and FR-123; `http_client` per FR-139; `extensions` per FR-173. `keep_alive_interval` sets the read timeout of FR-141.                               |
| `__aenter__`      | `async () -> Sequence[ResourcesRepository \| ToolsProvider]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Opens the transport, calls `server/discover` (FR-13), and returns the states of the requested `features` the server declares (FR-58). Raises `MCPConnectionError`, `MCPTimeout`, `MCPIncompatiblePeer`, `MCPProtocolError`, `MCPHTTPError` or `MCPAuthenticationError`, `ValueError` for colliding authentication headers (FR-122) and any exception the authentication hook raises, unchanged (FR-71); on any failure the transport is released before the exception propagates. Raises `MCPException` when the client was entered before (FR-172). |
| `__aexit__`       | `async (exc_type, exc, traceback) -> None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Fails in-flight requests with `MCPConnectionError`, closes open subscriptions and closes the HTTP client it created (FR-139). Never raises the transport's teardown errors; they are logged by type.                                                                                                                                                                                                                                                                                                                                                 |
| `identifier`      | property `-> str`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | The routing name of FR-62: the `identifier` argument, or a generated UUID when it is `None` (kept from `src/draive/mcp/client.py:273`, `297`; D-64).                                                                                                                                                                                                                                                                                                                                                                                                 |
| `description`     | property `-> MCPServerDescription`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | The `server/discover` result of the entering. Raises `MCPException` when not entered.                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `tools_fetch`     | `async (**extra: Any) -> Sequence[Tool]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Lists the tools and converts them (FR-19, FR-59).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `resources_list`  | `async (pagination: Pagination \| None, **extra: Any) -> Paginated[ResourceReference]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Kept from `src/draive/mcp/client.py:322-405` (FR-62).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `resource_fetch`  | `async (uri: str, **extra: Any) -> Collection[ResourceReference] \| ResourceContent \| None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Reads a resource; `None` when the server reports it missing (FR-15, FR-62).                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `listen`          | `(filter: MCPSubscriptionFilter, /) -> AbstractAsyncContextManager[AsyncIterator[MCPServerNotification]]`                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Opens a subscription for the context's duration (FR-27).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `resource_upload` | `async (uri: str, content: ResourceContent, **extra: Any) -> Meta`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Kept from `src/draive/mcp/client.py:456-462`: raises `NotImplementedError`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `resource_delete` | `async (uri: str, **extra: Any) -> None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Kept from `src/draive/mcp/client.py:464-470`: raises `NotImplementedError`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `request`         | `async (method: str, params: Mapping[str, BasicValue], /, *, timeout: float \| None = None) -> Mapping[str, BasicValue]`                                                                                                                                                                                                                                                                                                                                                                                                                                         | Sends any request with request metadata and returns its final result object (FR-146, FR-86).                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

`identifier` is the routing name of the client (FR-62) and the `mcp_server` value of logs and
metadata; it is not sent to the server. A client is entered at most once (FR-172). The
`**extra: Any` parameters are those of the protocols the client implements: `ToolsProvider.load`
(`src/draive/tools/provider.py:19-36`) and the resource protocols
(`src/draive/resources/types.py:329-362`). `MCPSkillsClient` and `MCPTasksClient` are the client
wrappers of [TDS-002](TDS-002-mcp-skills.md) and [TDS-003](TDS-003-mcp-tasks.md); the annotation of
`extensions` may name them through a private protocol that each wrapper class satisfies, to avoid an
import cycle (D-78).

### `MCPClients`

`MCPClients(client: MCPClient, *clients: MCPClient)` keeps the interface of
`src/draive/mcp/client.py:1311-1637`: it raises `ValueError` on duplicate identifiers, enters every
client concurrently, releases the entered ones when one fails, and aggregates `tools_fetch`
(collisions per FR-63) and resources (FR-62).

### `MCPServer`

| Member       | Signature                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Behavior                                                                                                                                                                                                                                                                                                                                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| constructor  | `(*, name: str, version: str \| None = None, title: str \| None = None, instructions: str \| None = None, resources: Iterable[ResourceTemplate[...] \| Resource] = (), tools: Toolbox \| Iterable[Tool] = Toolbox.empty, skills: Iterable[Skill] = (), tasks: MCPServerTasks \| None = None, authorization: MCPServerAuthorization \| None = None, allowed_origins: Collection[str] = (), message_limit: int = 16_777_216, observability: Observability \| Logger \| ObservabilityPreparing \| None = None)` | Prepares the handlers. Raises `ValueError` for the skills of FR-154, the tasks of FR-155, an invalid `authorization.challenge` (FR-111), a setting out of its range ([Settings](#settings)), or a `Resource` whose content is not `ResourceContent` (kept from `src/draive/mcp/server.py:259-262`). `version` `None` is sent as `""` (kept from `src/draive/mcp/server.py:116`). |
| `__aenter__` | `async () -> State`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Enters the server as a haiway `Disposable`: prepares the skill entries and returns a new serving state (FR-131).                                                                                                                                                                                                                                                                 |
| `__aexit__`  | `async (exc_type, exc, traceback) -> None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Releases nothing: the skill entries go with the serving state (FR-131).                                                                                                                                                                                                                                                                                                          |
| `endpoint`   | property `-> starlette.types.ASGIApp`                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | The HTTP transport endpoint (FR-40, FR-41, FR-111, FR-138), answering at every path it receives (FR-134) inside its host context (FR-114, FR-137); a callable object that is neither a function nor a method, such as an instance of a private ASGI class, so that a Starlette `Route` passes it every method (FR-134).                                                          |
| `asgi`       | `(*, disposables: Collection[Disposable] = (), jobs_store: JobsStore \| None = None) -> starlette.types.ASGIApp`                                                                                                                                                                                                                                                                                                                                                                                             | The convenience application of FR-133: its `ServerContext` enters `disposables` and the server and keeps its jobs on `jobs_store`.                                                                                                                                                                                                                                               |

```python
class MCPServerAuthorization(State):
    authorizing: Callable[[str], Awaitable[State | None]]  # None rejects the token
    principal: type[State]  # the class of every principal authorizing returns
    challenge: Mapping[str, str] = {}  # auth parameters of the Bearer challenge of a 401
```

- `authorizing` receives the bearer token without the `Bearer ` prefix; the returned `State` is
    bound in the handler's context (FR-111). It is called once per POST and owns no state of the
    server.
- `principal` is known with `authorizing` at construction (D-74); the tasks extension decodes a
    task's principal with it (TDS-003 FR-11, FR-29). A server without `authorization` binds no
    principal.
- `challenge` holds the auth parameters appended to the `Bearer` challenge of a 401, the point where
    a later OAuth layer announces `resource_metadata` (FR-111, D-34).

`tasks` takes the task configuration [`MCPServerTasks`](TDS-003-mcp-tasks.md#mcpservertasks) of
TDS-003; `None` serves no tasks. With it, the server derives the tasks extension (FR-156) and its
task tools spawn on the host's jobs runtime; the task behavior is TDS-003's.

`observability` serves both uses (D-92, D-93): given, the endpoint records each request through it
in a scope nested in the host context (FR-174), and `asgi()` gives it to its `ServerContext`
(FR-133); `None` leaves recording to the host context. `asgi(disposables=..., jobs_store=...)` takes
what only its application reads (D-93); a host that mounts `endpoint` lists its own disposables and
jobs store in its `ServerContext`.

Mounting in a host is done with an exact `Route`, `Route("/mcp", endpoint=server.endpoint)`, in an
application built by `haiway.starlette.application(ServerContext(..., disposables=(..., server)))`,
or one that installs `ServerContext.lifespan` and `ContextMiddleware` itself; one `MCPServer` per
`ServerContext` (FR-114, D-76). A `Mount` redirects `POST /mcp` with 307 (see
[The current system](#the-current-system)), which the client does not follow (FR-140). The
documentation says so (FR-84).

### Extensions

The extension types are private to `draive.mcp`: not exported and not part of its public API (D-72).
`MCPServer` registers only the derived skills (FR-153) and tasks (FR-156) extensions, and
`MCPClient` only those its `extensions` classes carry (FR-173); requirements on the types below are
internal contracts, tested through the private seam. `MCPRequest` is public.

```python
class MCPRequest(State):
    method: str
    params: Mapping[str, BasicValue]  # without _meta
    meta: Mapping[str, BasicValue]  # the request's _meta, request metadata included
    protocol_version: str
    client_capabilities: MCPClientCapabilities
    client_info: MCPImplementation | Missing = Missing  # absent when the client sent none


type MCPServerMethod = Callable[[MCPRequest], Awaitable[Mapping[str, BasicValue]]]
type MCPDispatchWrapping = Callable[
    [MCPRequest, Callable[[], Awaitable[Mapping[str, BasicValue]]]],
    Awaitable[Mapping[str, BasicValue]],
]


class MCPServerExtension(State):
    identifier: str  # FR-65
    settings: Mapping[str, BasicValue]  # advertised under capabilities.extensions
    unsupported: Literal["core", "reject"]  # FR-87
    methods: Mapping[str, MCPServerMethod]  # FR-69
    wrapping: Mapping[str, MCPDispatchWrapping]  # core method name -> wrapper, FR-70
    subscription_members: Collection[str]  # members of params.notifications it owns, FR-167


type MCPResultCompletion = Callable[
    [MCPClientSession, MCPSentRequest, Mapping[str, BasicValue]],
    Awaitable[Mapping[str, BasicValue]],
]


class MCPClientExtension(State):
    identifier: str  # FR-65
    settings: Mapping[str, BasicValue]  # declared in clientCapabilities.extensions
    unsupported: Literal["core", "reject"]  # FR-87
    result_types: Mapping[str, MCPResultCompletion]  # resultType -> completion, FR-86
```

- `MCPSentRequest` is a `State` with `method: str` and `params: Mapping[str, BasicValue]`, the
    request as sent without `_meta`.
- `MCPClientSession` is the protocol of the entered client with the attribute `identifier: str`,
    equal to `MCPClient.identifier` (FR-165), the attribute `request_timeout: float`, equal to the
    client's `request_timeout` setting in seconds and readable from the session `__mcp_session__()`
    returns before the client is entered (D-126, FR-194), the method
    `request(method, params, /, *, timeout) -> Mapping[str, BasicValue]`, the same as
    `MCPClient.request`, the raw-result request of FR-171,
    `raw_request(method, params, /, *, timeout: float | None = None, headers: Mapping[str, str] = NO_HEADERS) -> Mapping[str, BasicValue]`,
    and the private method `tool_headers(tool, arguments, /) -> Mapping[str, str]`, which returns
    the `Mcp-Param-<name>` headers of FR-38 that a remote call of the tool named `tool` sends for
    `arguments`, read from the tool listing as `MCPClient.tools_fetch` lists it (FR-19), and no
    headers for a tool not listed, a tool left out under FR-59 included (TDS-003 D-82); all are
    valid until the client exits. `MCPTasksClient.start` sends its request through `raw_request`
    with the headers `tool_headers` returns (TDS-003 FR-73; D-130;
    `src/draive/mcp/extensions.py:233-255`; `src/draive/mcp/client.py:745-774`, `1494-1511`;
    `src/draive/mcp/tasks/client.py:170-174` at 61d6e42).
- A method or wrapper returns the result object without `_meta.io.modelcontextprotocol/serverInfo`;
    the server adds it (FR-10). A returned object without `resultType` gets `"complete"`.
- A method or wrapper reports a protocol error by raising `MCPProtocolError(code, message, data)`,
    `data` optional, without `server`, as in `MCPProtocolError(-32602, "Unknown tool: x")`; the
    server's dispatch fills in its own name (FR-185, D-104). Any other exception becomes `-32603`
    (FR-147).
- The current `MCPRequest` is also available as `ctx.state(MCPRequest)` inside every server handler
    and tool call (FR-67); a tool a task job runs finds the one the job rebuilt (TDS-003 FR-11).
    `MCPRequest` and every type it holds round-trip through `to_json` and `from_json` (FR-159).
- Extension code inside `draive.mcp` has private accessors: the principal bound for the request
    (FR-162), a tool of the server by name (FR-163), the core `tools/call` handler run for a given
    `MCPRequest` (FR-164), the conversion of a `tools/call` result object for a named tool of an
    entered client (FR-166), the raw-result request (FR-171) and the check that a client carries an
    extension (FR-173).
- The deadline of a whole listing (FR-19) is the private helper
    `listing_deadline(method, /, *, limit, server)` of the seam: an async context manager that
    raises `MCPTimeout(method=method, timeout=limit, server=server)` when `limit` seconds pass, and
    lets any other `TimeoutError` through; the core's `tools/list` and `resources/list` listings and
    extension code inside `draive.mcp` use it (D-126).

### Client authentication

```python
class MCPAuthenticationRequest(State):
    endpoint: str  # the MCP endpoint URL of the client
    method: str  # the MCP method of the request about to be sent


class MCPAuthenticationChallenge(State):
    endpoint: str
    method: str
    status: Literal[401, 403]
    challenges: Sequence[str]  # every WWW-Authenticate value of the response, in order


class MCPClientAuthentication(State):
    authorizing: Callable[[MCPAuthenticationRequest], Awaitable[Mapping[str, str]]]
    rejected: Callable[[MCPAuthenticationChallenge], Awaitable[bool]]  # True: retry the request
```

- The application owns `MCPClientAuthentication` and everything it keeps (tokens, refresh state);
    the client only calls it (FR-122, FR-123). Both functions can run concurrently for concurrent
    requests of one client; serializing a refresh is the application's choice.
- A later OAuth implementation is built on this hook alone: `rejected` receives the challenges that
    carry `resource_metadata` and `scope`, and `authorizing` supplies the refreshed token (D-34).
- Returned header values are secrets the client never logs or serializes (FR-124). haiway's
    `Sensitive` redacts `str` and `repr` but leaves `to_json` and attribute access the raw value
    (`.venv/lib/python3.15/site-packages/haiway/types/sensitive.py:13-22`, `54`; D-81), so an
    application storing tokens in `State` keeps them out of `to_json` and `to_mapping` itself.

### Exceptions

| Exception                | Base           | Attributes                                                                                                         | Raised when                                                                                                                                                                                                                                                                                                                                    |
| ------------------------ | -------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPException`           | `Exception`    | `server: str` (client identifier or server name)                                                                   | Base of all; also misuse such as entering a client a second time.                                                                                                                                                                                                                                                                              |
| `MCPConnectionError`     | `MCPException` | —                                                                                                                  | The transport cannot be opened or ends before a response (refused connection, HTTP transport error, a subscription stream silent past its read timeout, FR-141).                                                                                                                                                                               |
| `MCPTimeout`             | `MCPException` | `method: str`, `timeout: float` (seconds)                                                                          | A request exceeded its timeout (FR-20), or a listing its deadline (FR-19).                                                                                                                                                                                                                                                                     |
| `MCPProtocolError`       | `MCPException` | `code: int`, `data: BasicValue \| None`; constructed as `MCPProtocolError(code, message, data=None, *, server="")` | The peer answered with a JSON-RPC error not mapped to another exception (the client passes its identifier as `server`), or a server handler reports a protocol error ([Extensions](#extensions)). `server` is optional on this exception only: an empty string means not given, and a server's dispatch fills in its own name (FR-185, D-104). |
| `MCPIncompatiblePeer`    | `MCPException` | `supported: Sequence[str]` (empty when unknown)                                                                    | The peer is a legacy peer or shares no protocol version (FR-9, FR-89).                                                                                                                                                                                                                                                                         |
| `MCPInvalidMessage`      | `MCPException` | —                                                                                                                  | The peer sent a message that breaks the protocol: an undecodable result, an unrecognized `resultType`, input requests (FR-11, FR-29).                                                                                                                                                                                                          |
| `MCPHTTPError`           | `MCPException` | `status: int`                                                                                                      | A 3xx (FR-140), a 401 or 403 without an authentication hook (FR-123), a 413 or 429 whatever its body (FR-89), or another status outside 2xx without a recognized JSON-RPC error body.                                                                                                                                                          |
| `MCPAuthenticationError` | `MCPException` | `status: Literal[401, 403]`                                                                                        | A request was rejected and the authentication hook declined to retry or the retries ran out (FR-123).                                                                                                                                                                                                                                          |

No exception message contains a header value, a request body or a tool argument (FR-72, FR-124).
`MCPClient.streamable_http` raises `ValueError` for an invalid `url` (FR-130), a setting out of its
range ([Settings](#settings)) or one extension declared twice (FR-173), and haiway's
`ValidationError` for a configured header the transport sets itself (FR-189, D-110).

### Settings

| Setting                      | Owner                                                      | Type and unit                                                                       | Range                    | Default                                                                                                                                                                                                                                  |
| ---------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `request_timeout`            | `MCPClient.streamable_http`                                | float, seconds                                                                      | > 0                      | 60 (D-16); also the deadline of a whole listing (FR-19, D-103)                                                                                                                                                                           |
| `message_limit`              | `MCPClient.streamable_http`, `MCPServer`                   | int, bytes                                                                          | ≥ 1024                   | 16 777 216 (16 MiB, `MCP_DEFAULT_MESSAGE_LIMIT`, D-112)                                                                                                                                                                                  |
| `authentication_retry_limit` | `MCPClient.streamable_http`                                | int, retries per request                                                            | ≥ 0                      | 1 (D-35)                                                                                                                                                                                                                                 |
| `keep_alive_interval`        | `MCPClient.streamable_http`                                | float, seconds                                                                      | > 0                      | 15 (D-54); the subscription read timeout is 3× it, 45 s by default (FR-141)                                                                                                                                                              |
| `allowed_origins`            | `MCPServer`                                                | collection of origin strings (`scheme://host[:port]`)                               | any                      | empty; a request without `Origin` is accepted (D-16, D-74)                                                                                                                                                                               |
| `authorization`              | `MCPServer`                                                | `MCPServerAuthorization \| None`                                                    | `challenge` per FR-111   | `None`: no authorization (D-24, D-74)                                                                                                                                                                                                    |
| `observability`              | `MCPServer`                                                | `Observability \| Logger \| ObservabilityPreparing \| None`                         | any                      | `None`: the endpoint enters no scope of its own and records through the host context (FR-174); `asgi()` omits the argument, so its `ServerContext` uses haiway's default, the root logger (D-55, D-74, D-92; `context.py:39`, `141-146`) |
| `jobs_store`                 | `MCPServer.asgi`                                           | `JobsStore \| None`                                                                 | any                      | `None`: haiway's `InMemoryJobsStore` (D-69, D-93; `context.py:155`)                                                                                                                                                                      |
| `disposables`                | `MCPServer.asgi`                                           | collection of haiway `Disposable`                                                   | any                      | empty: the `ServerContext` of `asgi()` enters only the server (D-69, D-93)                                                                                                                                                               |
| `poll_interval`              | `MCPServerTasks` (TDS-003)                                 | float, seconds                                                                      | finite, ≥ 0.001 (FR-155) | 1.0 (D-65, TDS-003 D-31); sent as `pollIntervalMs` (TDS-003 FR-20)                                                                                                                                                                       |
| MRTR retry limit             | constant of `draive.mcp`                                   | int, retries per call                                                               | —                        | 8 (D-16, D-75)                                                                                                                                                                                                                           |
| Schema depth limit           | constant of `draive.mcp` (`MCP_SCHEMA_DEPTH_LIMIT`)        | int, nesting levels per `inputSchema`, raw and translated (FR-75)                   | —                        | 32 (D-16, D-75)                                                                                                                                                                                                                          |
| Schema subschema limit       | constant of `draive.mcp` (`MCP_SCHEMA_SUBSCHEMA_LIMIT`)    | int, subschemas per `inputSchema`, raw and translated (FR-75)                       | —                        | 1024 (D-16, D-75)                                                                                                                                                                                                                        |
| Schema value limit           | constant of `draive.mcp` (`MCP_SCHEMA_VALUE_LIMIT`)        | int, values of the parameters translated from one `inputSchema`, counted per FR-186 | —                        | 65 536 (D-107, D-108, FR-186)                                                                                                                                                                                                            |
| Resource page cache limit    | constant of `draive.mcp` (`MCP_RESOURCE_PAGE_CACHE_LIMIT`) | int, `resources/list` results per client                                            | —                        | 8 (D-103, FR-184)                                                                                                                                                                                                                        |
| `ttlMs`, `cacheScope`        | `MCPServer`                                                | constants                                                                           | —                        | `0` and `"private"` (D-15, "as constants")                                                                                                                                                                                               |

The OAuth step-up limit, expiry skew and metadata limits that D-16 accepted are dropped with OAuth
(D-34). The concurrency limit and the stdio shutdown grace that D-16 accepted are dropped with the
stdio and stream transports they belonged to (D-20); the concurrency of HTTP requests is the ASGI
server's. The server keep-alive interval of D-16 is dropped with the open subscription streams
(D-71). The concurrency of task jobs is the host's jobs runtime's (D-69). The schema enum, type and
member limits of D-102 (`MCP_SCHEMA_ENUM_LIMIT`, `MCP_SCHEMA_TYPE_LIMIT`, `MCP_SCHEMA_MEMBER_LIMIT`)
are dropped with the client's schema checks (D-105).

Constructors raise `ValueError` for a value outside its range. The `key` of `MCPServerTasks` is
specified in [TDS-003](TDS-003-mcp-tasks.md#mcpservertasks); its length is checked by the
`MCPServer` constructor (FR-155).

## Data model

### Rules for every protocol type

- Every protocol type is a haiway `State`; Python field names are `snake_case` and wire names keep
    the schema's spelling through `Alias` ([R-12](#references)). Every decode of a received object
    is `from_json(..., ignore_extra=True)` (or the mapping form with `ignore_extra=True`), so
    unknown fields are ignored
    (`.venv/lib/python3.15/site-packages/haiway/attributes/state.py:1324-1331`; D-79).
- An optional field is `T | Missing = Missing`, haiway's absence value, so encoding omits it:
    `State.to_json` writes `null` for a `None` value (D-79). A field is `T | None` only where the
    schema gives `null` as a wire value, such as `ttlMs`; alternatives are separate `State` variants
    with a `Literal` tag field.
- JSON values are haiway `BasicValue`; JSON objects are `Mapping[str, BasicValue]`.
- The supported version is the constant `MCP_PROTOCOL_VERSION = "2026-07-28"`.

### JSON-RPC messages

| Type                         | Fields                                                              | Wire form                                                               |
| ---------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `MCPRequestMessage`          | `id: str \| int`, `method: str`, `params: Mapping[str, BasicValue]` | `{"jsonrpc": "2.0", "id", "method", "params"}`                          |
| `MCPNotificationMessage`     | `method: str`, `params: Mapping[str, BasicValue]`                   | `{"jsonrpc": "2.0", "method", "params"}`, `params` omitted when empty   |
| `MCPResultMessage`           | `id: str \| int`, `result: Mapping[str, BasicValue]`                | `{"jsonrpc": "2.0", "id", "result"}`                                    |
| `MCPErrorMessage`            | `id: str \| int`, `error: MCPError`                                 | `{"jsonrpc": "2.0", "id", "error"}`                                     |
| `MCPUnaddressedErrorMessage` | `error: MCPError`                                                   | `{"jsonrpc": "2.0", "error"}`, for a message whose ID could not be read |
| `MCPError`                   | `code: int`, `message: str`, `data: BasicValue \| Missing`          | `data` omitted when `Missing`                                           |

`MCPMessage` is the union of the five message types. Decoding classifies a JSON object by its keys:
`method` with `id` is a request, `method` without `id` a notification, `result` a result, `error`
with `id` an error, `error` without `id` an unaddressed error; anything else is malformed (FR-2).

### Protocol objects

Each type mirrors the named interface of [R-12](#references) field for field, restricted as noted:

| draive type                                                                                      | Schema interface                                                          | Restriction                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPImplementation`                                                                              | `Implementation` (`schema.ts:976`)                                        | `icons` neither sent nor read.                                                                                                                                                               |
| `MCPClientCapabilities`                                                                          | `ClientCapabilities` (`schema.ts:716`)                                    | Only `extensions` is ever sent (FR-78); decoding keeps every field.                                                                                                                          |
| `MCPServerCapabilities`                                                                          | `ServerCapabilities` (`schema.ts:793`)                                    | Sent: `tools`, `resources`, `extensions` (FR-57).                                                                                                                                            |
| `MCPServerDescription`                                                                           | `DiscoverResult` (`schema.ts:678`)                                        | Plus `server_info: MCPImplementation \| Missing` from `_meta`.                                                                                                                               |
| `MCPTool`                                                                                        | `Tool` (`schema.ts:1973`)                                                 | `input_schema`, `output_schema` kept as raw `Mapping[str, BasicValue]`; the client reads only `input_schema` (FR-59, D-105).                                                                 |
| `MCPToolAnnotations`                                                                             | `ToolAnnotations` (`schema.ts:1912`)                                      | Read and kept on the client, never trusted (FR-59).                                                                                                                                          |
| `MCPCallToolResult`                                                                              | `CallToolResult` (`schema.ts:1809`)                                       | `is_error: bool` defaults to `False`.                                                                                                                                                        |
| `MCPTextContent`, `MCPImageContent`, `MCPAudioContent`, `MCPResourceLink`, `MCPEmbeddedResource` | `ContentBlock` variants (`schema.ts:2305`)                                | Tagged by `type`; `annotations` read and ignored.                                                                                                                                            |
| `MCPTextResourceContents`, `MCPBlobResourceContents`                                             | `TextResourceContents`, `BlobResourceContents` (`schema.ts:1535`, `1548`) | —                                                                                                                                                                                            |
| `MCPResource`, `MCPResourceTemplate`                                                             | `Resource`, `ResourceTemplate` (`schema.ts:1441`, `1481`)                 | `icons` neither sent nor read.                                                                                                                                                               |
| `MCPSubscriptionFilter`                                                                          | `SubscriptionFilter` (`schema.ts:1270`)                                   | Members a server extension owns in `subscription_members` are kept on the server (FR-167).                                                                                                   |
| `MCPServerNotification`                                                                          | `ServerNotification` (`schema.ts:3174`)                                   | Variants: tools, resources and prompts list changed, resource updated, subscription acknowledged, progress, cancelled; any other method is kept as `MCPUnknownNotification(method, params)`. |
| `MCPInputRequiredResult`                                                                         | `InputRequiredResult` (`schema.ts:584`)                                   | `input_requests: Mapping[str, Mapping[str, BasicValue]] \| Missing`, `request_state: str \| Missing`; at least one present, otherwise the result is invalid (FR-28).                         |

### Results by `resultType`

A received result is classified before it is decoded: `"complete"` or absent decodes as the method's
result type; `"input_required"` decodes as `MCPInputRequiredResult`; a value registered by a
declared client extension goes to that extension (FR-86); any other value is invalid (FR-11).

### Client state

| State     | Entered by                      | Events and outcome                                                                                                                                                                                         |
| --------- | ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `new`     | construction                    | `enter` → `opening`; any request → `MCPException("not entered")`; `exit` → not possible (no context).                                                                                                      |
| `opening` | `enter`                         | `server/discover` succeeds → `open`; failure → the HTTP client it created closed (FR-139), `exited`, exception raised; caller cancelled → the HTTP client it created closed, `exited`, `CancelledError`.   |
| `open`    | discovery succeeded             | request → sent as its own POST; a failed POST fails only that request (`MCPConnectionError`, `MCPHTTPError`) and the client stays `open`; `exit` → `closing`; `enter` → `MCPException("already entered")`. |
| `closing` | `exit`                          | in-flight requests failed with `MCPConnectionError`, subscriptions closed, the HTTP client it created closed (FR-139), the cache of FR-17 dropped → `exited`.                                              |
| `exited`  | completed exit, failed entering | `enter` → `MCPException` without opening a connection (FR-172); any request → `MCPException("not entered")`.                                                                                               |

The HTTP transport keeps no connection whose loss would break the client: the `broken` state of
round 2 is gone with the stdio transport (D-20).

### Serving state

Entering an `MCPServer` returns a new private serving `State` holding the server it belongs to and
the skill entries prepared for it (FR-131); the server itself keeps no state between enterings, so
the serving state needs no transitions: it exists from entering to exit. The endpoint reads it from
its host context on every request (FR-114).

| Host context holds                                                 | Endpoint outcome         |
| ------------------------------------------------------------------ | ------------------------ |
| the serving state of the endpoint's own server                     | requests served (FR-138) |
| no serving state                                                   | 503, logged (FR-114)     |
| the serving state of another `MCPServer` (a shadowed server, D-76) | 503, logged (FR-114)     |

### Subscription state (client)

| State     | Events and outcome                                                                                                                                                                                                                                                                                                                                                                                                                        |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `opening` | server sends `notifications/subscriptions/acknowledged` → `active`; error response → `closed`, client raises it.                                                                                                                                                                                                                                                                                                                          |
| `active`  | notification → delivered tagged with the subscription ID; client cancels (closes the context) → `closed`; server ends it gracefully → completion result, then `notifications/cancelled`, then `closed` (FR-25), and the client iterator ends without raising and without yielding the cancellation (FR-142); transport ends, or no byte arrives within the read timeout (FR-141) → `closed`, client iterator raises `MCPConnectionError`. |
| `closed`  | no further notification for the ID is delivered.                                                                                                                                                                                                                                                                                                                                                                                          |

A draive server passes a subscription through `active` at once: it acknowledges and ends it in one
response (FR-25).

## Behavior requirements

Requirements keep their IDs across rounds. Requirements made void by an answer are marked withdrawn
with the decision that withdrew them; new requirements take the next free ID.

### FR-1 — Message format

**Statement:** Each peer MUST send only messages of the forms in [Data model](#json-rpc-messages),
with `jsonrpc` equal to `"2.0"` and an `id` that is a string or an integer, never `null`.

**Rationale:** The base protocol is JSON-RPC 2.0 with non-null IDs.

**Acceptance:**

1. Given any message a peer writes in the test suite, when it is parsed as JSON, then it is an
    object with `jsonrpc` `"2.0"` and, when it has an `id`, the `id` is a string or an integer.

**Source:** [R-2](#references), Messages.

### FR-2 — Malformed input

**Statement:** The ASGI endpoint MUST answer a POST body that is not valid JSON with status 400 and
an unaddressed error of code `-32700`, and a JSON value that is no message form of
[Data model](#json-rpc-messages), or that is a JSON-RPC result or error, with status 400 and an
unaddressed error of code `-32600`.

**Rationale:** The JSON-RPC error codes are standard; an unreadable ID cannot be echoed. Its place
among the endpoint's checks is FR-138. A client MUST NOT send responses ([R-5](#references), Sending
Messages 4), and a POSTed result or error gets the answer of an invalid request (D-63).

**Acceptance:**

1. Given the ASGI endpoint, when a POST body is `{"jsonrpc": "2.0", "id": 1,`, then the response is
    status 400 with body `{"jsonrpc":"2.0","error":{"code":-32700,...}}` and no handler runs.
1. Given the ASGI endpoint, when a POST body is `{"jsonrpc": "2.0", "id": 1}`, then the response is
    status 400 with an error of code `-32600`.
1. Given the ASGI endpoint, when a POST body is `{"jsonrpc": "2.0", "id": 1, "result": {}}`, then
    the response is status 400 with an unaddressed error of code `-32600`.

**Source:** [R-12](#references), `schema.ts:312-316`; [R-2](#references), Error Responses;
[R-5](#references), Sending Messages 5. D-63.

**Depends on:** FR-138

### FR-3 — Unique outstanding request IDs

**Statement:** The client MUST give each new request an integer ID, starting at 1 and increasing by
1 for every new request of one entering, where a resend under FR-123 is the request it resends and
keeps its ID, and an MRTR retry (FR-28) is a new request.

**Rationale:** IDs cannot repeat while a request awaits its response; a counter satisfies that
without bookkeeping. A resend after 401 or 403 repeats a message the server did not process (D-48).

**Acceptance:**

1. Given an entered client, when it sends three requests, then their IDs are 1, 2 and 3 in sending
    order, `server/discover` included.
1. Given a server answering the first `tools/list` with 401 and `rejected` returning `True`, then
    both POSTs carry the same ID, and the next request takes the following ID.

**Source:** [R-2](#references), Requests; derived: a per-entering counter is the one scheme that
needs no reuse check. D-48.

### FR-4 — Batches

**Statement:** The ASGI endpoint MUST answer a POST body that is a JSON array with status 400 and
one unaddressed error of code `-32600`, without processing any of its elements.

**Rationale:** JSON-RPC batching was removed from MCP. Its place among the endpoint's checks is
FR-138.

**Acceptance:**

1. Given the ASGI endpoint, when a POST body is
    `[{"jsonrpc":"2.0","id":1,"method":"server/discover"}]`, then the response is status 400 with
    one error of code `-32600` and no handler runs.

**Source:** [R-24](#references) (batching removed); [R-5](#references), Sending Messages 4 (one
message per POST).

**Depends on:** FR-138

### FR-5 — Unknown methods

**Statement:** A server MUST answer a request whose method neither a core feature it declares nor a
registered extension serves with error `-32601`.

**Rationale:** Standard JSON-RPC behavior; prompts, completions and removed methods fall here.

**Acceptance:**

1. Given a server without extensions, when it receives `prompts/list`, `ping` or `initialize`, then
    `prompts/list` and `ping` are answered with `-32601`, and `initialize` per FR-88.

**Source:** [R-12](#references), `schema.ts:314`; D-8.

### FR-6 — Request metadata

**Statement:** The client MUST put into the `_meta` of every request it sends
`io.modelcontextprotocol/protocolVersion` equal to `2026-07-28`,
`io.modelcontextprotocol/clientCapabilities` per FR-78 and FR-68, and
`io.modelcontextprotocol/clientInfo` equal to
`{"name": "draive", "version": <installed draive version>}`.

**Rationale:** Every request carries version and capabilities; clientInfo is recommended.

**Acceptance:**

1. Given a client with no extensions, when it sends `tools/list`, then `params._meta` holds the
    three keys, the capabilities are `{}`, and the version is
    `importlib.metadata.version("draive")`.

**Source:** [R-2](#references), `_meta`; derived for clientInfo: the implementation name and version
are what `Implementation` describes.

**Depends on:** FR-68, FR-78

### FR-7 — Missing or malformed request metadata

**Statement:** A server MUST answer with error `-32602`, over HTTP with status 400, with a message
that contains no value of the request and without calling a handler, a request whose `_meta` is not
a JSON object or lacks a string `io.modelcontextprotocol/protocolVersion` or the key
`io.modelcontextprotocol/clientCapabilities` (missing request metadata), and a request passing the
version check of FR-8 whose `io.modelcontextprotocol/clientCapabilities` is not a JSON object that
`MCPClientCapabilities` accepts, or whose `io.modelcontextprotocol/clientInfo` is present and not a
JSON object that `MCPImplementation` accepts (malformed request metadata), members those types do
not declare being ignored.

**Rationale:** Such a request is malformed. Its place among the endpoint's checks is step 9 of
FR-138: presence first, then the version of FR-8, then the shape, so that a client speaking another
version learns the supported one whatever its capabilities look like (D-121). The types are those of
[Data model](#data-model); the endpoint reads the capabilities and the client implementation with
`from_mapping(..., ignore_extra=True)` and answers the messages `Missing request metadata` and
`Malformed request metadata` (`src/draive/mcp/http.py:706-745` at e006f4a).

**Acceptance:**

1. Given a server, when it receives `tools/list` with `_meta` lacking `clientCapabilities`, then it
    answers `-32602` and does not call the handler.
1. Given a server, when it receives `tools/list` whose `_meta` is the string `"meta"`, or holds
    `clientCapabilities` `{}` and no `protocolVersion`, then it answers `-32602` with status 400
    and does not call the handler.
1. Given a server, when it receives `tools/list` whose `_meta` holds `protocolVersion` `2026-07-28`
    and `clientCapabilities` `"all"`, then it answers `-32602` with status 400, the error message
    does not contain `all`, and the handler is not called.
1. Given a server, when it receives `tools/list` whose `_meta` holds `protocolVersion` `2026-07-28`
    and `clientCapabilities` `{"extensions": 1}`, then it answers `-32602` with status 400 and does
    not call the handler.
1. Given a server, when it receives `tools/list` whose `_meta` holds `protocolVersion` `2026-07-28`,
    `clientCapabilities` `{}` and `clientInfo` `{"name": "c"}` or `"c"`, then it answers `-32602`
    with status 400 and does not call the handler.
1. Given a server, when it receives `tools/list` whose `_meta` holds `protocolVersion` `2026-07-28`,
    `clientCapabilities` `{"unknown": {}}` and `clientInfo`
    `{"name": "c", "version": "1", "x": 1}`, then the handler is called.

**Source:** [R-2](#references), `_meta`. D-121; `src/draive/mcp/http.py:706-745` at e006f4a;
`tests/test_mcp_endpoint.py:700-734` at e006f4a.

**Depends on:** FR-138

### FR-8 — Unsupported protocol version

**Statement:** A server MUST answer a request whose `io.modelcontextprotocol/protocolVersion` is not
`2026-07-28` with error `-32022` whose `data` is
`{"supported": ["2026-07-28"], "requested": <the requested value>}`, over HTTP with status 400.

**Rationale:** The server implements one version (D-6). Its place among the endpoint's checks is
FR-138.

**Acceptance:**

1. Given a server, when it receives `server/discover` with protocol version `2025-11-25`, then the
    error has code `-32022` and `data` `{"supported":["2026-07-28"],"requested":"2025-11-25"}`.

**Source:** [R-3](#references), Protocol Version Negotiation; D-6.

**Depends on:** FR-138

### FR-9 — No mutual version

**Statement:** When a response carries error `-32022`, the client MUST raise `MCPIncompatiblePeer`
with `supported` set to the error's `data.supported` (empty when absent or not a list of strings),
without retrying.

**Rationale:** With a single supported version, a server rejecting it shares no version with the
client.

**Acceptance:**

1. Given a server answering `server/discover` with `-32022` and `supported` `["2027-01-01"]`, when
    the client enters, then it raises `MCPIncompatiblePeer` with `supported == ("2027-01-01",)` and
    sends no second `server/discover`.

**Source:** [R-3](#references), Protocol Version Negotiation; D-6.

### FR-10 — Result envelope

**Statement:** A server MUST include `resultType` and `_meta.io.modelcontextprotocol/serverInfo`
(its `name`, `version` and, when set, `title`) in every result it sends.

**Rationale:** `resultType` is required; serverInfo is recommended on every result.

**Acceptance:**

1. Given `MCPServer(name="s", version="1")`, when it answers `tools/list`, then the result has
    `resultType` `"complete"` and `_meta`
    `{"io.modelcontextprotocol/serverInfo": {"name": "s", "version": "1"}}`.

**Source:** [R-2](#references), Responses and `_meta`.

### FR-11 — Result types on the client

**Statement:** The client MUST classify the `resultType` of every result it receives: an absent
value as `"complete"`, `"input_required"` for processing per FR-28, a value registered by a declared
extension for that extension per FR-86, and any other value by raising `MCPInvalidMessage`.

**Rationale:** An unrecognized `resultType` is invalid.

**Acceptance:**

1. Given a server answering `tools/list` without `resultType`, when the client lists tools, then the
    listing succeeds.
1. Given a server answering `tools/call` with `resultType` `"task"` and no extension declared, when
    the tool is called, then `MCPInvalidMessage` is raised.

**Source:** [R-2](#references), ResultType.

**Depends on:** FR-28

### FR-12 — `server/discover`

**Statement:** A server MUST answer `server/discover` with `supportedVersions` `["2026-07-28"]`, its
capabilities per FR-57, its `instructions` when set, and the cache fields per FR-16.

**Rationale:** Discovery is mandatory for servers ([R-8](#references)).

**Acceptance:**

1. Given `MCPServer(name="s", tools=[t], instructions="use t")`, when it receives `server/discover`,
    then the result has `supportedVersions` `["2026-07-28"]`, `capabilities` `{"tools": {}}` and
    `instructions` `"use t"`.

**Source:** [R-3](#references); [R-8](#references).

**Depends on:** FR-16, FR-57

### FR-13 — Discovery on entering

**Statement:** Entering an `MCPClient` MUST send `server/discover` as its first request and fail
with the exception of FR-9, FR-20, FR-89 or FR-71 when that request does not return a valid
`DiscoverResult`.

**Rationale:** The probe fails deterministically against legacy servers, and the client can use only
features the server declares.

**Acceptance:**

1. Given an HTTP server that accepts the POST and never answers, when the client enters, then it
    raises `MCPTimeout` after `request_timeout` seconds and its HTTP connections are closed.
1. Given a server whose `server/discover` result lacks `supportedVersions`, when the client enters,
    then it raises `MCPInvalidMessage`.

**Source:** [R-5](#references), Backward Compatibility; [R-14](#references) (features only after the
server's declaration); D-6.

**Depends on:** FR-9, FR-20, FR-71, FR-89

### FR-14 — Missing client capability

**Statement:** A server MUST answer a request that needs a client capability absent from the
request's `clientCapabilities` with error `-32021` whose `data.requiredCapabilities` names the
missing capabilities, over HTTP with status 400.

**Rationale:** The core needs no client capability; extensions with `unsupported="reject"` do
(FR-87).

**Acceptance:**

1. Given a server extension `x.example/e` with `unsupported="reject"` registering `e/run`, when a
    request for `e/run` omits `x.example/e` from `clientCapabilities.extensions`, then the error
    has code `-32021` and `data.requiredCapabilities` `{"extensions": {"x.example/e": {}}}`.

**Source:** [R-2](#references), `_meta`; [R-3](#references), Extension Negotiation.

### FR-15 — Retired error codes

**Statement:** A server MUST NOT emit error code `-32002` or `-32042`.

**Rationale:** `-32002` was replaced by `-32602` and `-32042` is retired; the client side is FR-143.

**Acceptance:**

1. Given a server, when it receives `resources/read` for an unknown URI and `tools/call` for an
    unknown tool, then neither answer carries `-32002` or `-32042`.

**Source:** [R-2](#references), Error Codes; [R-19](#references), Error Handling.

### FR-16 — Cache fields

**Statement:** A server MUST set `ttlMs` to `0` and `cacheScope` to `"private"` on every
`server/discover`, `tools/list`, `resources/list`, `resources/templates/list` and `resources/read`
result.

**Rationale:** The fields are required on cacheable results; the values are constants (D-15).

**Acceptance:**

1. Given a server, when it answers each of the five methods, then each result has `ttlMs` `0` and
    `cacheScope` `"private"`.

**Source:** [R-1](#references), Minor 5; [R-12](#references), `schema.ts:1081-1110`; D-15.

### FR-17 — Client caching

**Statement:** Within its one entering (FR-172), the client MUST answer `tools_fetch` from a
previous complete `tools/list` listing, and `resources_list` from a previous `resources/list` result
for the same cursor while the client still keeps that result (FR-184), without sending a request
exactly while fewer than `ttlMs` milliseconds have passed since that result was received (the
smallest `ttlMs` of the pages of a listing; a result with `ttlMs` absent or `0` is never reused),
and send the request otherwise.

**Rationale:** D-14 chose caching by `ttlMs` without a subscription; a listing is only as fresh as
its stalest page.

**Acceptance:**

1. Given a server answering `tools/list` with `ttlMs` `60000`, when `tools_fetch` is called twice
    within one second, then the server receives one `tools/list` request.
1. Given a server answering `tools/list` with `ttlMs` `100`, when `tools_fetch` is called again
    after 200 ms, then the server receives a second `tools/list` request.
1. Given a server answering with `ttlMs` `0`, when `tools_fetch` is called twice, then the server
    receives two requests.

**Source:** [R-9](#references); D-14; derived for the smallest `ttlMs` of a paginated listing: a
reused listing is stale once any of its pages is. D-103 (a dropped result is not reused).

**Depends on:** FR-184

### FR-18 — Server pagination

**Statement:** A server MUST return every list whole without `nextCursor` and answer any request
carrying a `cursor` with error `-32602`.

**Rationale:** D-21 chose a single page; a server issues no cursor, so every cursor is invalid.

**Acceptance:**

1. Given a server with 1000 tools, when it receives `tools/list`, then the result lists 1000 tools
    and has no `nextCursor`.
1. Given a server, when it receives `tools/list` with cursor `"bogus"`, then it answers `-32602`.

**Source:** [R-10](#references); D-21.

### FR-19 — Client pagination

**Statement:** The client MUST follow `nextCursor` until it is absent or repeats a cursor already
requested in the same listing, and fail a listing whose pages together take longer than
`request_timeout` seconds, measured from the start of the listing, with `MCPTimeout` carrying the
listing's method (`tools/list` or `resources/list`) and `request_timeout` as its timeout.

**Rationale:** Kept from the current client, which stops on cycles. A cycle check does not stop a
server issuing a fresh cursor on every page, so one deadline bounds the whole listing (D-103); the
listing's deadline ends no later than the timeout of FR-20 of any of its pages, since each page
starts after the listing does. The deadline bounds time, not memory: a hostile server answering at
once can send many pages of up to `message_limit` bytes each within it
([Failure modes](#failure-modes)).

**Acceptance:**

1. The current tests `test_mcp_tools_fetch_follows_pagination_cursor`,
    `test_mcp_tools_fetch_stops_on_repeated_cursor` and
    `test_mcp_tools_fetch_stops_on_cyclic_cursors` (`tests/test_mcp_tools.py:81-181`) pass against
    the new client.
1. Given `request_timeout=0.2` and a server answering every `tools/list` at once with one tool and a
    `nextCursor` it never issued before, when `tools_fetch` is called, then `MCPTimeout` with
    `method` `"tools/list"` and `timeout` `0.2` is raised 0.2 s (+ 0.05 s) after the call.
1. Given `request_timeout=0.2` and a server answering every `resources/list` at once with one
    resource and a `nextCursor` it never issued before, when `resources_list` is called with
    `Pagination.of(token=None, limit=1000000)`, then `MCPTimeout` with `method` `"resources/list"`
    and `timeout` `0.2` is raised 0.2 s (+ 0.05 s) after the call.

**Source:** `src/draive/mcp/client.py:480-498`; D-103; the tolerance of FR-20.

**Depends on:** FR-20

### FR-20 — Request timeout

**Statement:** The client MUST fail a request other than `subscriptions/listen` that has no complete
response `request_timeout` seconds (default 60) after the request was started, a time taken before
the authentication hook of FR-122 is first called and covering every call of that hook and every
POST and resend of FR-123, closing its response per FR-21 and raising `MCPTimeout` with the method
and the timeout (D-111).

**Rationale:** The protocol asks senders to time out requests ([R-16](#references), Timeouts). The
deadline is total and enforced by the client, because haiway's timeout applies to each phase of an
HTTP exchange and a server trickling bytes never trips it (`haiway/httpx/client.py:45-60`);
subscriptions are long-lived and get the read timeout of FR-141 instead (D-44). D-111 puts the hook
under the same deadline: the peer opens the deadline around the whole exchange
(`src/draive/mcp/peer.py:280-307` at e006f4a), whose loop calls the hook before each POST
(`src/draive/mcp/http.py:1054-1057` at e006f4a); a `TimeoutError` the hook raises itself, before the
deadline, propagates unchanged (FR-122).

**Acceptance:**

1. Given `request_timeout=0.1` and a server that never answers `tools/call`, when a tool is called,
    then `MCPTimeout` is raised after 0.1 s (± 0.05 s) and the server observes the response stream
    of that request closed.
1. Given an `MCPClient` constructed without `request_timeout`, then its timeout is 60 s.
1. Given `request_timeout=0.2` and a server that answers `tools/call` with an SSE stream carrying a
    comment line every 0.05 s and never a result, then `MCPTimeout` is raised after 0.2 s (± 0.05
    s).
1. Given `request_timeout=0.1` and an authentication hook whose `authorizing` waits 1 s before
    returning, when the client lists tools, then `MCPTimeout` is raised after 0.1 s (± 0.05 s) and
    no POST is sent.
1. Given `request_timeout=0.3`, an authentication hook whose `authorizing` waits 0.1 s and whose
    `rejected` returns `True`, and a server answering every `tools/list` POST with 401 after 0.05
    s, when the client lists tools with `authentication_retry_limit=5`, then `MCPTimeout` is raised
    after 0.3 s (± 0.05 s), before the retries run out.

**Source:** [R-16](#references), Timeouts; D-16; D-44; D-111;
`.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`; `src/draive/mcp/peer.py:280-307`
and `src/draive/mcp/http.py:1054-1057` at e006f4a.

**Depends on:** FR-21

### FR-21 — Caller cancellation

**Statement:** When the task awaiting a request is cancelled, the client MUST close that request's
HTTP response before the cancellation propagates, without sending `notifications/cancelled`.

**Rationale:** On Streamable HTTP, closing the stream is the cancellation signal and "No
`notifications/cancelled` message is required or expected" ([R-16](#references),
`cancellation.mdx:38-40`). Not sending one at all is a derived design choice, stricter than the
protocol text, which does not forbid it (D-53): a notification nobody expects is a POST with no
effect (FR-23).

**Acceptance:**

1. Given an in-flight `tools/call`, when the calling task is cancelled, then the server observes the
    response stream closed and receives no further POST for that request.

**Source:** [R-16](#references), Transport-Specific Cancellation; [R-5](#references), Sending
Messages (Note); D-53.

### FR-22 — Server-side cancellation

**Statement:** The ASGI endpoint MUST cancel the handler of a request when the client disconnects or
closes the response stream before the response completes, sending no message for that request
afterwards.

**Rationale:** A disconnect is cancellation on HTTP; cancelled requests get no response. Starlette
does not cancel an endpoint on disconnect by itself, so the endpoint awaits the ASGI `receive`
channel for `http.disconnect` alongside the handler task.

**Acceptance:**

1. Given a tool sleeping 10 s, when the client drops the connection, then the tool's task is
    cancelled within 0.5 s.

**Source:** [R-16](#references), Behavior Requirements; [R-5](#references), Cancellation; ASGI HTTP
connection scope (`http.disconnect` message, see [Unverified](#unverified)).

### FR-23 — Cancellation notifications over HTTP

**Statement:** The ASGI endpoint MUST answer a POSTed `notifications/cancelled` with 202 and no
body, leaving every handler running.

**Rationale:** On HTTP the core protocol uses no client notification for cancellation; the
notification is accepted as transport mechanics and has no effect.

**Acceptance:**

1. Given a tool call in flight, when a separate POST carries `notifications/cancelled` naming its
    ID, then that POST gets 202 and the tool call returns its result.

**Source:** [R-5](#references), Sending Messages 5 and Note; [R-16](#references).

### FR-24 — Progress

**Statement:** The client MUST NOT send `progressToken`.

**Rationale:** Progress is optional and D-19 chose none; the server side is FR-144.

**Acceptance:**

1. Given a client, when it calls a tool, then the request has no `progressToken`.

**Source:** [R-17](#references); D-19.

### FR-25 — `subscriptions/listen` on the server

**Statement:** A server MUST answer a `subscriptions/listen` that passes its checks (FR-138, FR-167)
with an SSE stream carrying, in this order and without waiting between them, the notification
`notifications/subscriptions/acknowledged`, the completion result, `notifications/cancelled` for the
request ID, and then the end of the stream, each of the three messages tagged with
`_meta.io.modelcontextprotocol/subscriptionId` equal to the request ID.

**Rationale:** D-71: a draive server emits no notification on a subscription (FR-26), so it ends
each one at once instead of holding the stream. The acknowledgement comes first ([R-7](#references),
`subscriptions.mdx:54-56`); a server ending a subscription on its own initiative SHOULD answer the
request with a completion result before closing the stream, shutdown being an example and not a
limit (`subscriptions.mdx:118-125`, `130-152`); and a server MUST send `notifications/cancelled` for
the request ID when it tears the stream down ([R-16](#references), `cancellation.mdx:11-14`; C-1).
With the result, the client knows the subscription closed cleanly (`subscriptions.mdx:156-158`).
Holding no stream, the server needs no keep-alive and no explicit close (D-30, D-56 superseded).

**Acceptance:**

1. Given the endpoint of `MCPServer(name="s", version="1")`, when it receives `subscriptions/listen`
    with ID 7, then the SSE stream carries, in order, the acknowledgement with `subscriptionId` 7
    and `notifications` `{}`, the result
    `{"resultType":"complete","_meta":{"io.modelcontextprotocol/subscriptionId":7,"io.modelcontextprotocol/serverInfo":{"name":"s","version":"1"}}}`
    for ID 7, `notifications/cancelled` with `requestId` 7, and then ends.
1. Given the same request, then the response is complete within 1 s of the request arriving, with no
    notification sent in between.

**Source:** [R-7](#references), `subscriptions.mdx:7-10`, `54-56`, `118-125`, `130-158`;
[R-16](#references), `cancellation.mdx:11-14`; [R-2](#references), Overview; D-71.

**Depends on:** FR-26, FR-167

### FR-26 — Acknowledged notification types

**Statement:** `MCPServer` MUST acknowledge every subscription with `notifications` equal to the
empty object `{}` and declare neither `listChanged` nor `subscribe`.

**Rationale:** A server acknowledges only the notification types it agrees to honor and omits the
others ([R-7](#references), `subscriptions.mdx:61-62`); the draive tools and resources of a server
do not change while it serves, and D-71 removes the agreement of extension members (FR-168), so the
tasks extension agrees to no `taskIds` (TDS-003 FR-59). Claude Code 2.1.346 subscribes only to a
server declaring `tools.listChanged` ([R-42](#references)), so it never subscribes to the bridge.

**Acceptance:**

1. Given a server, when a client subscribes to `toolsListChanged` and resource `a://x`, then the
    acknowledgement has `notifications` `{}` and `server/discover` shows no `listChanged`.
1. Given a server with tasks and a declaring client subscribing with `{"taskIds": ["T"]}`, then the
    acknowledgement has `notifications` `{}`.

**Source:** [R-7](#references), `subscriptions.mdx:61-62`; `src/draive/mcp/server.py:80-124` (fixed
tools and resources). D-71; TDS-003 FR-59. [R-42](#references).

### FR-27 — Subscriptions on the client

**Statement:** `MCPClient.listen(filter)` MUST send `subscriptions/listen`, wait for its
acknowledgement, yield every notification tagged with its ID until the context exits or the
subscription ends (FR-141, FR-142), and on exit cancel the subscription per FR-21.

**Rationale:** The pattern is mandatory on both peers; FR-152 keeps the fetched states from
subscribing (D-14).

**Acceptance:**

1. Given a test server that acknowledges and then sends two `notifications/resources/updated`, when
    the client iterates its `listen` context, then it receives the two notifications as
    `MCPServerNotification` values and, on exit, the server observes the stream closed.

**Source:** [R-7](#references); [R-2](#references), Overview; D-14.

**Depends on:** FR-21

### FR-28 — Input-required results

**Statement:** When a result of `tools/call` or `resources/read` is input-required with
`requestState` and without `inputRequests`, the client MUST retry the original request with a new
ID, the same params and the `requestState` echoed as `params.requestState`, at most 8 times, the
MRTR retry limit constant (D-75), then raise `MCPInvalidMessage`.

**Rationale:** The client declares no input kinds (D-7), so only state-only results can be
completed; the limit is D-16's, a constant since D-75. The echoed state travels in the request's
params, `InputResponseRequestParams.requestState`, which `CallToolRequestParams` and the parameters
of `resources/read` extend ([R-12](#references), `schema.ts:600-608`, `1206`, `1863`).

**Acceptance:**

1. Given a server answering the first `tools/call` with
    `{"resultType":"input_required", "requestState":"s1"}` and the second with a complete result,
    when the tool is called, then the second request has a new ID and `params.requestState` `"s1"`,
    and the call returns the complete result.
1. Given a server that always answers input-required, then the client sends 9 requests and raises
    `MCPInvalidMessage`.

**Source:** [R-6](#references), Client Requirements; D-7; D-16. [R-12](#references),
`schema.ts:600-608`, `1206`, `1863`.

### FR-29 — Undeclared input requests

**Statement:** The client MUST raise `MCPInvalidMessage` for an input-required result that carries
`inputRequests` or has neither `inputRequests` nor `requestState`.

**Rationale:** Servers are forbidden to request input kinds the client did not declare, and are
required to send one of the two fields.

**Acceptance:**

1. Given a server answering `tools/call` with an `elicitation/create` input request, when the tool
    is called, then `MCPInvalidMessage` is raised and no retry is sent.

**Source:** [R-6](#references), Server Requirements 6-7; D-7.

### FR-30 — Server-side MRTR for draive tools (withdrawn)

Withdrawn by D-7: draive tools get no input-request API. `MCPServer` never sends an input-required
result.

### FR-31 — Stream framing (withdrawn)

Withdrawn by D-20: no stream transport.

### FR-32 — stdio client process (withdrawn)

Withdrawn by D-20: no stdio transport.

### FR-33 — stdio client shutdown (withdrawn)

Withdrawn by D-20: no stdio transport.

### FR-34 — Unexpected server exit (withdrawn)

Withdrawn by D-20: no stdio transport.

### FR-35 — Stream server (withdrawn)

Withdrawn by D-20: no stream transport; concurrency of HTTP requests is the ASGI server's.

### FR-36 — End of input (withdrawn)

Withdrawn by D-20: no stream transport.

### FR-37 — HTTP client requests

**Statement:** The HTTP client MUST send each request as its own POST to the MCP endpoint with
`Content-Type: application/json`, `Accept: application/json, text/event-stream`,
`MCP-Protocol-Version: 2026-07-28`, `Mcp-Method` equal to the method, `Mcp-Name` equal to
`params.name` for `tools/call` and `prompts/get`, `params.uri` for `resources/read` and
`params.taskId` for `tasks/get`, `tasks/update` and `tasks/cancel` when that parameter is a string
and no `Mcp-Name` otherwise (D-131, D-132), and the configured headers, which FR-189 keeps from
sharing a name with these or with those of FR-38 (D-110), send a header value outside visible ASCII
and space, with leading or trailing whitespace, or matching `=?base64?…?=` as
`=?base64?<Base64 of its UTF-8>?=`, and accept both a JSON body and an SSE stream as the response.

**Rationale:** The transport's request metadata headers and value encoding.

**Acceptance:**

1. Given a call of tool `Grüße`, when it is sent, then `Mcp-Name` is `=?base64?R3LDvMOfZQ==?=`.
1. Given a server answering with an SSE stream holding one result event, then the call returns that
    result.
1. Given a `tasks/get` with `taskId` `task-1`, when it is sent, then `Mcp-Name` is `task-1`; with
    `taskId` `zadanie-ł`, then `Mcp-Name` is `=?base64?emFkYW5pZS3Fgg==?=`; the same holds for
    `tasks/update` and `tasks/cancel`.
1. Given a `prompts/get` with `name` `greeting`, when it is sent, then `Mcp-Name` is `greeting`.

**Source:** [R-5](#references), Sending Messages, Request Metadata, Value Encoding; D-110. D-131;
D-132; [R-5](#references), `streamable-http.mdx:286-291`; TDS-003
[R-4](TDS-003-mcp-tasks.md#references), `specification/2026-07-28/tasks.md:511`;
`src/draive/mcp/http.py:114-123`, `1121-1145` and `tests/test_mcp_transport.py:430-463` at 24bc06a.

### FR-38 — `x-mcp-header`

**Statement:** The HTTP client MUST send `Mcp-Param-<name>` for every argument whose property in the
tool's raw `inputSchema` carries `x-mcp-header`, encoded per FR-37 and omitted when the argument is
absent or `null`, and exclude from `tools_fetch` with a warning naming the tool and the reason every
tool whose `x-mcp-header` annotations break the constraints of [R-5](#references).

**Rationale:** The protocol requires clients to accept the annotation and drop invalid tools.

**Acceptance:**

1. Given a tool with property `region` annotated `"x-mcp-header": "Region"`, when it is called with
    `region="us-west1"`, then the POST has `Mcp-Param-Region: us-west1`.
1. Given a tool annotating a `number` property, when tools are fetched, then the tool is absent and
    a warning names it.

**Source:** [R-5](#references), Custom Headers from Tool Parameters; [R-18](#references),
x-mcp-header.

**Depends on:** FR-37

### FR-39 — HTTP client cancellation

**Statement:** The HTTP client MUST cancel a request by closing its response, without POSTing
`notifications/cancelled`.

**Rationale:** Closing the stream is the cancellation signal on HTTP, and no notification is
required or expected ([R-16](#references), `cancellation.mdx:38-40`); not sending one is a derived
design choice stricter than the protocol text (D-53).

**Acceptance:**

1. See FR-21, acceptance 1.

**Source:** [R-5](#references), Cancellation; [R-16](#references). D-53.

**Depends on:** FR-21

### FR-40 — HTTP server validation

**Statement:** The ASGI endpoint MUST answer: a request with a present `Origin` not in
`allowed_origins` with 403; any HTTP method other than POST with 405; a body over `message_limit`
with 413 and an unaddressed `-32600`; a missing or mismatching `MCP-Protocol-Version`, `Mcp-Method`,
or (for a method FR-37 names, when the body carries its named parameter and that parameter is not
`null`) `Mcp-Name` after Base64 decoding, with 400 and `-32020`; an unknown method with 404 and
`-32601`; an accepted notification with 202 and no body. The default `allowed_origins` is empty and
a request without `Origin` is accepted; the default `message_limit` is 16 MiB (16 777 216 bytes,
D-112).

**Rationale:** The transport's security and validation rules; defaults per D-16. Its place among the
endpoint's checks is FR-138. The protocol names GET and DELETE ([R-5](#references),
`streamable-http.mdx:683-684`); D-62 extends the answer to every method other than POST. Header
names are matched without regard to case, as HTTP field names are case-insensitive
([R-44](#references)) and Claude Code 2.1.346 sends them in lower case ([R-42](#references)). The
named methods are FR-37's, `prompts/get` and the task methods included (D-131, D-132); a missing
`Mcp-Name` is a mismatch when the body carries the named parameter, a named parameter that is absent
or `null` is left to the method's own check, and one that is present and no string equals no header
value, so it is answered with `-32020` (D-132; `src/draive/mcp/http.py:816-824` at 24bc06a).

**Acceptance:**

1. Given `Origin: https://evil.example`, when a POST arrives, then the response is 403 and no
    handler runs.
1. Given `Mcp-Name: a` for a body calling tool `b`, then the response is 400 with code `-32020`.
1. Given a GET, then the response is 405.
1. Given the default settings, when a POST without `Origin` carries a 16 777 217-byte body, then the
    response is 413.
1. Given a PUT, then the response is 405.
1. Given a `server/discover` POST whose headers are named `mcp-protocol-version` and `mcp-method`,
    with consistent values, then the response is 200, not `-32020`.
1. Given a `tasks/get`, `tasks/update` or `tasks/cancel` POST whose body has `taskId` `t-1`, when it
    carries no `Mcp-Name` or `Mcp-Name: t-2`, then the response is 400 with code `-32020` and no
    handler runs; with `Mcp-Name: t-1`, or `Mcp-Name: =?base64?dC0x?=`, it is not `-32020`.
1. Given a `prompts/get` POST whose body has `name` `p`, when it carries no `Mcp-Name` or
    `Mcp-Name: q`, then the response is 400 with code `-32020`.
1. Given a `tasks/get` POST whose body has `taskId` `7`, with no `Mcp-Name` or with `Mcp-Name: 7`,
    then the response is 400 with `{"code": -32020, "message": "Header mismatch"}`.

**Source:** [R-5](#references), Security & Endpoint, Server Validation, Protocol Version Header,
Earlier Streamable HTTP Revisions; 413 per [R-34](#references) (see [Unverified](#unverified));
D-11; D-16. D-62. Header case: [R-44](#references); [R-42](#references); D-99. Default
`message_limit`: D-112. Named methods: D-131; D-132; [R-5](#references),
`streamable-http.mdx:286-291`, `580`, `624-625`; `src/draive/mcp/http.py:114-123`, `816-824`,
`tests/test_mcp_endpoint.py:641-711` and `tests/test_mcp_tasks_server.py:889-921` at 24bc06a.

**Depends on:** FR-138

### FR-41 — HTTP response mode

**Statement:** The endpoint MUST answer `subscriptions/listen` with an SSE stream carrying the
header `X-Accel-Buffering: no` and every other request with one `application/json` body.

**Rationale:** D-17 chose JSON except subscriptions; one JSON body carries one message, and FR-25
sends three; proxies buffer SSE without the header. The keep-alive comments of D-16 are dropped with
the held streams (D-71).

**Acceptance:**

1. Given `tools/call`, then the response has `Content-Type: application/json`.
1. Given `subscriptions/listen`, then the response has `Content-Type: text/event-stream` and
    `X-Accel-Buffering: no`.

**Source:** [R-5](#references), Sending Messages 6 and Receiving Messages; D-17; D-71.

### FR-42 — Legacy HTTP headers

**Statement:** The ASGI endpoint MUST ignore `Mcp-Session-Id` and `Last-Event-ID`, never sending
`Mcp-Session-Id`.

**Rationale:** A modern-only server ignores session and resumption headers (D-6).

**Acceptance:**

1. Given a POST with `Mcp-Session-Id: x`, then it is processed as without it and the response has no
    `Mcp-Session-Id`.

**Source:** [R-5](#references), Earlier Streamable HTTP Revisions; D-6.

### FR-43 — HTTP disconnect (withdrawn)

Withdrawn by D-20: merged into FR-22, which is HTTP-only.

### FR-44 — Dual-era stdio client (withdrawn)

Withdrawn by D-6.

### FR-45 — Dual-era HTTP client (withdrawn)

Withdrawn by D-6.

### FR-46 — Dual-era server (withdrawn)

Withdrawn by D-6; the server's answer to `initialize` is FR-88.

### FR-47 — HTTP+SSE (withdrawn)

Withdrawn by D-6.

### FR-48 — `tools/list`

**Statement:** A server MUST list every tool of its `Toolbox` sorted by name, each with `name`,
`description` and `inputSchema` equal to the tool specification's parameters converted to plain
JSON, or `{"type": "object", "additionalProperties": false}` when the tool has none.

**Rationale:** Deterministic order helps caching; the no-parameter form is the recommended one.

**Acceptance:**

1. Given tools `b` and `a`, when listed, then the order is `a`, `b`.
1. The current tests of `src/draive/mcp/server.py` `_json_schema`
    (`tests/test_mcp_server_schema.py`) pass against the new conversion.

**Source:** [R-18](#references), Listing Tools, Tool; `src/draive/mcp/server.py:359-376`, `640-670`.

### FR-49 — `tools/call` failures

**Statement:** A server MUST answer a `tools/call` whose tool raises with a complete result having
`isError: true` and one text block holding the `ToolException` text `Toolbox.call` raised, logging
the failure with the tool name and the exception type only.

**Rationale:** `Toolbox.call` already reduces arbitrary failures to their type and keeps `ToolError`
text (D-5).

**Acceptance:**

1. Given a tool raising `ToolError("unknown project 'Nope'")`, then the text is
    `unknown project 'Nope'`.
1. Given a tool raising `RuntimeError("secret")`, then the text is
    `Tool exploding call failed with RuntimeError` and neither the result nor the logs contain
    `secret`.

**Source:** D-5; [R-18](#references), Error Handling; `src/draive/tools/toolbox.py:743-749`.

### FR-50 — Unknown tool

**Statement:** A server MUST answer `tools/call` naming a tool not in its `Toolbox` with error
`-32602` and message `Unknown tool: <name>`.

**Rationale:** An unknown tool is a protocol error.

**Acceptance:**

1. Given no tool `x`, when `tools/call` names `x`, then the error is `-32602` `Unknown tool: x`.

**Source:** [R-18](#references), Error Handling.

### FR-51 — Argument errors

**Statement:** A server MUST answer `tools/call` whose arguments are missing a required parameter or
fail decoding with a complete result having `isError: true` and the `ToolArgumentsException` text.

**Rationale:** Input validation errors are tool execution errors the model can correct.

**Acceptance:**

1. The current tests `test_call_tool_invalid_arguments_are_described_to_the_model` and
    `test_call_tool_without_required_arguments_is_an_error_result`
    (`tests/test_mcp_server_handlers.py:175`, `205`) pass against the new server.

**Source:** [R-18](#references), Error Handling; `src/draive/mcp/server.py:386-397`.

### FR-52 — Structured content

**Statement:** A server MUST answer a `tools/call` whose tool returned exactly one `ArtifactContent`
part with `structuredContent` equal to that part's `artifact` and that part sent as a text block of
its compact JSON, and a call whose tool returned two or more `ArtifactContent` parts with each of
them as a text block of its compact JSON and no `structuredContent`, never sending `outputSchema`.

**Rationale:** D-18 maps structured content to artifacts and D-31 limits `structuredContent` to a
single artifact; the client side is FR-145.

**Acceptance:**

1. Given a tool returning `ArtifactContent.of({"a": 1}, category="c")`, when it is called, then the
    result has `structuredContent` `{"a": 1}`, one text block `{"a":1}` and no embedded blob, and
    `tools/list` has no `outputSchema` for it.
1. Given a tool returning two artifacts `{"a": 1}` and `{"b": 2}`, then the result has the text
    blocks `{"a":1}` and `{"b":2}` and no `structuredContent`.

**Source:** [R-18](#references), Structured Content; D-18; D-31;
`src/draive/multimodal/artifact.py:12-50`.

### FR-53 — Resources

**Statement:** A server MUST list its `Resource` values and argument-less templates in
`resources/list` and its templates with arguments in `resources/templates/list`, never listing a
skill file, read a URI by exact match among its `Resource` values and skill files first and template
match second, answer a URI matching neither with error `-32602`, and answer a failure while
resolving with `-32603` and message `Internal error`, logged by exception type.

**Rationale:** Kept behavior; not-found code and internal errors per the revision. Skill files are
exact-match resources that are readable but not listed (D-64; TDS-002 FR-9, TDS-002 D-18); FR-154
keeps their URIs apart from `Resource` URIs.

**Acceptance:**

1. The current tests `test_resources_and_templates_are_listed_separately` and
    `test_read_unknown_resource_is_rejected` (`tests/test_mcp_server_handlers.py:236`, `292`) pass
    with the error code `-32602`.
1. Given a server with only skill `a`, then `resources/list` is empty and `resources/read` of
    `skill://a/SKILL.md` returns the file.

**Source:** `src/draive/mcp/server.py:231-352`; [R-19](#references), Error Handling. D-64; TDS-002
FR-9.

### FR-54 — Resource contents

**Statement:** A server MUST send resource content of a text media type that decodes in its charset
as `TextResourceContents` and any other as `BlobResourceContents`, except a skill file, which it
sends as `TextResourceContents` when its bytes decode as UTF-8 and as `BlobResourceContents`
otherwise, whatever its media type, with `mimeType` `text/markdown` for `SKILL.md`.

**Rationale:** Kept behavior. Skill files follow the rule of D-64 (TDS-002 FR-9, TDS-002 D-13).

**Acceptance:**

1. The current tests of `tests/test_mcp_resource_content.py` and
    `test_read_resource_text_like_mime_types_are_text`,
    `test_read_resource_undecodable_text_is_served_as_blob` pass against the new server.
1. Given a skill file of the bytes `0xE9` with media type `text/plain`, then it is sent as
    `BlobResourceContents`.
1. Given skill `a`, then `skill://a/SKILL.md` is sent as `TextResourceContents` with `mimeType`
    `text/markdown`.

**Source:** `src/draive/mcp/server.py:462-529`. D-64; TDS-002 FR-9.

### FR-55 — Prompts on the server (withdrawn)

Withdrawn by D-8.

### FR-56 — Completions (withdrawn)

Withdrawn by D-8.

### FR-57 — Server capabilities

**Statement:** A server MUST declare `tools: {}` exactly when its `Toolbox` has a tool,
`resources: {}` exactly when it has a resource, a template or a skill, `extensions` with the
settings of the derived skills (FR-153) and tasks (FR-156) extensions it registers, and nothing
else.

**Rationale:** Capabilities follow the configured features; experimental features stay off (D-5).
The skills extension requires the `resources` capability ([R-14](#references); D-64, TDS-002 FR-2).

**Acceptance:**

1. The current tests of `tests/test_mcp_server_capabilities.py` pass against `server/discover`.
1. Given a server with only skills, then `capabilities` holds `"resources": {}` and `extensions`
    holds `io.modelcontextprotocol/skills`.

**Source:** [R-12](#references), `schema.ts:793-890`; D-5; D-8; D-9. D-64; TDS-002 FR-2. D-65;
TDS-003 FR-1.

### FR-58 — Client features

**Statement:** Entering an `MCPClient` MUST return a `ToolsProvider` when `ToolsProvider` is in
`features` and the server declares `tools`, and a `ResourcesRepository` when it is in `features` and
the server declares `resources`, both with meta `{"mcp_server": identifier, "tags": tags}`.

**Rationale:** Kept behavior, restricted to declared capabilities.

**Acceptance:**

1. Given a server declaring only `tools`, when a client with both features enters, then it returns
    one `ToolsProvider`.

**Source:** `src/draive/mcp/client.py:636-698`; [R-14](#references) (use only declared features).

### FR-59 — Remote tool conversion

**Statement:** The client MUST convert each listed tool into a draive tool with `handling`
`"response"`, the server's name and description, and parameters translated from the tool's
`inputSchema` into `ModelToolParametersSpecification`; skip with a warning a tool whose
`inputSchema` cannot be translated or exceeds a limit of FR-75 or FR-186, an `inputSchema` counting
as one that cannot be translated when a subschema the translation visits holds `patternProperties`,
holds `unevaluatedProperties` with a value other than `true` or `false`, or holds
`unevaluatedProperties: false` while it or one of its direct `allOf`, `anyOf` or `oneOf` branches
holds `if`, `then`, `else`, `dependentSchemas`, `dependencies`, `$dynamicRef` or `$recursiveRef`
(D-133, D-134); send the call arguments in `tools/call` as the model produced them, without
validating them against the `inputSchema`; read neither the `outputSchema` nor the `$schema` dialect
of a tool; and leave tool annotations out of all of these.

**Rationale:** D-105: the server validates its own input and the model sees its error as the
`ToolError` of FR-60, while `structuredContent` passes through unchecked (FR-145). Not validating
`structuredContent` against `outputSchema` deviates from the protocol's SHOULD ([R-18](#references),
`tools.mdx:515`; C-16), because hostile schemas could stall the event loop and three review and fix
rounds kept finding bypasses of the listing-time rules. The translation inlines only references to
the schema's own `$defs` and `definitions` and refuses every other reference
(`src/draive/mcp/_schema.py:674-721` at e006f4a), so no network reference is dereferenced
([R-2](#references), `$ref` Resolution). A reference is a `$ref` keyword of a schema: a `"$ref"` key
inside a `const`, `default`, `enum` or `examples` value is data, and a property named `$ref` or
`$anchor` is a name, so neither makes a tool skipped (D-113, `src/draive/mcp/_schema.py:835-868` at
e006f4a). The translation closes every object to the names it declares, so a keyword that lets the
server accept other names cannot be carried and skips the tool (D-133, D-134); conditionals,
dependent schemas, dynamic references, `unevaluatedItems` and the other uses of
`unevaluatedProperties` only constrain what is accepted and are dropped. Known limit (D-134): the
check of `unevaluatedProperties: false` reads its own subschema and that subschema's direct branches
only, so a keyword of the list inside a `$ref` target or a nested `allOf` of it is not seen, and the
tool is kept with a translation that refuses the names that keyword evaluates.

**Acceptance:**

1. The current tests of `tests/test_mcp_tools.py` for `_tool_parameters` and
    `test_mcp_tools_fetch_skips_tools_with_unsupported_schemas` pass.
1. Given a tool whose `inputSchema` requires integer `n` and a server answering its calls with
    `isError: true` and the text `n must be an integer`, when the model calls it with `{"n": "x"}`,
    then the `tools/call` is sent with `arguments` `{"n": "x"}` and `ToolError` is raised whose
    text contains `n must be an integer`.
1. Given a tool with an `outputSchema` requiring integer property `a`, when the server returns
    `structuredContent` `{}`, then the call returns one `ArtifactContent` with `artifact` `{}` and
    raises nothing.
1. Given the same tool, when the server returns no `structuredContent` and one text block `ok`, then
    the call returns the text `ok` and raises nothing.
1. Given a tool whose `inputSchema` is
    `{"$schema": "https://example.com/custom", "type": "object"}`, then the tool is kept and no
    warning is logged.
1. Given a reachable test server at `<url>`, a tool whose `inputSchema` has a property
    `{"$ref": "<url>/s.json"}` and a tool whose `outputSchema` is `{"$ref": "<url>/o.json"}`, when
    the tools are fetched and the second one is called, then the first one is skipped with a
    warning naming it, the second one is kept, and the test server receives no request.
1. Given an `inputSchema` `{"type": "object", "properties": {"a": <s>}}` where `<s>` is
    `{"type": "object", "default": {"$ref": "#/b"}}`, `{"type": "object", "const": {"$ref": "x"}}`,
    `{"enum": [{"$ref": "x"}, "y"]}` or `{"type": "object", "examples": [{"$ref": "#A"}]}`, or an
    `inputSchema`
    `{"type": "object", "properties": {"$ref": {"type": "string"}, "$anchor":  {"type": "string"}}}`,
    then the tool is kept and its parameters have `type` `object`.
1. Given a tool whose `inputSchema` is
    `{"type": "object", "patternProperties": {"^a": {"type": "string"}}}`, or holds a property `a`
    whose subschema holds `patternProperties`, when tools are fetched, then the tool is absent and
    a warning names it.
1. Given a tool whose `inputSchema` is
    `{"type": "object", "properties": {"a": {"type": "string"}}, "unevaluatedProperties": {"type": "string"}}`,
    when tools are fetched, then the tool is absent and a warning names it.
1. Given a tool whose `inputSchema` is
    `{"type": "object", "properties": {"a": {"type": "string"}}, "if": {"required": ["a"]}, "then": {"properties": {"b": {"type": "string"}}}, "unevaluatedProperties": false}`,
    or holds the same `if` and `then` inside one `allOf` branch instead, when tools are fetched,
    then the tool is absent and a warning names it.
1. Given a tool whose `inputSchema` is the schema of acceptance 10 without `unevaluatedProperties`,
    the same with `"unevaluatedProperties": true`,
    `{"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "dependentSchemas": {"a": {"required": ["b"]}}}`
    or
    `{"type": "object", "properties": {"a": {"type": "array", "prefixItems": [{"type": "string"}], "unevaluatedItems": {"type": "string"}}}}`,
    when tools are fetched, then the tool is kept, no warning names it, and its parameters have
    `type` `object`.

**Source:** `src/draive/mcp/client.py:500-519`, `856-1307`; [R-18](#references), Tool and Structured
Content; D-105; C-16; `src/draive/mcp/client.py:780-842` and `src/draive/mcp/_schema.py:98-189`,
`674-721` at e006f4a; `tests/test_mcp_tools.py:397-414`, `428-445`, `467-482`, `505-532` at e006f4a;
[R-2](#references), `$ref` Resolution; D-113; `src/draive/mcp/_schema.py:835-868` and
`tests/test_mcp_schema.py:712-729` at e006f4a. D-133; D-134; [R-45](#references), §10.2, §11.3;
`src/draive/mcp/_schema.py:70-74`, `531`, `730-767`, `tests/test_mcp_schema.py:379-428`, `835-922`
and `tests/test_mcp_tools.py:447-468` at 24bc06a.

**Depends on:** FR-60, FR-75, FR-186

### FR-60 — Remote tool errors

**Statement:** The client MUST raise `ToolError` with text
`Remote tool <name> failed: <converted content as text>` for a remote tool call whose result has
`isError: true`, and let any other failure of the call propagate as the `MCPException` it is.

**Rationale:** `isError` content is meant for the model; protocol errors stay redacted to their type
by the toolbox (D-5).

**Acceptance:**

1. The current test `test_mcp_tool_call_error_carries_the_reported_content`
    (`tests/test_mcp_tools.py:115`) passes.

**Source:** D-5; `src/draive/mcp/client.py:531-541`; `src/draive/tools/toolbox.py:704-714`.

### FR-61 — Content conversion

**Statement:** Peers MUST convert content blocks as the current implementation does, the client
turning an embedded blob without `mimeType` into `ResourceContent` with `application/octet-stream`.

**Rationale:** Kept behavior; the missing-type case raised `NotImplementedError` and now takes the
default type the client uses elsewhere.

**Acceptance:**

1. The current tests `test_mcp_tool_call_returns_converted_content`,
    `test_convert_multimodal_content_maps_every_kind` and
    `test_convert_multimodal_content_converts_references_to_links` pass.
1. Given an embedded blob without `mimeType`, then the part is `ResourceContent` with that type.

**Source:** `src/draive/mcp/client.py:416`, `753-825`; `src/draive/mcp/server.py:532-637`.

### FR-62 — Resource URIs and routing

**Statement:** The client MUST scope resource URIs by its identifier, exposed as
`MCPClient.identifier`, restore them for the server, and route them in `MCPClients`, as the current
implementation does.

**Rationale:** Kept behavior.

**Acceptance:**

1. The current tests of `tests/test_mcp_resource_uri_round_trip.py`,
    `tests/test_mcp_resource_routing.py` and `tests/test_mcp_pagination.py` pass.
1. `MCPClient.streamable_http("docs", url=u).identifier == "docs"`, and a client constructed without
    `identifier` has a UUID as its identifier.

**Source:** `src/draive/mcp/client.py:322-454`, `552-613`, `1336-1512`.
`src/draive/mcp/client.py:273`, `297`; D-64 (TDS-002 D-27).

### FR-63 — Tool name collisions

**Statement:** `MCPClients.tools_fetch` MUST rename every tool whose name more than one client lists
to `<identifier>_<name>`, keep every other name, call the server with the original name, and raise
`ValueError` naming the tools when two tools still share a name after renaming.

**Rationale:** D-13 prefixes only colliding names; a remaining clash cannot be resolved without
renaming a tool D-13 keeps.

**Acceptance:**

1. Given clients `a` and `b` both listing `search` and `a` also listing `fetch`, then the tools are
    `a_search`, `b_search` and `fetch`, and calling `a_search` sends `tools/call` with name
    `search` to `a`.
1. Given client `a` listing `x` and `b_x`, and client `b` listing `x`, then `tools_fetch` raises
    `ValueError` naming `b_x`.

**Source:** [R-18](#references), Tool Names; D-13; derived for the remaining clash: D-13 keeps
non-colliding names.

### FR-64 — Prompts on the client (withdrawn)

Withdrawn by D-8.

### FR-65 — Extension identifiers

**Statement:** Constructing an `MCPClientExtension` or `MCPServerExtension` MUST raise `ValueError`
unless `identifier` is one or more dot-separated labels (each starting with a letter, ending with a
letter or digit, inner characters letters, digits or `-`), a `/`, and a name that starts and ends
with an alphanumeric and contains only alphanumerics, `-`, `_` and `.`.

**Rationale:** Internal contract (D-72). Extension identifiers follow the `_meta` key rules with a
mandatory prefix.

**Acceptance:**

1. `io.modelcontextprotocol/tasks` is accepted; `tasks`, `/tasks` and `io.-x/tasks` raise
    `ValueError`.

**Source:** [R-3](#references), Extension Negotiation; [R-2](#references), `_meta`.

### FR-66 — Advertised extensions

**Statement:** A server MUST put every registered extension into `server/discover`
`capabilities.extensions` as `identifier: settings`.

**Rationale:** Internal contract (D-72). Extensions are advertised in capabilities.

**Acceptance:**

1. Given extension `x.example/e` with settings `{"a": true}`, then `capabilities.extensions` is
    `{"x.example/e": {"a": true}}`.

**Source:** [R-3](#references); [R-13](#references); [R-14](#references).

### FR-67 — Request context

**Statement:** A server MUST bind the current `MCPRequest` as context state for the handler, the
extension code and the tool calls of every request.

**Rationale:** The protocol is stateless; handlers read version and capabilities from the request. A
tool a task job runs is not a tool call of a request: it finds the `MCPRequest` and the principal
the job rebuilds from its argument (TDS-003 FR-11, FR-159), not the request scope of FR-137 (D-65,
C-13).

**Acceptance:**

1. Given a tool reading `ctx.state(MCPRequest).client_capabilities.extensions`, when called with
    extension `x.example/e` declared, then it reads `{"x.example/e": {...}}`.

**Source:** [R-2](#references), Statelessness. D-65; TDS-003 FR-11.

### FR-68 — Client extensions on the wire

**Statement:** The client MUST declare each extension its `extensions` classes carry (FR-173) as
`identifier: settings` in `clientCapabilities.extensions` of every request, except an inactive one
(FR-150), treating an extension's result types as recognized only for that client.

**Rationale:** Capabilities travel per request; extension result types exist only when advertised.

**Acceptance:**

1. Given extension `x.example/e`, then every request's capabilities hold
    `{"extensions": {"x.example/e": {...}}}`.

**Source:** [R-2](#references), `_meta` and ResultType.

### FR-69 — Extension methods

**Statement:** A server MUST dispatch a request whose method an extension registers to that
extension's method, after the checks of FR-138 and FR-14.

**Rationale:** Internal contract (D-72). Tasks and Skills add methods; the client side is FR-146.

**Acceptance:**

1. Given a server extension registering `x/echo`, when a POST carries `x/echo` with params
    `{"v": 1}`, then the result is what the method returned plus `resultType` and serverInfo.

**Source:** [R-13](#references); [R-14](#references).

**Depends on:** FR-14, FR-138

### FR-70 — Dispatch wrapping

**Statement:** For a core method an extension wraps, a server MUST call the wrapper with the request
and a callable that runs the core handler, and send the wrapper's return value as the result, for
requests whose client declares the extension.

**Rationale:** Internal contract (D-72). The Tasks extension creates the task durably before
answering, so they wrap the dispatch.

**Acceptance:**

1. Given a wrapper of `tools/call` that returns `{"resultType": "task", "taskId": "t1"}` without
    calling the core, when a declaring client calls a tool, then the result is that object and the
    tool does not run.
1. Given the same request from a client not declaring the extension, then the tool runs (FR-87).

**Source:** [R-13](#references) (durable task before the response, `resultType: "task"`).

### FR-71 — Exceptions

**Statement:** Every failure the client surfaces MUST be an instance of the exception table in
[Interfaces](#exceptions), except `ValueError` for invalid arguments or configuration
([Settings](#settings), FR-63, FR-65, FR-122, FR-130), `ToolArgumentsException` that draive's tool
wrapper raises when arguments do not bind to the remote tool's call function, never from a check of
the server's schemas (`src/draive/tools/function.py:118-132` at e006f4a; FR-59, D-105),
`NotImplementedError` from `resource_upload` and `resource_delete` (kept,
`src/draive/mcp/client.py:456-470`), and an exception raised by an application hook, which
propagates unchanged (FR-122, FR-123).

**Rationale:** Typed domain exceptions (D-1); the server side is FR-147.

**Acceptance:**

1. Given a URL on which nothing listens, when the client enters, then `MCPConnectionError` is
    raised.
1. Given an entered client, when `resource_upload` is called, then `NotImplementedError` is raised
    and nothing is sent.

**Source:** D-1; `src/draive/mcp/client.py:456-470`. D-105.

### FR-72 — Logging

**Statement:** Peers MUST log through `ctx.log_*` with the client identifier or server name, at
warning level skipped tools and responses to unknown IDs and at error level handler failures by
exception type, never logging message payloads, tool arguments, results, header values or secrets.

**Rationale:** Observability without leaking data.

**Acceptance:**

1. Given a tool call with argument `"secret-value"` that fails, then no log record contains
    `secret-value`.

**Source:** D-1; `AGENTS.md` Security & Secrets.

### FR-73 — Metrics

**Statement:** Each peer MUST record, for every request it completes, `mcp.requests` as a `counter`
of value 1 and `mcp.request.duration` as a `histogram` in unit `ms`, through `ctx.record_info`, with
attributes `mcp.method` (the method, or on a server `unknown` for a method FR-187 names),
`mcp.server` (the client identifier or the server name) and `mcp.outcome`, one of `complete` (a
result), `error` (a JSON-RPC error), `timeout` (FR-20), `cancelled` (FR-21, FR-22) and `failure`
(any other exception).

**Rationale:** D-22 chose per-method and per-outcome metrics; the outcome classes partition how a
request can end under this document.

**Acceptance:**

1. Given a client calling a tool that succeeds, then one `mcp.requests` record with `mcp.outcome`
    `complete` and `mcp.method` `tools/call`, and one `mcp.request.duration` record, are observed
    through a test observability.
1. Given a server answering `-32602`, then its record has `mcp.outcome` `error`.

**Source:** D-22; `.venv/lib/python3.15/site-packages/haiway/context/observability.py:198` (metric
kinds); derived for the outcome values: they mirror the end states of FR-20 to FR-22 and FR-71.
D-109.

**Depends on:** FR-20, FR-21, FR-22, FR-187

### FR-74 — `$ref` resolution (withdrawn)

Withdrawn by D-105: the client checks no schema for references; the translation of FR-59 inlines
only the schema's own definitions and skips a tool with any other reference in its `inputSchema`,
and the `outputSchema` is not read, so no network reference is dereferenced (FR-59 acceptance 6).

### FR-75 — Schema limits

**Statement:** The client MUST skip with a warning naming the tool and the exceeded limit a tool
whose `inputSchema` nests deeper than `MCP_SCHEMA_DEPTH_LIMIT` (32) levels or holds more than
`MCP_SCHEMA_SUBSCHEMA_LIMIT` (1024) subschemas, counted on the raw `inputSchema` by the walk that
finds its `x-mcp-header` annotations (FR-38) and again on the schema the translation of FR-59
produces, where each reference counts as one nesting level and every inlined definition counts its
subschemas again.

**Rationale:** The limits bound the work of reading an untrusted schema ([R-2](#references),
Composition-Keyword Resource Use); limits per D-16, constants since D-75. Since D-105 the client
reads no `outputSchema`, so they bound the `inputSchema` alone, and both walks stop at the first
count past a limit (`src/draive/mcp/_schema.py:203-240`, `506-518` at e006f4a). The values the
translated parameters carry are bounded by FR-186, with the same warning.

**Acceptance:**

1. Given an `inputSchema` nested 33 levels, then the tool is skipped and the warning names
    `32 levels`.
1. Given an `inputSchema` with 1025 properties, then the tool is skipped and the warning names
    `1024 subschemas`.
1. Given an `inputSchema` `{"$ref": "#/$defs/d0", "$defs": {...}}` whose definitions `d0` to `dN-1`
    each reference the next one and whose last one is `{"type": "object"}`, then the tool is kept
    for N of 31 and 32, and skipped for N of 33 and 500.
1. Given an `inputSchema` whose root property references `D0`, where each of `D0` to `D23` is an
    object whose properties `a` and `b` both reference the next definition and `D24` is
    `{"type": "string"}`, then the tool is skipped and its translation ends within 1 s (wall time,
    unit test of the translation).
1. Given a tool with `{"type": "object"}` as its `inputSchema` and an `outputSchema` nested 40
    levels, then the tool is kept.

**Source:** [R-2](#references), Composition-Keyword Resource Use; D-16; D-75; D-105;
`src/draive/mcp/types.py:79-82` and `tests/test_mcp_schema.py:463-488`, `647-664` at e006f4a.

**Depends on:** FR-59

### FR-76 — HTTP body limit

**Statement:** The HTTP client MUST fail a request with `MCPConnectionError` when a JSON response
body or one SSE event exceeds `message_limit` bytes, 16 MiB by default (D-112).

**Rationale:** An unbounded response exhausts the client; the default is D-112's, which replaced
D-16's 64 MiB.

**Acceptance:**

1. Given `message_limit=1024` and a 2048-byte JSON response, then `MCPConnectionError` is raised.

**Source:** derived: the same bound as the server's request limit of FR-40; D-16; D-112;
`src/draive/mcp/types.py:87` at e006f4a.

### FR-77 — Authorization (withdrawn)

Withdrawn by D-10: replaced by FR-93 to FR-112, themselves withdrawn by D-34 except FR-111.

### FR-78 — Declared client capabilities

**Statement:** The client MUST NOT declare `roots`, `sampling`, `elicitation` or `experimental` in
`clientCapabilities`.

**Rationale:** Elicitation, Roots and Sampling are out of scope and experimental features stay off;
the server side is FR-148.

**Acceptance:**

1. Given any client, then the `clientCapabilities` of its requests contain only the key `extensions`
    of FR-68, or nothing.

**Source:** D-5; D-7; D-9.

### FR-79 — Elicitation on the client (withdrawn)

Withdrawn by D-7.

### FR-80 — Packaging

**Statement:** `pyproject.toml` MUST depend on neither `mcp` nor `mcp-types` and give the `mcp`
extra exactly `haiway[httpx]`, `haiway[starlette]`, `starlette~=1.10` and `uvicorn~=0.56.0`, with
`uv.lock` regenerated.

**Rationale:** The SDK is replaced (D-1); D-11 and D-28 fix the HTTP stack and the bridge's server.
`jsonschema`, which D-12 added for the client's validation, stays out of the extra: derived from
D-105, under which the client validates nothing against remote schemas, and at e006f4a no module of
`src/draive/` imports `jsonschema`, which only tests import (`tests/test_mcp_server_schema.py:4`).
The versions are those of the existing `starlette` extra and the uvicorn already locked; uvicorn is
limited to patch releases because the bridge drives its internals (D-80, A-7). The bridge imports
`h11` directly (`src/draive/claude/_bridge.py:9` at e006f4a), which the extra does not list: it
comes with uvicorn, whose 0.56.0 requires `h11>=0.8` (`uvicorn-0.56.0.dist-info/METADATA:28`), and
D-119 keeps the extra as it is.

**Acceptance:**

1. `rg -n '"mcp~|mcp-types' pyproject.toml uv.lock` finds nothing.
1. The `mcp` extra lists `starlette~=1.10` and `uvicorn~=0.56.0` and does not list `jsonschema`.

**Source:** D-1; D-11; D-28; D-80; D-105; `pyproject.toml:46`, `55`, `69`; `uv.lock:2561-2570`.
D-119.

### FR-81 — Import guard

**Statement:** `draive.mcp` MUST import without the `mcp` package, raising `ImportError` naming
`draive[mcp]` exactly when a dependency of the `mcp` extra is missing.

**Rationale:** The guard checks the SDK today.

**Acceptance:**

1. In an environment without `mcp` but with the extra's dependencies, `import draive.mcp` succeeds.
1. In an environment without `starlette`, `import draive.mcp` raises `ImportError` whose message
    contains `draive[mcp]`.

**Source:** `src/draive/mcp/__init__.py:1-6`; D-11; D-105 (no `jsonschema` in the extra, FR-80).

### FR-82 — Tools bridge serving

**Statement:** For each run with draive tools or skills, the tools bridge MUST serve the endpoint of
`MCPServer(name="draive", tools=toolbox, skills=config.skills, authorization=MCPServerAuthorization(authorizing=<the function of FR-115>, principal=_ClaudeCodeBridgePrincipal), tasks=MCPServerTasks(key=secrets.token_bytes(32)))`,
with `tasks=` passed only once the live check of TDS-003 FR-61 has passed and `None` until then, at
path `/mcp` (FR-135) of a uvicorn listener on a socket it binds itself to `127.0.0.1` on a port the
operating system assigns, its own modules importing none of `mcp`, `mcp_types` or `anyio` directly.

**Rationale:** D-20 leaves HTTP as the only transport and D-28 chose uvicorn; servers running
locally SHOULD bind only to localhost; an assigned port cannot collide with another run. The host
context of its requests is FR-161 and FR-136; the grace of its teardown goes to uvicorn (FR-117,
D-77). Starlette itself imports `anyio`, so only direct imports are excluded. Runs with skills and
no tools get the bridge too, and `ClaudeCodeToolsBridge.serve` takes the skills next to the toolbox
(D-64; TDS-002 FR-58, TDS-002 FR-59). The full call is D-85's; the task configuration is FR-160's.

**Acceptance:**

1. Given an agent with tools, when a run starts, then the `draive` entry's URL is
    `http://127.0.0.1:<port>/mcp` with a port above 0, and a connection to that port on another
    local address is refused.
1. `rg -n "import (mcp|anyio)|mcp_types" src/draive/claude` finds nothing.
1. Given skills and no tools, when a run starts, then the run's server entries hold the `draive`
    entry and its `server/discover` declares `io.modelcontextprotocol/skills`.

**Source:** D-20; D-28; D-85; [R-5](#references), Security & Endpoint 2;
`src/draive/claude/tools.py:136`, `214-232`. D-64; TDS-002 FR-59. D-65; FR-160.

**Depends on:** FR-115, FR-135, FR-160, FR-161

### FR-83 — Tests

**Statement:** The tests listed in [Compatibility and migration](#compatibility-and-migration) MUST
be rewritten against the new public API, connecting over HTTP to an `MCPServer` application served
in-process or, for clients that are only constructed, built with `MCPClient.streamable_http`,
referencing none of `mcp`, `mcp_types`, `MCPClient.stdio`, `server._server` or `client._session`.

**Rationale:** The SDK types, the stdio client and the internals they use disappear (D-1, D-20).

**Acceptance:**

1. `rg -n "from mcp|import mcp|MCPClient.stdio|_request_handlers|_session =" tests` finds nothing.
1. `tests/test_claude_tools.py` connects `MCPClient.streamable_http` with the bridge token to the
    bridge URL, and asserts that entering a client without the token raises `MCPHTTPError` with
    status 401 (FR-115, FR-123).

**Source:** inventory in [Compatibility and migration](#compatibility-and-migration); D-20.

**Depends on:** FR-115, FR-123

### FR-84 — Documentation

**Statement:** `docs/cookbooks/BasicMCP.md`, `docs/guides/ClaudeCode.md`,
`docs/guides/BasicToolsUse.md`, `docs/guides/Codex.md`, `docs/getting-started/installation.md`,
`README.md`, `skills/draive/references/providers-and-data.md` and `AGENTS.md` MUST describe the new
API, the supported version, HTTP as the only transport of `draive.mcp` with stdio servers
unsupported, the client authentication hook, the server authorization hook, mounting
`MCPServer.endpoint` with an exact Starlette `Route` in a haiway application whose `ServerContext`
lists the server among its disposables (a `Mount` answers `POST <path>` with a 307 the client does
not follow, FR-140), the server's `observability` recording the requests of a mounted endpoint in a
scope nested in the host's request scope, so that a request records to two places when it differs
from the host's and the caller's remote trace is not continued there, while it is under `asgi()` run
by an ASGI server outside any haiway scope (D-92, D-95, FR-174), the scope names
`draive.mcp.endpoint` and `draive.mcp.request` with a host preset of either name applying to that
scope (D-95, FR-137, FR-174), `asgi(disposables=..., jobs_store=...)` (D-93), one MCP server per
haiway application and one jobs store per MCP server with tasks (D-70, D-76, FR-114), a client
entered once and extensions passed as wrapper classes (FR-172, FR-173), the HTTP tools bridge, the
Claude Code prerequisites of FR-90 and FR-91, that the settings files Claude Code loads through
`setting_sources` can undo the pins of FR-90 and the proxy bypass of FR-128 and draive does not
control them (D-117), and that codex-cli 0.177.0 cannot connect to a draive `MCPServer` unless its
under-development feature `features.mcp_2026_07_28` is enabled, which draive does not enable, with
the removal of `MCPClient.stdio`, `MCPClient.sse`, `MCPServer.run_stdio`, `MCPServer.prepare_asgi`,
`MCPServer.prepare_streamable_http_asgi`, `MCPServer.run` and the `_mcp_relay` described only in the
section `## Migrating from the SDK-based API` of `docs/cookbooks/BasicMCP.md`.

**Rationale:** Behavior and API changes are documented. The removed names appear in one named
migration section only, so the check below can tell a migration note from a stale example (D-42).
D-69, D-70, D-73, D-76, D-78, D-92, D-93 and D-95 change what a deployer and a client author do. The
Codex sentence follows the probe of 0.177.0 ([R-43](#references), D-99). D-117 adjusts only the
settings draive generates, so the limit of the settings Claude Code loads itself is documented.

**Acceptance:**

1. `rg -n "MCPClient.stdio|MCPClient.sse|run_stdio|prepare_asgi|prepare_streamable_http_asgi|_mcp_relay" docs README.md skills AGENTS.md --glob '!docs/cookbooks/BasicMCP.md'`
    finds nothing.
1. In `docs/cookbooks/BasicMCP.md`, every line the same search finds lies between the heading
    `## Migrating from the SDK-based API` and the next `## ` heading, and that section names each
    of `MCPClient.stdio`, `MCPClient.sse`, `MCPServer.run_stdio` and `MCPServer.prepare_asgi`.
1. `make docs-lint` passes.
1. `docs/guides/ClaudeCode.md` has a paragraph naming `setting_sources`, `MCP_PROTOCOL_NEGOTIATION`
    and `NO_PROXY` that says settings loaded from those sources can override the values draive sets
    for a run with draive tools or skills.

**Source:** `AGENTS.md` Documentation; `docs/cookbooks/BasicMCP.md:23-24`, `87-96`;
`docs/guides/ClaudeCode.md:731-762`; `skills/draive/references/providers-and-data.md:131-135`,
`166-180` (per CodeExplorer report). D-39; D-42; D-69; D-70; D-73; D-76; D-78; D-92; D-93; D-95.
D-99; [R-43](#references). D-117.

**Depends on:** FR-90, FR-91, FR-114, FR-128, FR-140, FR-172, FR-173

### FR-85 — Removed constructors

**Statement:** `MCPClient.sse`, `MCPClient.stdio`, `MCPServer.prepare_asgi`,
`MCPServer.prepare_streamable_http_asgi`, `MCPServer.run` and `MCPServer.run_stdio` MUST NOT exist,
nor any stdio or stream transport in `draive.mcp`; the HTTP replacements are
`MCPClient.streamable_http`, `MCPServer.endpoint` and `MCPServer.asgi`.

**Rationale:** HTTP+SSE is out (D-6), stdio is out (D-20); no compatibility aliases (D-4).

**Acceptance:**

1. `hasattr(MCPClient, "sse")`, `hasattr(MCPClient, "stdio")`, `hasattr(MCPServer, "run_stdio")` and
    `hasattr(MCPServer, "prepare_asgi")` are false.

**Source:** D-4; D-6; D-20; [R-1](#references), Deprecated 2.

### FR-86 — Client result completion

**Statement:** When a result's `resultType` is registered by a declared client extension, the client
MUST call that extension's completion with the session, the sent request and the result, and process
the completion's return value as the request's result per FR-11.

**Rationale:** Internal contract (D-72). A `"task"` result reaches the final result only by polling.

**Acceptance:**

1. Given an extension registering `"task"` whose completion returns
    `{"resultType": "complete", "content": [], "isError": false}`, when a tool call returns
    `resultType` `"task"`, then the call returns empty content.

**Source:** [R-13](#references) (`tasks/get` polling after `resultType: "task"`).

**Depends on:** FR-11

### FR-87 — Extension fallback

**Statement:** When a request's `clientCapabilities.extensions` does not declare a server extension,
a server MUST run a core method that extension wraps without the wrapper, as FR-70 says, whatever
its `unsupported` value, and answer a method the extension registers with `-32601` (FR-5) when it
has `unsupported="core"` and with `-32021` (FR-14) when it has `unsupported="reject"`.

**Rationale:** The supporting party either reverts to core behavior or rejects; the client side is
FR-150. D-65 (TDS-003 RQ-1) states that `unsupported="reject"` rejects only the extension's own
methods: the derived tasks extension uses it and runs task tools synchronously for a client not
declaring it (TDS-003 FR-4, D-18, D-35). `-32601` for the methods of an inactive extension is the
routing of FR-138 step 11, as FR-153 states for skills. Internal contract (D-72).

**Acceptance:**

1. Given a server extension wrapping `tools/call` with `unsupported="core"`, when a client not
    declaring it calls a tool, then the tool runs without the wrapper.
1. Given a server extension `x.example/e` with `unsupported="reject"` registering `e/run`, when a
    client not declaring it sends `e/run`, then the error has code `-32021`.
1. Given an extension with `unsupported="reject"` wrapping `tools/call` and registering `e/run`,
    when a client not declaring it calls a tool, then the tool runs and the result is the core
    handler's, and its `e/run` gets `-32021`.
1. Given a server extension with `unsupported="core"` registering `e/run`, when a client not
    declaring it sends `e/run`, then the error has code `-32601`.

**Source:** [R-3](#references), Extension Negotiation. D-65; TDS-003 FR-4; FR-153.

**Depends on:** FR-14, FR-70

### FR-88 — `initialize` from legacy clients

**Statement:** A server MUST answer a request with method `initialize` that passes steps 1 to 6 of
FR-138, whatever its `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` headers, with status 400
and error `-32022` whose `data` is
`{"supported": ["2026-07-28"], "requested": <params.protocolVersion, or null when absent>}`.

**Rationale:** The protocol asks a modern-only server to name its supported versions in its answer
to `initialize`, the only diagnostic a legacy client can show. The check comes before the header
checks (FR-138), since a legacy client sends neither `Mcp-Method` nor the `2026-07-28`
`MCP-Protocol-Version` (D-41). It comes after authorization (D-114): a server with `authorization`
answers an `initialize` without an accepted token with 401 (FR-111), as any other request.

**Acceptance:**

1. Given the ASGI endpoint, when a POST carries `initialize` with protocol version `2025-11-25`,
    then the response is 400 with that error and no handler runs.
1. Given the same POST without `Mcp-Method` and with `MCP-Protocol-Version: 2025-11-25`, then the
    response is the same and not `-32020`.

**Source:** [R-3](#references), Backward Compatibility ("SHOULD name the protocol versions it
supports in any error it returns to an `initialize` request"); D-6. D-41. D-114.

**Depends on:** FR-138

### FR-89 — Legacy servers

**Statement:** Entering a client MUST raise `MCPIncompatiblePeer` with empty `supported` when the
`server/discover` probe gets a 4xx response other than 401, 403, 413 and 429 whose body is not a
JSON-RPC error with code `-32022`, `-32020`, `-32021` or `-32602`.

**Rationale:** These outcomes identify a legacy server and the client does not fall back (D-6). 401
and 403 belong to FR-123, and 413 and 429 say nothing about the protocol era (D-40); they always
raise `MCPHTTPError` with their status, whatever their body (D-57, [Exceptions](#exceptions)).

**Acceptance:**

1. Given an HTTP server answering 405 with an empty body, then entering raises
    `MCPIncompatiblePeer`.
1. Given an HTTP server answering 400 with error `-32601`, then entering raises
    `MCPIncompatiblePeer`.
1. Given an HTTP server answering 429 with a JSON-RPC error body, then entering raises
    `MCPHTTPError` with status 429.
1. Given an HTTP server answering 401 and a client without `authentication`, then entering raises
    `MCPHTTPError` with status 401.

**Source:** [R-5](#references), Backward Compatibility; D-6. D-40. D-57.

**Depends on:** FR-123

### FR-90 — Claude Code negotiation pins

**Statement:** When the agent serves draive tools or skills, the Claude Code launch MUST set
`MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` in the process environment after
`inherit_env` and `config.env` are applied, overriding any value they give, and set the same two
values in the `env` of the settings it generates whenever that `env` defines any of
`MCP_SDK_GENERATION`, `MCP_PROTOCOL_NEGOTIATION`, `NO_PROXY` and `no_proxy`.

**Rationale:** On the v2 runtime Claude Code asks HTTP servers whether they speak 2026-07-28;
without the pins it can connect the bridge with the earlier handshake, which the modern-only server
rejects (D-6); D-23 chose overriding. The other launch settings of a run with skills,
`CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1` kept and `--disable-slash-commands` omitted when the live
check of TDS-002 FR-61 shows that the flag hides skills the bridge serves, and otherwise passed as
for every run, exactly when no plugin directory is configured, are TDS-002 FR-60 and TDS-002 FR-61
(D-64; TDS-002 D-53). Claude Code 2.1.346 sends `server/discover` first with and without the pins in
10 of 10 runs ([R-42](#references)): on that version the pins are a guard against another default or
a feature flag (A-2), not a requirement for connecting. Claude Code applies the `env` of its
settings over its process environment (`src/draive/claude/launch.py:923-925` at e006f4a; not probed,
see [Unverified](#unverified)), where a configured value would undo the pins, so D-117 writes them
there too, together with the proxy variables of FR-128, whenever that `env` names any of the four;
an `env` naming none of them is left as configured. The settings files Claude Code loads itself
through `setting_sources` (`--setting-sources`, `src/draive/claude/launch.py:564-565` at e006f4a)
can still undo the pins: draive does not control them, and the guide says so (FR-84, D-117).

**Acceptance:**

1. Given an agent with tools, when it launches, then the environment passed to Claude Code holds
    both values.
1. Given an agent with tools and `config.env={"MCP_PROTOCOL_NEGOTIATION": "legacy"}`, then the
    environment passed to Claude Code holds `auto`.
1. Given an agent with neither tools nor skills, then neither variable is set by draive.
1. Given an agent with tools, no inherited `NO_PROXY` or `no_proxy`, and the configured settings
    `{"env": {"MY_SETTING": "value", "MCP_PROTOCOL_NEGOTIATION": "legacy"}}`, then the `env` of the
    generated settings is
    `{"MY_SETTING": "value", "MCP_SDK_GENERATION": "v2",  "MCP_PROTOCOL_NEGOTIATION": "auto", "NO_PROXY": "127.0.0.1,localhost",  "no_proxy": "127.0.0.1,localhost"}`.
1. Given an agent with tools and the configured settings `{"env": {"MY_SETTING": "value"}}`, then
    the `env` of the generated settings is `{"MY_SETTING": "value"}`.
1. Given an agent with neither tools nor skills and the configured settings
    `{"env": {"NO_PROXY": "corp.example", "MCP_PROTOCOL_NEGOTIATION": "legacy"}}`, then the `env`
    of the generated settings is that mapping unchanged.

**Source:** D-6; D-23; [R-23](#references), MCP client runtimes; [R-27](#references);
`src/draive/claude/launch.py:601-687` at 6d88d83. D-64; TDS-002 FR-60. D-99; [R-42](#references).
D-117; `src/draive/claude/launch.py:349-356`, `895-941` and `tests/test_claude_launch.py:1646-1723`
at e006f4a.

### FR-91 — Claude Code version floor

**Statement:** `docs/guides/ClaudeCode.md` MUST state Claude Code 2.1.292 as the minimum version for
draive tools.

**Rationale:** Claude Code's v2 runtime asks HTTP servers whether they support revision 2026-07-28
([R-23](#references), MCP client runtimes), and 2.1.274 made the v2 runtime with 2026-07-28
negotiation with direct HTTP servers the default on the installs that fetch no feature flags, "as
other installs already do" ([R-40](#references), per WebExplorer); 2.1.292, which also negotiates it
with stdio servers on every install ([R-26](#references)), is later, so it meets the prerequisites
of FR-90. It is not shown to be the lowest version (see [Unverified](#unverified)). The installed
version is not checked (FR-149).

**Acceptance:**

1. `docs/guides/ClaudeCode.md` names 2.1.292 as the minimum for tools.

**Source:** [R-40](#references); [R-23](#references), MCP client runtimes; [R-26](#references),
2.1.292; D-6; D-23.

**Depends on:** FR-90

### FR-92 — Legacy Claude Code failure

**Statement:** When Claude Code reports the `draive` server of a run as failed, the agent MUST fail
the run with the existing `ClaudeCodeUnavailable` for an unconnected tools server, its message also
naming the minimum version and the two variables of FR-90.

**Rationale:** A Claude Code that connects with `initialize` gets the answer of FR-88 and reports
the server failed; the failure is visible and actionable, and reuses the existing check.

**Acceptance:**

1. Given a fake Claude Code that POSTs `initialize` to the bridge and reports the `draive` server as
    failed, then the agent raises `ClaudeCodeUnavailable` whose message contains `2.1.292`.

**Source:** `src/draive/claude/agent.py:984-991`; D-6.

**Depends on:** FR-88, FR-90

### FR-93 — Authorization configuration (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-94 — Unauthorized responses (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-95 — Protected resource metadata (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-96 — Canonical server URI (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-97 — Authorization server selection (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-98 — Authorization server metadata (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-99 — PKCE (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-100 — Registration selection (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-101 — Authorization request (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-102 — Authorization response (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-103 — Token request (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-104 — Token storage (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-105 — Token use (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-106 — Refresh (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-107 — Step-up (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-108 — One flow at a time (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-109 — HTTPS endpoints (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-110 — OAuth secrets (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-111 — Server authorization

**Statement:** The endpoint MUST decide authorization from the request headers alone, at step 3 of
FR-138 and before it reads the body, as follows: without `authorization`, ignore it; with
`authorization`, call its `authorizing` with the bearer token of each POST, answer a POST without an
`Authorization: Bearer` header, or whose token `authorizing` rejects by returning `None`, with 401
and `WWW-Authenticate: Bearer` followed by the `challenge` parameters (none by default), bind the
returned principal `State` in the request scope of FR-137, and, when `authorizing` raises, record
the exception type at error level in the context steps 1 to 10 of FR-138 run in and answer with 500
and no body.

**Rationale:** D-24 chose a validation hook binding a principal; D-34 postpones protected resource
metadata and keeps a bare challenge, with `challenge` as the point where a later OAuth layer
announces `resource_metadata`; an exception says nothing about the token, so it is a server failure.
D-74 moves the hook to the constructor together with its principal class
([`MCPServerAuthorization`](#mcpserver)), so `authorizing` without `principal` cannot be built. Its
place before the body is read is D-114's, which moved it from after the body and header checks
(D-41): a client without an accepted token makes the endpoint read and parse nothing (C-5 moot); the
endpoint does this at `src/draive/mcp/http.py:315-321`, before `_body` at `323-331`, at e006f4a. It
runs inside the host context (D-69), so a failure is recorded through the host's observability, or
through the server's `observability` when it has one (D-92, FR-174). A constructor given a
`challenge` whose name is not an HTTP token or whose value cannot be a quoted string raises
`ValueError`.

**Acceptance:**

1. Given `authorizing` accepting only `"t1"`, when a POST carries `Authorization: Bearer t2`, then
    the response is 401 with `WWW-Authenticate: Bearer` and no handler runs.
1. Given `challenge={"resource_metadata": "https://s.example/prm"}`, then the 401 carries
    `WWW-Authenticate: Bearer resource_metadata="https://s.example/prm"`.
1. Given the same, when a POST carries `Bearer t1` and calls a tool reading `ctx.state(Principal)`,
    then the tool reads the returned principal.
1. Given `authorizing` raising `RuntimeError("x")`, then the response is 500 with no body and no log
    record contains `x`.
1. Given `challenge={"a b": "x"}` or `challenge={"realm": "x\"y"}`, then constructing the
    `MCPServer` raises `ValueError`.
1. Given a server without `authorization`, when a POST carries `Authorization: Bearer x`, then it is
    processed as without the header.

**Source:** D-24; D-34; D-74; [R-5](#references), Security & Endpoint 3; derived for the `challenge`
format: auth parameters are tokens with quoted-string values in a `WWW-Authenticate` header, and for
500 on exceptions: an exception is no verdict on the token. D-41; D-69; D-92. D-114;
`src/draive/mcp/http.py:308-331`, `372-421` at e006f4a.

**Depends on:** FR-138, FR-174

### FR-112 — Metadata fetch limits (withdrawn)

Withdrawn by D-34: OAuth is postponed; the client authentication hook (FR-122 to FR-124) replaces
it.

### FR-113 — Codex live fixture

**Statement:** `tests/_codex_mcp_server.py` and the two live tests that start it
(`tests/test_codex_live.py:579-640`, the start failure and the environment of a stdio server) MUST
be deleted.

**Rationale:** D-27 removes native stdio servers from the Codex integration; both tests exercise
only stdio servers and are the fixture's only users; the HTTP live test of the integration
(`tests/test_codex_live.py:670`) stays. D-26's choice to keep the fixture rested on its stdio
protocol, which D-27 removes with the transport.

**Acceptance:**

1. `test -e tests/_codex_mcp_server.py` fails and `rg -n "_codex_mcp_server" tests` finds nothing.

**Source:** D-26; D-27; `tests/test_codex_live.py:579-640`, `670` (per CodeExplorer report).

### FR-114 — Endpoint without its serving state

**Statement:** The endpoint MUST answer a request that reaches the serving check of FR-138 with 503
and no body, and record an error-level log naming the server, when its host context holds no serving
state or holds the serving state of another `MCPServer`.

**Rationale:** Handlers need the skill entries of the serving state, which exists only while the
server is entered by its host (FR-131); 503 tells the client the endpoint cannot serve now (D-39). A
host context holds one serving state per type, the later disposable's (`context.py:194-213`,
`haiway/context/state.py:80-92`; [R-41](#references)), so a second `MCPServer` in one
`ServerContext` is shadowed; its endpoint refuses every request with this fixed answer and the log
tells the deployer (D-76, derived: the shadowed server is not serving in that context, the case D-39
answers with 503). A request that arrives before the host's lifespan has started never reaches the
endpoint: haiway's `ContextMiddleware` fails it with 500 (`middleware.py:184-193`,
`context.py:233-266`).

**Acceptance:**

1. Given an application
    `application(ServerContext(), routes=[Route("/mcp", endpoint=server.endpoint)])` run with its
    lifespan, when a valid `server/discover` POST arrives, then the response is 503 and an error
    log record names the server.
1. Given `ServerContext(disposables=(a, b))` with two `MCPServer`s `a` and `b` and a route to each
    endpoint, run with its lifespan, when each endpoint receives a valid `server/discover`, then
    `a` answers 503 with an error log record naming `a`, and `b` answers 200.
1. Given an application whose context lists the server, run with its lifespan, when a valid
    `server/discover` arrives, then the response is 200.

**Source:** D-39; D-69; D-76;
`.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-213`, `233-266`;
`haiway/starlette/middleware.py:184-193`; [R-41](#references).

**Depends on:** FR-131, FR-138

### FR-115 — Bridge token

**Statement:** For each run, the tools bridge MUST authenticate requests with a bearer token made of
32 octets from `secrets.token_bytes`, Base64url-encoded without padding, through an `authorizing`
function (FR-111) that compares the token in constant time with `hmac.compare_digest` and returns
`_ClaudeCodeBridgePrincipal()`, a private serializable `State` with no fields, for the run's token
and `None` otherwise, with no `challenge`, keeping the token out of logs, exception messages and the
command line.

**Rationale:** A loopback port, unlike the 0700 socket directory of today, is reachable by every
local process; D-29 chose a static bearer header; a bare challenge suits a token no authorization
server issues (D-34). The principal class is D-82's: the token admits one client, the run's Claude
Code, so the principal carries nothing beyond its presence; with no fields it serializes as `{}`
into a task's job argument and decodes back (TDS-003 FR-8, FR-11; derived: no consumer of further
fields exists).

**Acceptance:**

1. Given a running bridge, when a POST carries no `Authorization` or a wrong token, then the
    response is 401 with `WWW-Authenticate: Bearer` and no tool runs.
1. Given two runs, then their tokens differ.
1. Given a run, then neither the Claude Code arguments nor any log record contains the token.
1. Given a tool reading `ctx.state(_ClaudeCodeBridgePrincipal)` called with the run's token, then it
    reads the principal, and `_ClaudeCodeBridgePrincipal.from_json(principal.to_json())` equals it.

**Source:** D-24; D-29; D-34; D-82; `src/draive/claude/_storage.py:194-210` (0700 directory today);
[R-5](#references), Security & Endpoint 3; derived for 32 octets: 256 bits, beyond guessing.

**Depends on:** FR-111

### FR-116 — Claude Code server entry

**Statement:** The MCP server entries draive hands to Claude Code for a run (the `mcpServers` of the
`initialize` control request) MUST hold, exactly for a run with draive tools or skills, the `draive`
entry `{"type": "http", "url": <the bridge URL>, "headers": {"Authorization": "Bearer <token>"}}`.

**Rationale:** Claude Code reads an entry without `type` as stdio; D-29 chose the static header; a
configured `Authorization` header makes a 401 a failed connection instead of an OAuth attempt. At
4fa0d24 draive passes the entries in the `initialize` control request it writes to Claude Code
(`src/draive/claude/launch.py:224-225`, `342-343`, `869-881`) and writes no `mcp.json`
(`rg -n "mcp\.json" src tests docs` finds nothing), so the header is held by no file (C-14).

**Acceptance:**

1. Given an agent with tools, when the run's `initialize` control request is read, then its `draive`
    entry in `mcpServers` has exactly the keys `type`, `url` and `headers`, and `type` is `"http"`.
1. Given an agent with neither tools nor skills, then no bridge starts and the `mcpServers` of the
    run's `initialize` control request have no `draive` entry.

**Source:** D-29; [R-23](#references), HTTP servers and authentication (per WebExplorer);
`src/draive/claude/launch.py:224-225`, `342-343`, `869-881`. D-64; TDS-002 FR-59.

**Depends on:** FR-115

### FR-117 — Bridge lifecycle

**Statement:** The tools bridge of a run with draive tools or skills MUST, after entering its host
context (FR-161) and before Claude Code is launched, bind its socket, build its uvicorn `Config`
subclass whose `configure_logging` does nothing (FR-120) as
`(app, http=<its H11Protocol subclass>, ws="none", log_config=None, access_log=False, lifespan="off", timeout_graceful_shutdown=grace)`
with the application of FR-135 and no `log_level`, and run `serve(sockets=[socket])` of a uvicorn
`Server` subclass whose `capture_signals` does nothing in a task until the server's `started` is
true; and on the run's exit set `should_exit`, await that task, whose shutdown closes the listener
and the socket, waits for the requests in flight at most `grace` seconds and cancels those still
running, and then exit its host context.

**Rationale:** D-80 replaces the manual startup, main loop and shutdown sequence of D-28: `serve`
loads the configuration, starts, loops until `should_exit` and shuts down
(`.venv/lib/python3.15/site-packages/uvicorn/server.py:88-113`), and the no-op `capture_signals`
keeps the process' signal handlers (`server.py:328-346`, FR-120). `lifespan="off"` because the
bridge enters its server itself (FR-161), and `started` is set at the end of `startup`
(`server.py:115-205`). D-77 passes the bridge `grace` to uvicorn's `timeout_graceful_shutdown`: its
shutdown closes the listeners and the given sockets, pauses 0.1 s, waits for the requests at most
that long and then cancels them (`server.py:281-308`), keeping the socket bridge's semantics
(`grace`, cleanup of cancelled calls left running, failures logged by type, FR-72). Any local
process can reach the loopback port (A-6), so D-114 bounds what one without the token can hold: it
holds a connection only until the deadlines of FR-190 and FR-191 or the `Connection: close` of
FR-192 end it. D-120 removes the connection cap of D-118: uvicorn's `limit_concurrency` answers 503
to a request whose headers arrive while that many connections are open, those that sent nothing
included (`uvicorn/protocols/http/h11_impl.py:233-239`,
`uvicorn/protocols/http/flow_control.py:42-54`), so idle connections without the token, renewed at
each header deadline, refused every authorized call. Without it (`uvicorn/config.py:229`, default
`None`) uvicorn refuses no request for the number of open connections (FR-193), and the exposure
that remains is accepted in [Failure modes](#failure-modes) (`src/draive/claude/_bridge.py:24-35`,
`136-152` at e006f4a). `ws="none"` keeps every connection under the deadlines, since an upgraded
connection would leave them (`_bridge.py:141-142` at e006f4a, whose comment still names the removed
cap): with no WebSocket protocol uvicorn handles an upgrade request as the plain request it is and
logs `Unsupported upgrade request.` (`h11_impl.py:158-174`, `229-231`). The `http=` protocol is the
subclass of D-119 (FR-120, FR-190), which pins uvicorn's h11 implementation. Without `log_level`,
and with `configure_logging` doing nothing, `Config` leaves the `uvicorn.*` loggers alone (FR-120);
`access_log=False` is passed as before (D-52) and the protocol subclass turns the access records off
(D-119). Failures at startup are FR-129.

**Acceptance:**

1. Given a tool call in flight, when the run exits with `grace=0.1`, then the listener is closed
    within 0.5 s and connecting to its port is refused.
1. Given a socket that fails to bind, then the run fails with `ClaudeCodeUnavailable` before Claude
    Code is launched.
1. Given a bridge started as stated, then a POST of `server/discover` to `/mcp` with the token is
    answered with status 200.
1. Given a tool call that returns after 0.2 s and `grace=1`, when the run exits during the call,
    then the call completes and its response is sent before the listener's task ends.
1. Given a running bridge, when 40 connections one after another each send the headers of
    `POST /mcp` with `Content-Length: 8388608` and 65,536 bytes of its body, alternately without
    `Authorization` and with `Authorization: Bearer wrong`, and keep their end open, then each is
    answered 401 with `WWW-Authenticate: Bearer` and `Connection: close`, the bridge closes each
    connection, the endpoint reads no body, and a following POST of `server/discover` with the
    token, while those 40 connections are still open on the client's side, is answered 200.
1. Given a running bridge, when `GET /mcp` arrives with `Upgrade: websocket`, `Connection: Upgrade`,
    `Sec-WebSocket-Key` and `Sec-WebSocket-Version: 13`, then the response status line is
    `HTTP/1.1 405`, not `101`.

**Source:** D-28; D-52; D-77; D-80; `.venv/lib/python3.15/site-packages/uvicorn/server.py:88-113`,
`115-205`, `281-308`, `328-346`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:214`,
`420-426`; `src/draive/claude/tools.py:101-165`, `175-232`; `src/draive/claude/agent.py:551-562`.
D-64. D-114; D-118; D-119; D-120; `src/draive/claude/_bridge.py:24-35`, `123-157` and
`tests/test_claude_tools.py:408-477` at e006f4a;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:158-174`, `229-239`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/flow_control.py:42-54`;
`.venv/lib/python3.15/site-packages/uvicorn/config.py:229`.

**Depends on:** FR-82, FR-135, FR-161, FR-190, FR-192

### FR-118 — No sandbox allowance for the bridge

**Statement:** Serving draive tools or skills MUST NOT add any network, local binding or Unix socket
entry to the generated sandbox settings.

**Rationale:** Claude Code's MCP connections run outside the sandbox, which covers shell commands
only; an allowance would let sandboxed commands reach the bridge.

**Acceptance:**

1. Given the same configuration with tools, with only skills and with neither, then the generated
    `settings.sandbox` is equal in all three.

**Source:** [R-35](#references) (per WebExplorer); `src/draive/claude/config.py:758-766` at 6d88d83;
`src/draive/claude/_settings.py:829-834`.

### FR-119 — Relay removal

**Statement:** The change MUST delete `src/draive/claude/_mcp_relay.py`, the bridge socket and its
`mcp-*` directory, leaving a tools bridge that starts no process.

**Rationale:** The relay carried stdio to the socket; Claude Code reaches the HTTP bridge itself.

**Acceptance:**

1. `test -e src/draive/claude/_mcp_relay.py` fails, and
    `rg -n "start_unix_server|_RELAY" src/draive/claude` finds nothing.

**Source:** D-20; `src/draive/claude/tools.py:35`, `157`, `172`;
`src/draive/claude/_mcp_relay.py:25-55`.

### FR-120 — Process-wide state of the bridge

**Statement:** Serving the tools bridge MUST leave the process' signal handlers and `logging`
configuration as they were, with no exception (the level names, and the level, handlers and
propagation of every logger, `uvicorn.access` included), and write no record to the `uvicorn.access`
logger.

**Rationale:** The agent runs inside the application's process, which owns its signals and logging;
uvicorn's `capture_signals` replaces the `SIGINT` and `SIGTERM` handlers on the main thread
(`uvicorn/server.py:328-346`), which the subclass of FR-117 overrides. `Config.__init__` calls
`configure_logging` (`uvicorn/config.py:304`), which registers the `TRACE` level name and, for
`access_log=False`, clears the handlers of `uvicorn.access` and turns off its propagation
(`config.py:388-430`); D-116 leaves all of that untouched, so the bridge's `Config` subclass
overrides `configure_logging` with one that does nothing (D-119). uvicorn's HTTP protocol then
decides access logging from `logging.getLogger("uvicorn.access").hasHandlers()`
(`uvicorn/protocols/http/h11_impl.py:58-59`, writing at `483-491`), which a handler of the
application, or of an ancestor, makes true; the bridge's `H11Protocol` subclass sets its
`access_log` to `False` (`src/draive/claude/_bridge.py:168-185` at e006f4a). C-6 is moot. The
`uvicorn.error` records that remain are accepted (D-61), since suppressing them would change global
logging configuration, and none carries the token: `Started server process [<pid>]` and
`Finished server process [<pid>]` (`uvicorn/server.py:101-113`); `Shutting down` (`server.py:282`),
`Waiting for connections to close.` and `Waiting for background tasks to complete.`
(`server.py:310-321`), and the error record
`Cancel <n> running task(s), timeout graceful shutdown exceeded` (`server.py:298-302`), expected
when a request outlasts `grace`; warnings for malformed or unsupported requests
(`uvicorn/protocols/http/h11_impl.py:155-240`), among them `Unsupported upgrade request.` and the
note that no WebSocket library is detected for an upgrade request (`h11_impl.py:163-168`, FR-117);
and `Exception in ASGI application` with its traceback if the application raises, with the other
errors of an ASGI call (`h11_impl.py:415-437`). With `lifespan="off"` no lifespan record is written,
and with the socket given the address line is not logged (`server.py:197-203`).

**Acceptance:**

1. Given a `SIGINT` handler installed by the test, when an agent with tools runs on the main thread,
    then `signal.getsignal(SIGINT)` returns that handler during and after the run.
1. Given a `logging` configuration set by the test, then after the run every logger that existed
    before it, `uvicorn.access` included, has the level, handlers and propagation it had, and
    `logging.getLevelNamesMapping()` equals what it was before the run.
1. Given an agent with tools whose tool is called once, then no log record of the run comes from
    `uvicorn.access` and none contains the bridge token.
1. Given a `uvicorn.access` logger configured by the test with one handler, level `INFO` and
    propagation on, when an agent with tools runs and its tool is called once, then after the run
    that logger has the same handler, level and propagation, `logging.addLevelName` was not called
    during the run, and no record of the run comes from `uvicorn.access`.

**Source:** D-28; D-52; D-61; D-80; `AGENTS.md` Logging & Observability;
`.venv/lib/python3.15/site-packages/uvicorn/server.py:101-113`, `197-203`, `282-321`, `328-346`;
`.venv/lib/python3.15/site-packages/uvicorn/config.py:304`, `388-430`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:155-240`, `415-437`. D-116;
D-119; D-120; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:58-59`,
`483-490`; `src/draive/claude/_bridge.py:160-185` and `tests/test_claude_bridge_runs.py:230-283` at
e006f4a.

**Depends on:** FR-117

### FR-121 — Closing subscriptions (withdrawn)

Withdrawn by D-71: the server ends every subscription at once (FR-25), so it keeps no open stream
and has no `close_subscriptions`.

### FR-122 — Client authentication headers

**Statement:** When `MCPClient.streamable_http` is given `authentication`, the client MUST call its
`authorizing` with the endpoint URL and the request's method before every POST, resends included,
and add the returned headers to that POST, raise `ValueError` without sending when a returned header
name equals, ignoring case, a name in `headers`, `Content-Type`, `Accept`, `MCP-Protocol-Version`,
`Mcp-Method`, `Mcp-Name` or one starting with `Mcp-Param-`, and let an exception raised by
`authorizing` propagate unchanged.

**Rationale:** D-34 asks for a per-request hook that adds headers next to the static ones; one owner
per header name keeps both sources from conflicting; transport headers belong to FR-37 and FR-38.
The hook is a constructor parameter, not context state, because `MCPClients` aggregates clients of
different servers and a context-wide hook would send one server's credentials to another.

**Acceptance:**

1. Given `authorizing` returning `{"Authorization": "Bearer a"}`, when the client lists tools, then
    the `server/discover` and `tools/list` POSTs each carry that header and `authorizing` was
    called twice with methods `server/discover` and `tools/list`.
1. Given `headers={"authorization": "x"}` and `authorizing` returning `{"Authorization": "y"}`, then
    the request raises `ValueError` and nothing is sent.
1. Given `authorizing` raising `KeyError("k")`, then the request raises that `KeyError`.

**Source:** D-34; [R-5](#references), Request Metadata; derived for the collision rule (one owner
per header) and for the parameter (per-server credentials).

**Depends on:** FR-37

### FR-123 — Rejected requests

**Statement:** When a POST is answered 401 or 403, the client MUST, with `authentication`, call its
`rejected` with the endpoint URL, the method, the status and every `WWW-Authenticate` value in
order, then send the same message with the same JSON-RPC ID again as a new POST when it returns
`True` and fewer than `authentication_retry_limit` resends of that request were sent, and otherwise
raise `MCPAuthenticationError` with the status, and, without `authentication`, raise `MCPHTTPError`
with the status.

**Rationale:** D-34 lets the hook refresh credentials and the client retry a bounded number of
times; a rejected POST was not processed, so resending the same message is safe. A later OAuth layer
needs exactly the status and the challenges to discover, refresh or step up. The resend keeps the ID
because it is the same request (D-48, FR-3).

**Acceptance:**

1. Given a server answering the first `tools/list` with 401 and
    `WWW-Authenticate: Bearer resource_metadata="u"`, and `rejected` returning `True`, then
    `rejected` receives status 401 and `('Bearer resource_metadata="u"',)`, `authorizing` is called
    again, and the second POST succeeds.
1. Given `rejected` returning `False`, then `MCPAuthenticationError` with status 401 is raised and
    no second POST is sent.
1. Given a server always answering 403 and `rejected` always returning `True`, then the client sends
    1 + `authentication_retry_limit` POSTs and raises `MCPAuthenticationError` with status 403.

**Source:** D-34; D-35 (default limit 1); [R-15](#references) (401 and 403 carry the challenges an
OAuth client acts on). D-48.

**Depends on:** FR-3, FR-122

### FR-124 — Authentication secrets

**Statement:** The client MUST NOT log, put into exception messages, metrics or `repr`, or serialize
with `to_json` or `to_mapping`, any value of `headers` or of the headers `authorizing` returns.

**Rationale:** Header values carry credentials; haiway 0.73.1's `Sensitive` redacts `str` and
`repr`, while `to_json`, `to_mapping` and attribute access return the raw value (D-81), so the
client keeps the values out of every other output itself.

**Acceptance:**

1. Given `headers={"X-Key": "s1"}` and `authorizing` returning `{"Authorization": "Bearer s2"}`,
    when a request fails with `MCPHTTPError`, then neither the exception's text, `repr(client)` nor
    any log or metric record contains `s1` or `s2`.

**Source:** D-34; D-81; `AGENTS.md` Security & Secrets;
`.venv/lib/python3.15/site-packages/haiway/types/sensitive.py:13-22`, `53-56`.

**Depends on:** FR-122

### FR-125 — Codex MCP servers over HTTP only

**Statement:** The Codex integration MUST offer MCP servers over HTTP only, with
`CodexStdioMCPServer`, the `CodexMCPServer` alias, the stdio branch of `_mcp_servers_table` and
`_secret_names` removed, `CodexConfig.mcp_servers` typed `Mapping[str, CodexHTTPMCPServer]`, and
`MCP_TOKEN_PREFIX`, `_secret_variable`, the reserved `DRAIVE_MCP_*` names, `_without_secrets` and
the redaction of `prepared.secrets` kept for the bearer tokens of `CodexHTTPMCPServer`.

**Rationale:** D-27 removes native stdio entries and keeps `DRAIVE_MCP_*` for HTTP bearer tokens; a
union with one member left is a second name for one type.

**Acceptance:**

1. `rg -n "CodexStdioMCPServer|CodexMCPServer\b|_secret_names" src/draive` finds nothing.
1. The tests of `tests/test_codex_hardening.py:33-41` and the bearer-token tests of
    `tests/test_codex_mcp_servers.py` pass unchanged.
1. Given a `CodexHTTPMCPServer` with `bearer_token`, then the app-server environment holds
    `DRAIVE_MCP_0_TOKEN` and the commands' environment policy excludes `DRAIVE_MCP_*`.

**Source:** D-27; `src/draive/codex/config.py:29`, `53-54`, `68-74`, `393-470`, `533-561`;
`src/draive/codex/runtime.py:1033`, `1068-1086` (per CodeExplorer report, `config.py` lines opened
in part). `src/draive/codex/__init__.py:8`, `15`, `73`, `92`.

### FR-126 — Codex stdio tests and docs

**Statement:** The change MUST delete the stdio-only tests of `tests/test_codex_mcp_servers.py`
(lines 22, 76, 105, 112, 197), move its tests that use a stdio server only as a vehicle (lines 132,
147, 154, 177, 231) and `tests/test_codex_sandbox_live.py:321-335` to a `CodexHTTPMCPServer`, and
reduce `docs/guides/Codex.md` to HTTP MCP servers, without the stdio sandbox note of lines 613-617.

**Rationale:** D-27 removes the tests and docs of native stdio entries; the behaviors the vehicle
tests check (names, timeouts, staged configuration, secrets in errors) remain for HTTP servers.

**Acceptance:**

1. `rg -n -i "stdio" tests/test_codex_mcp_servers.py tests/test_codex_sandbox_live.py docs/guides/Codex.md`
    finds nothing that refers to an MCP server.

**Source:** D-27; the test classification and doc lines per CodeExplorer report.

### FR-127 — Claude Code MCP servers over HTTP only

**Statement:** Constructing a `ClaudeCodeConfig` MUST raise haiway's `ValidationError` naming the
server when an entry of `mcp_servers` has a `command` key, has no `type`, or has `type` `"stdio"`;
the check applies to the user's entries only, before the tools bridge's entry is added.

**Rationale:** D-27 removes the stdio (command) entries; Claude Code reads an entry without `type`
as stdio; the bridge's own entry is HTTP after FR-116 and is not the user's. The error type follows
the other `ClaudeCodeConfig` field checks, which raise haiway's `ValidationError` from their field
verifiers, with the `ValueError` chained as its cause.

**Acceptance:**

1. `ClaudeCodeConfig(mcp_servers={"x": {"command": "npx"}})` and
    `ClaudeCodeConfig(mcp_servers={"x": {"url": "https://a.example/mcp"}})` raise `ValidationError`
    naming `x`.
1. `ClaudeCodeConfig(mcp_servers={"x": {"type": "http", "url": "https://a.example/mcp"}})` is
    accepted.
1. The Claude tests with `command` entries (`tests/test_claude_launch.py:200`, `222`, `305`, `1451`;
    `tests/test_claude_connectors.py:179`, `197`, `255`, `294`, `314`, `318`;
    `tests/test_claude_sandbox_live.py:839`) use HTTP entries.

**Source:** D-27; `src/draive/claude/config.py:682-684`, `772-774`;
`src/draive/claude/launch.py:869-881`; [R-23](#references) (entry without `type` is stdio, per
WebExplorer); test lines per CodeExplorer report.

**Depends on:** FR-116

### FR-128 — Loopback proxy bypass

**Statement:** When the agent serves draive tools or skills, the Claude Code launch MUST set each of
`NO_PROXY` and `no_proxy` to its base value followed by those of `127.0.0.1` and `localhost` it does
not already hold, as comma-separated entries compared ignoring case and surrounding spaces, or to
`127.0.0.1,localhost` when the base value is empty, where the base value is the variable's own value
after `inherit_env` and `config.env` are applied when that is set and non-empty, and the other
variable's value otherwise; and, whenever the `env` of the settings it generates defines any of
`MCP_SDK_GENERATION`, `MCP_PROTOCOL_NEGOTIATION`, `NO_PROXY` and `no_proxy`, set both variables in
that `env` by the same rule, taking the values over the process environment before the pins and this
bypass, updated with that `env`.

**Rationale:** The launch inherits `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and their lower-case
forms (`src/draive/claude/launch.py:88-95`), which could route the loopback bridge, and its bearer
token, through a proxy (D-46). Each variable keeps the entries of whoever set it, and one that is
unset or empty starts from the other (D-115), since a client reading only that one would otherwise
miss the other's entries (`src/draive/claude/launch.py:899-901` at e006f4a). Claude Code 2.1.346
sends loopback MCP requests through `HTTP_PROXY` or `HTTPS_PROXY` and fails when `NO_PROXY` does not
name `127.0.0.1`, and connects directly when it does ([R-42](#references)). The settings' `env` is
covered for the reason given in FR-90 (D-117); the settings Claude Code loads through
`setting_sources` stay outside draive's control (FR-84).

**Acceptance:**

1. Given an agent with tools and neither variable set, when it launches, then both are
    `127.0.0.1,localhost` in the environment passed to Claude Code.
1. Given an inherited `NO_PROXY=corp.example` and no `no_proxy`, then both are
    `corp.example,127.0.0.1,localhost`.
1. Given `config.env={"no_proxy": "localhost"}` and neither variable inherited, then both are
    `localhost,127.0.0.1`.
1. Given an agent with neither tools nor skills, then draive sets neither variable.
1. Given an inherited `no_proxy=corp.example` and `config.env={"no_proxy": "127.0.0.1, LOCALHOST"}`,
    then both are `127.0.0.1, LOCALHOST`.
1. Given an inherited `NO_PROXY=""` and `no_proxy=corp.example`, then both are
    `corp.example,127.0.0.1,localhost`.
1. Given an inherited `NO_PROXY=a.example` and `config.env={"no_proxy": "b.example"}`, then
    `NO_PROXY` is `a.example,127.0.0.1,localhost` and `no_proxy` is
    `b.example,127.0.0.1,localhost`.
1. Given neither variable inherited and the configured settings
    `{"env": {"NO_PROXY": "corp.example"}}`, then both variables in the `env` of the generated
    settings are `corp.example,127.0.0.1,localhost`.
1. Given an inherited `no_proxy=a.example` and the configured settings
    `{"env": {"NO_PROXY": "b.example"}}`, then in the `env` of the generated settings `NO_PROXY` is
    `b.example,127.0.0.1,localhost` and `no_proxy` is `a.example,127.0.0.1,localhost`.
1. Given an inherited `NO_PROXY=a.example` and the configured settings `{"env": {"no_proxy": ""}}`,
    then both variables in the `env` of the generated settings are `a.example,127.0.0.1,localhost`.

**Source:** D-46; `src/draive/claude/launch.py:82-99`, `607-659`. D-99; [R-42](#references). D-115;
D-117; `src/draive/claude/launch.py:349-356`, `895-941` and `tests/test_claude_launch.py:1584-1723`
at e006f4a.

**Depends on:** FR-90

### FR-129 — Bridge startup failure

**Statement:** The tools bridge MUST raise `ClaudeCodeUnavailable`, chained to the cause, having
exited what it entered and closed its socket and before Claude Code is launched, when entering its
host context (FR-161), binding the socket, or uvicorn's `serve` before `started` is true fails with
an `Exception` or a `SystemExit`, while `asyncio.CancelledError` and `KeyboardInterrupt` propagate
unchanged.

**Rationale:** Preparing the skill entries is part of entering the server (FR-131), so its failure
is a startup failure (D-64; TDS-002 FR-17); uvicorn calls `sys.exit(STARTUP_FAILURE)` on some
startup failures (`.venv/lib/python3.15/site-packages/uvicorn/server.py:115-118`, `189-192`), and a
`SystemExit` escaping into the application's process would end it (D-47); cancellation is not a
failure and keeps propagating, as structured concurrency requires (derived).

**Acceptance:**

1. Given a skill whose loader fails, then the run raises `ClaudeCodeUnavailable` chained to the
    loader's exception before Claude Code is launched, and no port stays open.
1. Given a socket that fails to bind, then the run raises `ClaudeCodeUnavailable` chained to the
    `OSError`.
1. Given a uvicorn `serve` that raises `SystemExit` before `started`, when an agent with tools runs,
    then the run raises `ClaudeCodeUnavailable`, no `SystemExit` escapes, Claude Code is not
    launched and the port is closed.

**Source:** D-47; `.venv/lib/python3.15/site-packages/uvicorn/server.py:115-118`, `189-192`;
`src/draive/claude/agent.py:551-562`. D-64; TDS-002 FR-17.

**Depends on:** FR-117, FR-161

### FR-130 — Endpoint URL validation

**Statement:** `MCPClient.streamable_http` MUST raise `ValueError` when `url` is not an absolute URL
with the scheme `http` or `https` and a non-empty host.

**Rationale:** New behavior (D-43): the current constructor passes any string on
(`src/draive/mcp/client.py:234-277`), and its only `ValueError` is the duplicate-identifier check of
`MCPClients` (`src/draive/mcp/client.py:1328`).

**Acceptance:**

1. `MCPClient.streamable_http(url="mcp.example.com/mcp")`, `url="ftp://a.example/mcp"`, `url="/mcp"`
    and `url="http:///mcp"` each raise `ValueError`.
1. `MCPClient.streamable_http(url="http://127.0.0.1:8000/mcp")` and `url="https://a.example/mcp"`
    are accepted.

**Source:** D-43; `src/draive/mcp/client.py:234-277`, `1328`.

### FR-131 — Server as a disposable

**Statement:** Entering an `MCPServer` as a haiway `Disposable` MUST prepare the skill entries per
TDS-002 FR-17 and return a new serving state holding the server and those entries, raising the
preparation's exception when it fails.

**Rationale:** D-69 makes the server a disposable of its host: the host's `ServerContext` enters it
with its other disposables, binds the returned state, and only then enters its jobs runtime in that
context, so the state is in every request scope and in the context the runtime's jobs copy
(`.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-231`; [R-41](#references)).
That is the one entry order of a host (D-86), which the tools bridge follows in its own host context
(FR-161), so the task job finds the serving state in its runtime's context (TDS-003 FR-7, FR-68).
The server keeps no state of its own: the skill entries live in the serving state and go with it on
exit (D-64; TDS-002 D-12), so entering a server again, or in two hosts, needs no guard. haiway
enters disposables concurrently (`haiway/context/disposables.py:107-171`); the server needs nothing
from the other disposables to prepare its entries.

**Acceptance:**

1. Given a server with skill `a`, when it is entered, then the returned state is a new serving state
    whose entries hold `a`, and entering it a second time returns a different serving state.
1. Given a skill whose loader fails, when the server is entered, then the entering raises the
    loader's exception.
1. Given
    `application(ServerContext(disposables=(server,)), routes=[Route("/mcp", endpoint=server.endpoint)])`
    run with its lifespan, when `POST /mcp` carries `server/discover`, then the response is 200.
1. Given a server with tasks in such an application, when a declaring client creates a task, then
    the task job reads the serving state of that server (TDS-003 FR-68).

**Source:** D-69; D-86; `.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-231`;
`haiway/context/disposables.py:107-171`; [R-41](#references). D-64; TDS-002 FR-17. TDS-003 FR-7,
FR-68.

### FR-132 — Lifespan entered once (withdrawn)

Withdrawn by D-69: the server has no lifespan; it keeps no state between enterings, and each
entering returns its own serving state (FR-131).

### FR-133 — Convenience application

**Statement:** `MCPServer.asgi(*, disposables=(), jobs_store=None)` MUST return the application
`haiway.starlette.application(ServerContext(disposables=(*disposables, server), observability=observability, jobs_store=jobs_store), routes=...)`,
built from its own `disposables` and `jobs_store` and the server's `observability`, with the
`observability` argument omitted when the setting is `None`, whose routes pass every HTTP request,
whatever its path and method, to the endpoint processing of FR-138 without the scope of FR-174, not
through `MCPServer.endpoint`.

**Rationale:** D-69 keeps `asgi()` as a convenience over haiway's application; D-74 moved its
settings to the constructor, and D-93 moves `disposables` and `jobs_store`, which only this
application reads, back to `asgi()`, so no setting can be given without effect, while
`observability`, which the mounted endpoint reads too (D-92), stays on the server. The request scope
of this application already records through the server's observability (`middleware.py:184-193`,
`context.py:283-337`), so its routes skip the scope of FR-174, which would add a second scope per
request, a new trace for a `Logger` and a second backend per request for an `ObservabilityPreparing`
(derived from D-92 and D-93). The application runs the `ServerContext` lifespan, so run on its own
by an ASGI server it enters the disposables and the server, binds their states and enters a jobs
runtime on the given store (`context.py:194-231`); `ServerContext` accepts no `None` `observability`
(`context.py:146`, and `request_observability` would fail its callable assertion on it,
`context.py:320-337`), so omitting the argument applies haiway's default, the root logger
(`context.py:39`, `146`), while `jobs_store` `None` is accepted and gives haiway's
`InMemoryJobsStore` (`context.py:147`, `155`). A `ServerContext` serves one run
(`context.py:122-128`), so each call builds a new one. Mounted in a host, an application of `asgi()`
would bring a second context; a host mounts `endpoint` instead ([Interfaces](#mcpserver)).

**Acceptance:**

1. Given a disposable providing state `X`, when the application of `asgi(disposables=(d,))` is run
    with its lifespan and a tool of a request reads `ctx.state(X)`, then it reads the disposable's
    state.
1. Given `observability=<a test observability>`, when a tool logs through `ctx.log_info`, then the
    test observability receives the record.
1. Given `observability=None`, when a tool of a request logs through `ctx.log_info`, then the
    request is answered and the root logger receives the record.
1. Given a server with tasks and `asgi(jobs_store=<a test store recording open>)`, when the
    application is run with its lifespan, then the test store is opened.
1. Given an application of `asgi()` run on its own, when `POST /anything` carries `server/discover`,
    then the response is 200.
1. Given a server with `observability=<a test Observability counting the scopes it enters>`, when
    its `asgi()` application handles one `tools/call`, then the count equals the one of the same
    call through
    `application(ServerContext(disposables=(s,), observability=<a second such backend>), routes=[Route("/mcp", endpoint=s.endpoint)])`
    with a server `s` without `observability`.

**Source:** D-69; D-74; D-91; D-92; D-93;
`.venv/lib/python3.15/site-packages/haiway/starlette/context.py:39`, `122-157`, `194-231`,
`283-337`; `haiway/starlette/application.py:16-106`; `haiway/starlette/middleware.py:184-193`.

**Depends on:** FR-131, FR-134, FR-174

### FR-134 — Path-independent endpoint

**Statement:** `MCPServer.endpoint` MUST be a callable object that is neither a function nor a
method and that processes every HTTP request it receives as a request to the MCP endpoint, whatever
its path and method, without answering with a redirect.

**Rationale:** A host mounts the endpoint with an exact `Route`, which passes the full path on
(`starlette/routing.py:206-249`) and serves a non-function, non-method endpoint as ASGI for every
method, while it wraps a function or bound method as `func(request) -> response` allowing only GET
(`starlette/routing.py:224-234`), which would answer the MCP POST with 405; an endpoint routing on
its own path would answer that path with 404 or a redirect (`starlette/routing.py:718-733`), and the
client follows no redirect (FR-140). Derived from D-39, which has `POST /mcp` served without a
redirect wherever the endpoint is mounted.

**Acceptance:**

1. Given a host with `Route("/mcp", endpoint=server.endpoint)` and the server in its context, when
    `POST /mcp` carries `server/discover`, then the response is 200 and not 307.
1. Given the same endpoint routed at `/deep/path`, when `POST /deep/path` carries `server/discover`,
    then the response is 200.
1. Given `server.endpoint`, when `inspect.isfunction` and `inspect.ismethod` are applied to it, then
    both return `False`, and given `Route("/mcp", endpoint=server.endpoint)` in a host with the
    server in its context, when `POST /mcp` carries `server/discover`, then the response is 200 and
    not 405.

**Source:** D-39; D-91; `.venv/lib/python3.15/site-packages/starlette/routing.py:206-249`,
`224-234`, `718-733`.

### FR-135 — Bridge routing

**Statement:** The tools bridge MUST give uvicorn an application that passes HTTP requests whose
path is exactly `/mcp` to its server's endpoint and answers every other path with 404 and no
redirect.

**Rationale:** `POST /mcp` is the URL of the `draive` entry (FR-116) and has to be served without
the 307 a `Mount` gives (D-39). The bridge enters its server itself (FR-161), so the application
answers no lifespan (uvicorn's `lifespan="off"`, FR-117).

**Acceptance:**

1. Given a running bridge, when `POST /mcp` with the bridge token carries `server/discover`, then
    the response is 200.
1. Given a running bridge, when `POST /mcp/` or `POST /other` arrives, then the response is 404 and
    has no `Location` header.

**Source:** D-39; FR-116; `.venv/lib/python3.15/site-packages/starlette/routing.py:372-410`,
`718-733`.

**Depends on:** FR-161

### FR-136 — Bridge request context

**Statement:** The tools bridge MUST run each ASGI HTTP call of its application in an asyncio task
created with a copy of the `contextvars.Context` it captured after binding its serving state and
before entering its jobs runtime (FR-161), calling the server's endpoint without haiway's
`ContextMiddleware` with the private state `MCPTasksJobs`, holding a `JobsBinding` of the bridge's
jobs runtime, bound around the call (D-129).

**Rationale:** Tools see the agent's state and observability as today, where every connection runs
in a copy of the context that entered the bridge (`src/draive/claude/tools.py:154-158`); uvicorn
creates request tasks without an explicit context (`uvicorn/protocols/http/h11_impl.py:256-262`), so
the explicit wrapper stays (D-45, D-80). The copy holds the serving state and the jobs runtime bound
around the agent, if any, so it is the host context the endpoint expects (FR-137) and tools see the
agent's jobs runtime, not the bridge's, which holds only the bridge's tasks and which the tasks
extension reaches through `MCPTasksJobs` (D-129; TDS-003 FR-46;
`src/draive/claude/_bridge.py:150-187`, `291-302`, `368` at 909456b). Steps 1 to 10 of FR-138 run in
it and the endpoint's request scope nests in it, recording through the agent's observability.

**Acceptance:**

1. Given a tool reading a state bound around the agent, when Claude Code calls it, then the tool
    reads that state.
1. Given an agent run under a test observability, when a tool logs through `ctx.log_info`, then the
    record reaches that observability and not the root logger.
1. Given an agent inside a `Jobs.scope` holding one job, when Claude Code calls a tool listing the
    jobs of the runtime it sees, then the tool lists exactly that job.
1. Given an agent bound to no jobs runtime, when Claude Code calls a tool listing the jobs of the
    runtime it sees, then `Jobs.query` raises `JobsMissing` in the tool.

**Source:** D-45; D-80; `src/draive/claude/tools.py:154-158`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:256-262`. D-129;
`src/draive/claude/_bridge.py:150-187`, `291-302`, `368` at 909456b.

**Depends on:** FR-161

### FR-137 — Request scope of the endpoint

**Statement:** The endpoint MUST route and dispatch each request that passes steps 1 to 10 of FR-138
in a `ctx.scope` named `draive.mcp.request` nested in the context those steps ran in (the scope of
FR-174 when it was entered, otherwise the host context), holding the principal of FR-111 and the
`MCPRequest` (FR-67) and inheriting that context's states, observability and jobs runtime, without
an observability of its own.

**Rationale:** D-69 runs the endpoint inside the host's ambient request scope: haiway's
`ContextMiddleware` opens it with the disposables' states and the request's observability and binds
the jobs runtime around it
(`.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-193`), and the tools bridge
builds the same context itself, with the agent's jobs runtime and its own reached by the tasks
extension only (FR-136, FR-161, D-129). The nested scope adds what the request brings and the states
and disposables of a host preset named `draive.mcp.request`, which haiway applies to a scope entered
by name without explicit presets (`haiway/context/scope.py:93-109`); the name is fixed so that this
is documented, not accidental (D-95, FR-84). With the server's `observability` it nests in the scope
of FR-174 and records through it (D-92). A tool a task job runs runs in the job's scope with the
`MCPRequest` and principal the job rebuilds (TDS-003 FR-11), not in this scope (D-65).

**Acceptance:**

1. Given a host whose `ServerContext` lists a disposable providing state `X` and the server, when a
    tool of a request reads `ctx.state(X)`, then it reads the disposable's state.
1. Given a server without `observability` in a host whose `ServerContext` has
    `observability=<a test observability>`, when a tool logs through `ctx.log_info`, then the test
    observability receives the record.
1. Given a server with tasks in such a host, when a declaring client calls a task tool, then
    `Jobs.spawn` succeeds on the host's jobs runtime (TDS-003 FR-3).
1. Given a tool reading `ctx.state(MCPRequest).method`, then it reads `tools/call`.
1. Given a host whose `ServerContext` has
    `presets=(ContextPresets.of("draive.mcp.request", <state Y>),)`, when a tool reads
    `ctx.state(<type of Y>)`, then it reads Y.

**Source:** D-69; `.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-193`;
`haiway/context/scope.py:93-109`; [R-41](#references). D-65; TDS-003 FR-3, FR-11. D-92. D-95.

**Depends on:** FR-114, FR-138, FR-174

### FR-138 — Order of endpoint checks

**Statement:** The endpoint MUST check each POST in this order and answer the first failing check,
processing nothing further: (1) a present `Origin` not in `allowed_origins`, 403 (FR-40); (2) any
HTTP method other than POST, 405 (FR-40); (3) authorization from the request headers, before any
part of the body is read, 401 or 500 (FR-111); (4) a body over `message_limit`, 413 (FR-40); (5) a
body that is not JSON, `-32700` (FR-2); (6) a JSON array, a value that is no message form, or a
JSON-RPC result or error, `-32600` (FR-4, FR-2); (7) a request with method `initialize`, `-32022`
(FR-88); (8) a missing `MCP-Protocol-Version` or `Mcp-Method`, a `Mcp-Method` unequal to the body's
method, an `MCP-Protocol-Version` unequal to the body's
`_meta.io.modelcontextprotocol/protocolVersion` when the body has one, or, for a method FR-37 names
whose body carries its named parameter not `null`, a missing or mismatching `Mcp-Name`, `-32020`
(FR-40); (9) for a request, missing request metadata, `-32602` (FR-7), then an unsupported protocol
version, `-32022` (FR-8), then malformed request metadata, `-32602` (FR-7); (10) its server not
serving in the host context, 503 (FR-114); (11) routing: a notification, 202 (FR-40, FR-23); an
unknown method, `-32601` with 404 (FR-5, FR-40); then the method's own checks and dispatch (FR-14,
FR-18, FR-69, FR-87, FR-167); steps 1 to 10 run in the host context, inside the scope of FR-174 when
it is entered, and step 11 inside the scope of FR-137.

**Rationale:** D-41 gave the order of the decided checks, and D-114 moves authorization before the
body: the checks that need no body, `Origin` and the method, keep their place before it, and every
check from the body limit on needs the body, the header checks of step 8 included, whose `-32020`
answer is addressed to the request's ID (`src/draive/mcp/http.py:689-700` at e006f4a). So a client
without an accepted token makes the endpoint read and parse nothing (`http.py:308-331` at e006f4a,
C-5 moot): what happens to the unread body is the host's, and the tools bridge closes the connection
after the answer (FR-192). The checks of steps 4 to 6 come before step 7 because legacy `initialize`
is detected from the parsed body (derived). Step 8 checks presence and consistency only, so a client
speaking another version consistently gets `-32022` with `data.supported` from step 9 (FR-9), not
`-32020`, and D-121 checks the shape of the request metadata after the version for the same reason,
so that capabilities of another version's form do not hide the version answer
(`src/draive/mcp/http.py:706-745` at e006f4a). The named methods of step 8 include `prompts/get` and
the task methods (D-131, D-132), so a task request without its `Mcp-Name` is answered at step 8,
before the routing of step 11 and before the tasks extension's own checks, whether or not the server
serves that extension (`src/draive/mcp/http.py:114-123`, `694-705`, `816-824` at 24bc06a). D-62
answers every method other than POST like GET and DELETE, and D-63 a POSTed response like an invalid
request. D-69 replaces the lifespan check with the serving check, and D-71 removes the check of
subscriptions after closing. Claude Code 2.1.346, answered with 401 and a bare `Bearer` challenge,
sends one more `initialize` without `mcp-*` headers, and its requests carry the configured
`Authorization` unchanged ([R-42](#references)), so step 3 answers that `initialize` with 401 as
well (before D-114, step 6 answered it with `-32022`); Claude Code reports the `draive` server
failed and the run fails per FR-92, whose message names the version floor and the pins rather than
the token. The bridge token is generated by draive for each run (FR-115), so a 401 at the bridge
comes only from a defect, and no answer carries a secret.

**Acceptance:**

1. Given `allowed_origins=()` and `authorization`, when a POST carries
    `Origin: https://evil.example` and no token, then the response is 403.
1. Given a POST of `initialize` without `Mcp-Method` and without a token to an endpoint with
    `authorization`, then the response is 401, not `-32022` or `-32020`.
1. Given `tools/list` without `Mcp-Method`, then the error is `-32020`.
1. Given `server/discover` with `MCP-Protocol-Version: 2027-01-01` and the same `_meta` version,
    then the error is `-32022` with `data.supported` `["2026-07-28"]`.
1. Given `authorization` and a host context without the server's serving state, when a POST carries
    a wrong token, then the response is 401; with the right token, it is 503.
1. Given a PATCH or OPTIONS request, then the response is 405.
1. Given `authorizing` accepting only `t1` and `message_limit=1024`, when a POST with
    `Authorization: Bearer t2` carries the body `{}`, the body `not json`, a legacy `initialize`
    without `Mcp-Method`, or 1,025 spaces, then each response is 401 with
    `WWW-Authenticate: Bearer` and no handler runs.
1. Given `authorizing` accepting only `t1`, when a POST of `tools/list` declares
    `Content-Length: 8388608` and carries no `Authorization` header, or `Bearer t2`, and its body
    is never sent, then the endpoint answers 401 with `WWW-Authenticate: Bearer` without calling
    the ASGI `receive` once.
1. Given `server/discover` with `MCP-Protocol-Version: 2025-11-25` and a `_meta` holding
    `protocolVersion` `2025-11-25` and `clientCapabilities` `"all"`, then the error is `-32022`
    with status 400, not `-32602`, and no handler runs.
1. Given a server without the tasks extension, when a `tasks/cancel` POST whose body has `taskId`
    `t-1` carries no `Mcp-Name`, then the error is `-32020` with status 400, not `-32601`; with
    `Mcp-Name: t-1`, the error is `-32601` with status 404.

**Source:** D-41; derived for steps 4 to 6 and for the content of step 8; [R-5](#references), Server
Validation. D-62; D-63; D-69; D-71; [R-5](#references), `streamable-http.mdx:80-81`, `683-684`.
D-99; [R-42](#references). D-114; `src/draive/mcp/http.py:303-370`, `610-760` and
`tests/test_mcp_endpoint.py:573-589`, `1186-1266`, `1433-1441` at e006f4a. D-121;
`tests/test_mcp_endpoint.py:754-771` at e006f4a. D-131; D-132; `src/draive/mcp/http.py:114-123`,
`694-705`, `816-824` at 24bc06a.

### FR-139 — HTTP client of `MCPClient`

**Statement:** An `MCPClient` MUST send every HTTP request with `follow_redirects=False` and an
explicit `timeout`, `request_timeout` or, for `subscriptions/listen`, three times
`keep_alive_interval`, through the `http_client` given to `streamable_http`, which it neither enters
nor closes, or, when none is given, through a haiway `HTTPXClient` it creates on entering and closes
on exiting.

**Rationale:** D-44 makes the client own its HTTP client; an injected client is owned by whoever
created it, so the `MCPClient` neither opens nor closes it, and tests pass it explicitly instead of
through a context lookup. `HTTPRequesting` treats a `None` per-request value as the client's default
(`haiway/helpers/http_client.py:379-382`), so both values are passed on every request and an
injected client cannot follow redirects or apply another timeout (D-59). haiway's timeout applies
per phase (`haiway/httpx/client.py:45-60`); FR-20 adds the total deadline.

**Acceptance:**

1. Given an injected `http_client` recording requests, when the client enters and lists tools, then
    both POSTs go through it, and after the client exits the injected client is still open.
1. Given no `http_client`, when the client exits, then the `HTTPXClient` it created is closed.
1. Given an injected `http_client` recording the arguments of each call, when the client lists tools
    and opens a subscription with `keep_alive_interval=0.1`, then every call has
    `follow_redirects=False`, the POSTs of `server/discover` and `tools/list` have `timeout` equal
    to `request_timeout`, and the `subscriptions/listen` POST has `timeout` 0.3.

**Source:** D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`, `134-140`;
`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:358-411`. D-59;
`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:379-382`.

**Depends on:** FR-20

### FR-140 — Redirects

**Statement:** The HTTP client MUST raise `MCPHTTPError` with the status for a 3xx response, without
following it.

**Rationale:** Headers of the authentication hook and static `headers` never reach another origin
(D-44, FR-124); today's client follows redirects (`src/draive/mcp/client.py:255-257`), so a server
behind a redirect now fails visibly ([Public API changes](#public-api-changes)). This holds for an
injected client too, since FR-139 passes `follow_redirects=False` on every request (D-59).

**Acceptance:**

1. Given a server answering `server/discover` with 307 and `Location` naming a second test server,
    when the client enters, then `MCPHTTPError` with status 307 is raised and the second server
    receives no request.
1. Given the same server and an injected `HTTPXClient(follow_redirects=True)`, then the outcome is
    the same.

**Source:** D-44; `src/draive/mcp/client.py:255-257`.

**Depends on:** FR-139

### FR-141 — Subscription read timeout

**Statement:** The client MUST end a `subscriptions/listen` stream on which no byte arrives for
three times `keep_alive_interval` (default 15 s, so 45 s), closing its response and raising
`MCPConnectionError` from the subscription's iterator.

**Rationale:** D-44 replaces the infeasible "no timeout": haiway's `HTTPXClient` cannot disable
timeouts and applies them per phase (`haiway/httpx/client.py:45-60`), so the read timeout of the
listen request is this bound, and keep-alive comments, which only third-party servers send (A-8),
reset it. The factor 3 is the brief's example (D-44); the interval is the client's own setting
(D-54), since the client cannot observe the server's; servers that send no keep-alive are risk A-8.
The read timeout is passed on the listen request itself (FR-139, D-59).

**Acceptance:**

1. Given `keep_alive_interval=0.1` and a server that acknowledges a subscription and then sends
    nothing, then the iterator raises `MCPConnectionError` between 0.3 s and 0.4 s after the
    acknowledgement.
1. Given the same client and a server that sends a comment line every 0.05 s for 1 s, then the
    subscription stays open for that second.
1. Given an `MCPClient` constructed without `keep_alive_interval`, then its subscription read
    timeout is 45 s.

**Source:** D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`;
[R-5](#references), `streamable-http.mdx:148`. D-54.

**Depends on:** FR-27, FR-139

### FR-142 — Graceful end of a subscription on the client

**Statement:** The iterator of `MCPClient.listen` MUST end without raising when the subscription's
stream carries the empty `subscriptions/listen` result, without yielding the
`notifications/cancelled` that follows it.

**Rationale:** A graceful server end (FR-25) is a normal end of the subscription (D-49); the
trailing notification closes the request on the protocol level and carries nothing for the
application.

**Acceptance:**

1. Given an open subscription, when the server ends it per FR-25, then `async for` over the iterator
    finishes without an exception and yields no `notifications/cancelled`.

**Source:** D-49; [R-7](#references), Graceful Closure.

**Depends on:** FR-25, FR-27

### FR-143 — Retired error codes on the client

**Statement:** The client MUST treat a `-32002` or `-32602` answer to `resources/read` as a missing
resource, returning `None` from `resource_fetch`.

**Rationale:** `-32002` was replaced by `-32602`, and the protocol asks clients to still accept it.

**Acceptance:**

1. Given a server answering `resources/read` with `-32002`, when `resource_fetch` is called, then it
    returns `None`.
1. Given a server answering `resources/read` with `-32602`, then it returns `None`.

**Source:** [R-2](#references), Error Codes; [R-19](#references), Error Handling;
`src/draive/resources/types.py:329-365` (`None` means missing).

### FR-144 — Progress on the server

**Statement:** A server MUST process a request carrying `progressToken` as if it carried none,
sending no `notifications/progress`.

**Rationale:** Progress is optional and D-19 chose none.

**Acceptance:**

1. Given a server, when it receives `tools/call` with `_meta.progressToken` `"p"`, then the response
    is a JSON body with the result and no `notifications/progress`.

**Source:** [R-17](#references); D-19.

### FR-145 — Structured content on the client

**Statement:** The client MUST convert a result carrying `structuredContent` into one
`ArtifactContent` whose `artifact` is the `structuredContent` and whose `category` is the tool's
name as the server lists it, dropping the result's other content blocks.

**Rationale:** D-32 keeps only the artifact on the client, named by the tool. Conversion happens in
`MCPClient` before `MCPClients` renames colliding tools (FR-63), so the name is the server's.

**Acceptance:**

1. Given a server result for tool `t` with `structuredContent` `{"a": 1}` and a text block
    `{"a":1}`, when the client converts it, then the output is exactly one `ArtifactContent` with
    `artifact` `{"a": 1}` and `category` `"t"`.

**Source:** [R-18](#references), Structured Content; D-18; D-32;
`src/draive/multimodal/artifact.py:12-50`.

### FR-146 — Extension methods on the client

**Statement:** `MCPClient.request` MUST send any method with request metadata per FR-6 and return
its final result object per FR-11.

**Rationale:** Tasks and Skills add methods that the client wrappers send; `request` stays public
(D-72).

**Acceptance:**

1. Given a server extension registering `x/echo`, when `MCPClient.request("x/echo", {"v": 1})` is
    awaited, then it returns what the method returned plus `resultType` and serverInfo.

**Source:** [R-13](#references); [R-14](#references).

**Depends on:** FR-6, FR-11

### FR-147 — Handler exceptions on the server

**Statement:** A server MUST answer a handler exception that is not `MCPProtocolError` with `-32603`
and message `Internal error`.

**Rationale:** Arbitrary messages are not sent (D-5).

**Acceptance:**

1. Given a resource template raising `RuntimeError("secret")`, then the error is `-32603`
    `Internal error` and does not contain `secret`.

**Source:** D-1; D-5.

### FR-148 — Capabilities a server declares

**Statement:** A server MUST NOT declare `logging`, `prompts`, `completions` or `experimental`.

**Rationale:** Prompts, completions and Logging are out of scope and experimental features stay off.

**Acceptance:**

1. Given any server, then its `server/discover` capabilities contain only the keys of FR-57.

**Source:** D-5; D-8; D-9.

**Depends on:** FR-57

### FR-149 — No version check

**Statement:** draive MUST NOT check the installed Claude Code version.

**Rationale:** D-23 chose no version check; an older Claude Code fails at run start with FR-92.

**Acceptance:**

1. Given a fake `claude` that fails on `--version`, when an agent with tools runs, then the run is
    not affected by it.

**Source:** D-23.

**Depends on:** FR-91

### FR-150 — Extension fallback on the client

**Statement:** When the server's `capabilities.extensions` does not declare a client extension,
entering the client MUST raise `MCPIncompatiblePeer` when the extension has `unsupported="reject"`,
and treat the extension as inactive for the client when it has `unsupported="core"`: absent from the
`clientCapabilities.extensions` of every later request, with its result types unrecognized.

**Rationale:** Internal contract (D-72). The supporting party either reverts to core behavior or
rejects. D-88: declaring an extension tells the server the client handles its result types, which an
inactive extension rejects (FR-11), so the client stops declaring it (derived). `server/discover`,
the first request, declares every configured extension, since the server's support is unknown before
it.

**Acceptance:**

1. Given a client extension `x.example/e` with `unsupported="reject"` and a server not advertising
    it, when the client enters, then `MCPIncompatiblePeer` is raised.
1. Given the same extension with `unsupported="core"`, then entering succeeds, the `tools/list`
    request that follows has no `x.example/e` in `clientCapabilities.extensions`, and a result with
    one of its result types raises `MCPInvalidMessage`.

**Source:** [R-3](#references), Extension Negotiation; D-88.

**Depends on:** FR-13

### FR-151 — Subscriptions requested after closing (withdrawn)

Withdrawn by D-71: there is no closing step; every subscription ends at once (FR-25).

### FR-152 — No subscriptions from fetched states

**Statement:** The `ToolsProvider` and `ResourcesRepository` returned by entering an `MCPClient`
MUST NOT open subscriptions.

**Rationale:** D-14 chose caching by `ttlMs` without a subscription.

**Acceptance:**

1. Given an entered client whose server declares `tools.listChanged`, when tools are fetched, then
    the server receives no `subscriptions/listen`.

**Source:** D-14.

**Depends on:** FR-58

### FR-153 — Derived skills extension

**Statement:** A server constructed with skills MUST register the skills extension it derives from
them through the private extension seam (D-72): identifier `io.modelcontextprotocol/skills`,
settings `{"directoryRead": true}` (FR-66), methods `skills/list`, `skills/get` and
`resources/directory/read` (FR-69) with the behavior of TDS-002, and `unsupported="core"` (FR-87).

**Rationale:** D-64: the server derives the extension from its skills, with the skills as the one
owner of the data (TDS-002 D-11), serves directory reads (TDS-002 D-23), and falls back to the core
for clients not declaring it (TDS-002 D-14), so those clients get `-32601` for its methods (FR-138
step 11) and still read skill files through `resources/read` (FR-53).

**Acceptance:**

1. Given a server with skill `a` and a client not declaring the extension, then `skills/list` is
    answered with `-32601` and `resources/read` of `skill://a/SKILL.md` returns the file.
1. Given the same server, then `server/discover` holds `capabilities.extensions`
    `{"io.modelcontextprotocol/skills": {"directoryRead": true}}`.

**Source:** D-64; TDS-002 FR-1, TDS-002 FR-11, TDS-002 FR-12.

**Depends on:** FR-66, FR-69, FR-87

### FR-154 — Skills of a server

**Statement:** Constructing an `MCPServer` MUST raise `ValueError` for two skills with one name and
for a skill file URI equal to the URI of a `Resource` in `resources`.

**Rationale:** Skill names identify skills and their URIs (TDS-002 FR-3); a skill file and a
`Resource` at one URI would make `resources/read` ambiguous (D-64; TDS-002 FR-15). An explicit
skills extension can no longer be passed (D-72), so its check is gone.

**Acceptance:**

1. Given two skills named `a`, then the constructor raises `ValueError`.
1. Given a `Resource` at `skill://a/SKILL.md` and skill `a`, then the constructor raises
    `ValueError`.

**Source:** D-64; D-72; TDS-002 FR-15.

**Depends on:** FR-153

### FR-155 — Tasks of a server

**Statement:** Constructing an `MCPServer` with `tasks` MUST raise `ValueError` for a `tasks.key`
under 32 bytes, without the key in its message, and for a `tasks.poll_interval` that is not finite
or is below 0.001 seconds.

**Rationale:** D-65 (TDS-003 RQ-2): the key length is the HMAC key floor of TDS-003 FR-27, and the
interval range keeps `pollIntervalMs` at 1 ms or more (TDS-003 FR-63). An explicit tasks extension
can no longer be passed (D-72), and the jobs concurrency is the host's (D-69), so neither is checked
here.

**Acceptance:**

1. Given a 31-byte key, then the constructor raises `ValueError` whose message does not contain the
    key; given a 32-byte key, the server is constructed.
1. Given `poll_interval` `0.0005`, `-1.0` or `float("inf")`, then the constructor raises
    `ValueError`; given `0.001`, it constructs.

**Source:** D-65; D-69; D-72; TDS-003 FR-27, FR-63.

**Depends on:** FR-156

### FR-156 — Derived tasks extension

**Statement:** A server constructed with `tasks` MUST register the tasks extension it derives from
them through the private extension seam (D-72): identifier `io.modelcontextprotocol/tasks`, settings
`{}` (FR-66), methods `tasks/get`, `tasks/update` and `tasks/cancel` (FR-69), a wrapper of
`tools/call` (FR-70), each with the behavior of TDS-003, and `unsupported="reject"` (FR-87).

**Rationale:** D-65 (TDS-003 RQ-2): the server derives the extension from its task configuration, as
FR-153 does from skills, so a client declaring the extension gets tasks (TDS-003 FR-1) and one not
declaring it gets task tools run in the request and `-32021` for the task methods (TDS-003 FR-4,
FR-87). The form of the derived extension is the main agent's (TDS-003 D-35).

**Acceptance:**

1. Given `MCPServer(name="s", tasks=MCPServerTasks(...))`, when a client sends `server/discover`,
    then `capabilities.extensions` maps `io.modelcontextprotocol/tasks` to `{}`.
1. Given `MCPServer(name="s")`, then `capabilities.extensions` has no such key.
1. Given the server with `tasks` and a client not declaring the extension, when it sends
    `tasks/get`, then the error is `-32021`.

**Source:** D-65; TDS-003 FR-1, FR-4, D-35.

**Depends on:** FR-66, FR-69, FR-70, FR-87

### FR-157 — Jobs runtime of the lifespan (withdrawn)

Withdrawn by D-69 and D-70: the host provides the jobs runtime (FR-131, FR-161) and the task job is
registered once at import (TDS-003 FR-7).

### FR-158 — Lifespan exit with tasks (withdrawn)

Withdrawn by D-69 and D-77: the host exits its jobs runtime, and the server claims no bound on it.

### FR-159 — Serializable request

**Statement:** `MCPRequest` and every type it holds MUST be serializable `State` types whose
`to_json` text decodes with `from_json` into an equal value.

**Rationale:** D-65 (TDS-003 RQ-4, TDS-003 D-15): a task job receives the request only through its
argument, which haiway stores as JSON, and rebuilds it for the tool (TDS-003 FR-8, FR-11, C-13).
haiway `State` provides both methods
(`.venv/lib/python3.15/site-packages/haiway/attributes/state.py:1324`, `1458`).

**Acceptance:**

1. Given an `MCPRequest` of a `tools/call` with `_meta`, capabilities and client info, then
    `MCPRequest.from_json(request.to_json()) == request`.
1. Given an `MCPRequest` whose client sent no client info, then the same holds.

**Source:** D-65; TDS-003 FR-8, FR-11.

### FR-160 — Tasks on the bridge

**Statement:** Once the live check of TDS-003 FR-61 has passed, the tools bridge MUST construct its
server for each run with `tasks=MCPServerTasks(key=secrets.token_bytes(32))`, a new key per run.

**Rationale:** D-65 (TDS-003 RQ-5, TDS-003 D-28): an in-memory store (FR-161) and a random key per
run, so task IDs die with the run; the key meets FR-155. A task's principal is the bridge's
`_ClaudeCodeBridgePrincipal` of FR-115, decoded with the principal class of its `authorization`
(D-82). The one static task job (D-70) serves every run of a process, so tasks on the bridge are
gated only by the live check. The realistic risk the check guards against is that Claude Code
declares the tasks extension while a `-p` run does not follow its tasks once input closes, so a task
goes unpolled; the synchronous fallback for a client not declaring the extension (FR-87) rarely
applies (D-89). The launch of Claude Code is unchanged (D-68): nothing here sets Claude Code's task
variables.

**Acceptance:**

1. Given an agent with a task tool, when a run starts, then the bridge's `server/discover` declares
    `io.modelcontextprotocol/tasks`.
1. Given two runs in one process, then the second run starts and a task ID of the first answers
    `-32602` on the second.
1. The Unverified section of TDS-003 records the passed live check of TDS-003 FR-61 before the
    change is released.

**Source:** D-65; D-70; D-82; D-89; TDS-003 FR-46, FR-61, D-28; FR-115. D-68.

**Depends on:** FR-82, FR-115, FR-155, FR-161, TDS-003 FR-61

### FR-161 — Bridge host

**Statement:** The tools bridge MUST enter its server in the task that enters the bridge, then build
its host context in a new task running in a copy of that task's context by binding the serving state
the server returned, capturing the context of its requests (FR-136), binding the private state
`MCPTaskToolsJobs` holding `Jobs.binding()` of the agent's jobs runtime when `Jobs.binding()` finds
one, and entering `Jobs.scope(store=InMemoryJobsStore())`, new for each run, and, after the uvicorn
task of FR-117 has ended, exit the jobs runtime and those states in reverse order and then the
server.

**Rationale:** D-69 makes the bridge its own small host: the agent's captured context plus its own
jobs runtime on an in-memory store. The server is entered in the task entering the bridge, the
agent's, and not in the host task, whose start is not interrupted, so that the run's cancellation
and budget reach the skills' loaders while the server prepares its entries (TDS-002 D-61;
`src/draive/claude/_bridge.py:76-102`, `142-187` at 61d6e42). The order is the one entry order of
FR-131 (D-86): jobs run in the context copied when `Jobs.scope` is entered
(`.venv/lib/python3.15/site-packages/haiway/context/jobs/access.py:40-44`), so task tools see the
agent's state and observability and the task job finds the serving state; request calls run in
copies of the context captured before the runtime is entered (FR-136). The bridge's runtime holds
only its tasks (D-129): a task run enters `MCPTaskToolsJobs` around the tool, so the tool sees the
agent's jobs runtime (TDS-003 FR-46; `src/draive/claude/_bridge.py:150-187` at 909456b;
`src/draive/mcp/tasks/server.py:134`, `434-440` at 909456b); without one, a task run sees the
bridge's runtime, as neither haiway 0.73.1 (`access.py:454-481`) nor 0.74.0 (`access.py:465-492` at
0.74.0) binds the absence of a runtime, and the jobs its tool starts end with the run, a limitation
the user chose to document (D-130; TDS-003 D-86, FR-51). haiway's default `concurrency_limit` of 2
applies (`access.py:28-34`). The runtime is entered without `observability`, so each try's scope
records through the backend of the context `Jobs.scope` was entered in, the agent's
(`access.py:101-108`; `haiway/context/observability.py:965-991`; D-96). Exiting the jobs runtime
waits for a task tool that ignores its cancellation without a bound (`access.py:57-59`;
[Failure modes](#failure-modes)).

**Acceptance:**

1. Given a task tool reading a state bound around the agent, when a declaring client calls it
    through the bridge, then the completed task's result holds that state's value.
1. Given a server whose skill loader fails, when the run starts, then no jobs runtime is entered and
    the run fails per FR-129.
1. Given a run, when it exits, then the jobs runtime is exited before the server and after the
    listener is closed.
1. Given an agent inside a spawn-only `Jobs.scope` (`concurrency_limit=0`) holding one job, when a
    declaring client runs through the bridge a task tool listing the jobs of the runtime it sees,
    then the completed task lists exactly that job.

**Source:** D-69; D-86; `.venv/lib/python3.15/site-packages/haiway/context/jobs/access.py:28-59`,
`101-108`; TDS-003 FR-46; D-45; D-96. D-129; `src/draive/claude/_bridge.py:150-187` at 909456b;
`access.py:454-481`. D-130; TDS-002 D-61; `src/draive/claude/_bridge.py:76-102`, `142-187` at
61d6e42.

**Depends on:** FR-131, FR-136

### FR-162 — Principal for extensions

**Statement:** `draive.mcp` MUST give its extension code a private accessor that returns the
principal bound for the request by FR-111, whatever its type, or reports that none is bound.

**Rationale:** D-65 (TDS-003 RQ-6, TDS-003 D-15): the tasks extension stores the principal in the
job argument (TDS-003 FR-8, FR-29) without knowing its class; tools keep reading it by its own type
(FR-111).

**Acceptance:**

1. Given `authorizing` returning `P(user="a")`, when an extension method calls the accessor, then it
    returns `P(user="a")`.
1. Given an application without `authorizing`, then the accessor reports that none is bound.

**Source:** D-65; TDS-003 FR-8, FR-29.

**Depends on:** FR-111, FR-137

### FR-163 — Tool lookup for extensions

**Statement:** `draive.mcp` MUST give its extension code a private lookup that returns the tool of
the server with a given name, or reports that the server has none.

**Rationale:** D-65 (TDS-003 RQ-7a): the tasks wrapper decides by the tool's `execution` whether a
`tools/call` runs as a task (TDS-003 FR-2).

**Acceptance:**

1. Given a server with tool `t`, then the lookup of `t` returns that tool and the lookup of `x`
    reports none.

**Source:** D-65; TDS-003 FR-2.

**Depends on:** FR-48

### FR-164 — Core `tools/call` handler for extensions

**Statement:** `draive.mcp` MUST give its extension code a private call that runs the core
`tools/call` handler for a given `MCPRequest` in the current scope, outside the request that created
it, and returns the handler's result object or raises its `MCPProtocolError`, catching only
`Exception` so that `asyncio.CancelledError` propagates.

**Rationale:** D-65 (TDS-003 RQ-7b): the task job runs the tool as the request would, with the
failures of FR-49, FR-50 and FR-147 (TDS-003 FR-9, FR-10). D-66 (TDS-003 RQ-7 as amended, TDS-003
FR-69): haiway gives a try cancelled by a stopping runtime back to the store uncounted, so a handler
catching the cancellation would store a result for an interrupted run.

**Acceptance:**

1. Given a server with tool `t`, when the call runs the core handler for a rebuilt `tools/call` of
    `t` inside a job, then it returns the same result as the request would.
1. Given a rebuilt `tools/call` of a tool the server lacks, then it raises `MCPProtocolError` with
    code `-32602` and message `Unknown tool: <name>`.
1. Given a tool sleeping 10 s, when the task running the call is cancelled, then the call raises
    `asyncio.CancelledError` and returns no result.

**Source:** D-65; TDS-003 FR-9, FR-10. D-66; TDS-003 FR-69.

**Depends on:** FR-49, FR-50, FR-70, FR-147

### FR-165 — Client session identifier

**Statement:** The `MCPClientSession` an extension's completion receives MUST carry `identifier`,
equal to the entered client's `MCPClient.identifier`.

**Rationale:** D-65 (TDS-003 RQ-8): the handle text names the client the task belongs to (TDS-003
FR-31, D-11, D-20).

**Acceptance:**

1. Given client `srv` and a client extension's completion, when it runs, then it reads
    `session.identifier == "srv"`.

**Source:** D-65; TDS-003 FR-31.

**Depends on:** FR-62, FR-86

### FR-166 — Result conversion for extensions

**Statement:** `draive.mcp` MUST give its extension code a private conversion of a `tools/call`
result object for a named tool of an entered client into the tool's output exactly as a remote tool
call does: `isError` to the `ToolError` of FR-60, and content and artifact conversion with the
tool's name as category (FR-61, FR-145), checking no `outputSchema`, reading no tool listing and
sending no request (FR-59, D-105).

**Rationale:** D-65 (TDS-003 RQ-9, TDS-003 D-20): a task's result is the result of the underlying
`tools/call`, so it is labelled as a direct result (TDS-003 FR-32). Since D-105 a direct result is
not checked against an `outputSchema`, so neither is a task's, and the listing D-67 chose is no
longer read (`src/draive/mcp/client.py:844-865` at e006f4a).

**Acceptance:**

1. Given a result object with `isError: true` and text `bad` for tool `t`, then the conversion
    raises `ToolError` with text `Remote tool t failed: bad`.
1. Given `structuredContent` `{"a": 1}` for tool `t`, then the output is one `ArtifactContent` of
    category `t`.
1. Given `t` listed with an `outputSchema` requiring `a` and `structuredContent` `{}`, then the
    conversion returns one `ArtifactContent` of category `t` and raises nothing.
1. Given an entered client that has sent no `tools/list` and a result with `structuredContent` `{}`
    for `t`, then the conversion sends no request and returns one `ArtifactContent` of category
    `t`.

**Source:** D-65; TDS-003 FR-32, D-20; D-32; D-67; D-105.

**Depends on:** FR-59, FR-60, FR-61, FR-145

### FR-167 — Extension members of a subscription filter

**Statement:** A server MUST answer with `-32021` (FR-14) a `subscriptions/listen` whose
`params.notifications` holds a member that a server extension with `unsupported="reject"` lists in
`subscription_members`, when the request does not declare that extension.

**Rationale:** Internal contract (D-72). The tasks extension adds `taskIds` to the filter in
`params.notifications` ([R-13](#references); the shape per WebExplorer, see
[Unverified](#unverified)) and requires `-32021` for a client not declaring it (TDS-003 FR-25),
which D-71 keeps. The core decodes the filter ignoring unknown members
([Rules](#rules-for-every-protocol-type)), and an undeclared extension runs no code for the request
(FR-87), so the extension names its members in advance; D-71 removes the agreement part of the
former per-member functions, so names are all it gives.

**Acceptance:**

1. Given the derived tasks extension and a client not declaring it, when it sends
    `subscriptions/listen` with `notifications` `{"taskIds": ["T"]}`, then the answer is `-32021`.
1. Given the same server and a declaring client, then the subscription is acknowledged with
    `notifications` `{}` and ended per FR-25.

**Source:** D-65; D-71; D-72; TDS-003 FR-25; FR-87.

**Depends on:** FR-14, FR-87

### FR-168 — Extension members of an acknowledgement (withdrawn)

Withdrawn by D-71: every acknowledgement carries `notifications` `{}` (FR-26).

### FR-169 — Serving state of the lifespan (withdrawn)

Withdrawn by D-69: the serving state FR-131 returns replaces `_MCPTasksServing`, and the host binds
it before its jobs runtime is entered (FR-131).

### FR-170 — Context of a result completion (withdrawn)

Withdrawn by D-75: `MCPTasksClient.start` reads the created task through the raw-result request of
FR-171 instead of a completion.

### FR-171 — Raw-result request for extensions

**Statement:** `draive.mcp` MUST give its extension code a private request on the entered client
that sends a request as `MCPClient.request` does, input-required results included (FR-28, FR-29),
and returns the result object as received for every other `resultType`, without calling any client
extension's completion (FR-86); the request takes a keyword-only argument `headers` of type
`Mapping[str, str]`, no headers by default, and sends its entries as HTTP headers with every POST of
the request, its input-required retries included.

**Rationale:** Internal contract (D-72). D-75: `MCPTasksClient.start` reads the created task through
this request and decodes `resultType` itself (TDS-003), which replaces the per-call future that
FR-170 had a completion resolve. Everything else a request does (request metadata, authentication,
timeout, the MRTR retry) stays, so a task tool's input-required answer behaves as for any call
(derived: D-75 skips only the completions). D-128: `MCPTasksClient.start` passes the headers of
FR-38 for the called tool through `headers` (TDS-003 FR-73); the request is
`MCPClientSession.raw_request(method, params, /, *, timeout=None, headers=NO_HEADERS)`
(`src/draive/mcp/extensions.py:233-244` at 2601347), reached only through the private
`MCPClient.__mcp_session__()` (`src/draive/mcp/client.py:1235-1251` at 2601347), and sends `headers`
with each POST of its retry loop (`client.py:1253-1295` at 2601347).

**Acceptance:**

1. Given a client declaring an extension that registers `"task"` with a completion that records its
    calls, when the raw-result request of a `tools/call` is answered with `resultType` `"task"`,
    then it returns that result object and the completion is not called.
1. Given a server answering the first `tools/call` with
    `{"resultType":"input_required",  "requestState":"s1"}` and the second with a complete result,
    then the raw-result request returns the complete result.
1. Given the same server, when the raw-result request of that `tools/call` is awaited with
    `headers={"Mcp-Param-Region": "us-west1"}`, then both POSTs carry `Mcp-Param-Region: us-west1`.
1. Given a raw-result request awaited without `headers`, then its POST carries no header starting
    with `Mcp-Param-`.

**Source:** D-72; D-75; D-128.

**Depends on:** FR-28, FR-86, FR-146

### FR-172 — Single-use client

**Statement:** Entering an `MCPClient` that was entered before MUST raise `MCPException` without
opening a connection or sending a request.

**Rationale:** D-73: a client is single-use; the states of [Client state](#client-state) end in
`exited`. A second connection takes a new `MCPClient`, so a cache, request IDs (FR-3) and a server
description never cross connections.

**Acceptance:**

1. Given a client that was entered and exited, when it is entered again, then `MCPException` is
    raised and the server receives no request.
1. Given a client whose entering failed, when it is entered again, then `MCPException` is raised.
1. Given an entered client, when it is entered again, then `MCPException` is raised.

**Source:** D-73.

**Depends on:** FR-13

### FR-173 — Client extensions by wrapper class

**Statement:** `MCPClient.streamable_http` MUST take as `extensions` the client wrapper classes, use
the private `MCPClientExtension` each class carries as the client's extension (FR-68), raise
`ValueError` when two classes carry extensions of one identifier, and give the wrapper classes a
private check whether a client carries a given extension.

**Rationale:** D-78: the client declares extensions by taking the wrapper classes, as `features`
takes state types, keeping one place for the connection settings and allowing skills and tasks on
one connection; the wrappers raise `ValueError` when built over a client lacking their extension
(TDS-002, TDS-003), for which they use the private check (D-73). Two extensions of one identifier
cannot both be declared in `clientCapabilities.extensions`, a map by identifier (derived).

**Acceptance:**

1. Given `extensions=(MCPSkillsClient,)` and a server declaring the skills extension, then every
    request's `clientCapabilities.extensions` holds `io.modelcontextprotocol/skills`.
1. Given `extensions=(MCPSkillsClient, MCPTasksClient)`, then both extensions are declared and
    `MCPSkillsClient(client)` and `MCPTasksClient(client)` can be built over that client.
1. Given `extensions=(MCPTasksClient, MCPTasksClient)`, then `streamable_http` raises `ValueError`.
1. Given a client built without `extensions`, then the private check reports that it carries neither
    extension.

**Source:** D-73; D-78; [R-3](#references), Extension Negotiation.

**Depends on:** FR-68

### FR-174 — Observability scope of the endpoint

**Statement:** When the server has an `observability`, `MCPServer.endpoint` MUST process each HTTP
request it receives inside a `ctx.scope` named `draive.mcp.endpoint` of kind `"server"` nested in
its host context and entered with that observability resolved for the request: an `Observability` as
it is, a `Logger` as haiway's `LoggerObservability(logger)`, and an `ObservabilityPreparing` called
with the `traceparent` and `tracestate` entries that `haiway.starlette.request_trace_context` reads
from the request, `None` for each entry it does not report.

**Rationale:** D-92: a mounted endpoint records through the server's `observability` in a scope
nested in the host's request scope. A `ctx.scope` given an observability records itself and
everything inside it through that observability and restores the enclosing one at its exit
(`.venv/lib/python3.15/site-packages/haiway/context/scope.py:84-91`;
`haiway/context/observability.py:965-1008`, `1060-1093`, `1237-1306`). It takes only
`Observability | Logger | None` (`haiway/context/access.py:155-165`), so the endpoint resolves the
third form of the setting itself, the way `ServerContext.request_observability` resolves the same
value for the application of `asgi()` (`haiway/starlette/context.py:283-337`;
`haiway/starlette/trace.py:8-40`, exported by `haiway/starlette/__init__.py:15`, `25`;
`LoggerObservability` exported by `haiway/__init__.py:76`, `218`): derived from D-93, which keeps
one `observability` setting for the mounted endpoint and for `asgi()`, so both resolve it the same
way. The `ObservabilityPreparing` is called with the request's trace context because that is the
call haiway's protocol defines (`haiway/starlette/types.py:9-30`), so a backend of the deployer's
can still read it; haiway's own OpenTelemetry backend does not continue it here (D-95). That backend
continues the remote trace it was prepared with only for a root scope
(`haiway/opentelemetry/observability.py:903-910`; `is_root` is `scope_id == parent_id`,
`haiway/context/identifier.py:152-153`), and this scope is nested in the host's request scope, so it
does not continue the caller's remote trace: under a host whose observability is haiway's
OpenTelemetry backend its spans fall under the host's current span
(`haiway/opentelemetry/observability.py:909-910`, `128-134`, `927`), and otherwise they start a new
trace. The request scope of the application of `asgi()` is a root scope when the ASGI server runs
outside any haiway scope, so remote trace continuation applies there (FR-133;
`haiway/context/identifier.py:104`). The kind is haiway's for "the handling of an incoming request"
(`haiway/context/access.py:207-212`), which this scope is for the server's observability (derived).
The name is fixed because a scope entered without explicit presets applies the preset registered
under its name (`haiway/context/scope.py:93-109`; `haiway/context/presets.py:274-284`) and the host
binds its `ServerContext` presets around every request (`haiway/starlette/middleware.py:184-187`;
`haiway/starlette/context.py:73-76`), so which host preset applies to the scope is documented, not
accidental (D-95). The scope is given no state of its own, so it keeps the host context's states and
jobs runtime (`haiway/context/scope.py:100-106`) for FR-114, FR-137 and TDS-003 FR-3, together with
the states and disposables of a host preset named `draive.mcp.endpoint` when one is registered. Four
consequences follow, and the documentation states them (FR-84): the host's request scope, and what
haiway's middleware records in it, stay with the host's observability
(`haiway/starlette/middleware.py:184-193`) while everything the endpoint and its tools record goes
to the server's, so one request records to two places when the two differ; a `LoggerObservability`
that never saw the host's request scope starts a trace of its own for the nested scope
(`haiway/context/observability.py:806-836`); the scope does not continue the caller's remote trace
(above); and a host preset named `draive.mcp.endpoint` applies to the scope. A server without
`observability` enters no such scope and records through its host context (FR-137); the application
of `asgi()` skips this scope (FR-133); task runs keep the host's observability (TDS-003 D-46,
TDS-003 FR-56).

**Acceptance:**

1. Given a server with `observability=<test observability T>` mounted with
    `Route("/mcp", endpoint=server.endpoint)` in a host whose `ServerContext` has
    `observability=<test observability H>`, when a tool logs through `ctx.log_info`, then T
    receives the record and H does not.
1. Given the same, when the request ends, then H has recorded the entering and exiting of the host's
    request scope and T the entering and exiting of one scope of kind `"server"`.
1. Given the same with `authorizing` raising `RuntimeError("x")`, when a POST carries a token, then
    T receives the error record of FR-111 and H does not.
1. Given `observability=<an ObservabilityPreparing recording its arguments>` and a POST carrying
    `traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01` and no `tracestate`,
    then it is called once for the request with that `traceparent` and `tracestate=None`.
1. Given `observability=getLogger("mcp-test")` with a handler attached, when a tool logs through
    `ctx.log_info`, then the handler receives the record.
1. Given a server with `observability=<test observability T>` in a host whose `ServerContext` lists
    a disposable providing state `X`, when a tool reads `ctx.state(X)`, then it reads the
    disposable's state.
1. Given a server with `observability=OpenTelemetry.observability` (haiway), OpenTelemetry
    configured to export spans to an in-memory exporter, and a host whose `ServerContext` has
    `observability=<test observability H>`, when a POST carries
    `traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01`, then the exported span
    of the `draive.mcp.endpoint` scope has no parent and a trace ID other than
    `0af7651916cd43dd8448eb211c80319c`.
1. Given a server with `observability=<test observability T>` in a host whose `ServerContext` has
    `presets=(ContextPresets.of("draive.mcp.endpoint", <state Y>),)`, when a tool reads
    `ctx.state(<type of Y>)`, then it reads Y.

**Source:** D-92; D-93; D-95; `.venv/lib/python3.15/site-packages/haiway/context/scope.py:84-91`,
`93-109`; `haiway/context/access.py:155-165`, `207-212`; `haiway/context/observability.py:806-836`,
`965-1008`, `1060-1093`, `1237-1306`; `haiway/context/identifier.py:152-153`;
`haiway/context/presets.py:274-284`; `haiway/opentelemetry/observability.py:128-134`, `903-910`,
`927`; `haiway/starlette/context.py:73-76`, `283-337`; `haiway/starlette/trace.py:8-40`;
`haiway/starlette/types.py:9-30`; `haiway/starlette/middleware.py:184-193`.

### FR-175 — Bridge token in reported output

**Statement:** The Claude Code agent MUST NOT let the bridge token of a run appear in any log record
it writes, any event it yields, or the message or `stderr` of any exception it raises, including
when Claude Code writes the token back on its standard output or standard error, as its `mcp_status`
control response does with the configured `headers.Authorization`.

**Rationale:** The token admits tool calls on the loopback port (FR-115), and Claude Code 2.1.346
echoes each server's configured `headers.Authorization` in its `mcp_status` control response
([R-42](#references)). draive sends no `mcp_status` (`src/draive/claude/launch.py:218`,
`src/draive/claude/process.py:233`), but Claude Code can echo the configuration it failed to load in
display text (`src/draive/claude/process.py:1095-1096`), and today's redaction covers only the
server and plugin error messages of the start event (`src/draive/claude/process.py:1090-1113`) and
the `stderr` tail (`src/draive/claude/process.py:966`; `src/draive/utils/_processes.py:155-173`).
FR-115 keeps the token out of logs, exception messages and the command line; this requirement
extends that to events and to output Claude Code echoes (D-100).

**Acceptance:**

1. Given a fake Claude Code that, for a run with tools, writes after its `initialize` response a
    `control_response` line holding the run's `draive` entry with its `headers.Authorization`, a
    start event whose MCP server error message holds the token, an assistant text holding the token
    and the token on standard error, and then exits with code 1, when the run is consumed with a
    handler capturing every log record, then neither the JSON form of any yielded event, nor any
    captured record, nor the message or `stderr` of the raised exception or of any exception in its
    `__cause__` chain contains the token.

**Source:** D-100; [R-42](#references); FR-115; `src/draive/claude/launch.py:218`, `246-254`;
`src/draive/claude/process.py:233`, `966`, `1090-1113`; `src/draive/utils/_processes.py:155-173`.

**Depends on:** FR-115, FR-116

### FR-176 — Nested unevaluated keywords (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time.

### FR-177 — Branching reference cycles (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time.

### FR-178 — `uniqueItems` (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time.

### FR-179 — `enum` size (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time; its constant (`MCP_SCHEMA_ENUM_LIMIT`) is removed.

### FR-180 — `type` array size (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time; its constant (`MCP_SCHEMA_TYPE_LIMIT`) is removed.

### FR-181 — Subschema width (withdrawn)

Withdrawn by D-105: the client validates nothing against the server's schemas, so the shape this
refused costs nothing at listing or call time; its constant (`MCP_SCHEMA_MEMBER_LIMIT`) is removed.

### FR-182 — `pattern` not evaluated (withdrawn)

Withdrawn by D-105: the client evaluates no keyword of the server's schemas; the parameters
translated for the model keep `pattern` (`tests/test_mcp_schema.py:677` at e006f4a).

### FR-183 — `patternProperties` not evaluated (withdrawn)

Withdrawn by D-105: the client evaluates no keyword of the server's schemas.

### FR-184 — Resource page cache limit

**Statement:** The client MUST keep at most `MCP_RESOURCE_PAGE_CACHE_LIMIT` (8) `resources/list`
results for reuse under FR-17, dropping the least recently stored result when storing another would
keep more.

**Rationale:** Cursors are the server's, so a server can make the client store a result for every
cursor it issues; the cap bounds what one client keeps (D-103).

**Acceptance:**

1. Given a server with 10 pages of one resource each, every result with `ttlMs` `60000`, when
    `resources_list` is called with a limit of 10 and no token, and then with a limit of 1 and no
    token, then the client keeps 8 results after the first call (observed through its private
    state), and the server receives 11 `resources/list` requests in all, the last one for the first
    page.

**Source:** D-103.

**Depends on:** FR-17

### FR-185 — Server name of a handler's protocol error

**Statement:** A server MUST set `server` to its own name on an `MCPProtocolError` with an empty
`server` that a handler raises inside its dispatch, before the error leaves the dispatch.

**Rationale:** Extension code reports protocol errors in the short form
`MCPProtocolError(code, message)` without knowing the server serving it ([Extensions](#extensions),
TDS-003); the dispatch knows it (D-104).

**Acceptance:**

1. Given a server named `"s"` with a private extension method `x/fail` raising
    `MCPProtocolError(-32602, "Unknown tool: x")`, when `x/fail` is dispatched, then the
    `MCPProtocolError` leaving the dispatch has `server` `"s"`, and the client receives error
    `-32602` with message `Unknown tool: x`.
1. Given the same method raising `MCPProtocolError(-32602, "Unknown tool: x", server="other")`, then
    the error leaving the dispatch has `server` `"other"`.

**Source:** D-104.

**Depends on:** FR-69

### FR-186 — Translated value limit

**Statement:** The client MUST skip, with the warning of FR-75, a tool whose `inputSchema`
translates into tool parameters holding more than `MCP_SCHEMA_VALUE_LIMIT` (65,536) values, counted
as the translation of FR-59 produces them: each subschema it translates counts its keywords (after
`oneOf` becomes `anyOf`, `const` a one-member `enum`, and a subschema with `properties` gains
`type`) other than `$ref`, `allOf`, `$comment`, `$defs`, `$id`, `$schema`, `definitions` and
`title`; each `properties` object counts its members, each `anyOf` and `prefixItems` array its
elements, and each value of `required`, `enum` and any other keyword that holds no subschema its
object members and array elements at every nesting level; a definition counts again wherever a
reference inlines it; each `allOf` branch, before it is combined, counts the keywords, the
`properties` members and the `required` names gathered from the subschema and the branches before
it; and every text, an object key or a string value, counts one more for every 64 characters of its
length, rounded down.

**Rationale:** Inlining repeats definitions, so the data they carry (`enum`, `default`, texts) grows
with every reference: before the limit, 500 properties referencing a 100,000-member `enum` took 3.09
s to list and 500 properties with a 1 MB description sent 500 M characters to the model (D-107). The
value and the text weight are D-108's. The translation counts as it produces and stops at the first
count past the limit (`src/draive/mcp/_schema.py:52-53`, `565-672` at e006f4a).

**Acceptance:**

1. Given the `inputSchema`
    `{"type": "object", "properties": {"p0": {"$ref": "#/$defs/E"}}, "$defs": {"E": {"enum": [0, 1, ..., n - 1]}}}`,
    which holds 4 + n values (`type`, `properties`, `p0`, `enum` and the n members), when n is
    65,532, then the tool is kept and `p0` has an `enum` of 65,532 members; when n is 65,533, then
    the tool is skipped with the warning of FR-75.
1. Given 500 properties each referencing a definition `{"enum": [0, 1, ..., 99999]}`, then the tool
    is skipped and its translation ends within 0.5 s (wall time, unit test of the translation).
1. Given an `inputSchema` whose root property references `D0`, where each of `D0` to `D5` is an
    object whose properties `a` and `b` both reference the next definition and `D6` is
    `{"type": "array", "default": [0, 1, ..., 1999]}`, then the tool is skipped.
1. Given 500 properties each referencing a definition `{"type": "string", "description": t}` with
    `t` a text of 1,000,000 characters, then the tool is skipped; so it is with `x-note` in place
    of `description`.
1. Given 200 properties each referencing an object definition whose one property name is a text of
    1,000,000 characters, then the tool is skipped.
1. Given an object schema with 20,000 keywords of no known meaning and an `allOf` of 1,000 empty
    branches, or with 100 properties and 900 empty branches, or with a `required` of 20,000 names
    and 1,000 branches `{"required": ["z"]}`, then the tool is skipped and its translation ends
    within 0.5 s (wall time, unit test of the translation; before D-107 it took up to 4.5 s and
    kept the tool).
1. Given properties `billing` and `shipping` referencing a definition `Address` that holds a
    property `country` referencing `Country`, a property `origin` referencing `Country`, and
    `Country` a string `enum` of 250 members, then the tool is kept and both `origin` and
    `shipping.country` hold the 250 members.

**Source:** D-107; D-108; `src/draive/mcp/types.py:83-86`, `src/draive/mcp/_schema.py:52-53`,
`565-672` and `tests/test_mcp_schema.py:491-644` at e006f4a.

**Depends on:** FR-59, FR-75

### FR-187 — Metric label of methods a server does not handle

**Statement:** A server MUST set the `mcp.method` attribute of the records of FR-73 to `unknown` for
a request whose method is not `subscriptions/listen`, has no core handler of the server and is no
method of an extension the server registered.

**Rationale:** Clients name any method they like; one label for every method the server does not
handle keeps the metric attributes to the methods it serves (D-109).

**Acceptance:**

1. Given a server, when a client sends `x/unknown`, then its `mcp.requests` record has `mcp.method`
    `unknown` and `mcp.outcome` `error`.
1. Given a server, when a client sends `tools/list` with cursor `x`, then its record has
    `mcp.method` `tools/list` and `mcp.outcome` `error`.
1. Given a server with a private extension registering the method `x/ext` (FR-69), when a client
    sends `x/ext`, then its record has `mcp.method` `x/ext`.
1. Given a server, when a client sends `subscriptions/listen`, then its record has `mcp.method`
    `subscriptions/listen`.

**Source:** D-109; `src/draive/mcp/server.py:359-375` and
`tests/test_mcp_server_handlers.py:1221-1252` at e006f4a.

**Depends on:** FR-73

### FR-188 — Log of a method a server does not handle

**Statement:** A server MUST log at info level, through `ctx.log_info` with its server name, the
name of each method FR-187 records as `unknown`, cut to its first 64 characters and quoted as a
Python string literal.

**Rationale:** The exact name stays available to an operator without entering a metric attribute
(D-109); cutting and quoting keep a client from writing long or forged log lines (FR-72).

**Acceptance:**

1. Given a server named `s`, when a client sends a method named with 64 `a` followed by `TAIL`, then
    one info record names `s` and holds `'` followed by the 64 `a` and `'`, no record holds `TAIL`,
    and the `mcp.requests` record has `mcp.method` `unknown`.

**Source:** D-109; `src/draive/mcp/server.py:374` at e006f4a.

**Depends on:** FR-72, FR-187

### FR-189 — Configured headers of the transport

**Statement:** `MCPClient.streamable_http` MUST raise haiway's `ValidationError` with path
`.headers[<name>]` and a message naming the header but not its value, before any request, when a
name in `headers` equals, ignoring case, `Content-Type`, `Accept`, `MCP-Protocol-Version`,
`Mcp-Method` or `Mcp-Name`, or starts, ignoring case, with `Mcp-Param-`.

**Rationale:** D-110: the transport sets these headers itself (FR-37, FR-38), so a configured one
could only be dropped or conflict; refusing it at construction tells the developer at once. Only the
name enters the error, because the value can be a credential (FR-124). The other setting checks of
`streamable_http` raise `ValueError` ([Settings](#settings)); this one raises `ValidationError` as
the user decided. The client checks the names with the transport's own rule
(`src/draive/mcp/client.py:335-341`, `src/draive/mcp/http.py:910-912`, `1426-1432` at e006f4a), the
one FR-122 applies to the headers of the authentication hook.

**Acceptance:**

1. Given `headers` holding one of `Content-Type`, `accept`, `MCP-Protocol-Version`, `mcp-method`,
    `Mcp-Name`, `Mcp-Param-Region` or `mcp-param-x` with the value `secret-value`, when
    `MCPClient.streamable_http(url="http://127.0.0.1/mcp", headers=...)` is called, then
    `ValidationError` is raised whose `path` joins to `.headers[<that name>]`, whose text contains
    `sets the header <that name> itself` and does not contain `secret-value`.
1. Given `headers={"Authorization": "Bearer x", "X-Mcp-Name": "y", "Mcp-Session": "z"}`, then
    `MCPClient.streamable_http` returns a client and raises nothing.

**Source:** D-110; `src/draive/mcp/client.py:335-341`, `src/draive/mcp/http.py:910-912`, `1426-1432`
and `tests/test_mcp_client_lifecycle.py:239-262` at e006f4a.

**Depends on:** FR-37, FR-38, FR-124

### FR-190 — Header deadline of the bridge

**Statement:** The tools bridge MUST close a connection that has not delivered the complete headers
of a request 10 s after the connection was made or after the response to its previous request
completed, whichever is later, with data arriving in that time not extending it.

**Rationale:** D-114, D-118 and D-120: the bridge caps no connections (FR-193), so this deadline is
what ends a connection that sends no request; uvicorn's keep-alive timeout ends a kept-alive
connection idle for 5 s, its default (`uvicorn/config.py:234`;
`uvicorn/protocols/http/h11_impl.py:74`, `321-330`, `363-371`), but it is not armed for a new
connection and arriving data unsets it (`h11_impl.py:98-112`, `178-182`), so a connection sending
nothing, or headers a byte at a time, would otherwise stay open for good
(`src/draive/claude/_bridge.py:31-35` at e006f4a). The bridge's `H11Protocol` subclass (D-119) arms
one timer when the connection is made and again when a response completes, keeps it while h11
reports the client's side `IDLE` (no complete request headers yet), cancels it when the client's
side leaves `IDLE` or the connection closes, and closes the transport when it fires
(`_bridge.py:187-222` at e006f4a). Claude Code sends each request at once over loopback, so 10 s
does not touch it.

**Acceptance:**

1. Given a running bridge with the header deadline lowered to 1 s, when 80 connections that send
    nothing and 4 that send `POST /mcp HTTP/1.1` and then a header one byte every 50 ms are opened,
    then the bridge closes each of the 84 within 3 s of its opening, and a POST of
    `server/discover` with the token after that is answered 200.
1. Given the header deadline lowered to 0.5 s and a connection whose `server/discover` with the
    token was answered 200 without `Connection: close`, when the client then sends nothing, or the
    start of a next request one header byte every 50 ms, then the bridge closes the connection
    within 3 s.
1. Given the header deadline lowered to 0.1 s and a tool that returns after 0.3 s, when it is called
    with the token, then the response is 200 with the tool's result.

**Source:** D-114; D-118; D-119; D-120; `src/draive/claude/_bridge.py:31-35`, `169-222` and
`tests/test_claude_tools.py:511-582`, `609-628` at e006f4a;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:74`, `98-112`, `178-182`,
`321-330`, `363-371`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:234`.

**Depends on:** FR-117

### FR-191 — Body deadline of the bridge

**Statement:** The tools bridge MUST answer with status 408, an empty body and `Connection: close` a
request for which its server's endpoint is still waiting for a part of the request body 10 s after
the bridge's application call for that request began, while setting no time bound on a call whose
body has arrived.

**Rationale:** D-114 and D-118: the endpoint holds a body in memory up to `message_limit` (FR-40),
and a body left unfinished would hold its connection and that memory
(`src/draive/claude/_bridge.py:28-31` at e006f4a). The bridge gives the endpoint a `receive` bounded
by the deadline, which returns `http.disconnect` when it expires; the endpoint answers nothing to a
disconnect (`src/draive/mcp/http.py:323-325` at e006f4a), so the bridge sends the 408 itself after
the endpoint returns (`_bridge.py:294-312`, `336-345`). Once the last body part has arrived,
`receive` is no longer bounded, so a tool call runs as long as it takes, bounded only by `grace` at
the run's exit (FR-117).

**Acceptance:**

1. Given the body deadline lowered to 0.2 s, when a POST to `/mcp` with the token declares
    `Content-Length: 1000` and sends 6 bytes of its body, then it is answered 408 with
    `Connection: close`, no earlier than 0.2 s after it was sent.
1. Given the body deadline lowered to 0.1 s and a tool that returns after 0.3 s, when it is called
    with the token, then the response is 200 with the tool's result.

**Source:** D-114; D-118; `src/draive/claude/_bridge.py:28-31`, `283-340`,
`src/draive/mcp/http.py:323-325` and `tests/test_claude_tools.py:585-627` at e006f4a.

**Depends on:** FR-117

### FR-192 — Connection close before the body

**Statement:** The tools bridge MUST send `Connection: close` with every response, its endpoint's or
its own, that starts before the application has received the last part of the request body.

**Rationale:** D-118: after an answer that left the body unread, uvicorn keeps the connection and
receives the rest of the body, discarding it, before it reads the next request
(`uvicorn/protocols/http/h11_impl.py:266-278`), so a client could go on sending and hold its
connection open as long as it sends. A response carrying `Connection: close` disables keep-alive in
h11 (`.venv/lib/python3.15/site-packages/h11/_connection.py:84-90`, `305-308`), and uvicorn closes
the connection after it (`h11_impl.py:523-526`). The answers concerned are those of steps 1 to 4 of
FR-138 (403, 405, 401, 500, 413), the 404 of FR-135 and the 408 of FR-191; a response sent after the
whole body arrived keeps the connection open for the next request. The bridge adds the header on the
way out (`src/draive/claude/_bridge.py:309-329` at e006f4a).

**Acceptance:**

1. Given a running bridge, when a POST to `/mcp` without `Authorization`, a POST to `/mcp` with
    `Authorization: Bearer wrong` and a POST to `/other` each declare `Content-Length: 8388608`,
    send 1,024 bytes of the body and go on sending 1,024 bytes every 10 ms, then they are answered
    401, 401 and 404, each with `Connection: close`, and the bridge closes each connection while
    its client is still sending.
1. Given a POST of `server/discover` with the token whose body is sent whole, then the response is
    200 without `Connection: close` and the connection stays open for a next request.

**Source:** D-118; D-120; `src/draive/claude/_bridge.py:283-340` and
`tests/test_claude_tools.py:331-372`, `479-509` at e006f4a;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:266-278`, `523-526`;
`.venv/lib/python3.15/site-packages/h11/_connection.py:84-90`, `305-308`.

**Depends on:** FR-117, FR-135

### FR-193 — No connection cap on the bridge

**Statement:** The tools bridge MUST NOT refuse a request on a connection it has accepted, with 503
or otherwise, because of the number of connections open to it.

**Rationale:** D-120: a cap counted every open connection, those that sent nothing included, so any
local process without the token could hold the cap's worth of idle connections, renewed at each
header deadline, and make every authorized tool call fail. The bridge passes no `limit_concurrency`,
whose default `None` turns uvicorn's 503 off
(`.venv/lib/python3.15/site-packages/uvicorn/config.py:229`,
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:233-239`;
`src/draive/claude/_bridge.py:136-152` at e006f4a). Connections are bounded in time by FR-190 to
FR-192, not in count; the exposure that remains, the file descriptors of the host process, is
accepted in [Failure modes](#failure-modes).

**Acceptance:**

1. Given a running bridge with the header deadline lowered to 1 s, when 80 connections that send
    nothing and 4 that send `POST /mcp HTTP/1.1` and then a header one byte every 50 ms are open,
    then a `tools/call` of a tool of the bridge with the token is answered 200 with a result whose
    `isError` is not `true`.
1. `rg -n "limit_concurrency" src/draive/claude` finds nothing.

**Source:** D-120; `src/draive/claude/_bridge.py:136-152` and `tests/test_claude_tools.py:511-556`
at e006f4a; `.venv/lib/python3.15/site-packages/uvicorn/config.py:229`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:233-239`.

**Depends on:** FR-117, FR-190

### FR-194 — Client session request timeout

**Statement:** The `MCPClientSession` that `MCPClient.__mcp_session__()` returns MUST carry
`request_timeout`, equal to the client's `request_timeout` setting in seconds, also when it is taken
before the client is entered.

**Rationale:** D-126 (TDS-002 D-66): `MCPSkillsClient` bounds its paged listings and directory reads
by the client's listing deadline (FR-19; TDS-002 FR-23, FR-64), and a wrapper takes its session
before its client enters; D-127 makes the attribute a requirement. The session holds the value the
client was constructed with (`src/draive/mcp/client.py:1218`, `1430`, `1438-1440` and
`src/draive/mcp/extensions.py:208-212` at fae116f).

**Acceptance:**

1. Given `MCPClient.streamable_http(url="http://127.0.0.1:9/mcp", request_timeout=7.5)`, not
    entered, then `client.__mcp_session__().request_timeout` equals `7.5`.

**Source:** D-126; D-127; `src/draive/mcp/client.py:1218`, `1430`, `1438-1440`,
`src/draive/mcp/extensions.py:208-212` and `tests/test_mcp_client_extensions.py:348-352` at fae116f.

**Depends on:** FR-19, FR-165

### NFR-1 — Strict typing

**Statement:** `src/draive/mcp/` MUST pass Pyright in strict mode without ignore comments, with
`Any` only in the JSON encoding and decoding functions and in the `**extra: Any` parameters the
protocols it implements require (`ToolsProvider.load`, the resource fetching, listing, uploading and
deleting protocols).

**Rationale:** Repository rule; the protocols fix those parameters
(`src/draive/tools/provider.py:19-36`, `src/draive/resources/types.py:329-362`).

**Acceptance:**

1. `make lint` passes and `rg -n "type: ignore|pyright: ignore" src/draive/mcp` finds nothing.
1. Every line `rg -n "\bAny\b" src/draive/mcp` finds is an import, a `**extra: Any` parameter or
    lies in a JSON encoding or decoding function.

**Source:** `AGENTS.md` Typing & Immutability; `src/draive/tools/provider.py:19-36`;
`src/draive/resources/types.py:329-362`.

### NFR-2 — No postponed annotations

**Statement:** Modules under `src/draive/mcp/` MUST NOT contain
`from __future__ import annotations`.

**Rationale:** It silently empties `State` fields.

**Acceptance:**

1. `rg -n "from __future__ import annotations" src/draive/mcp` finds nothing.

**Source:** D-5.

### NFR-3 — Non-blocking I/O

**Statement:** The implementation MUST perform all I/O through asyncio or haiway's asynchronous
clients, calling no blocking file, socket or process function on the event loop.

**Rationale:** Repository rule.

**Acceptance:**

1. A review of `src/draive/mcp/` finds no `subprocess`, `socket`, `open(` or `time.sleep` call.

**Source:** `AGENTS.md` Concurrency & Async.

### NFR-4 — Offline unit tests

**Statement:** The unit tests of `draive.mcp` MUST run without network access, connecting to
`MCPServer` applications in the test's own process over loopback or through an injected HTTP client
(FR-139).

**Rationale:** Repository rule.

**Acceptance:**

1. `make test` passes with network disabled.

**Source:** `AGENTS.md` Testing & CI.

**Depends on:** FR-139

### NFR-5 — No head-of-line blocking

**Statement:** Over one transport, a response MUST be delivered to its caller as soon as it is read,
independent of other in-flight requests.

**Rationale:** Requests on one connection are independent.

**Acceptance:**

1. Given a tool that sleeps 1 s and a tool that returns at once, called in that order through one
    client, then the second returns before the first.

**Source:** [R-2](#references), Statelessness.

### NFR-6 — Inline stream release

**Statement:** Each layer of `draive.mcp` that opens an HTTP response or an SSE stream (client JSON
and SSE responses, `MCPClient.listen`, server SSE responses) MUST release it in an inline
`try`/`finally` of the function that opened it, without a closing or task wrapper.

**Rationale:** Project rule (D-5): no closing or task wrapper; each layer releases its stream
itself.

**Acceptance:**

1. `rg -n "contextlib\.closing|\ba?closing\(" src/draive/mcp` finds nothing.
1. Given a `listen` context exited after the first notification, then the server observes the stream
    closed before `__aexit__` returns.
1. Given a test HTTP client counting open responses, when a request returns, raises or is cancelled,
    then no response stays open.

**Source:** D-5.

### NFR-7 — Type-specific helpers on the class

**Statement:** Public helpers specific to one type of `draive.mcp` MUST be class or static methods
of that type, with module-level functions kept private.

**Rationale:** Project rule (D-5).

**Acceptance:**

1. `rg -n "^(async )?def [^_]" src/draive/mcp` finds nothing.

**Source:** D-5.

## Security and failure modes

### Trust boundaries

| Boundary                       | Trusted side                                      | Untrusted input                                                                 | Controls                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Client ← server                | the draive application                            | every message, tool schema, annotation, content block, `requestState`, redirect | FR-2, FR-11, FR-19 (listing deadline), FR-29, FR-59 (arguments and `structuredContent` not checked against the server's schemas, which the server owns, D-105, C-16), FR-75, FR-76, FR-140 (no redirect followed), FR-184, FR-186 (translated values); decoding cost linear since haiway 0.73.1 (RQ-H-5, D-122, [Failure modes](#failure-modes))                                                                                                                                                                                                                                                                                                                                                                                    |
| Server ← client                | the draive application and its tools              | every message, header, argument, URI and bearer token                           | FR-2, FR-4, FR-7, FR-8, FR-40, FR-50, FR-51, FR-53, FR-111, FR-138 (order of the checks: authorization before the body is read, D-114); decoding cost linear since haiway 0.73.1 (RQ-H-5, D-122, [Failure modes](#failure-modes))                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Server ← browser               | —                                                 | requests from web pages (DNS rebinding)                                         | FR-40 (`Origin`); local binding is the deployer's (see below)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Client → authentication hook   | the application's hook                            | 401 and 403 challenges, passed to the hook unparsed                             | FR-122 (header ownership), FR-123 (bounded retries), FR-124 (no secret output)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Tools bridge ← local processes | the agent process and the Claude Code it launched | any connection to the loopback port                                             | FR-82 (loopback only), FR-115 (per-run token), FR-116 (token only in the `initialize` control request on Claude Code's standard input, in no file, C-14; same-user processes outside the sandbox are not kept out, A-6), FR-175 (token kept out of logs, events and errors, also when Claude Code echoes it), FR-118 (no sandbox allowance), FR-40 (`Origin`), FR-128 (no proxy between Claude Code and the bridge), FR-138 (body read only after the token is accepted), FR-190 and FR-191 (header and body deadlines), FR-192 (connection closed after an answer that leaves the body unread), FR-193 (no connection cap, D-120: connections bounded in time, not in count, accepted exposure in [Failure modes](#failure-modes)) |

`MCPServer.asgi` returns an application and binds no socket; binding to `127.0.0.1` for local use is
the responsibility of whoever runs it, and `docs/cookbooks/BasicMCP.md` says so (FR-84). The tools
bridge is the one place draive binds a socket (FR-82).

### Failure modes

| Failure                                                                                        | Detection                                                                                                                                                                                                                         | Behavior                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Caller observes                                                                                                                                                                           |
| ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Server unreachable                                                                             | connection error                                                                                                                                                                                                                  | request failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `MCPConnectionError` from entering or the request                                                                                                                                         |
| Server is legacy                                                                               | probe outcome                                                                                                                                                                                                                     | connections closed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | `MCPIncompatiblePeer` (FR-89)                                                                                                                                                             |
| Version mismatch                                                                               | `-32022`                                                                                                                                                                                                                          | no retry                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | `MCPIncompatiblePeer` (FR-9)                                                                                                                                                              |
| Server hangs                                                                                   | timeout                                                                                                                                                                                                                           | response closed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `MCPTimeout` (FR-20)                                                                                                                                                                      |
| Oversized response                                                                             | length check                                                                                                                                                                                                                      | request failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `MCPConnectionError` (FR-76)                                                                                                                                                              |
| Oversized request                                                                              | length check                                                                                                                                                                                                                      | 413                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `MCPHTTPError` with status 413 (FR-40, FR-89)                                                                                                                                             |
| Server rate-limits                                                                             | status 429                                                                                                                                                                                                                        | request failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `MCPHTTPError` with status 429 (FR-89)                                                                                                                                                    |
| Server redirects                                                                               | status 3xx                                                                                                                                                                                                                        | not followed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | `MCPHTTPError` with the status (FR-140)                                                                                                                                                   |
| Subscription stream silent                                                                     | read timeout                                                                                                                                                                                                                      | stream closed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | `MCPConnectionError` from the iterator (FR-141)                                                                                                                                           |
| Protocol violation in a result                                                                 | classification                                                                                                                                                                                                                    | request failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `MCPInvalidMessage` (FR-11, FR-29)                                                                                                                                                        |
| HTTP error without JSON-RPC body                                                               | status                                                                                                                                                                                                                            | request failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `MCPHTTPError` ([Exceptions](#exceptions))                                                                                                                                                |
| Request rejected (401, 403)                                                                    | status                                                                                                                                                                                                                            | hook asked, bounded retries                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | `MCPAuthenticationError`, or `MCPHTTPError` without a hook (FR-123)                                                                                                                       |
| Token rejected (server)                                                                        | `authorizing` returns `None`                                                                                                                                                                                                      | 401                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | client's hook decides, or the client fails (FR-111, FR-123)                                                                                                                               |
| Authorization hook raises                                                                      | server                                                                                                                                                                                                                            | 500, logged by type                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `MCPHTTPError` (FR-111)                                                                                                                                                                   |
| Endpoint without its serving state                                                             | serving check of FR-138 (the server missing from the host's `ServerContext`, or shadowed by another `MCPServer`, D-76)                                                                                                            | 503, error log naming the server                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `MCPHTTPError` with status 503 (FR-114)                                                                                                                                                   |
| Request before the host's lifespan started                                                     | haiway's `ContextMiddleware` (`context.py:233-266`)                                                                                                                                                                               | 500 from the host, the endpoint not reached                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | `MCPHTTPError` with status 500                                                                                                                                                            |
| Tool raises                                                                                    | handler                                                                                                                                                                                                                           | `isError` result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | model sees text per FR-49; client raises `ToolError` (FR-60)                                                                                                                              |
| Handler raises                                                                                 | server                                                                                                                                                                                                                            | `-32603`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | `MCPProtocolError` (FR-71)                                                                                                                                                                |
| Bridge cannot enter its server, bind or start                                                  | entering error, bind error, startup error or `SystemExit`                                                                                                                                                                         | run not launched, what was entered exited, socket closed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | `ClaudeCodeUnavailable` (FR-129)                                                                                                                                                          |
| Claude Code connects with `initialize`                                                         | FR-88 answer, Claude Code reports the server failed                                                                                                                                                                               | run fails                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | `ClaudeCodeUnavailable` (FR-92)                                                                                                                                                           |
| Claude Code sends a wrong token                                                                | FR-115                                                                                                                                                                                                                            | 401, Claude Code reports the connection failed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `ClaudeCodeUnavailable` (FR-92)                                                                                                                                                           |
| A task tool ignores cancellation at the bridge's exit                                          | the bridge's jobs runtime shutdown                                                                                                                                                                                                | the exit waits for the tool without a bound (`access.py:57-59`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | a late end of the run (FR-161)                                                                                                                                                            |
| Request without an accepted token (server with `authorization`)                                | step 3 of FR-138, from the headers                                                                                                                                                                                                | 401 before the body is read; the unread body is left to the host (D-114)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | `MCPHTTPError` with status 401, or the hook's retry (FR-111, FR-123)                                                                                                                      |
| Many connections to the bridge from a local process (accepted residual, D-120)                 | none: the bridge caps no connections (FR-193)                                                                                                                                                                                     | each connection holds a file descriptor of the host process and up to h11's 16 KiB buffer of incomplete request headers (`h11/_connection.py:69`, `485`; `uvicorn/protocols/http/h11_impl.py:60-64`) until the header deadline of FR-190, the body deadline of FR-191 or the `Connection: close` of FR-192 closes it, so the exposure is bounded in time, not in count; a flood renewed at each deadline can exhaust the descriptors of the host process (reported: under `ulimit -n 256`, 399 renewed idle connections, see [Unverified](#unverified)) | idle connections refuse no authorized request (FR-193); while the descriptors are exhausted, `open()` and subprocess spawns of the host process fail with `EMFILE`, until the flood stops |
| Bridge connection sends no complete request headers                                            | header deadline of FR-190                                                                                                                                                                                                         | connection closed 10 s after it was made or after its previous response                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | the connection is closed without an answer                                                                                                                                                |
| Bridge request body unfinished                                                                 | body deadline of FR-191                                                                                                                                                                                                           | 408 with `Connection: close` 10 s after the call began; the endpoint dispatches nothing                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | status 408                                                                                                                                                                                |
| Bridge answer before the body was received                                                     | FR-192                                                                                                                                                                                                                            | `Connection: close`, the connection closed after the answer                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | the answer, then the end of the connection                                                                                                                                                |
| Deeply nested or large request body                                                            | none: haiway validates it while the endpoint builds `MCPRequest` at step 9 of FR-138, after authorization (step 3, D-114), so only a client with an accepted token, or any client of a server without `authorization`, reaches it | work linear in the size of the body on the event loop since haiway 0.73.1 (D-122): 8,000 nesting levels decoded in about 1.6 ms, flat data about 0.03 s per MB (flat 2 MB arrays in 61 ms, per the brief of D-122); a nesting of about 35,000 levels or more is refused in about 2 ms and answered `-32600` (C-17)                                                                                                                                                                                                                                      | the sender gets its answer, or `-32600` for a nesting haiway refuses                                                                                                                      |
| Deeply nested or large notifications, listings or results from a hostile server                | none: haiway validates `MCPNotificationMessage` and every decoded protocol object (D-101)                                                                                                                                         | work linear in the size of the message on the event loop since haiway 0.73.1 (D-122); a nesting of about 35,000 levels or more is refused in about 2 ms (C-17)                                                                                                                                                                                                                                                                                                                                                                                          | `MCPInvalidMessage` for a nesting haiway refuses                                                                                                                                          |
| A message of a peer at `message_limit` (accepted residual, D-112)                              | not refused: within the limit                                                                                                                                                                                                     | linear work on the event loop: the JSON parse, haiway's decoding and, for a tool listing, the handling of each `inputSchema` (FR-75, FR-186); measured before D-112 about 9 s for an `inputSchema` of about 60 MB and 0.24 s for one of 6 MB, so roughly 2 to 3 s at 16 MiB (extrapolated, not measured at 16 MiB; measured with haiway 0.73.0 and not repeated with 0.73.1, which halves haiway's share for flat arrays, D-122)                                                                                                                        | every other task of the process waits for that time; no error                                                                                                                             |
| Hostile server sends many fresh pages at once                                                  | none: the deadline of FR-19 bounds time, not memory (D-103)                                                                                                                                                                       | the pages received within `request_timeout` are held, each up to `message_limit` bytes                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `MCPTimeout` at the deadline (FR-19)                                                                                                                                                      |
| Remote tool called with arguments failing its `inputSchema`                                    | none on the client (D-105)                                                                                                                                                                                                        | sent as the model produced them; the server validates them                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | the server's error result: `ToolError` with its text, which the model sees (FR-59, FR-60)                                                                                                 |
| Remote tool result whose `structuredContent` fails its `outputSchema`, or has none             | none on the client (D-105, C-16)                                                                                                                                                                                                  | passed through as received                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | an `ArtifactContent` of the `structuredContent`, or the converted content blocks (FR-59, FR-145)                                                                                          |
| `inputSchema` exceeding a schema limit once translated                                         | FR-75, FR-186                                                                                                                                                                                                                     | translation stopped at the first count past the limit                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | the tool is missing from `tools_fetch`, with the warning of FR-75                                                                                                                         |
| Root `anyOf` branches of an `inputSchema` declaring many properties (accepted residual, D-106) | not refused: bounded by FR-75 and FR-186                                                                                                                                                                                          | each property of a branch is compared, by deep equality, with the declarations of that name already merged, about the number of branches times the value limit, about 0.19 s measured at the limits (`src/draive/mcp/_schema.py:466-485` at e006f4a)                                                                                                                                                                                                                                                                                                    | the listing takes longer, up to that bound; no error                                                                                                                                      |

Since haiway 0.73.1 provides [RQ-H-5](#rq-h-5--linear-or-skipped-validation-of-json-values) (D-122),
the nesting depth of a message no longer stalls the event loop of a server or a client: its decoding
is linear in its size, and a message nested about 35,000 levels or more is refused in about 2 ms as
a type-mismatch `ValidationError`, not a `RecursionError`, which the endpoint answers `-32600` and
the client raises as `MCPInvalidMessage` (C-17, accepted by D-124). A server with `authorization`
answers a client without an accepted token before reading its body, and whether the host then
receives and discards the rest of that body or closes the connection is the host's: uvicorn's h11
protocol keeps the connection and discards the body (`uvicorn/protocols/http/h11_impl.py:266-278`),
while the tools bridge closes it (FR-192). With haiway 0.73.1 too, a message within `message_limit`
costs work linear in its size (D-112): an application connecting to an untrusted MCP server lowers
`MCPClient.streamable_http(message_limit=...)` to bound that cost. Since D-105 no cost grows with a
schema times the data checked against it: the client checks no data against a remote schema, and the
cost of translating one is bounded by FR-75 and FR-186 (D-106).

## Compatibility and migration

### Public API changes

| Before                                                                                                    | After                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Requirement                                                        |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `MCPClient.stdio(...)`                                                                                    | removed; stdio servers are unsupported, with no shim (D-4, D-20)                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | FR-85                                                              |
| `MCPClient.streamable_http(..., timeout, sse_read_timeout, terminate_on_close, ...)`                      | same name; `timeout`, `sse_read_timeout`, `terminate_on_close` removed; `request_timeout` `float \| None = None` becomes `float = 60.0`; `headers` `Mapping[str, Any] \| None` becomes `Mapping[str, str]`; `features` and `tags` take defaults instead of `None`; adds `authentication`, `authentication_retry_limit`, `message_limit`, `keep_alive_interval`, `extensions` (wrapper classes) and `http_client`; `url` is validated; redirects are no longer followed; a client is entered once (`src/draive/mcp/client.py:234-277`) | FR-20, FR-37, FR-122, FR-130, FR-139, FR-140, FR-172, FR-173       |
| `MCPClient.resource_upload`, `resource_delete` (`src/draive/mcp/client.py:456-470`)                       | kept; raise `NotImplementedError`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | FR-71                                                              |
| `MCPClient.identifier` (`src/draive/mcp/client.py:297`)                                                   | kept; now in the interface table                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | FR-62                                                              |
| `MCPClient.sse(...)`                                                                                      | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | FR-85                                                              |
| `MCPClient.__init__(identifier, *, session_manager, features, tags)` (`src/draive/mcp/client.py:288-295`) | private                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | FR-85                                                              |
| `MCPServer.run_stdio()`, `run(read_stream, write_stream, ...)`                                            | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | FR-85                                                              |
| `MCPServer.prepare_streamable_http_asgi(path, json_response, stateless)`                                  | `endpoint`, mounted by the caller with an exact `Route` in a haiway application listing the server among its disposables, and `asgi()`, a ready application                                                                                                                                                                                                                                                                                                                                                                           | FR-40, FR-41, FR-85, FR-111, FR-131, FR-133, FR-134                |
| `MCPServer.prepare_asgi(...)`                                                                             | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | FR-85                                                              |
| —                                                                                                         | `MCPServer(title=..., skills=..., tasks=..., authorization=..., allowed_origins=..., message_limit=..., observability=...)` and `asgi(disposables=..., jobs_store=...)`; the server is a haiway `Disposable`                                                                                                                                                                                                                                                                                                                          | [Interfaces](#mcpserver), FR-111, FR-131, FR-133, FR-153 to FR-156 |
| —                                                                                                         | protocol types, `MCPRequest`, `MCPServerAuthorization`, authentication types and exceptions exported from `draive.mcp`; the extension types stay private (D-72)                                                                                                                                                                                                                                                                                                                                                                       | [Interfaces](#interfaces)                                          |
| `MCPServer(disposables=...)` (`src/draive/mcp/server.py:90-93`)                                           | moved to `asgi(disposables=...)`, entered by its `ServerContext` (FR-133, D-93)                                                                                                                                                                                                                                                                                                                                                                                                                                                       | FR-133                                                             |
| `claude_code_agent(tools=...)` bridge over the relay and a Unix socket                                    | bridge over loopback HTTP with a per-run token, for runs with draive tools or skills; served by uvicorn (D-28, D-64)                                                                                                                                                                                                                                                                                                                                                                                                                  | FR-82, FR-115 to FR-120                                            |
| `CodexStdioMCPServer`, `CodexMCPServer`                                                                   | removed; `CodexConfig.mcp_servers` takes `CodexHTTPMCPServer` values                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | FR-125                                                             |
| `ClaudeCodeConfig.mcp_servers` with `command` entries                                                     | rejected with `ValidationError`; HTTP entries only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | FR-127                                                             |

There are no deprecation aliases (D-4). Applications that connect to stdio MCP servers through
`draive.mcp` lose that ability without replacement, and those that reach an MCP server through a
redirect now get `MCPHTTPError` and configure the final URL (FR-140); the documentation says so
(FR-84). Applications serving `MCPServer` list it among the disposables of their haiway
`ServerContext` and mount `endpoint` (FR-131, FR-114), one server per application (D-76). Data
stored by applications is not affected: draive keeps no MCP state on disk.

### Inventory and migration

| Item                                                                                                                                                        | Current use                                                                                                 | Migration                                                                      | Requirement                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------- |
| `pyproject.toml:46`, `uv.lock`                                                                                                                              | `mcp` extra pulls `mcp~=2.3`, `httpx2~=2.18`                                                                | drop `mcp`; extra per D-11, D-28 and D-105                                     | FR-80                         |
| `src/draive/mcp/__init__.py:1-15`                                                                                                                           | guard on `import mcp`, three exports                                                                        | guard on the extra's dependencies; new exports                                 | FR-81                         |
| `src/draive/mcp/client.py`, `server.py`                                                                                                                     | SDK-based, with stdio and SSE                                                                               | rewritten as the components above, HTTP only                                   | all                           |
| `src/draive/claude/tools.py:101-318`                                                                                                                        | `MCPServer` over a Unix socket and SDK framing                                                              | HTTP listener, token, lifecycle                                                | FR-82, FR-115, FR-117, FR-119 |
| `src/draive/claude/_mcp_relay.py`                                                                                                                           | stdio relay Claude Code starts                                                                              | deleted                                                                        | FR-119                        |
| `src/draive/claude/launch.py:607-659`, `869-881`                                                                                                            | `draive` stdio entry; no protocol pins (the only MCP variable is `CLAUDE_CODE_MCP_ALLOWLIST_ENV`, line 624) | HTTP entry with header; negotiation pins; loopback proxy bypass                | FR-90, FR-116, FR-128         |
| `src/draive/claude/agent.py:984-991`                                                                                                                        | unconnected tools server check                                                                              | message names the prerequisites                                                | FR-92                         |
| `tests/test_mcp_client_lifecycle.py`                                                                                                                        | fake SDK session managers                                                                                   | in-process HTTP server; same behaviors                                         | FR-83                         |
| `tests/test_mcp_pagination.py`, `test_mcp_tools.py`                                                                                                         | `client._session` stubs                                                                                     | in-process HTTP test server                                                    | FR-83, FR-19, FR-59           |
| `tests/test_mcp_resource_*.py` (3 files)                                                                                                                    | `mcp.types`, `clients._resources`, `MCPClient.stdio(command="true")` as a constructor                       | new types; `MCPClient.streamable_http`                                         | FR-83, FR-62                  |
| `tests/test_mcp_server_*.py` (3 files)                                                                                                                      | `server._server._request_handlers`, `prepare_asgi`                                                          | requests to the in-process application                                         | FR-83, FR-48 to FR-57         |
| `tests/test_tools_toolbox_tool_error.py:150-172`                                                                                                            | `MCPServer._tool_handlers`                                                                                  | `tools/call` to the in-process application                                     | FR-83, FR-49                  |
| `tests/test_claude_tools.py`                                                                                                                                | `MCPClient.stdio` through the relay (lines 114, 165, 252, 386)                                              | `MCPClient.streamable_http` with the token                                     | FR-83, FR-115                 |
| `tests/test_claude_agent.py:221-230`, `tests/test_claude_launch.py:1447-1522`, `tests/test_claude_connectors.py:197-206`, `tests/_claude_cli.py:206`, `233` | stdio `draive` entry and a fake CLI reading it                                                              | HTTP entry; the fake CLI POSTs to the bridge                                   | FR-83, FR-116                 |
| `tests/_codex_mcp_server.py`, `tests/test_codex_live.py:579-640`                                                                                            | stdlib stdio server for Codex, configured natively                                                          | deleted with the two stdio-only tests                                          | FR-113                        |
| `src/draive/codex/config.py:68-74`, `393-470`, `533-561`, `__init__.py:8`, `15`, `73`, `92`                                                                 | stdio server type, union and secrets                                                                        | removed; bearer-token handling kept                                            | FR-125                        |
| `tests/test_codex_mcp_servers.py`, `tests/test_codex_sandbox_live.py:321-335`, `docs/guides/Codex.md:548-618`                                               | stdio servers and their secrets                                                                             | deleted or moved to HTTP servers                                               | FR-126                        |
| `src/draive/claude/config.py:682-684`, `772-774` and the Claude tests with `command` entries                                                                | unvalidated entries, stdio examples                                                                         | validation; HTTP entries                                                       | FR-127                        |
| `docs/cookbooks/BasicMCP.md`, `mkdocs.yml:126`                                                                                                              | old API with stdio and SSE                                                                                  | new API, HTTP only, authentication and authorization hooks, local binding note | FR-84                         |
| `docs/guides/ClaudeCode.md`, `docs/getting-started/installation.md:64`, `README.md:213`                                                                     | relay and `draive[mcp]` mentions                                                                            | HTTP bridge, prerequisites, extra contents                                     | FR-84, FR-91                  |
| `skills/draive/references/providers-and-data.md:131-181`                                                                                                    | relay and old API                                                                                           | new API                                                                        | FR-84                         |
| `AGENTS.md:35`                                                                                                                                              | package line                                                                                                | new modules                                                                    | FR-84                         |

The Codex integration does not use `draive.mcp`: draive tools reach Codex as dynamic tools
(`src/draive/codex/runtime.py:474-481`), and `CodexConfig.mcp_servers` is Codex's own configuration,
HTTP only after FR-125, with bearer tokens passed as `DRAIVE_MCP_<index>_TOKEN` variables that
commands never inherit (`src/draive/codex/config.py:29`, `53-54`, `537-561`;
`src/draive/codex/runtime.py:1068-1086`). No draive path serves tools to Codex over MCP, so D-6
breaks no draive feature there; a user who configures a `CodexHTTPMCPServer` pointing at a draive
`MCPServer` gets a failed server, since codex-cli 0.173.0 and 0.177.0 send `initialize` by default
and nothing else after an error answer ([R-39](#references), [R-43](#references)); only the
under-development feature `features.mcp_2026_07_28` of 0.177.0 makes it send `server/discover`, and
draive enables no under-development Codex feature (D-99); `docs/guides/Codex.md` says so (FR-84).
MCP servers that Claude Code plugins, subagents or project settings bring are Claude Code's own
configuration, whose entries draive does not read: it checks only the names of
`ClaudeCodeConfig.mcp_servers` (`src/draive/claude/launch.py:834-841`), and an allowlist of
connectors drops those servers without reading them (`src/draive/claude/config.py:391-396`); D-27
names only `ClaudeCodeConfig.mcp_servers`, so they are out of scope, and FR-127 checks user entries
only (D-38).

### Rollout and rollback

The change ships as one pre-release change on `feature/mcp-rewrite` (D-4). Rollback is reverting it;
no data migration exists in either direction.

## Coverage

Columns: **N** normal path; **In** input classes (empty, bounds, malformed, duplicate, wrong type);
**Err** errors and failures; **Conc** concurrency and ordering; **Int** interruption, crash and
restart; **St** states and transitions; **Lim** limits and capacity; **Sec** security; **Cfg**
configuration; **Obs** observability; **Mig** compatibility and migration; **Life** resource
lifecycle. "I" refers to [Interfaces](#interfaces), "DM" to [Data model](#data-model).

| Row                              | N                                                            | In                                                                                                                                                                     | Err                                                                                   | Conc                                                                                     | Int                                                                                          | St                                            | Lim                                                                                                                                                                                         | Sec                                                                                                                                                                    | Cfg                                                                                                                                                                                                             | Obs                                                                                                                                  | Mig                                                                                       | Life                                                                                  |
| -------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Message codec                    | FR-1                                                         | FR-2, FR-4                                                                                                                                                             | FR-2, FR-138                                                                          | N/A: pure function                                                                       | N/A: holds no state                                                                          | N/A: stateless                                | FR-40, FR-76; RQ-H-5 (validation cost, provided by haiway 0.73.1, D-122)                                                                                                                    | FR-72                                                                                                                                                                  | FR-40, FR-76 (`message_limit`)                                                                                                                                                                                  | FR-72                                                                                                                                | FR-83                                                                                     | N/A: allocates nothing                                                                |
| Request metadata and versions    | FR-6                                                         | FR-7, FR-8                                                                                                                                                             | FR-7, FR-8, FR-9, FR-88, FR-138 (step 9 order, D-121)                                 | N/A: per request                                                                         | N/A: per request                                                                             | N/A: stateless by R-2                         | N/A: fixed size                                                                                                                                                                             | FR-14                                                                                                                                                                  | N/A: version is a constant                                                                                                                                                                                      | FR-72                                                                                                                                | FR-88, FR-89                                                                              | N/A: allocates nothing                                                                |
| `server/discover` and entering   | FR-12, FR-13                                                 | FR-13, FR-130                                                                                                                                                          | FR-9, FR-13, FR-89, FR-140                                                            | FR-3 (first request)                                                                     | FR-13, DM client state                                                                       | DM client state                               | FR-20                                                                                                                                                                                       | FR-10 (self-reported, display only), FR-140                                                                                                                            | FR-16, FR-130                                                                                                                                                                                                   | FR-72, FR-73                                                                                                                         | FR-85                                                                                     | DM client state, FR-139                                                               |
| `tools/list` (server)            | FR-48                                                        | FR-18                                                                                                                                                                  | FR-71, FR-147                                                                         | N/A: read-only over a fixed toolbox                                                      | FR-22                                                                                        | N/A: tools fixed per server                   | FR-18 (single page)                                                                                                                                                                         | FR-111                                                                                                                                                                 | FR-16                                                                                                                                                                                                           | FR-72, FR-73                                                                                                                         | FR-83                                                                                     | N/A: allocates nothing beyond the response                                            |
| `tools/call` (server)            | FR-61, FR-52                                                 | FR-50, FR-51                                                                                                                                                           | FR-49, FR-147                                                                         | NFR-5                                                                                    | FR-22, FR-114                                                                                | N/A: no call state                            | FR-40                                                                                                                                                                                       | FR-49, FR-72, FR-111                                                                                                                                                   | N/A: no setting                                                                                                                                                                                                 | FR-72, FR-73                                                                                                                         | FR-83                                                                                     | FR-67, FR-137                                                                         |
| Tools (client)                   | FR-59, FR-60, FR-61, FR-145                                  | FR-38, FR-59, FR-75, FR-186                                                                                                                                            | FR-11, FR-19 (listing deadline), FR-29, FR-59, FR-60                                  | FR-3, NFR-5                                                                              | FR-21                                                                                        | FR-17                                         | FR-19, FR-28, FR-75, FR-76, FR-186                                                                                                                                                          | FR-59 (server schemas not checked, D-105, C-16), FR-75, FR-186; RQ-H-5 (decoding cost, provided by haiway 0.73.1, D-122)                                               | FR-20; the schema limits are constants (FR-75, FR-186)                                                                                                                                                          | FR-72, FR-73                                                                                                                         | FR-83                                                                                     | FR-17 (cache dropped on exit), FR-152                                                 |
| Remote tool schema translation   | FR-59, FR-75, FR-186                                         | FR-59 (local references only; data values and property names are no references, D-113; D-133, D-134), FR-75, FR-186 (at and beyond each limit)                         | FR-59, FR-75 (skipped with a warning)                                                 | N/A: computed per listing, no shared state                                               | N/A: a pure translation at listing time                                                      | N/A: stateless                                | FR-75, FR-186; the root `anyOf` residual in [Failure modes](#failure-modes) (D-106)                                                                                                         | FR-59 (no network reference dereferenced), FR-75, FR-186; arguments and `structuredContent` not checked (D-105, C-16)                                                  | [Settings](#settings) (constants)                                                                                                                                                                               | FR-75 (warning naming the tool)                                                                                                      | FR-59 (tools of any `$schema` dialect kept, D-105)                                        | N/A: holds no resource                                                                |
| Collisions (`MCPClients`)        | FR-63                                                        | FR-63                                                                                                                                                                  | FR-63                                                                                 | N/A: computed per fetch                                                                  | N/A: no state                                                                                | N/A: computed per fetch, no state             | N/A: no limit                                                                                                                                                                               | N/A: names only                                                                                                                                                        | N/A: no setting                                                                                                                                                                                                 | FR-72                                                                                                                                | FR-63                                                                                     | N/A: allocates nothing                                                                |
| Resources (server)               | FR-53, FR-54                                                 | FR-18, FR-53                                                                                                                                                           | FR-15, FR-53, FR-147                                                                  | NFR-5                                                                                    | FR-22                                                                                        | N/A: fixed per server                         | FR-40                                                                                                                                                                                       | FR-53 (exact or template match only)                                                                                                                                   | FR-16                                                                                                                                                                                                           | FR-72, FR-73                                                                                                                         | FR-83                                                                                     | FR-131 (skill entries in the serving state)                                           |
| Resources (client)               | FR-62                                                        | FR-143                                                                                                                                                                 | FR-19 (listing deadline), FR-71, FR-143                                               | FR-62                                                                                    | FR-21                                                                                        | FR-17                                         | FR-19, FR-76, FR-184                                                                                                                                                                        | FR-62 (URIs scoped to the client)                                                                                                                                      | N/A: no setting; the cache limit is a constant (FR-184)                                                                                                                                                         | FR-72, FR-73                                                                                                                         | FR-83                                                                                     | FR-17, FR-184                                                                         |
| Subscriptions                    | FR-25, FR-27                                                 | FR-26, FR-167                                                                                                                                                          | FR-27, FR-141, FR-167                                                                 | FR-25 (acknowledgement first, then result, then cancellation)                            | FR-27, FR-141, FR-142; a draive server holds no stream (FR-25)                               | DM subscription state (client)                | FR-141 (client read timeout); N/A on the server: the stream ends at once                                                                                                                    | N/A: carries no data beyond notification types                                                                                                                         | FR-141 (`keep_alive_interval`)                                                                                                                                                                                  | FR-72                                                                                                                                | N/A: new                                                                                  | FR-27, NFR-6; the server releases its stream in the same response (FR-25)             |
| Cancellation                     | FR-21, FR-22                                                 | FR-23                                                                                                                                                                  | FR-23                                                                                 | FR-22 (race with completion)                                                             | N/A: is the interruption                                                                     | N/A: no state of its own                      | N/A: one close per request                                                                                                                                                                  | N/A: affects only the sender's requests                                                                                                                                | N/A: no setting                                                                                                                                                                                                 | FR-73 (`cancelled`)                                                                                                                  | N/A: new                                                                                  | FR-22                                                                                 |
| Progress                         | FR-24, FR-144                                                | FR-144                                                                                                                                                                 | N/A: never sent                                                                       | N/A: never sent                                                                          | N/A: never sent                                                                              | N/A: none (D-19)                              | N/A: none                                                                                                                                                                                   | N/A: none                                                                                                                                                              | N/A: none                                                                                                                                                                                                       | N/A: none                                                                                                                            | N/A: new                                                                                  | N/A: allocates nothing                                                                |
| MRTR                             | FR-28                                                        | FR-29                                                                                                                                                                  | FR-28, FR-29                                                                          | FR-28 (new ID)                                                                           | FR-21                                                                                        | N/A: state travels in `requestState`          | FR-28 (constant limit 8)                                                                                                                                                                    | FR-29                                                                                                                                                                  | N/A: the limit is a constant (D-75)                                                                                                                                                                             | FR-72                                                                                                                                | N/A: new                                                                                  | N/A: allocates nothing                                                                |
| HTTP client transport            | FR-37, FR-139                                                | FR-37, FR-38, FR-130, FR-189 (configured transport header names)                                                                                                       | FR-89, FR-123, FR-140                                                                 | NFR-5                                                                                    | FR-20, FR-21, FR-39, FR-141                                                                  | DM client state, FR-172                       | FR-76 (default 16 MiB; linear cost of a message at the limit in [Failure modes](#failure-modes), D-112), FR-141                                                                             | FR-122, FR-124, FR-140, FR-189                                                                                                                                         | I (`streamable_http`), FR-139, FR-141 (`keep_alive_interval`)                                                                                                                                                   | FR-72, FR-73                                                                                                                         | FR-85, FR-140, FR-172                                                                     | DM client state (`closing`, `exited`), FR-139, NFR-6                                  |
| HTTP server transport            | FR-41, FR-134                                                | FR-2, FR-4, FR-40, FR-138                                                                                                                                              | FR-40, FR-114, FR-138                                                                 | NFR-5                                                                                    | FR-22, FR-114                                                                                | DM serving state                              | FR-40; RQ-H-5 (decoding cost, provided by haiway 0.73.1, D-122)                                                                                                                             | FR-40, FR-111, FR-138 (authorization before the body is read, D-114); RQ-H-5 (decoding cost for clients holding an accepted token, provided by haiway 0.73.1, D-122)   | FR-40, FR-111 (`authorization`), I (`allowed_origins`)                                                                                                                                                          | FR-72, FR-73, FR-137, FR-174 (the server's `observability` when given, else the host's), FR-187, FR-188 (methods it does not handle) | FR-42, FR-85                                                                              | FR-137 (scope per request), NFR-6                                                     |
| Server disposable and endpoint   | FR-131, FR-133, FR-137, FR-174                               | FR-134 (any path)                                                                                                                                                      | FR-114, FR-131 (skill preparation fails)                                              | N/A: the server keeps no state between enterings (FR-131); concurrent requests are NFR-5 | FR-131 (entries go with the serving state); host shutdown bounds requests (D-77)             | DM serving state                              | N/A: one serving state per entering                                                                                                                                                         | FR-114 (shadowed server refused, D-76), FR-137                                                                                                                         | I (`observability`; `disposables` and `jobs_store` of `asgi()`), FR-133, FR-174                                                                                                                                 | FR-114 (error log), FR-137, FR-174 (the server's `observability` when given, else the host's)                                        | FR-84 (mounting guidance, two places of records, trace continuation, scope names), FR-133 | FR-131 (serving state per entering), FR-133 (`ServerContext` owns the disposables)    |
| Server authorization hook        | FR-111                                                       | FR-111 (missing, malformed header; invalid `challenge`)                                                                                                                | FR-111 (raises)                                                                       | N/A: called per request, no shared state                                                 | N/A: per request                                                                             | N/A: stateless                                | N/A: no limit                                                                                                                                                                               | FR-111, FR-138 (its place: from the headers, before the body is read, D-114)                                                                                           | FR-111 (`authorization`, `challenge`)                                                                                                                                                                           | FR-111 (logged by type), FR-174 (through the server's `observability` when given)                                                    | N/A: new                                                                                  | N/A: owns nothing                                                                     |
| Client authentication hook       | FR-122, FR-123                                               | FR-122 (colliding or transport header names)                                                                                                                           | FR-122 (hook raises), FR-123 (declined, exhausted)                                    | I (hook called concurrently; the application serializes)                                 | FR-123 (resend after 401 or 403, same ID)                                                    | N/A: the client keeps no authentication state | FR-123 (`authentication_retry_limit`, default 1); FR-20 (the deadline covers the hook, D-111)                                                                                               | FR-124, FR-140                                                                                                                                                         | I (`authentication`)                                                                                                                                                                                            | FR-124 (no values in logs or metrics)                                                                                                | N/A: new                                                                                  | I (the application owns the hook)                                                     |
| Server extensions                | FR-66, FR-69, FR-70, FR-153, FR-156, FR-162 to FR-164        | FR-65                                                                                                                                                                  | FR-14, FR-87, FR-147, FR-167, FR-185                                                  | NFR-5                                                                                    | FR-22                                                                                        | N/A: stateless per request                    | N/A: no own limit                                                                                                                                                                           | FR-67 (capabilities per request); private seam (D-72)                                                                                                                  | FR-66                                                                                                                                                                                                           | FR-72, FR-73                                                                                                                         | N/A: new                                                                                  | I (extension states live with the server)                                             |
| Skills plug-in (server)          | FR-53, FR-54, FR-153                                         | FR-154                                                                                                                                                                 | FR-129, FR-131, FR-154                                                                | N/A: entries fixed per serving state (TDS-002 FR-17)                                     | FR-131 (entries go with the serving state)                                                   | DM serving state                              | N/A: size limits are TDS-002 FR-13                                                                                                                                                          | FR-53 (exact match only), FR-154                                                                                                                                       | I (`skills`)                                                                                                                                                                                                    | N/A: logging of skill failures is TDS-002 FR-16                                                                                      | FR-82 (the bridge serves skills), FR-116                                                  | FR-131 (entries prepared on entering, dropped with the serving state)                 |
| Tasks plug-in (server)           | FR-131, FR-156, FR-159                                       | FR-155                                                                                                                                                                 | FR-155, FR-164                                                                        | FR-137 (`Jobs.spawn` on the host's runtime); claims are TDS-003's                        | FR-164 (cancellation propagates); restarts and runtime exit are the host's and TDS-003 FR-23 | DM serving state                              | N/A: the jobs concurrency is the host's (D-69)                                                                                                                                              | FR-155 (key length), FR-162                                                                                                                                            | [Settings](#settings) (`poll_interval`; `jobs_store` of `asgi()`), FR-155                                                                                                                                       | N/A: task runs record through the host's observability (D-69), specified by TDS-003 FR-56, which depends on TDS-003 RQ-H-4 (D-94)    | FR-87 (non-declaring clients), FR-160                                                     | FR-133 and FR-161 (the host owns the jobs runtime); jobs owned by the store (TDS-003) |
| Client extensions                | FR-68, FR-86, FR-146, FR-165, FR-166, FR-171, FR-173, FR-194 | FR-65, FR-173 (two classes of one identifier)                                                                                                                          | FR-11, FR-150, FR-166 (`ToolError`, `MCPInvalidMessage` for an invalid result; D-105) | NFR-5                                                                                    | FR-21                                                                                        | N/A: no state beyond the client's             | N/A: no own limit                                                                                                                                                                           | N/A: run in the client's trust domain                                                                                                                                  | FR-68, FR-173                                                                                                                                                                                                   | FR-72                                                                                                                                | N/A: new                                                                                  | I (session valid until exit)                                                          |
| `MCPClients`                     | FR-62, FR-63                                                 | I (duplicate identifiers)                                                                                                                                              | I (failed entering releases)                                                          | I (concurrent entering)                                                                  | I (failed entering releases)                                                                 | DM client state                               | N/A: no limit of its own                                                                                                                                                                    | N/A: as each client                                                                                                                                                    | N/A: no setting of its own                                                                                                                                                                                      | FR-72                                                                                                                                | FR-83                                                                                     | I (enters and exits its clients)                                                      |
| Capabilities                     | FR-57, FR-78, FR-148                                         | N/A: fixed by configuration                                                                                                                                            | N/A: no failure path                                                                  | N/A: computed per request                                                                | N/A: no state                                                                                | N/A: no state                                 | N/A: fixed size                                                                                                                                                                             | FR-78, FR-148                                                                                                                                                          | FR-57                                                                                                                                                                                                           | N/A: nothing to report                                                                                                               | FR-78, FR-148                                                                             | N/A: allocates nothing                                                                |
| Tools bridge                     | FR-82, FR-116, FR-135, FR-160, FR-161                        | FR-115 (missing or wrong token), FR-135 (other paths), FR-117 (upgrade requests answered as plain HTTP), FR-190 (incomplete request headers), FR-191 (unfinished body) | FR-92, FR-129, FR-191 (408)                                                           | FR-136 (each call in a copy of the host context); FR-193 (no connection cap, D-120)      | FR-117 (grace, then cancellation), FR-129, FR-161                                            | DM serving state                              | FR-40 (`message_limit`), FR-190 and FR-191 (10 s deadlines), FR-192, FR-193 (no connection cap: bounded in time, not in count, accepted residual in [Failure modes](#failure-modes), D-120) | FR-82, FR-115, FR-116, FR-118, FR-128, FR-175, FR-190 to FR-193, A-6, FR-136 and FR-161 (tools see the agent's jobs runtime, the bridge's holds only its tasks, D-129) | FR-90, FR-91, FR-128, FR-149 (no version check); FR-90 and FR-128 also in the settings' `env` (D-117), not in settings Claude Code loads through `setting_sources` (FR-84); the deadlines are constants (D-118) | FR-92, FR-120, FR-136, FR-175 (logging configuration untouched, no access records, D-116)                                            | FR-82, FR-84, FR-119, FR-160 (after TDS-003 FR-61)                                        | FR-117, FR-119, FR-120, FR-161, FR-190 and FR-192 (connections closed)                |
| Native MCP entries of the agents | FR-125, FR-127                                               | FR-127 (`command`, missing or `stdio` type)                                                                                                                            | FR-127                                                                                | N/A: run by Codex or Claude Code                                                         | N/A: run by Codex or Claude Code                                                             | N/A: configuration only                       | N/A: no limit                                                                                                                                                                               | FR-125 (`DRAIVE_MCP_*` kept for tokens)                                                                                                                                | FR-125, FR-127                                                                                                                                                                                                  | N/A: configuration only                                                                                                              | FR-125, FR-126, FR-127                                                                    | N/A: owned by the agent process                                                       |
| Codex live fixture               | FR-113                                                       | N/A: deleted                                                                                                                                                           | N/A: deleted                                                                          | N/A: deleted                                                                             | N/A: deleted                                                                                 | N/A: deleted                                  | N/A: deleted                                                                                                                                                                                | N/A: deleted                                                                                                                                                           | N/A: deleted                                                                                                                                                                                                    | N/A: deleted                                                                                                                         | FR-113                                                                                    | N/A: deleted                                                                          |
| Packaging, docs and code rules   | FR-80, FR-81, FR-84, NFR-1 to NFR-3, NFR-6, NFR-7            | N/A: no input                                                                                                                                                          | FR-81                                                                                 | N/A: build time                                                                          | N/A: build time                                                                              | N/A: no state                                 | N/A: no limit                                                                                                                                                                               | N/A: no runtime boundary                                                                                                                                               | FR-80                                                                                                                                                                                                           | N/A: build time                                                                                                                      | FR-84, FR-85                                                                              | NFR-6                                                                                 |

## Open questions

[OQ-1](#oq-1--protocol-eras-per-side) to [OQ-30](#oq-30--subscriptions-requested-after-closing) are
resolved and kept as asked; OQ-5, OQ-20 and OQ-25 are superseded or moot through D-34.
[OQ-31](#oq-31--keep-alive-interval-of-the-client) to
[OQ-33](#oq-33--bound-of-the-wait-of-close_subscriptions), raised in round 6, are resolved by D-54
to D-56. [OQ-34](#oq-34--listing-of-the-result-conversion), raised in round 10, is resolved by D-67.
[OQ-35](#oq-35--settings-only-the-convenience-application-uses), raised in round 12, is resolved by
D-92, with the main agent's triage D-93. [OQ-36](#oq-36--recursion-through-patternproperties),
raised in round 15, is closed as moot by D-105. [OQ-37](#oq-37--nesting-depth-haiway-refuses),
raised in round 20, is resolved by D-124. No question is open.

### OQ-1 — Protocol eras per side

**Resolved** by [D-6](#decisions) on 2026-12-07. The question as asked:

- **Header:** Eras
- **Question:** Should draive's MCP client and server speak only the stateless 2026-07-28 protocol,
    or also the legacy handshake-based revisions (2025-11-25 and earlier, with the deprecated
    HTTP+SSE transport as the last fallback)?
- **Why it matters:** Blocks FR-8, FR-9, FR-13, FR-42, FR-44 to FR-47 and FR-85. Revision 2026-07-28
    breaks the wire format: a modern-only client fails against a legacy server, and a modern-only
    server fails against a legacy client ([R-3](#references), Compatibility Matrix). The only
    consumer of `MCPServer` is Claude Code through the tools bridge
    (`src/draive/claude/tools.py:136`), and `MCPClient`'s cookbook example connects to the reference
    filesystem server (`docs/cookbooks/BasicMCP.md:24`). Dual-era support adds the `initialize`
    lifecycle, sessions and server-initiated requests of 2025-11-25 as a second protocol engine; the
    2025-11-25 lifecycle, transport and utility pages are grounded in round 2 if chosen.
- **Options:**
    - **Dual-era both sides** — the client probes and falls back to `initialize` on stdio and
        Streamable HTTP; the server also answers `initialize` with legacy semantics per stream or
        session; HTTP+SSE dropped on both sides; every Claude Code configuration keeps working.
    - **Dual-era client, modern server** — the client probes and falls back as above; the server
        answers only modern requests and rejects `initialize` naming its supported versions; the
        Claude Code launch pins `MCP_PROTOCOL_NEGOTIATION=auto`, overriding a user's `legacy` passed
        through `inherit_env`; Claude Code runs on the v1 runtime or older than 2.1.292 cannot use
        draive tools.
    - **Dual-era client with HTTP+SSE** — as the previous option, plus the client's HTTP+SSE fallback
        for 2024-11-05 servers.
    - **Modern only, both sides** — one protocol engine; servers on MCP TypeScript SDK 1.x and legacy
        clients cannot be used.
- **Recommendation:** none for the whole question. The facts favor a dual-era client: Claude Code's
    documentation says the MCP TypeScript SDK 1.x runtime predates revision 2026-07-28
    ([R-23](#references), MCP client runtimes), so servers built on it speak only legacy revisions.
    They do not settle the server side: draive launches Claude Code with an allowlisted environment
    (`src/draive/claude/launch.py:82-99`), so it can pin the negotiation, and it declares no minimum
    Claude Code version (no such check found in `src/draive/claude/`), so older or v1-runtime Claude
    Code would still send `initialize`.

### OQ-2 — Elicitation and server input requests

**Resolved** by [D-7](#decisions) on 2026-12-07. The question as asked:

- **Header:** Elicitation
- **Question:** Should draive support elicitation (a server asking the user for input mid-request,
    through input-required results) on the client side, on the server side, or not at all?
- **Why it matters:** Blocks FR-28 to FR-30 and FR-79. The MRTR retry mechanics are mandatory either
    way ([R-2](#references), Overview); this decides whether the client declares the `elicitation`
    capability and takes an application handler that answers form and URL requests, and whether
    draive tools served by `MCPServer` get an API to request input, which needs an integrity key for
    `requestState` ([R-6](#references), Server Requirements 4-5).
- **Options:**
    - **Neither side** — no `elicitation` capability; servers cannot ask draive for input; draive
        tools cannot ask clients.
    - **Client side only** — the application installs an elicitation handler in the context; without
        one the capability is not declared.
    - **Both sides** — as above, plus a tool-facing API on `MCPServer` with HMAC-protected
        `requestState` and a configured key.

### OQ-3 — Prompts and completions

**Resolved** by [D-8](#decisions) on 2026-12-07. The question as asked:

- **Header:** Prompts
- **Question:** Should the core implement MCP prompts (`prompts/list`, `prompts/get`) and argument
    completions (`completion/complete`), and on which side?
- **Why it matters:** Blocks FR-55, FR-56 and FR-64. draive has no prompt type: the closest are
    `Template` and `TemplatesRepository` (`src/draive/multimodal/templates/types.py:69`,
    `src/draive/multimodal/templates/repository.py:61`), so serving or consuming prompts needs a new
    mapping; the current implementation offers neither (`src/draive/mcp/client.py:1314`).
- **Options:**
    - **Neither** — no `prompts` or `completions` capability; both stay out of scope.
    - **Prompts, client side** — `MCPClient` lists and gets prompts as `MultimodalContent` messages;
        the server offers none.
    - **Prompts, both sides** — plus `MCPServer` serves draive `Template`s as prompts; no completions.
    - **Prompts and completions** — both sides, completions for prompt arguments and resource template
        parameters.

### OQ-4 — Deprecated client features

**Resolved** by [D-9](#decisions) on 2026-12-07. The question as asked:

- **Header:** Deprecated
- **Question:** Should the core implement the Roots, Sampling and Logging features that revision
    2026-07-28 deprecates?
- **Why it matters:** Blocks FR-78. Each adds a capability, an input-request kind or the per-request
    `io.modelcontextprotocol/logLevel` with `notifications/message`; none is implemented today.
- **Options:**
    - **None of them (Recommended)** — no `roots`, `sampling` or `logging` capability. The changelog
        says new implementations should not add them ([R-1](#references), Deprecated 1).
    - **All three** — both sides, with application handlers for roots and sampling on the client and
        log forwarding on the server.
    - **Logging only** — the server emits `notifications/message` when asked per request, the client
        logs them through `ctx`; no roots or sampling.

### OQ-5 — Authorization

**Resolved** by [D-10](#decisions) on 2026-12-07. Superseded by [D-34](#decisions). The question as
asked:

- **Header:** OAuth
- **Question:** Should the core implement MCP authorization (OAuth 2.1 with protected resource
    metadata, resource indicators and client ID metadata documents) for the HTTP transport?
- **Why it matters:** Blocks FR-77. Authorization is OPTIONAL in MCP ([R-15](#references)); today
    the HTTP client takes static headers only (`src/draive/mcp/client.py:234-270`). Client-side
    OAuth needs token storage, a browser or redirect flow and refresh, which is a large interface of
    its own.
- **Options:**
    - **Out of scope, headers only** — static headers, `Authorization` included, as today; OAuth is a
        non-goal.
    - **Client OAuth here** — `MCPClient` performs discovery and the authorization code flow with PKCE
        through an application-provided redirect handler.
    - **Separate follow-up spec** — this spec defines a pluggable authorization hook on the HTTP
        client and server; OAuth itself is specified later.

### OQ-6 — HTTP stack

**Resolved** by [D-11](#decisions) on 2026-12-07. The question as asked:

- **Header:** HTTP stack
- **Question:** Should the MCP HTTP transport use haiway's `HTTPClient` with the httpx backend on
    the client side and Starlette for the server endpoint, or the same client with a plain ASGI
    callable and no Starlette?
- **Why it matters:** Blocks FR-40, FR-80 and FR-81: the dependencies of the `mcp` extra and the
    return type of `MCPServer.asgi`. haiway's `HTTPRequesting` streams response bodies
    (`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:358-411`), so both options
    use it for the client and SSE parsing. The extras exist as `httpx = ["haiway[httpx]"]` and
    `starlette = ["haiway[starlette]", "starlette~=1.10"]` (`pyproject.toml:53-55`).
- **Options:**
    - **HTTPClient and Starlette** — the `mcp` extra pulls `haiway[httpx]` and Starlette; `asgi()`
        returns a Starlette application with request scopes from haiway's `ContextMiddleware`.
    - **HTTPClient and plain ASGI** — the `mcp` extra pulls only `haiway[httpx]`; `asgi()` returns an
        ASGI callable mountable in any framework; context scoping is written in the transport.

### OQ-7 — JSON Schema 2020-12 validation

**Resolved** by [D-12](#decisions) on 2026-12-07; D-12 is superseded by [D-105](#decisions) on
2026-12-15, so the client validates nothing against remote schemas. The question as asked:

- **Header:** Schemas
- **Question:** Should the client add a JSON Schema 2020-12 validator to check tool arguments and
    structured results against the raw `inputSchema` and `outputSchema`, or keep only translating
    schemas into draive's specification and skipping tools it cannot translate?
- **Why it matters:** Blocks FR-59 and FR-80. MCP says clients and servers MUST validate schemas by
    their declared or default dialect ([R-2](#references), JSON Schema Usage), while draive's
    `ModelToolParametersSpecification` is a closed subset (`src/draive/models/types.py:305`).
    `jsonschema` is only a dev dependency (`pyproject.toml:69`).
- **Options:**
    - **Translate and validate (Recommended)** — add `jsonschema` to the `mcp` extra; the client
        validates arguments before sending and `structuredContent` on receipt; translation still feeds
        the model. Recommended because the validation rule is a MUST ([R-2](#references)).
    - **Translate only** — current behavior, no runtime dependency; breaches the validation MUST on
        the client, which validates nothing against the raw schema, while the server validates through
        draive's decoding of the schemas it generates.

### OQ-8 — Tool name collisions across servers

**Resolved** by [D-13](#decisions) on 2026-12-07. The question as asked:

- **Header:** Collisions
- **Question:** When several servers aggregated by `MCPClients` expose the same tool name, which
    tool does the model get?
- **Why it matters:** Blocks FR-63. Today the last one wins with a warning
    (`src/draive/mcp/client.py:1520-1535`); MCP says aggregating clients SHOULD disambiguate, for
    example by prefixing a server identifier ([R-18](#references), Tool Names). Prefixes must keep
    names within the 128 characters Claude Code accepts (`src/draive/claude/tools.py:30`).
- **Options:**
    - **Prefixed on collision** — only colliding names become `<identifier>_<name>`; others keep their
        names.
    - **Always prefixed** — every tool becomes `<identifier>_<name>`; names change for all users.
    - **Reject** — `tools_fetch` raises `ValueError` naming the colliding servers.
    - **Last wins, warning** — current behavior; ignores the SHOULD of [R-18](#references).

### OQ-9 — Client caching and change notifications

**Resolved** by [D-14](#decisions) on 2026-12-07. The question as asked:

- **Header:** Caching
- **Question:** Should `MCPClient` cache `tools/list` and `resources/list` results for their `ttlMs`
    and drop the cache on list-changed notifications from a subscription it keeps open?
- **Why it matters:** Blocks FR-17 and the use of FR-27. Today every `ToolsProvider.load` lists the
    tools again (`src/draive/tools/provider.py:22-38`).
- **Options:**
    - **No cache** — every load lists again; subscriptions are only available through `listen`.
    - **Cache by `ttlMs`** — reuse a fresh result; no subscription.
    - **Cache plus subscription** — reuse until `ttlMs` expires or a list-changed notification
        arrives; one subscription per entered client when the server declares `listChanged`.

### OQ-10 — Server cache fields

**Resolved** by [D-15](#decisions) on 2026-12-07. The question as asked:

- **Header:** Server TTL
- **Question:** Which `ttlMs` and `cacheScope` should `MCPServer` put on its cacheable results?
- **Why it matters:** Blocks FR-16; both fields are required ([R-12](#references),
    `schema.ts:1081-1110`). A client treats an absent or zero `ttlMs` as immediately stale
    ([R-9](#references)).
- **Options:**
    - **0 and private** — always stale, never shared; constants.
    - **Configurable** — `MCPServer(ttl_ms=..., cache_scope=...)`, defaults 0 and `"private"`.

### OQ-11 — Limits and default durations

**Resolved** by [D-16](#decisions) on 2026-12-07. The question as asked:

- **Header:** Limits
- **Question:** Are these defaults right: `request_timeout` 60 s; MRTR retry limit 8;
    `message_limit` 64 MiB; stdio shutdown grace 2 s before `SIGTERM` and 2 s before `SIGKILL`; SSE
    keep-alive 15 s; schema depth 32 and 1024 subschemas; `allowed_origins` none (absent `Origin`
    always accepted); `concurrency_limit` 64 per stream connection; OAuth step-up limit 2, expiry
    skew 30 s, metadata documents 1 MiB and 10 s?
- **Why it matters:** Blocks the defaults of FR-20, FR-28, FR-31, FR-33, FR-35, FR-40, FR-41, FR-59,
    FR-75, FR-76, FR-106, FR-107 and FR-112. The 64 MiB line limit and the 2 s graces exist today
    (`src/draive/claude/tools.py:33`;
    `.venv/lib/python3.15/site-packages/mcp/client/stdio.py:61-64`); the request timeout is
    unbounded today (`src/draive/mcp/client.py:171`).
- **Options:**
    - **Accept as proposed** — the values above.
    - **Change values** — the user gives the values to change.

### OQ-12 — HTTP server response mode

**Resolved** by [D-17](#decisions) on 2026-12-07. The question as asked:

- **Header:** SSE mode
- **Question:** Should `MCPServer` over HTTP answer every request with an SSE stream, or with plain
    JSON except for `subscriptions/listen`?
- **Why it matters:** Blocks FR-41; both are allowed ([R-5](#references), Sending Messages 6), and
    with progress off (FR-24) no other request emits notifications.
- **Options:**
    - **JSON except subscriptions** — one JSON body per request; SSE only for `subscriptions/listen`
        and, if OQ-14 adds progress, for requests with a `progressToken`.
    - **Always SSE** — one code path; every response is a stream.

### OQ-13 — Structured content

**Resolved** by [D-18](#decisions) on 2026-12-07. The question as asked:

- **Header:** Structured
- **Question:** Should `structuredContent` map to draive `ArtifactContent` on the client, and should
    `ArtifactContent` returned by a served tool become `structuredContent` (with its JSON text kept
    as a text block), with `outputSchema` left out?
- **Why it matters:** Blocks FR-52. The server embeds artifacts as JSON blobs today
    (`src/draive/mcp/server.py:622-635`); a tool returning structured content SHOULD also return the
    serialized JSON as text ([R-18](#references), Structured Content).
- **Options:**
    - **Map to artifacts** — as described.
    - **Ignore** — current behavior.

### OQ-14 — Progress

**Resolved** by [D-19](#decisions) on 2026-12-07. The question as asked:

- **Header:** Progress
- **Question:** Should progress map both ways: each `ProcessingEvent` yielded by a served draive
    tool becomes `notifications/progress` with `progress` counting events and `message` the event
    name, and progress of a remote tool becomes `ProcessingEvent`s of the calling tool, without
    resetting timeouts?
- **Why it matters:** Blocks FR-24. A draive tool's output chunks include `ProcessingEvent`
    (`src/draive/tools/types.py:84`), which carries no numeric progress
    (`src/draive/utils/event.py:12-24`).
- **Options:**
    - **Both ways** — as described; HTTP responses with a token become SSE.
    - **None** — no tokens sent, no progress emitted.

### OQ-15 — stdio standard error and restarts

**Resolved** by [D-20](#decisions) on 2026-12-07. The question as asked:

- **Header:** stdio
- **Question:** Should the stdio client forward the server's standard error to `ctx.log_debug`, and
    should it restart a server process that exits unexpectedly?
- **Why it matters:** Blocks FR-32 and FR-34. MCP lets clients capture, forward or ignore standard
    error and says they SHOULD restart a crashed server ([R-4](#references)).
- **Options:**
    - **Forward, no restart** — standard error logged at debug level, line by line; a crash leaves the
        client `broken` until it exits.
    - **Forward and restart** — as above, plus one restart per crash; in-flight requests still fail.
    - **Inherit, no restart** — standard error goes to the parent's standard error, as with the SDK.

### OQ-16 — Server page size

**Resolved** by [D-21](#decisions) on 2026-12-07. The question as asked:

- **Header:** Page size
- **Question:** Should `MCPServer` paginate its lists, and with which page size?
- **Why it matters:** Blocks FR-18; the page size is the server's choice ([R-10](#references)).
- **Options:**
    - **Single page** — every list whole, no `nextCursor`, as today; every cursor is invalid.
    - **Fixed page size** — a setting with a default the user gives; cursors are opaque offsets.

### OQ-17 — Metrics

**Resolved** by [D-22](#decisions) on 2026-12-07. The question as asked:

- **Header:** Metrics
- **Question:** Which metrics should the core record: a request counter and a duration per method
    and outcome on both peers, or none beyond logs?
- **Why it matters:** Blocks FR-73; no metrics are recorded today (see [Unverified](#unverified)).
- **Options:**
    - **Per method and outcome** — `mcp.requests` (count) and `mcp.request.duration` (ms), attributes
        `mcp.method`, `mcp.outcome`, `mcp.server`.
    - **None** — logs only.

### OQ-18 — Claude Code prerequisites

**Resolved** by [D-23](#decisions) on 2026-12-07. The question as asked:

- **Header:** Claude pins
- **Question:** How should draive make Claude Code speak 2026-07-28 to the tools bridge: set
    `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` overriding any user value, reject
    user values that conflict, and should it check that Claude Code is at least 2.1.292 before a
    run?
- **Why it matters:** Blocks FR-90 and FR-91. A user can pass `MCP_PROTOCOL_NEGOTIATION=legacy`
    through `inherit_env` or `config.env`, which draive applies last
    (`src/draive/claude/launch.py:607-659`); with it Claude Code keeps every server on the earlier
    handshake ([R-27](#references)) and the tools bridge fails (FR-92). draive checks no Claude Code
    version today.
- **Options:**
    - **Override, no version check** — the pins are applied after `config.env`; an older Claude Code
        fails at run start with FR-92.
    - **Reject conflicts, no version check** — `ClaudeCodeConfig` raises `ValueError` when
        `inherit_env` or `env` sets either variable while tools are served.
    - **Override and check version** — as the first option, plus `claude --version` before each run,
        raising `ClaudeCodeUnavailable` below 2.1.292.

### OQ-19 — Server-side authorization

**Resolved** by [D-24](#decisions) on 2026-12-07. The question as asked:

- **Header:** Server auth
- **Question:** Does `MCPServer` over HTTP need an authorization hook (an application function that
    validates the bearer token of each request and publishes protected resource metadata), or does
    it stay unauthenticated, protected by the deployment?
- **Why it matters:** Blocks FR-111. Servers SHOULD authenticate their connections
    ([R-5](#references), Security & Endpoint), and an MCP server that supports authorization MUST
    publish protected resource metadata ([R-15](#references), Overview 4). D-10 did not ask for it.
- **Options:**
    - **None** — as FR-111; deployments put the endpoint behind their own gateway.
    - **Validation hook** — `MCPServer.asgi(authorizing=...)` takes a function from the token to a
        principal `State` bound in the context; a rejected token gets 401 with `resource_metadata`;
        the metadata document is served from configuration.

### OQ-20 — Missing token store

**Resolved** by [D-25](#decisions) on 2026-12-07. Moot since [D-34](#decisions) postponed OAuth. The
question as asked:

- **Header:** Token store
- **Question:** When an HTTP client with `authorization` runs in a context without an
    `MCPOAuthTokenStore`, should it keep tokens in memory for the lifetime of the client, or fail?
- **Why it matters:** Blocks FR-104 for that case. In memory, every new client asks the user to
    authorize again; failing makes the store mandatory.
- **Options:**
    - **In memory per client** — tokens live in the `MCPClient` instance and are dropped on exit.
    - **Fail** — entering raises `MCPAuthorizationError(reason="token")` naming the missing state.

### OQ-21 — Codex live fixture

**Resolved** by [D-26](#decisions) applied to the live probe ([R-39](#references)): codex-cli
0.173.0 speaks the earlier revision by default, so the fixture stayed; D-27 then deleted it
(FR-113). The question as asked:

- **Header:** Codex test
- **Question:** Should the MCP server the Codex live tests start (today
    `tests/_codex_mcp_server.py`, a stdio server answering `initialize`) stay a legacy stdio server
    configured natively in Codex, or become an `MCPServer` served over Streamable HTTP that Codex
    reaches as an HTTP MCP server?
- **Why it matters:** Blocks FR-113. D-26 chose to let a live probe of the pinned Codex against a
    Streamable HTTP server decide; the probe is pending. Codex's release notes call revision
    2026-07-28 opt-in in 0.147.0, and 0.174.0 says "Broaden legacy fallback for MCP discovery over
    HTTP"; no configuration key selecting the revision is in Codex's MCP documentation
    ([R-36](#references); see [Unverified](#unverified)). The fixture exercises Codex's own MCP
    client, not `draive.mcp`.
- **Options:**
    - **Keep the stdio fixture** — the live tests keep passing whatever Codex's default is; they do
        not cover `draive.mcp`.
    - **`MCPServer` over HTTP** — the live tests also cover `draive.mcp` against Codex; chosen when
        the probe shows Codex speaking 2026-07-28 over HTTP by default.

### OQ-22 — Several artifacts in one tool result

**Resolved** by [D-31](#decisions) on 2026-12-07. The question as asked:

- **Header:** Artifacts
- **Question:** When a served draive tool returns more than one `ArtifactContent` part, what should
    `MCPServer` send, given that `structuredContent` is a single JSON object?
- **Why it matters:** Blocks FR-52 for that case. D-18 maps an artifact to `structuredContent`, and
    `ArtifactContent.artifact` is one JSON object (`src/draive/multimodal/artifact.py:12-29`).
- **Options:**
    - **Only a single artifact** — `structuredContent` only when exactly one artifact is returned;
        otherwise every artifact is a text block of its JSON and no `structuredContent` is sent.
    - **Wrapped list** — `structuredContent` is `{"artifacts": [<each artifact>]}` whenever at least
        one artifact is returned; a client sees a different shape for one and for several artifacts
        unless the single case is wrapped too.
    - **First artifact** — the first becomes `structuredContent`, the others text blocks; the model
        sees all of them as text.

### OQ-23 — Structured content on the client

**Resolved** by [D-32](#decisions) on 2026-12-07. The question as asked:

- **Header:** Client SC
- **Question:** When a remote tool result carries `structuredContent`, which `category` should the
    client's `ArtifactContent` get, and should the client keep the result's text blocks, which by
    the protocol's advice repeat the same JSON?
- **Why it matters:** Blocks FR-52 on the client. `ArtifactContent.of` requires a category for a raw
    mapping (`src/draive/multimodal/artifact.py:42-50`), and a tool returning structured content
    SHOULD also return it as text ([R-18](#references), Structured Content), so keeping both shows
    the model the data twice.
- **Options:**
    - **Artifact plus content, tool name** — content blocks kept, artifact appended with category
        equal to the tool's name.
    - **Artifact only, tool name** — content blocks dropped when `structuredContent` is present,
        artifact with category equal to the tool's name.
    - **Artifact plus content, fixed** — content blocks kept, artifact with the fixed category
        `mcp_structured_content`.

### OQ-24 — HTTP server for the tools bridge

**Resolved** by [D-28](#decisions) on 2026-12-07. The question as asked:

- **Header:** Bridge HTTP
- **Question:** Which HTTP server should run the tools bridge's Starlette application on its
    loopback listener: uvicorn, added to the `mcp` extra, or a minimal HTTP/1.1 server written in
    `draive.mcp` on `asyncio.start_server`?
- **Why it matters:** Blocks FR-80, FR-82, FR-117 and FR-120, `blocking`. With stdio gone the bridge
    must serve HTTP itself; haiway and Starlette provide no server, and uvicorn reaches the
    environment today only through the `mcp` SDK being removed (`uv.lock:1249-1266`).
- **Options:**
    - **uvicorn (Recommended)** — one more runtime dependency of the `mcp` extra, which users install
        today already through the SDK; no HTTP parsing code in draive. The bridge cannot call
        `Server.serve`, which replaces the `SIGINT` and `SIGTERM` handlers on the main thread
        (`uvicorn/server.py:88-90`, `328-346`), so it drives `startup`, `main_loop` and `shutdown`
        itself, binds the socket itself (`serve(sockets=...)`, `startup(sockets=...)`), and passes
        `log_config=None` (`uvicorn/config.py:388-391`), as FR-120 requires; shutdown waits for open
        connections up to `timeout_graceful_shutdown`, set from the bridge `grace`, before the
        lifespan shutdown (`uvicorn/server.py:281-308`). Recommended because uvicorn (0.55.0 when
        asked, 0.56.0 at 7bc4353) is already resolved in `uv.lock:2561` and offers these entry points.
    - **Built-in HTTP/1.1 server** — no new dependency and no process-wide side effects; draive owns
        request parsing, SSE output, keep-alive, disconnect detection and the lifespan, all
        security-sensitive code to write and test.

### OQ-25 — Where the server publishes protected resource metadata

**Resolved** by [D-33](#decisions) on 2026-12-07. Superseded by [D-34](#decisions): protected
resource metadata is postponed. The question as asked:

- **Header:** PRM path
- **Question:** With the authorization hook of D-24, where should `MCPServer` serve its protected
    resource metadata document, which URL should its 401 name, and is the document required at all?
- **Why it matters:** Blocks FR-111's 401 header, including the tools bridge's (FR-115), whose
    per-run token no authorization server issues. The application returned by `asgi()` answers only
    under the path it is mounted at, while the well-known location is
    `/.well-known/oauth-protected-resource` plus the endpoint path at the host root
    ([R-25](#references)); a client follows the URL of the 401 first (FR-95).
- **Options:**
    - **Under the mount path** — `asgi(authorizing=..., resource_metadata=...)` answers GET
        `<mount>/.well-known/oauth-protected-resource`, an exception to FR-40's 405 for GET, and names
        that URL in the 401; required whenever `authorizing` is given.
    - **Separate application** — `MCPServer.resource_metadata_asgi(...)` is mounted by the deployer at
        the well-known root path, and `asgi()` takes the URL to announce; required whenever
        `authorizing` is given.
    - **Optional metadata** — `asgi()` takes the metadata URL as an optional argument; without it the
        401 carries a bare `Bearer` challenge, which the tools bridge uses; with it, the document is
        served by the deployer.

### OQ-26 — Authentication of the tools bridge

**Resolved** by [D-29](#decisions) on 2026-12-07. The question as asked:

- **Header:** Bridge auth
- **Question:** How should Claude Code authenticate to the loopback tools bridge: a per-run bearer
    token written as a static `Authorization` header into the run's `mcp.json` and checked by the
    D-24 hook, or a `headersHelper` command that Claude Code runs to read the token on each
    connection?
- **Why it matters:** Blocks FR-115 and FR-116, `blocking`. Unlike the 0700 socket directory of
    today (`src/draive/claude/_storage.py:194-210`), a loopback port is reachable by every local
    process. Claude Code accepts static `headers` and a `headersHelper` shell command run on each
    connection with a 10 s limit, and with a configured `Authorization` header it reports a 401 as a
    failed connection instead of starting OAuth ([R-23](#references), per WebExplorer). `mcp.json`
    lives in the launch directory, which the command sandbox never reads
    (`src/draive/claude/workspace.py:237`); processes of the same user outside the sandbox can read
    it under either option (A-6).
- **Options:**
    - **Static bearer header (Recommended)** — the token is a value in `mcp.json`; no extra process
        per connection. Recommended because the file is already private to the run and the header
        disables the OAuth fallback (`workspace.py:237`; [R-23](#references)).
    - **`headersHelper` command** — the token stays in a separate file the helper prints; one shell
        process per connection and a 10 s limit, with no protection gained while `mcp.json` is equally
        private.

### OQ-27 — Native stdio MCP servers of the agent integrations

**Resolved** by [D-27](#decisions) on 2026-12-07. The question as asked:

- **Header:** Native stdio
- **Question:** Does removing stdio (D-20) also remove the stdio MCP server entries users pass to
    the agents as native configuration, `CodexStdioMCPServer` and command entries of
    `ClaudeCodeConfig.mcp_servers`, or only the stdio transport of `draive.mcp`?
- **Why it matters:** Blocks the scope of
    [Compatibility and migration](#compatibility-and-migration), `blocking`. Those entries are run
    by Codex and Claude Code, not by `draive.mcp` (`src/draive/codex/config.py:393-470`;
    `src/draive/claude/config.py:794-796` at 6d88d83), and the `DRAIVE_MCP_*` variables carry the
    secrets of both stdio and HTTP Codex servers (`src/draive/codex/config.py:29`, `53-54`,
    `537-561`). Codex 0.173.0 speaks only the earlier revision by default ([R-39](#references)), so
    stdio and HTTP entries to legacy servers are what Codex users connect to today.
- **Options:**
    - **Only `draive.mcp` (Recommended)** — native entries, their tests and the `DRAIVE_MCP_*`
        handling stay unchanged. Recommended because the user gave the answer to OQ-15, which asked
        about the stdio client of `draive.mcp` (D-20).
    - **Also native entries** — `CodexStdioMCPServer` and stdio entries of
        `ClaudeCodeConfig.mcp_servers` are removed with their tests and docs; `DRAIVE_MCP_*` stays for
        HTTP bearer tokens.

### OQ-28 — Ending subscriptions before the host drains connections

**Resolved** by [D-30](#decisions) on 2026-12-07. The question as asked:

- **Header:** Sub. close
- **Question:** On which trigger should `MCPServer` end its open subscriptions gracefully (empty
    result, then `notifications/cancelled`), given that an ASGI host such as uvicorn sends the
    lifespan shutdown only after open connections have closed?
- **Why it matters:** Blocks FR-25's closing. The cancellation page says a server MUST send
    `notifications/cancelled` when it tears a subscription down ([R-16](#references)), and uvicorn
    waits for connections, up to `timeout_graceful_shutdown`, before the lifespan shutdown
    (`uvicorn/server.py:281-308`); a subscription cancelled by that timeout ends without either
    message.
- **Options:**
    - **Explicit close method** — `MCPServer` gets `async close_subscriptions()`, which the deployer
        calls before stopping its host and the tools bridge calls in FR-117's teardown.
    - **Bounded subscription lifetime** — every subscription ends gracefully after a maximum duration
        the user gives; clients resubscribe; open streams never hold a shutdown longer than it.
    - **No graceful end** — subscriptions end with the transport; the server breaks the cancellation
        MUST on host shutdown, recorded as a conflict.

### OQ-29 — Authentication retry limit

**Resolved** by [D-35](#decisions) on 2026-12-07. The question as asked:

- **Header:** Auth retries
- **Question:** How many times should an HTTP client resend a request after a 401 or 403 when its
    authentication hook asks to retry, by default (`authentication_retry_limit`)?
- **Why it matters:** Blocks the default of FR-123. D-34 asks for a bounded number of retries
    without a number; the step-up limit of 2 that D-16 accepted was dropped with OAuth (D-34).
- **Options:**
    - **1 (Recommended)** — one refresh per request; a second rejection fails it. Recommended because
        Claude Code and Codex both refresh their header helpers once after a 401 or 403
        ([R-23](#references), [R-36](#references), per WebExplorer).
    - **2** — room for a refresh followed by a step-up to more scopes, the case the dropped OAuth
        step-up limit covered.

### OQ-30 — Subscriptions requested after closing

**Resolved** by [D-36](#decisions) on 2026-12-07. The question as asked:

- **Header:** Late subs
- **Question:** After `MCPServer.close_subscriptions()` has run, what should the server do with a
    new `subscriptions/listen` it receives?
- **Why it matters:** Blocks FR-121 for that case. The call is made before a host stops (D-30), but
    the application keeps serving other requests until the host shuts it down.
- **Options:**
    - **End it at once** — acknowledged, then closed per FR-25 immediately; clients see the same
        sequence as for any graceful end.
    - **Refuse with 503** — no acknowledgement; the client sees the endpoint as temporarily
        unavailable, as for requests outside the lifespan (FR-114).
    - **Accept normally** — a later `close_subscriptions()` call ends it; a subscription opened after
        the last call can still hold the host's shutdown.

### OQ-31 — Keep-alive interval of the client

**Resolved** by [D-54](#decisions) on 2026-12-07. The question as asked:

- **Header:** Keep-alive
- **Question:** Where should an MCP client take the keep-alive interval from whose triple bounds the
    silence of a `subscriptions/listen` stream (45 s for the server default of 15 s)?
- **Why it matters:** Blocks how FR-141 is configured and its acceptance 1, and adds or not a
    parameter to `MCPClient.streamable_http`. The interval is a setting of `MCPServer.asgi` the
    client cannot observe, and third-party servers may send keep-alive comments at other intervals
    or not at all ([R-5](#references), `streamable-http.mdx:148`; A-8).
- **Options:**
    - **Client setting** — `streamable_http(keep_alive_interval: float = 15.0)`, range > 0; the read
        timeout is 3× it; users of servers with a longer interval raise it.
    - **Fixed constant** — the client assumes the server default, 15 s, so the read timeout is a
        constant 45 s; servers with a longer interval or none lose quiet subscriptions.

### OQ-32 — Observability of a general application

**Resolved** by [D-55](#decisions) on 2026-12-07. The question as asked:

- **Header:** App logging
- **Question:** Should `MCPServer.asgi` accept the observability its request scopes record through,
    instead of always using haiway's default root logger?
- **Why it matters:** Concerns FR-137 and the `asgi` signature. A host using OpenTelemetry or
    another haiway observability cannot see the requests and tool calls of the application
    otherwise; `ServerContext` accepts an `Observability`, a `Logger` or an `ObservabilityPreparing`
    (`haiway/starlette/context.py:146`).
- **Options:**
    - **Root logger only** — no parameter; FR-137 stays as written; hosts read records from the root
        logger.
    - **`observability` parameter** —
        `asgi(observability: Observability | Logger | ObservabilityPreparing | None = None)` passed to
        the server's `ServerContext`; `None` keeps the root logger; one more parameter to document and
        test.

### OQ-33 — Bound of the wait of `close_subscriptions`

**Resolved** by [D-56](#decisions) on 2026-12-07. The question as asked:

- **Header:** Close bound
- **Question:** How long should `MCPServer.close_subscriptions()` wait for subscriptions to write
    their closing messages, given that the `request_timeout` the triage named belongs to the client
    and the server has no such setting?
- **Why it matters:** Blocks FR-121's acceptance 3 and adds or not a parameter. A client that
    stopped reading can hold the call until its connection drops, which delays the host's shutdown
    and the bridge's teardown (FR-117).
- **Options:**
    - **Call parameter** — `close_subscriptions(timeout: float = 60.0)`; the deployer and the bridge
        choose per call; streams still open at the bound are closed without their closing messages.
    - **Server setting** — `MCPServer(close_timeout: float = 60.0)`; one value for every call of a
        server.
    - **Fixed constant** — 60 s, the client's default `request_timeout`; no parameter.
    - **Unbounded** — the wait ends only when each stream is written or its connection is lost; no new
        parameter, shutdowns can hang on a stalled client.

### OQ-34 — Listing of the result conversion

**Resolved** by [D-67](#decisions) on 2026-12-12; moot as far as the schema check goes since
[D-105](#decisions) (2026-12-15): no result is checked against an `outputSchema`. The question as
asked, raised in round 10 (D-65):

- **Header:** Task schema
- **Question:** When an application or the model reads the result of a remote MCP task, draive
    converts it like a direct tool result, including the check of the result against the output
    schema the server published for that tool in its tool listing. A task can be read in a
    connection that has not listed the server's tools yet, for example after a restart, so the
    schema may not be at hand. Should reading a task's result fetch the tool listing to get the
    schema, or check only when a listing is already at hand?
- **Why it matters:** Decides whether reading a task result can send an extra `tools/list` request,
    and whether a resumed task's result is always checked. Blocks acceptance 3 of FR-166 and TDS-003
    FR-32's acceptance 3.
- **Options:**
    - **Listing at hand (Recommended)** — use the last complete tool listing the client received in
        its current connection, whatever its freshness, and send no request; a result read before any
        listing is converted without the schema check.
    - **Fetch the listing** — get the listing as `tools_fetch` does (FR-17), sending `tools/list` when
        no fresh listing is cached; every result of a listed tool is checked, at the cost of one extra
        request per read when the server forbids caching (draive servers always do, D-15).
- **Recommendation:** Listing at hand: TDS-003 FR-32 reads "Without the tool in the client's listing
    there is no `outputSchema` to validate against", which presumes no fetch.
- **Blocks:** FR-166 acceptance 3.

### OQ-35 — Settings only the convenience application uses

**Resolved** by [D-92](#decisions) on 2026-12-14, with the main agent's triage [D-93](#decisions).
The question as asked:

- **Header:** asgi config
- **Question:** An MCP server built with draive can be used two ways: mounted as one endpoint in a
    larger web application, or run on its own through the ready-made application its `asgi()` method
    builds. Following the decision to keep all settings of the server in one place, the server's
    constructor also takes three settings that only the ready-made application reads: `disposables`
    (resources such as database clients opened while it runs), `observability` (where logs go) and
    `jobs_store` (where background task jobs are kept). When the server is mounted, the larger
    application provides these and the three constructor values have no effect. Should they stay on
    the constructor?
- **Why it matters:** A deployer who mounts the server and sets one of the three sees it silently
    ignored; moving them changes the public signatures of `MCPServer(...)` and `asgi()` and the
    documentation and TDS-003 text that names them.
- **Options:**
    - **Keep on the constructor** — as written now (D-74): every setting of a server is given in one
        call; the three are documented as read only by `asgi()` and are ignored when the server is
        mounted. No change to the requirements.
    - **Move to `asgi()`** — `asgi(*, disposables=(), observability=None, jobs_store=None)` takes the
        three and the constructor keeps only what the endpoint itself reads; no setting can be given
        without effect. Changes the [MCPServer](#mcpserver) signature, FR-133, the
        [Settings](#settings) table and the TDS-003 text that passes `jobs_store`; reversible before
        release.
    - **Mounted endpoint honors `observability`** — keep the three on the constructor and let a
        mounted endpoint log through the server's `observability` when it is given, in a scope nested
        in the host's; `disposables` and `jobs_store` stay `asgi()`-only. Changes FR-137 and FR-111's
        logging; requests of one host then log to two places when the values differ.
- **Recommendation:** none: the choice weighs one place for all settings (D-74) against settings
    that can be given without effect, which only the user can weigh.
- **Blocks:** no requirement; an answer other than "Keep on the constructor" rewrites FR-133 (and
    FR-137 and FR-111 for the third option), the [MCPServer](#mcpserver) interface and the
    [Settings](#settings) table.

### OQ-36 — Recursion through `patternProperties`

**Closed as moot** by [D-105](#decisions) on 2026-12-15: the client validates nothing against remote
schemas, so FR-177 and the glossary entry it concerned are withdrawn. Raised in round 15 (D-102).
The question as asked:

- **Header:** Pattern loops
- **Question:** When draive connects to an MCP server, it refuses remote tools whose argument
    schemas could make checking a call's arguments take exponential time, such as a recursive schema
    that branches into itself twice for the same piece of data. Separately, draive no longer checks
    `patternProperties` (rules for property names matching a pattern) when it checks arguments, so a
    recursion that passes only through such a rule never runs. Should the refusal still count
    recursion that passes through `patternProperties`?
- **Why it matters:** The two answers refuse different tools: a schema whose only branching
    recursion goes through `patternProperties` is skipped under one and kept under the other. Both
    keep the client safe, since such a recursion is never evaluated while `patternProperties` is not
    checked.
- **Options:**
    - **Count it** — the refusal reads the schema as JSON Schema defines it, `patternProperties`
        included, as the code did when the question was asked (code removed under D-105). Some
        harmless tools are skipped; nothing changes if draive later checks `patternProperties` again.
    - **Ignore it** — the refusal reads the schema as draive's check runs it, skipping
        `patternProperties`; more tools are kept. If draive later checks `patternProperties` again,
        this rule has to change with it, or the refusal stops covering those recursions.
- **Recommendation:** none: keeping more tools against tying the refusal to the current way of
    checking arguments is a trade-off only the user can weigh.
- **Blocks:** FR-177 for ways back through `patternProperties` and the overlap rule of
    [Part of the instance](#glossary); no other requirement.

### OQ-37 — Nesting depth haiway refuses

**Resolved** by [D-124](#decisions) on 2026-12-16: the limit is accepted. Raised in round 20 (D-122,
C-17). The question as asked:

- **Header:** Deep nesting
- **Question:** draive reads every message an MCP peer sends through haiway, whose release 0.73.1
    (now pinned) validates JSON data in time linear in its size, so deeply nested messages no longer
    freeze the application. That release refuses data nested about 35,000 levels or more in about 2
    ms, answering it as an invalid message, while Python's JSON parser accepts up to at least 50,000
    levels. draive's request to haiway asked that no depth the parser accepts be refused. Should
    draive accept this limit, or ask haiway to lift it?
- **Why it matters:** A message nested between about 35,000 levels and the parser's own limit is
    refused (`-32600` from a draive server, `MCPInvalidMessage` in a draive client) instead of
    processed. The cost of decoding is solved either way.
- **Options:**
    - **Accept the limit** — RQ-H-5 stays recorded as provided; such messages stay refused, quickly
        and with the usual invalid-message error. No work in haiway or draive; the request can be
        reopened later.
    - **Ask haiway to lift it** — a new haiway request asks for validation that accepts every depth
        `json.loads` accepts, still in linear time; RQ-H-5 is recorded as provided in part until a
        release delivers it. Work in haiway; nothing changes for draive's code.
- **Recommendation:** Accept the limit: the refusal takes about 2 ms and is answered as an invalid
    message, and no requirement of this document depends on depths beyond 30,000 levels.
- **Blocks:** no requirement; an answer of "Ask haiway to lift it" adds an item to
    [Required from haiway](#required-from-haiway) and changes the status of RQ-H-5.

## Unverified

- The interop findings behind D-131 (servers on the official TypeScript SDK, server-everything
    2.4.1, rejecting 7 of 7 task reads and cancels; the conformance suite expecting `-32020`) and
    D-133 are the main agent's report of 2026-12-18 and were not reproduced here. The tests cited at
    24bc06a for D-131 to D-134 were run here at 24bc06a (`tests/test_mcp_transport.py`,
    `test_mcp_endpoint.py`, `test_mcp_tasks_server.py`, `test_mcp_schema.py`, `test_mcp_tools.py`:
    506 passed), and the outcomes of FR-59 acceptance 8 to 11 and of the known limit of D-134 were
    probed on `tool_parameters` at 24bc06a; FR-138 acceptance 10 was read from the code
    (`src/draive/mcp/http.py:694-705`, `src/draive/mcp/server.py:447-466` at 24bc06a), not run.

- That haiway 0.74.0, which draive requires since 6d88d83, still provides RQ-H-5 with the costs
    measured on 0.73.1 was not measured: its native extension `_native/_nstruct` differs from
    0.73.1's, and no measurement of the brief of D-122 was repeated on it.

- The inventory of current behavior beyond the lines cited above (absence of prompts, notifications,
    `structuredContent` and metrics; test contents) comes from a CodeExplorer report and was not
    re-read line by line.

- haiway facts not opened here: `ctx.spawn` binding to the enclosing scope
    (`haiway/context/access.py:360`), per CodeExplorer report.

- haiway citations were re-grounded at haiway 0.73.0 by a diff against 0.72.0 (D-97): the lines of
    files the diff shows unchanged were carried over without being opened again, and the moved and
    changed lines were opened. That every `.py` file of haiway 0.73.1 is byte-identical to 0.73.0,
    only `_native/_nstruct` differing, is taken from the brief of D-122 (a `diff -rq` of the two
    installs), not repeated here, as 0.73.0 is no longer installed (D-123).

- The behavior haiway 0.73.1 provides for RQ-H-5 (D-122) is taken from the brief of 2026-12-16:
    haiway commit 8b7c519 was not read here; the times of `State` validation (0.45 ms at 8,000
    levels, about 2 times per doubling, 1 to 5 ms up to 30,000 levels, refusal in about 2 ms from
    35,000 levels, 61 ms for flat 2 MB arrays) and of `MCPMessages.decoded` (1.6 ms at 8,000 levels,
    2.2 ms at 10,000; 7.2 to 8.4 s and 11.5 s with 0.73.0) were measured on the caller's Mac and not
    repeated here, and the regression test (`tests/test_mcp_types.py:121-138` at 533d7e1) was read,
    not run. Acceptance 2 of RQ-H-5 (1 MB against 2 MB of flat data) was not measured. Only the
    depths `json.loads` of CPython 3.15.1 parses (35,000 and 50,000 levels, not 100,000) were probed
    here.

- The Tasks and Skills extension facts are from the live pages [R-13](#references) and
    [R-14](#references), which have no revision tag.

- Which request Claude Code versions other than 2.1.346 send first to an HTTP server under
    `MCP_PROTOCOL_NEGOTIATION=auto` (2.1.346 sends `server/discover`, [R-42](#references)): its
    documentation says the v2 runtime asks HTTP servers whether they support revision 2026-07-28
    ([R-23](#references)) without naming the method; the TypeScript SDK it is built on probes with
    `server/discover` in `auto` mode ([R-38](#references)), per WebExplorer through a summarizing
    fetch.

- Claude Code's HTTP server entries (`type`, `url`, `headers`, `headersHelper`) and its reporting of
    a 401 as a failed connection when `Authorization` is configured ([R-23](#references)), and that
    MCP servers run outside its command sandbox ([R-35](#references)), per WebExplorer through a
    summarizing fetch; that the Claude Code process itself, which connects to HTTP servers, is
    outside the sandbox is inferred from `src/draive/claude/config.py:484-485` and
    [R-35](#references).

- The live probes of 2026-12-14 of Claude Code 2.1.346 ([R-42](#references)) and codex-cli 0.177.0
    ([R-43](#references)) were run by the coordinator and reported to this document, not repeated
    here; that Claude Code declares the tasks extension only under a remote feature flag is inferred
    from its absence when Anthropic cannot be reached, and its task polling was not tested.

- RFC 9110 §5.1 per WebExplorer through a summarizing fetch that cut the sentence after "Field names
    are case-insensitive and ought to be registered within the" ([R-44](#references)).

- Codex release notes on revision 2026-07-28: opt-in in 0.147.0, and "Broaden legacy fallback for
    MCP discovery over HTTP" in 0.174.0 (2026-12-04) ([R-37](#references), per WebExplorer). The
    probe of D-26 settled the behavior of the pinned 0.173.0 ([R-39](#references)).

- The live probe of codex-cli 0.173.0 ([R-39](#references)) was run by the coordinator's
    Experimenter and reported to this document, not repeated here; its source-code findings (PR
    #35724 describing the 2026-07-28 mode as opt-in, a stdio-only `CODEX_MCP_PROTOCOL_VERSION`, the
    fix #65753 not in 0.173.0) are unverified.

- That an ASGI server delivers `http.disconnect` on the `receive` channel when the client goes away
    (FR-22) follows the ASGI HTTP specification as recalled, not opened.

- The lowest Claude Code version that negotiates 2026-07-28 with HTTP servers: the release note of
    2.1.274 ([R-40](#references)) makes it the default with direct HTTP servers on installs that
    fetch no feature flags "as other installs already do", and [R-23](#references) documents the v2
    runtime from 2.1.232 on installs that fetch flags; both per WebExplorer through a fetch model
    that returned the 2.1.274 sentence in pieces. No source names 2.1.292 for HTTP servers, which
    FR-91 keeps as the floor because it is later than 2.1.274.

- The bridge facts taken from a CodeExplorer report and opened here only in part: the test call
    sites (`tests/test_claude_tools.py:114`, `165`, `252`, `386`;
    `tests/test_claude_agent.py:221-230`; `tests/_claude_cli.py:206`, `233`), the docs line ranges
    cited in FR-84, and the Codex secret exclusion (`src/draive/codex/runtime.py:1068-1086`).

- `-32601` at `schema.ts:314` and `requestState` at `schema.ts:600-608` were read from the raw file
    of the tag fetched on 2026-12-07, not from a WebExplorer report (C-9).

- The placement of the tasks extension's `taskIds` in `params.notifications` of
    `subscriptions/listen` and of `notifications/subscriptions/acknowledged` (FR-167) is per
    WebExplorer through a summarizing fetch of `modelcontextprotocol/ext-tasks` at `09781e8`
    (`specification/2026-07-28/tasks.md`, `schema/2026-07-28/schema.ts`), fetched 2026-12-11; the
    schema declares the two `taskIds` interfaces without wiring them into the base types, so the
    placement rests on the specification's code blocks.

- That a `ctx.scope` entered with an observability inside haiway's request scope records itself and
    everything in it through that observability, restores the host's at its exit, keeps the
    inherited states and jobs runtime, and starts a trace of its own in a `LoggerObservability`
    (FR-174) is read from `haiway/context/scope.py:84-106`,
    `haiway/context/observability.py:806-836`, `965-1008`, `1060-1093` and `1237-1306`, not run.

- That the scope of FR-174 does not continue the caller's remote trace under haiway's OpenTelemetry
    backend, falling under the host's current span or starting a new trace, while the root request
    scope of `asgi()` continues it, and that a host preset applies to the named scopes of FR-137 and
    FR-174, are read from `haiway/opentelemetry/observability.py:128-134`, `903-910`, `927`,
    `haiway/context/identifier.py:152-153` and `haiway/context/scope.py:93-109`, not run. So is a
    consequence: a response to a mounted endpoint whose server has `observability` then carries the
    host scope's `trace-id` header (`haiway/starlette/middleware.py:210`) and `traceparent` headers
    from the active trace context (`middleware.py:211-214`) that can name different traces.

- RFC 9110 §15.5.14 per WebExplorer through a summarizing fetch: 413 means the server refuses a
    request whose content is larger than it is willing to process (FR-40, FR-76,
    [R-34](#references)); only the opening of the definition returned verbatim.

- Every time measured for D-101 and D-102, the latter now only of historical interest (D-105)
    (haiway 0.73.0 validating 1,000, 8,000 and 20,000 nesting levels in 0.04 s, 3.3 s and about 7.7
    s before failing, 0.25 s per MB of flat data against 0.018 s per MB for `json.loads`, 5.5 s for
    a 16 KB notification nested 8,000 levels deep, and the attack times in the acceptance criteria
    of FR-176 to FR-181) is taken from the brief of 2026-12-15, not run here; neither is the machine
    they were measured on recorded. That haiway's `State` validation goes through the native
    `_nstruct` module is read from `haiway/attributes/native.py:402-432`; its complexity is not read
    from the native source.

- The behavior of FR-184, FR-185 and the listing deadline of FR-19 is read from the code at e006f4a
    (`src/draive/mcp/_schema.py`, `client.py:1720-1738`, `server.py:347-352`, `types.py:187-215`),
    and the deadline's helper as moved unchanged at db2445b (`src/draive/mcp/extensions.py:359-380`,
    used at `client.py:759` and `966`) (D-126), not run here; FR-182 and FR-183 were being
    implemented in the working tree when this round was written and are specified from D-102 alone;
    all of FR-176 to FR-183 are withdrawn by D-105.

- The measurements of D-106 and D-107 (0.19 s for the root `anyOf` merge at the limits; 3.09 s and
    0.11 s, 0.28 s and 0.09 s, and 500 M characters for the amplified schemas) are taken from the
    brief of 2026-12-15, not run here, on a machine not recorded.

- The behavior of FR-59, FR-75, FR-166 and FR-186 to FR-188 is read from the code and tests at
    e006f4a (`src/draive/mcp/_schema.py`, `client.py:696-865`, `server.py:359-375`,
    `types.py:79-86`, `tests/test_mcp_schema.py`, `tests/test_mcp_tools.py`,
    `tests/test_mcp_server_handlers.py:1221-1252`); the tests were not run here. The value count of
    FR-186 acceptance 1 (4 + n) is derived from reading `_schema.py:506-672` and agrees with the
    test's comment (`tests/test_mcp_schema.py:544-562`).

- The protocol sentences behind C-16 were re-read on 2026-12-15 only through a summarizing fetch of
    the `2026-07-28` tag (per WebExplorer): "Clients **SHOULD** validate structured results against
    this schema" in `tools.mdx`, whose line number it could not give (this document keeps
    `tools.mdx:515` as cited since D-53), and "Clients and servers MUST validate schemas according
    to their declared or default dialect" in `basic/index.mdx`, JSON Schema Usage.

- The behavior behind D-110, D-111 and D-113 (FR-20, FR-59, FR-189) is read from the code and tests
    at e006f4a (`src/draive/mcp/client.py:335-341`, `peer.py:280-307`, `http.py:1054-1057`,
    `1143-1160`, `_schema.py:835-868`, `tests/test_mcp_client_lifecycle.py:239-262`,
    `tests/test_mcp_schema.py:712-729`); the tests were not run here, and no test at e006f4a covers
    a slow authentication hook against the deadline (FR-20 acceptance 4 and 5).

- The costs of a message at the limit in [Failure modes](#failure-modes) (about 9 s for an
    `inputSchema` of about 60 MB, 0.24 s for 6 MB) come from the brief of D-112, measured before
    D-112 and not repeated here; the 2 to 3 s at 16 MiB is extrapolated from them, not measured.

- The behavior behind D-114 to D-119 (FR-80, FR-84, FR-88, FR-90, FR-111, FR-117, FR-120, FR-128,
    FR-138 and FR-190 to FR-192) is read from the code and tests at e006f4a
    (`src/draive/mcp/http.py`, `src/draive/claude/_bridge.py`, `src/draive/claude/launch.py`,
    `tests/test_mcp_endpoint.py`, `tests/test_claude_tools.py`, `tests/test_claude_launch.py`,
    `tests/test_claude_bridge_runs.py`); the tests were not run for this document.

- That Claude Code applies the `env` of its settings over its process environment (FR-90, FR-128,
    D-117) rests on the main agent's triage and the comment at `src/draive/claude/launch.py:923-925`
    (at e006f4a); it was not probed, and no reference of this document states it.

- The h11 facts of FR-190 and FR-192 are read from h11 0.16.0 and uvicorn 0.56.0 as installed, not
    run here: that a response with `Connection: close` disables keep-alive
    (`h11/_connection.py:84-90`, `305-308`), after which uvicorn closes the connection
    (`uvicorn/protocols/http/h11_impl.py:523-526`); that the client's side stays `IDLE` until the
    headers of a request are complete is taken from the bridge's use of it
    (`src/draive/claude/_bridge.py:212-221` at e006f4a) and the tests of FR-190, not from h11's
    source.

- The probes behind D-120 come from the brief of round 19 (the focused security re-check of
    2026-12-15) and were not repeated here: with the cap of D-118, 96 of 96 authorized calls refused
    with 503 over 24 s while a local process without the token held 64 idle connections renewed at
    each header deadline; without it, under `ulimit -n 256`, 399 renewed idle connections made the
    host process fail `open()` and subprocess spawns with `EMFILE` until the flood stopped
    ([Failure modes](#failure-modes)).

- The behavior behind D-120 and D-121 (FR-7, FR-117, FR-138, FR-190, FR-193) is read from
    `src/draive/mcp/http.py`, `src/draive/claude/_bridge.py`, `tests/test_claude_tools.py` and
    `tests/test_mcp_endpoint.py` at e006f4a; the tests were not run for this document. No test
    covers FR-7 acceptance 6 (members the types do not declare ignored); it rests on
    `ignore_extra=True` at `src/draive/mcp/http.py:737-741` at e006f4a.

- FR-194 and its test are read with `git show` at fae116f; the test was not run for this document.

## Traceability

Each requirement with its source, the number of its acceptance criteria and the requirements it
depends on. Decisions D-1 to D-5 trace to the brief, D-6 to D-38 and D-54 to D-57 to the user's
answers of 2026-12-07, D-64 to the user's decisions in TDS-002 (its RQ-8 to the main agent's TDS-002
D-27), D-65 to the user's decisions in TDS-003 (its RQ-1, the derived extension's form and the
`poll_interval` default to the main agent's TDS-003 D-31 and D-35), D-66 to the main agent's review
triage in TDS-003 version 0.4, D-67 and D-68 to the user's answers of 2026-12-12, and D-39 to D-53
and D-58 to D-63 to the main agent's triage of the two independent reviews of 2026-12-07, not to the
user. D-69 to D-75 trace to the user's decisions of 2026-12-14, D-76 to D-78 to the SubtaskManager's
decisions delegated by the user (D-73) or taken within D-69, D-79 to D-91 and D-95 to the main
agent's review triage of 2026-12-14, D-92 and D-94 to the user's answers of 2026-12-14, D-93 to the
main agent's triage of D-92, D-96 and D-97 to the main agent's brief of 2026-12-14 (haiway 0.73.0),
and D-98 to D-100 to the main agent's brief of 2026-12-14 (plan step 0.4), D-101 to D-104 to the
user's decisions of 2026-12-15, and D-105 to D-107 and D-109 to the user's answers of 2026-12-15 to
Q-5 to Q-8, D-108 to the coordinator within D-107, D-110 to D-112 to the user's answers of
2026-12-15 to Q-9, Q-11 and Q-12, D-113 to the coordinator, D-114 to D-116 to the user's answers of
2026-12-15 to Q-1 to Q-3 of the R2 review, D-117 to the main agent's triage of that review, and
D-118 and D-119 to the SubtaskManager within D-114, and D-120 and D-121 to the user's answers of
2026-12-15 to Q-4 and Q-5 of the R2 re-check, and D-122 and D-123 to the main agent's brief of
2026-12-16 (haiway 0.73.1 and the landed MCP swap), D-124 to the user's answer of 2026-12-16 to
OQ-37, D-125 and D-127 to the main agent's briefs of 2026-12-16, D-126 to the user's decision of
2026-12-16 in TDS-002 (its D-66), and D-128 to the user's decision of 2026-12-17 in TDS-003 (its
D-82), and D-129 to the user's decision of 2026-12-17 in TDS-003 (its D-85), and D-130 to the user's
decision of 2026-12-17 in TDS-003 (its D-86) and the main agent's brief of 2026-12-17, and D-131 and
D-133 to the user's decisions of 2026-12-18 after the interop testing (D-131 in TDS-003, its D-87),
and D-132 and D-134 to the main agent's brief of 2026-12-18 ([Decisions](#decisions)).

| ID                                                                   | Title                                               | Source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Acceptance criteria | Depends on                                           |
| -------------------------------------------------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ---------------------------------------------------- |
| [FR-1](#fr-1--message-format)                                        | Message format                                      | [R-2](#references), Messages.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | —                                                    |
| [FR-2](#fr-2--malformed-input)                                       | Malformed input                                     | [R-12](#references), `schema.ts:312-316`; [R-2](#references), Error Responses; [R-5](#references), Sending Messages 5. D-63.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 3                   | FR-138                                               |
| [FR-3](#fr-3--unique-outstanding-request-ids)                        | Unique outstanding request IDs                      | [R-2](#references), Requests; derived: a per-entering counter is the one scheme that needs no reuse check. D-48.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 2                   | —                                                    |
| [FR-4](#fr-4--batches)                                               | Batches                                             | [R-24](#references) (batching removed); [R-5](#references), Sending Messages 4 (one message per POST).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 1                   | FR-138                                               |
| [FR-5](#fr-5--unknown-methods)                                       | Unknown methods                                     | [R-12](#references), `schema.ts:314`; D-8.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                                                    |
| [FR-6](#fr-6--request-metadata)                                      | Request metadata                                    | [R-2](#references), `_meta`; derived for clientInfo: the implementation name and version are what `Implementation` describes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | FR-68, FR-78                                         |
| [FR-7](#fr-7--missing-or-malformed-request-metadata)                 | Missing or malformed request metadata               | [R-2](#references), `_meta`. D-121; `src/draive/mcp/http.py:706-745` at e006f4a; `tests/test_mcp_endpoint.py:700-734` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 6                   | FR-138                                               |
| [FR-8](#fr-8--unsupported-protocol-version)                          | Unsupported protocol version                        | [R-3](#references), Protocol Version Negotiation; D-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 1                   | FR-138                                               |
| [FR-9](#fr-9--no-mutual-version)                                     | No mutual version                                   | [R-3](#references), Protocol Version Negotiation; D-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 1                   | —                                                    |
| [FR-10](#fr-10--result-envelope)                                     | Result envelope                                     | [R-2](#references), Responses and `_meta`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                                                    |
| [FR-11](#fr-11--result-types-on-the-client)                          | Result types on the client                          | [R-2](#references), ResultType.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-28                                                |
| [FR-12](#fr-12--serverdiscover)                                      | `server/discover`                                   | [R-3](#references); [R-8](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | FR-16, FR-57                                         |
| [FR-13](#fr-13--discovery-on-entering)                               | Discovery on entering                               | [R-5](#references), Backward Compatibility; [R-14](#references) (features only after the server's declaration); D-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 2                   | FR-9, FR-20, FR-71, FR-89                            |
| [FR-14](#fr-14--missing-client-capability)                           | Missing client capability                           | [R-2](#references), `_meta`; [R-3](#references), Extension Negotiation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | —                                                    |
| [FR-15](#fr-15--retired-error-codes)                                 | Retired error codes                                 | [R-2](#references), Error Codes; [R-19](#references), Error Handling.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                                    |
| [FR-16](#fr-16--cache-fields)                                        | Cache fields                                        | [R-1](#references), Minor 5; [R-12](#references), `schema.ts:1081-1110`; D-15.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 1                   | —                                                    |
| [FR-17](#fr-17--client-caching)                                      | Client caching                                      | [R-9](#references); D-14; derived for the smallest `ttlMs` of a paginated listing: a reused listing is stale once any of its pages is. D-103 (a dropped result is not reused).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 3                   | FR-184                                               |
| [FR-18](#fr-18--server-pagination)                                   | Server pagination                                   | [R-10](#references); D-21.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | —                                                    |
| [FR-19](#fr-19--client-pagination)                                   | Client pagination                                   | `src/draive/mcp/client.py:480-498`; D-103; the tolerance of FR-20.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 3                   | FR-20                                                |
| [FR-20](#fr-20--request-timeout)                                     | Request timeout                                     | [R-16](#references), Timeouts; D-16; D-44; D-111; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`; `src/draive/mcp/peer.py:280-307` and `http.py:1054-1057` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 5                   | FR-21                                                |
| [FR-21](#fr-21--caller-cancellation)                                 | Caller cancellation                                 | [R-16](#references), Transport-Specific Cancellation; [R-5](#references), Sending Messages (Note); D-53.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 1                   | —                                                    |
| [FR-22](#fr-22--server-side-cancellation)                            | Server-side cancellation                            | [R-16](#references), Behavior Requirements; [R-5](#references), Cancellation; ASGI HTTP connection scope (`http.disconnect` message, see [Unverified](#unverified)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |
| [FR-23](#fr-23--cancellation-notifications-over-http)                | Cancellation notifications over HTTP                | [R-5](#references), Sending Messages 5 and Note; [R-16](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                                    |
| [FR-24](#fr-24--progress)                                            | Progress                                            | [R-17](#references); D-19.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                                                    |
| [FR-25](#fr-25--subscriptionslisten-on-the-server)                   | `subscriptions/listen` on the server                | [R-7](#references), `subscriptions.mdx:7-10`, `54-56`, `118-125`, `130-158`; [R-16](#references), `cancellation.mdx:11-14`; [R-2](#references), Overview; D-71.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-26, FR-167                                        |
| [FR-26](#fr-26--acknowledged-notification-types)                     | Acknowledged notification types                     | [R-7](#references), `subscriptions.mdx:61-62`; `src/draive/mcp/server.py:80-124` (fixed tools and resources). D-71; TDS-003 FR-59. [R-42](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 2                   | —                                                    |
| [FR-27](#fr-27--subscriptions-on-the-client)                         | Subscriptions on the client                         | [R-7](#references); [R-2](#references), Overview; D-14.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | FR-21                                                |
| [FR-28](#fr-28--input-required-results)                              | Input-required results                              | [R-6](#references), Client Requirements; D-7; D-16. [R-12](#references), `schema.ts:600-608`, `1206`, `1863`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 2                   | —                                                    |
| [FR-29](#fr-29--undeclared-input-requests)                           | Undeclared input requests                           | [R-6](#references), Server Requirements 6-7; D-7.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                                    |
| [FR-30](#fr-30--server-side-mrtr-for-draive-tools-withdrawn)         | Server-side MRTR for draive tools (withdrawn)       | Withdrawn by [D-7](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-31](#fr-31--stream-framing-withdrawn)                            | Stream framing (withdrawn)                          | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-32](#fr-32--stdio-client-process-withdrawn)                      | stdio client process (withdrawn)                    | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-33](#fr-33--stdio-client-shutdown-withdrawn)                     | stdio client shutdown (withdrawn)                   | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-34](#fr-34--unexpected-server-exit-withdrawn)                    | Unexpected server exit (withdrawn)                  | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-35](#fr-35--stream-server-withdrawn)                             | Stream server (withdrawn)                           | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-36](#fr-36--end-of-input-withdrawn)                              | End of input (withdrawn)                            | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-37](#fr-37--http-client-requests)                                | HTTP client requests                                | [R-5](#references), Sending Messages, Request Metadata, Value Encoding; D-110. D-131; D-132; [R-5](#references), `streamable-http.mdx:286-291`; TDS-003 [R-4](TDS-003-mcp-tasks.md#references), `tasks.md:511`; `src/draive/mcp/http.py:114-123`, `1121-1145` and `tests/test_mcp_transport.py:430-463` at 24bc06a.                                                                                                                                                                                                                                                                                                                                                     | 4                   | —                                                    |
| [FR-38](#fr-38--x-mcp-header)                                        | `x-mcp-header`                                      | [R-5](#references), Custom Headers from Tool Parameters; [R-18](#references), x-mcp-header.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 2                   | FR-37                                                |
| [FR-39](#fr-39--http-client-cancellation)                            | HTTP client cancellation                            | [R-5](#references), Cancellation; [R-16](#references). D-53.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 1                   | FR-21                                                |
| [FR-40](#fr-40--http-server-validation)                              | HTTP server validation                              | [R-5](#references), Security & Endpoint, Server Validation, Protocol Version Header, Earlier Streamable HTTP Revisions; 413 per [R-34](#references) (see [Unverified](#unverified)); D-11; D-16. D-62. Header case: [R-44](#references); [R-42](#references); D-99. Default `message_limit`: D-112. Named methods: D-131; D-132; `src/draive/mcp/http.py:114-123`, `816-824`, `tests/test_mcp_endpoint.py:641-711` and `tests/test_mcp_tasks_server.py:889-921` at 24bc06a.                                                                                                                                                                                             | 9                   | FR-138                                               |
| [FR-41](#fr-41--http-response-mode)                                  | HTTP response mode                                  | [R-5](#references), Sending Messages 6 and Receiving Messages; D-17; D-71.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | —                                                    |
| [FR-42](#fr-42--legacy-http-headers)                                 | Legacy HTTP headers                                 | [R-5](#references), Earlier Streamable HTTP Revisions; D-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 1                   | —                                                    |
| [FR-43](#fr-43--http-disconnect-withdrawn)                           | HTTP disconnect (withdrawn)                         | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-44](#fr-44--dual-era-stdio-client-withdrawn)                     | Dual-era stdio client (withdrawn)                   | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-45](#fr-45--dual-era-http-client-withdrawn)                      | Dual-era HTTP client (withdrawn)                    | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-46](#fr-46--dual-era-server-withdrawn)                           | Dual-era server (withdrawn)                         | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-47](#fr-47--httpsse-withdrawn)                                   | HTTP+SSE (withdrawn)                                | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-48](#fr-48--toolslist)                                           | `tools/list`                                        | [R-18](#references), Listing Tools, Tool; `src/draive/mcp/server.py:359-376`, `640-670`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 2                   | —                                                    |
| [FR-49](#fr-49--toolscall-failures)                                  | `tools/call` failures                               | D-5; [R-18](#references), Error Handling; `src/draive/tools/toolbox.py:743-749`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 2                   | —                                                    |
| [FR-50](#fr-50--unknown-tool)                                        | Unknown tool                                        | [R-18](#references), Error Handling.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |
| [FR-51](#fr-51--argument-errors)                                     | Argument errors                                     | [R-18](#references), Error Handling; `src/draive/mcp/server.py:386-397`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 1                   | —                                                    |
| [FR-52](#fr-52--structured-content)                                  | Structured content                                  | [R-18](#references), Structured Content; D-18; D-31; `src/draive/multimodal/artifact.py:12-50`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | —                                                    |
| [FR-53](#fr-53--resources)                                           | Resources                                           | `src/draive/mcp/server.py:231-352`; [R-19](#references), Error Handling. D-64; TDS-002 FR-9.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 2                   | —                                                    |
| [FR-54](#fr-54--resource-contents)                                   | Resource contents                                   | `src/draive/mcp/server.py:462-529`. D-64; TDS-002 FR-9.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 3                   | —                                                    |
| [FR-55](#fr-55--prompts-on-the-server-withdrawn)                     | Prompts on the server (withdrawn)                   | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-56](#fr-56--completions-withdrawn)                               | Completions (withdrawn)                             | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-57](#fr-57--server-capabilities)                                 | Server capabilities                                 | [R-12](#references), `schema.ts:793-890`; D-5; D-8; D-9. D-64; TDS-002 FR-2. D-65; TDS-003 FR-1.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 2                   | —                                                    |
| [FR-58](#fr-58--client-features)                                     | Client features                                     | `src/draive/mcp/client.py:636-698`; [R-14](#references) (use only declared features).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                                    |
| [FR-59](#fr-59--remote-tool-conversion)                              | Remote tool conversion                              | `src/draive/mcp/client.py:500-519`, `856-1307`; [R-18](#references), Tool and Structured Content; D-105; C-16; `src/draive/mcp/client.py:780-842`, `_schema.py:98-189`, `674-721` and `tests/test_mcp_tools.py` at e006f4a; [R-2](#references), `$ref` Resolution; D-113; `_schema.py:835-868` and `tests/test_mcp_schema.py:712-729` at e006f4a. D-133; D-134; [R-45](#references), §10.2, §11.3; `_schema.py:70-74`, `531`, `730-767`, `tests/test_mcp_schema.py:379-428`, `835-922` and `tests/test_mcp_tools.py:447-468` at 24bc06a.                                                                                                                                | 11                  | FR-60, FR-75, FR-186                                 |
| [FR-60](#fr-60--remote-tool-errors)                                  | Remote tool errors                                  | D-5; `src/draive/mcp/client.py:531-541`; `src/draive/tools/toolbox.py:704-714`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 1                   | —                                                    |
| [FR-61](#fr-61--content-conversion)                                  | Content conversion                                  | `src/draive/mcp/client.py:416`, `753-825`; `src/draive/mcp/server.py:532-637`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 2                   | —                                                    |
| [FR-62](#fr-62--resource-uris-and-routing)                           | Resource URIs and routing                           | `src/draive/mcp/client.py:322-454`, `552-613`, `1336-1512`. `src/draive/mcp/client.py:273`, `297`; D-64 (TDS-002 D-27).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 2                   | —                                                    |
| [FR-63](#fr-63--tool-name-collisions)                                | Tool name collisions                                | [R-18](#references), Tool Names; D-13; derived for the remaining clash: D-13 keeps non-colliding names.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 2                   | —                                                    |
| [FR-64](#fr-64--prompts-on-the-client-withdrawn)                     | Prompts on the client (withdrawn)                   | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-65](#fr-65--extension-identifiers)                               | Extension identifiers                               | [R-3](#references), Extension Negotiation; [R-2](#references), `_meta`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | —                                                    |
| [FR-66](#fr-66--advertised-extensions)                               | Advertised extensions                               | [R-3](#references); [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | —                                                    |
| [FR-67](#fr-67--request-context)                                     | Request context                                     | [R-2](#references), Statelessness. D-65; TDS-003 FR-11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | —                                                    |
| [FR-68](#fr-68--client-extensions-on-the-wire)                       | Client extensions on the wire                       | [R-2](#references), `_meta` and ResultType.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 1                   | —                                                    |
| [FR-69](#fr-69--extension-methods)                                   | Extension methods                                   | [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-14, FR-138                                        |
| [FR-70](#fr-70--dispatch-wrapping)                                   | Dispatch wrapping                                   | [R-13](#references) (durable task before the response, `resultType: "task"`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 2                   | —                                                    |
| [FR-71](#fr-71--exceptions)                                          | Exceptions                                          | D-1; `src/draive/mcp/client.py:456-470`. D-105; `src/draive/tools/function.py:118-132` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 2                   | —                                                    |
| [FR-72](#fr-72--logging)                                             | Logging                                             | D-1; `AGENTS.md` Security & Secrets.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |
| [FR-73](#fr-73--metrics)                                             | Metrics                                             | D-22; `.venv/lib/python3.15/site-packages/haiway/context/observability.py:198` (metric kinds); derived for the outcome values: they mirror the end states of FR-20 to FR-22 and FR-71.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 2                   | FR-20, FR-21, FR-22, FR-187                          |
| [FR-74](#fr-74--ref-resolution-withdrawn)                            | `$ref` resolution (withdrawn)                       | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-75](#fr-75--schema-limits)                                       | Schema limits                                       | [R-2](#references), Composition-Keyword Resource Use; D-16; D-75; D-105; `src/draive/mcp/types.py:79-82` and `tests/test_mcp_schema.py:463-488`, `647-664` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 5                   | FR-59                                                |
| [FR-76](#fr-76--http-body-limit)                                     | HTTP body limit                                     | derived: the same bound as the server's request limit of FR-40; D-16; D-112; `src/draive/mcp/types.py:87` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                                    |
| [FR-77](#fr-77--authorization-withdrawn)                             | Authorization (withdrawn)                           | Withdrawn by [D-10](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-78](#fr-78--declared-client-capabilities)                        | Declared client capabilities                        | D-5; D-7; D-9.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 1                   | —                                                    |
| [FR-79](#fr-79--elicitation-on-the-client-withdrawn)                 | Elicitation on the client (withdrawn)               | Withdrawn by [D-7](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                                                    |
| [FR-80](#fr-80--packaging)                                           | Packaging                                           | D-1; D-11; D-28; D-80; D-105; `pyproject.toml:46`, `55`, `69`; `uv.lock:2561-2570`. D-119.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | —                                                    |
| [FR-81](#fr-81--import-guard)                                        | Import guard                                        | `src/draive/mcp/__init__.py:1-6`; D-11; D-105.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 2                   | —                                                    |
| [FR-82](#fr-82--tools-bridge-serving)                                | Tools bridge serving                                | D-20; D-28; D-85; [R-5](#references), Security & Endpoint 2; `src/draive/claude/tools.py:136`, `214-232`. D-64; TDS-002 FR-59. D-65; FR-160.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 3                   | FR-115, FR-135, FR-160, FR-161                       |
| [FR-83](#fr-83--tests)                                               | Tests                                               | inventory in [Compatibility and migration](#compatibility-and-migration); D-20.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-115, FR-123                                       |
| [FR-84](#fr-84--documentation)                                       | Documentation                                       | `AGENTS.md` Documentation; `docs/cookbooks/BasicMCP.md:23-24`, `87-96`; `docs/guides/ClaudeCode.md:731-762`; `skills/draive/references/providers-and-data.md:131-135`, `166-180` (per CodeExplorer report). D-39; D-42; D-69; D-70; D-73; D-76; D-78; D-92; D-93; D-95. D-99; [R-43](#references). D-117.                                                                                                                                                                                                                                                                                                                                                               | 4                   | FR-90, FR-91, FR-114, FR-128, FR-140, FR-172, FR-173 |
| [FR-85](#fr-85--removed-constructors)                                | Removed constructors                                | D-4; D-6; D-20; [R-1](#references), Deprecated 2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                                    |
| [FR-86](#fr-86--client-result-completion)                            | Client result completion                            | [R-13](#references) (`tasks/get` polling after `resultType: "task"`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-11                                                |
| [FR-87](#fr-87--extension-fallback)                                  | Extension fallback                                  | [R-3](#references), Extension Negotiation. D-65; TDS-003 FR-4; FR-153.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 4                   | FR-14, FR-70                                         |
| [FR-88](#fr-88--initialize-from-legacy-clients)                      | `initialize` from legacy clients                    | [R-3](#references), Backward Compatibility ("SHOULD name the protocol versions it supports in any error it returns to an `initialize` request"); D-6. D-41. D-114.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 2                   | FR-138                                               |
| [FR-89](#fr-89--legacy-servers)                                      | Legacy servers                                      | [R-5](#references), Backward Compatibility; D-6. D-40. D-57.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 4                   | FR-123                                               |
| [FR-90](#fr-90--claude-code-negotiation-pins)                        | Claude Code negotiation pins                        | D-6; D-23; [R-23](#references), MCP client runtimes; [R-27](#references); `src/draive/claude/launch.py:601-687` at 6d88d83. D-64; TDS-002 FR-60. D-99; [R-42](#references). D-117; `src/draive/claude/launch.py:349-356`, `895-941` and `tests/test_claude_launch.py:1646-1723` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                             | 6                   | —                                                    |
| [FR-91](#fr-91--claude-code-version-floor)                           | Claude Code version floor                           | [R-40](#references); [R-23](#references), MCP client runtimes; [R-26](#references), 2.1.292; D-6; D-23.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | FR-90                                                |
| [FR-92](#fr-92--legacy-claude-code-failure)                          | Legacy Claude Code failure                          | `src/draive/claude/agent.py:984-991`; D-6.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | FR-88, FR-90                                         |
| [FR-93](#fr-93--authorization-configuration-withdrawn)               | Authorization configuration (withdrawn)             | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-94](#fr-94--unauthorized-responses-withdrawn)                    | Unauthorized responses (withdrawn)                  | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-95](#fr-95--protected-resource-metadata-withdrawn)               | Protected resource metadata (withdrawn)             | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-96](#fr-96--canonical-server-uri-withdrawn)                      | Canonical server URI (withdrawn)                    | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-97](#fr-97--authorization-server-selection-withdrawn)            | Authorization server selection (withdrawn)          | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-98](#fr-98--authorization-server-metadata-withdrawn)             | Authorization server metadata (withdrawn)           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-99](#fr-99--pkce-withdrawn)                                      | PKCE (withdrawn)                                    | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-100](#fr-100--registration-selection-withdrawn)                  | Registration selection (withdrawn)                  | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-101](#fr-101--authorization-request-withdrawn)                   | Authorization request (withdrawn)                   | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-102](#fr-102--authorization-response-withdrawn)                  | Authorization response (withdrawn)                  | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-103](#fr-103--token-request-withdrawn)                           | Token request (withdrawn)                           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-104](#fr-104--token-storage-withdrawn)                           | Token storage (withdrawn)                           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-105](#fr-105--token-use-withdrawn)                               | Token use (withdrawn)                               | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-106](#fr-106--refresh-withdrawn)                                 | Refresh (withdrawn)                                 | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-107](#fr-107--step-up-withdrawn)                                 | Step-up (withdrawn)                                 | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-108](#fr-108--one-flow-at-a-time-withdrawn)                      | One flow at a time (withdrawn)                      | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-109](#fr-109--https-endpoints-withdrawn)                         | HTTPS endpoints (withdrawn)                         | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-110](#fr-110--oauth-secrets-withdrawn)                           | OAuth secrets (withdrawn)                           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-111](#fr-111--server-authorization)                              | Server authorization                                | D-24; D-34; D-74; [R-5](#references), Security & Endpoint 3; derived for the `challenge` format: auth parameters are tokens with quoted-string values in a `WWW-Authenticate` header, and for 500 on exceptions: an exception is no verdict on the token. D-41; D-69; D-92. D-114; `src/draive/mcp/http.py:308-331`, `372-421` at e006f4a.                                                                                                                                                                                                                                                                                                                              | 6                   | FR-138, FR-174                                       |
| [FR-112](#fr-112--metadata-fetch-limits-withdrawn)                   | Metadata fetch limits (withdrawn)                   | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-113](#fr-113--codex-live-fixture)                                | Codex live fixture                                  | D-26; D-27; `tests/test_codex_live.py:579-640`, `670` (per CodeExplorer report).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 1                   | —                                                    |
| [FR-114](#fr-114--endpoint-without-its-serving-state)                | Endpoint without its serving state                  | D-39; D-69; D-76; `.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-213`, `233-266`; `haiway/starlette/middleware.py:184-193`; [R-41](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 3                   | FR-131, FR-138                                       |
| [FR-115](#fr-115--bridge-token)                                      | Bridge token                                        | D-24; D-29; D-34; D-82; `src/draive/claude/_storage.py:194-210` (0700 directory today); [R-5](#references), Security & Endpoint 3; derived for 32 octets: 256 bits, beyond guessing.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 4                   | FR-111                                               |
| [FR-116](#fr-116--claude-code-server-entry)                          | Claude Code server entry                            | D-29; [R-23](#references), HTTP servers and authentication (per WebExplorer); `src/draive/claude/launch.py:224-225`, `342-343`, `869-881`. D-64; TDS-002 FR-59.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-115                                               |
| [FR-117](#fr-117--bridge-lifecycle)                                  | Bridge lifecycle                                    | D-28; D-52; D-77; D-80; `.venv/lib/python3.15/site-packages/uvicorn/server.py:88-113`, `115-205`, `281-308`, `328-346`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:214`, `420-426`; `src/draive/claude/tools.py:101-165`, `175-232`; `src/draive/claude/agent.py:551-562`. D-64. D-114; D-118; D-119; D-120; `src/draive/claude/_bridge.py:24-35`, `123-157` and `tests/test_claude_tools.py:408-477` at e006f4a; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:158-174`, `229-239`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/flow_control.py:42-54`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:229`. | 6                   | FR-82, FR-135, FR-161, FR-190, FR-192                |
| [FR-118](#fr-118--no-sandbox-allowance-for-the-bridge)               | No sandbox allowance for the bridge                 | [R-35](#references) (per WebExplorer); `src/draive/claude/config.py:758-766` at 6d88d83; `src/draive/claude/_settings.py:829-834`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 1                   | —                                                    |
| [FR-119](#fr-119--relay-removal)                                     | Relay removal                                       | D-20; `src/draive/claude/tools.py:35`, `157`, `172`; `src/draive/claude/_mcp_relay.py:25-55`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | —                                                    |
| [FR-120](#fr-120--process-wide-state-of-the-bridge)                  | Process-wide state of the bridge                    | D-28; D-52; D-61; D-80; `AGENTS.md` Logging & Observability; `.venv/lib/python3.15/site-packages/uvicorn/server.py:101-113`, `197-203`, `282-321`, `328-346`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:304`, `388-430`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:155-240`, `415-437`. D-116; D-119; D-120; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:58-59`, `483-491`; `src/draive/claude/_bridge.py:160-185` and `tests/test_claude_bridge_runs.py:230-283` at e006f4a.                                                                                                                       | 4                   | FR-117                                               |
| [FR-121](#fr-121--closing-subscriptions-withdrawn)                   | Closing subscriptions (withdrawn)                   | Withdrawn by [D-71](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-122](#fr-122--client-authentication-headers)                     | Client authentication headers                       | D-34; [R-5](#references), Request Metadata; derived for the collision rule (one owner per header) and for the parameter (per-server credentials).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 3                   | FR-37                                                |
| [FR-123](#fr-123--rejected-requests)                                 | Rejected requests                                   | D-34; D-35 (default limit 1); [R-15](#references) (401 and 403 carry the challenges an OAuth client acts on). D-48.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 3                   | FR-3, FR-122                                         |
| [FR-124](#fr-124--authentication-secrets)                            | Authentication secrets                              | D-34; D-81; `AGENTS.md` Security & Secrets; `.venv/lib/python3.15/site-packages/haiway/types/sensitive.py:13-22`, `53-56`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | FR-122                                               |
| [FR-125](#fr-125--codex-mcp-servers-over-http-only)                  | Codex MCP servers over HTTP only                    | D-27; `src/draive/codex/config.py:29`, `53-54`, `68-74`, `393-470`, `533-561`; `src/draive/codex/runtime.py:1033`, `1068-1086` (per CodeExplorer report, `config.py` lines opened in part). `src/draive/codex/__init__.py:8`, `15`, `73`, `92`.                                                                                                                                                                                                                                                                                                                                                                                                                         | 3                   | —                                                    |
| [FR-126](#fr-126--codex-stdio-tests-and-docs)                        | Codex stdio tests and docs                          | D-27; the test classification and doc lines per CodeExplorer report.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |
| [FR-127](#fr-127--claude-code-mcp-servers-over-http-only)            | Claude Code MCP servers over HTTP only              | D-27; `src/draive/claude/config.py:682-684`, `772-774`; `src/draive/claude/launch.py:869-881`; [R-23](#references) (entry without `type` is stdio, per WebExplorer); test lines per CodeExplorer report.                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 3                   | FR-116                                               |
| [FR-128](#fr-128--loopback-proxy-bypass)                             | Loopback proxy bypass                               | D-46; `src/draive/claude/launch.py:82-99`, `607-659`. D-99; [R-42](#references). D-115; D-117; `src/draive/claude/launch.py:349-356`, `895-941` and `tests/test_claude_launch.py:1584-1723` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 10                  | FR-90                                                |
| [FR-129](#fr-129--bridge-startup-failure)                            | Bridge startup failure                              | D-47; `.venv/lib/python3.15/site-packages/uvicorn/server.py:115-118`, `189-192`; `src/draive/claude/agent.py:551-562`. D-64; TDS-002 FR-17.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 3                   | FR-117, FR-161                                       |
| [FR-130](#fr-130--endpoint-url-validation)                           | Endpoint URL validation                             | D-43; `src/draive/mcp/client.py:234-277`, `1328`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 2                   | —                                                    |
| [FR-131](#fr-131--server-as-a-disposable)                            | Server as a disposable                              | D-69; D-86; `.venv/lib/python3.15/site-packages/haiway/starlette/context.py:194-231`; `haiway/context/disposables.py:107-171`; [R-41](#references). D-64; TDS-002 FR-17. TDS-003 FR-7, FR-68.                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 4                   | —                                                    |
| [FR-132](#fr-132--lifespan-entered-once-withdrawn)                   | Lifespan entered once (withdrawn)                   | Withdrawn by [D-69](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-133](#fr-133--convenience-application)                           | Convenience application                             | D-69; D-74; D-91; D-92; D-93; `.venv/lib/python3.15/site-packages/haiway/starlette/context.py:39`, `122-157`, `194-231`, `283-337`; `haiway/starlette/application.py:16-106`; `haiway/starlette/middleware.py:184-193`.                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 6                   | FR-131, FR-134, FR-174                               |
| [FR-134](#fr-134--path-independent-endpoint)                         | Path-independent endpoint                           | D-39; D-91; `.venv/lib/python3.15/site-packages/starlette/routing.py:206-249`, `224-234`, `718-733`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 3                   | —                                                    |
| [FR-135](#fr-135--bridge-routing)                                    | Bridge routing                                      | D-39; FR-116; `.venv/lib/python3.15/site-packages/starlette/routing.py:372-410`, `718-733`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 2                   | FR-161                                               |
| [FR-136](#fr-136--bridge-request-context)                            | Bridge request context                              | D-45; D-80; `src/draive/claude/tools.py:154-158`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:256-262`. D-129; `src/draive/claude/_bridge.py:150-187`, `291-302`, `368` at 909456b.                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 4                   | FR-161                                               |
| [FR-137](#fr-137--request-scope-of-the-endpoint)                     | Request scope of the endpoint                       | D-69; `.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-193`; `haiway/context/scope.py:93-109`; [R-41](#references). D-65; TDS-003 FR-3, FR-11. D-92. D-95.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 5                   | FR-114, FR-138, FR-174                               |
| [FR-138](#fr-138--order-of-endpoint-checks)                          | Order of endpoint checks                            | D-41; derived for steps 4 to 6 and for the content of step 8; [R-5](#references), Server Validation. D-62; D-63; D-69; D-71; [R-5](#references), `streamable-http.mdx:80-81`, `683-684`; D-92. D-99; [R-42](#references). D-114; `src/draive/mcp/http.py:303-370`, `610-760` and `tests/test_mcp_endpoint.py:573-589`, `1186-1266`, `1433-1441` at e006f4a. D-121; `tests/test_mcp_endpoint.py:754-771` at e006f4a. D-131; D-132; `src/draive/mcp/http.py:114-123`, `694-705`, `816-824` at 24bc06a.                                                                                                                                                                    | 10                  | —                                                    |
| [FR-139](#fr-139--http-client-of-mcpclient)                          | HTTP client of `MCPClient`                          | D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`, `134-140`; `.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:358-411`. D-59; `.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:379-382`.                                                                                                                                                                                                                                                                                                                                                                                                                       | 3                   | FR-20                                                |
| [FR-140](#fr-140--redirects)                                         | Redirects                                           | D-44; `src/draive/mcp/client.py:255-257`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 2                   | FR-139                                               |
| [FR-141](#fr-141--subscription-read-timeout)                         | Subscription read timeout                           | D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`; [R-5](#references), `streamable-http.mdx:148`. D-54.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 3                   | FR-27, FR-139                                        |
| [FR-142](#fr-142--graceful-end-of-a-subscription-on-the-client)      | Graceful end of a subscription on the client        | D-49; [R-7](#references), Graceful Closure.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 1                   | FR-25, FR-27                                         |
| [FR-143](#fr-143--retired-error-codes-on-the-client)                 | Retired error codes on the client                   | [R-2](#references), Error Codes; [R-19](#references), Error Handling; `src/draive/resources/types.py:329-365` (`None` means missing).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 2                   | —                                                    |
| [FR-144](#fr-144--progress-on-the-server)                            | Progress on the server                              | [R-17](#references); D-19.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                                                    |
| [FR-145](#fr-145--structured-content-on-the-client)                  | Structured content on the client                    | [R-18](#references), Structured Content; D-18; D-32; `src/draive/multimodal/artifact.py:12-50`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 1                   | —                                                    |
| [FR-146](#fr-146--extension-methods-on-the-client)                   | Extension methods on the client                     | [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-6, FR-11                                          |
| [FR-147](#fr-147--handler-exceptions-on-the-server)                  | Handler exceptions on the server                    | D-1; D-5.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                                                    |
| [FR-148](#fr-148--capabilities-a-server-declares)                    | Capabilities a server declares                      | D-5; D-8; D-9.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 1                   | FR-57                                                |
| [FR-149](#fr-149--no-version-check)                                  | No version check                                    | D-23.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-91                                                |
| [FR-150](#fr-150--extension-fallback-on-the-client)                  | Extension fallback on the client                    | [R-3](#references), Extension Negotiation; D-88.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 2                   | FR-13                                                |
| [FR-151](#fr-151--subscriptions-requested-after-closing-withdrawn)   | Subscriptions requested after closing (withdrawn)   | Withdrawn by [D-71](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-152](#fr-152--no-subscriptions-from-fetched-states)              | No subscriptions from fetched states                | D-14.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-58                                                |
| [FR-153](#fr-153--derived-skills-extension)                          | Derived skills extension                            | D-64; TDS-002 FR-1, TDS-002 FR-11, TDS-002 FR-12.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 2                   | FR-66, FR-69, FR-87                                  |
| [FR-154](#fr-154--skills-of-a-server)                                | Skills of a server                                  | D-64; D-72; TDS-002 FR-15.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-153                                               |
| [FR-155](#fr-155--tasks-of-a-server)                                 | Tasks of a server                                   | D-65; D-69; D-72; TDS-003 FR-27, FR-63.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 2                   | FR-156                                               |
| [FR-156](#fr-156--derived-tasks-extension)                           | Derived tasks extension                             | D-65; TDS-003 FR-1, FR-4, D-35.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 3                   | FR-66, FR-69, FR-70, FR-87                           |
| [FR-157](#fr-157--jobs-runtime-of-the-lifespan-withdrawn)            | Jobs runtime of the lifespan (withdrawn)            | Withdrawn by [D-69](#decisions) and [D-70](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 0                   | —                                                    |
| [FR-158](#fr-158--lifespan-exit-with-tasks-withdrawn)                | Lifespan exit with tasks (withdrawn)                | Withdrawn by [D-69](#decisions) and [D-77](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 0                   | —                                                    |
| [FR-159](#fr-159--serializable-request)                              | Serializable request                                | D-65; TDS-003 FR-8, FR-11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | —                                                    |
| [FR-160](#fr-160--tasks-on-the-bridge)                               | Tasks on the bridge                                 | D-65; D-70; D-82; D-89; TDS-003 FR-46, FR-61, D-28; FR-115. D-68.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 3                   | FR-82, FR-115, FR-155, FR-161, TDS-003 FR-61         |
| [FR-161](#fr-161--bridge-host)                                       | Bridge host                                         | D-69; D-86; `.venv/lib/python3.15/site-packages/haiway/context/jobs/access.py:28-59`, `101-108`; TDS-003 FR-46; D-45; D-96. D-129; `src/draive/claude/_bridge.py:150-187` at 909456b; `access.py:454-481`. D-130; TDS-002 D-61; `src/draive/claude/_bridge.py:76-102`, `142-187` at 61d6e42.                                                                                                                                                                                                                                                                                                                                                                            | 4                   | FR-131, FR-136                                       |
| [FR-162](#fr-162--principal-for-extensions)                          | Principal for extensions                            | D-65; TDS-003 FR-8, FR-29.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-111, FR-137                                       |
| [FR-163](#fr-163--tool-lookup-for-extensions)                        | Tool lookup for extensions                          | D-65; TDS-003 FR-2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 1                   | FR-48                                                |
| [FR-164](#fr-164--core-toolscall-handler-for-extensions)             | Core `tools/call` handler for extensions            | D-65; TDS-003 FR-9, FR-10. D-66; TDS-003 FR-69.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 3                   | FR-49, FR-50, FR-70, FR-147                          |
| [FR-165](#fr-165--client-session-identifier)                         | Client session identifier                           | D-65; TDS-003 FR-31.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | FR-62, FR-86                                         |
| [FR-166](#fr-166--result-conversion-for-extensions)                  | Result conversion for extensions                    | D-65; TDS-003 FR-32, D-20; D-32; D-67; D-105.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 4                   | FR-59, FR-60, FR-61, FR-145                          |
| [FR-167](#fr-167--extension-members-of-a-subscription-filter)        | Extension members of a subscription filter          | D-65; D-71; D-72; TDS-003 FR-25; FR-87.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 2                   | FR-14, FR-87                                         |
| [FR-168](#fr-168--extension-members-of-an-acknowledgement-withdrawn) | Extension members of an acknowledgement (withdrawn) | Withdrawn by [D-71](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-169](#fr-169--serving-state-of-the-lifespan-withdrawn)           | Serving state of the lifespan (withdrawn)           | Withdrawn by [D-69](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-170](#fr-170--context-of-a-result-completion-withdrawn)          | Context of a result completion (withdrawn)          | Withdrawn by [D-75](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                                                    |
| [FR-171](#fr-171--raw-result-request-for-extensions)                 | Raw-result request for extensions                   | D-72; D-75; D-128.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 4                   | FR-28, FR-86, FR-146                                 |
| [FR-172](#fr-172--single-use-client)                                 | Single-use client                                   | D-73.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 3                   | FR-13                                                |
| [FR-173](#fr-173--client-extensions-by-wrapper-class)                | Client extensions by wrapper class                  | D-73; D-78; [R-3](#references), Extension Negotiation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 4                   | FR-68                                                |
| [FR-174](#fr-174--observability-scope-of-the-endpoint)               | Observability scope of the endpoint                 | D-92; D-93; D-95; `.venv/lib/python3.15/site-packages/haiway/context/scope.py:84-91`, `93-109`; `haiway/context/access.py:155-165`, `207-212`; `haiway/context/observability.py:806-836`, `965-1008`, `1060-1093`, `1237-1306`; `haiway/context/identifier.py:152-153`; `haiway/context/presets.py:274-284`; `haiway/opentelemetry/observability.py:128-134`, `903-910`, `927`; `haiway/starlette/context.py:73-76`, `283-337`; `haiway/starlette/trace.py:8-40`; `haiway/starlette/types.py:9-30`; `haiway/starlette/middleware.py:184-193`.                                                                                                                           | 8                   | —                                                    |
| [FR-175](#fr-175--bridge-token-in-reported-output)                   | Bridge token in reported output                     | D-100; [R-42](#references); FR-115; `src/draive/claude/launch.py:218`, `246-254`; `src/draive/claude/process.py:233`, `966`, `1090-1113`; `src/draive/utils/_processes.py:155-173`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 1                   | FR-115, FR-116                                       |
| [FR-176](#fr-176--nested-unevaluated-keywords-withdrawn)             | Nested unevaluated keywords (withdrawn)             | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-177](#fr-177--branching-reference-cycles-withdrawn)              | Branching reference cycles (withdrawn)              | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-178](#fr-178--uniqueitems-withdrawn)                             | `uniqueItems` (withdrawn)                           | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-179](#fr-179--enum-size-withdrawn)                               | `enum` size (withdrawn)                             | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-180](#fr-180--type-array-size-withdrawn)                         | `type` array size (withdrawn)                       | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-181](#fr-181--subschema-width-withdrawn)                         | Subschema width (withdrawn)                         | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-182](#fr-182--pattern-not-evaluated-withdrawn)                   | `pattern` not evaluated (withdrawn)                 | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-183](#fr-183--patternproperties-not-evaluated-withdrawn)         | `patternProperties` not evaluated (withdrawn)       | Withdrawn by [D-105](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 0                   | —                                                    |
| [FR-184](#fr-184--resource-page-cache-limit)                         | Resource page cache limit                           | D-103.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 1                   | FR-17                                                |
| [FR-185](#fr-185--server-name-of-a-handlers-protocol-error)          | Server name of a handler's protocol error           | D-104.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 2                   | FR-69                                                |
| [FR-186](#fr-186--translated-value-limit)                            | Translated value limit                              | D-107; D-108; `src/draive/mcp/types.py:83-86`, `src/draive/mcp/_schema.py:52-53`, `565-672` and `tests/test_mcp_schema.py:491-644` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 6                   | FR-59, FR-75                                         |
| [FR-187](#fr-187--metric-label-of-methods-a-server-does-not-handle)  | Metric label of methods a server does not handle    | D-109; `src/draive/mcp/server.py:359-375` and `tests/test_mcp_server_handlers.py:1221-1252` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 4                   | FR-73                                                |
| [FR-188](#fr-188--log-of-a-method-a-server-does-not-handle)          | Log of a method a server does not handle            | D-109; `src/draive/mcp/server.py:374` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | FR-72, FR-187                                        |
| [FR-189](#fr-189--configured-headers-of-the-transport)               | Configured headers of the transport                 | D-110; `src/draive/mcp/client.py:335-341`, `http.py:910-912`, `1426-1432` and `tests/test_mcp_client_lifecycle.py:239-262` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 2                   | FR-37, FR-38, FR-124                                 |
| [FR-190](#fr-190--header-deadline-of-the-bridge)                     | Header deadline of the bridge                       | D-114; D-118; D-119; D-120; `src/draive/claude/_bridge.py:31-35`, `169-222` and `tests/test_claude_tools.py:511-582`, `609-628` at e006f4a; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:74`, `98-112`, `178-182`, `321-330`, `363-371`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:234`.                                                                                                                                                                                                                                                                                                                                          | 3                   | FR-117                                               |
| [FR-191](#fr-191--body-deadline-of-the-bridge)                       | Body deadline of the bridge                         | D-114; D-118; `src/draive/claude/_bridge.py:28-31`, `283-340`, `src/draive/mcp/http.py:323-325` and `tests/test_claude_tools.py:585-627` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 2                   | FR-117                                               |
| [FR-192](#fr-192--connection-close-before-the-body)                  | Connection close before the body                    | D-118; D-120; `src/draive/claude/_bridge.py:283-340` and `tests/test_claude_tools.py:331-372`, `479-509` at e006f4a; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:266-278`, `523-526`; `.venv/lib/python3.15/site-packages/h11/_connection.py:84-90`, `305-308`.                                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-117, FR-135                                       |
| [FR-193](#fr-193--no-connection-cap-on-the-bridge)                   | No connection cap on the bridge                     | D-120; `src/draive/claude/_bridge.py:136-152` and `tests/test_claude_tools.py:511-556` at e006f4a; `.venv/lib/python3.15/site-packages/uvicorn/config.py:229`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:233-239`.                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-117, FR-190                                       |
| [FR-194](#fr-194--client-session-request-timeout)                    | Client session request timeout                      | D-126; D-127; `src/draive/mcp/client.py:1218`, `1430`, `1438-1440`, `src/draive/mcp/extensions.py:208-212` and `tests/test_mcp_client_extensions.py:348-352` at fae116f.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | 1                   | FR-19, FR-165                                        |
| [NFR-1](#nfr-1--strict-typing)                                       | Strict typing                                       | `AGENTS.md` Typing & Immutability; `src/draive/tools/provider.py:19-36`; `src/draive/resources/types.py:329-362`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 2                   | —                                                    |
| [NFR-2](#nfr-2--no-postponed-annotations)                            | No postponed annotations                            | D-5.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |
| [NFR-3](#nfr-3--non-blocking-io)                                     | Non-blocking I/O                                    | `AGENTS.md` Concurrency & Async.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 1                   | —                                                    |
| [NFR-4](#nfr-4--offline-unit-tests)                                  | Offline unit tests                                  | `AGENTS.md` Testing & CI.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-139                                               |
| [NFR-5](#nfr-5--no-head-of-line-blocking)                            | No head-of-line blocking                            | [R-2](#references), Statelessness.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 1                   | —                                                    |
| [NFR-6](#nfr-6--inline-stream-release)                               | Inline stream release                               | D-5.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 3                   | —                                                    |
| [NFR-7](#nfr-7--type-specific-helpers-on-the-class)                  | Type-specific helpers on the class                  | D-5.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                                    |

## References

All MCP pages were fetched on 2026-12-07 from the `2026-07-28` tag of
`github.com/modelcontextprotocol/modelcontextprotocol` unless stated otherwise. Line citations of
`schema.ts`, `cancellation.mdx`, `tools.mdx` and `streamable-http.mdx` refer to the raw files at
that tag, read in round 6. The lines of `subscriptions.mdx` and `cancellation.mdx` quoted for D-71
(FR-25, FR-26) were read from the raw files at commit `e913a6032fb7dcb9862ddf25953f07cbc6f2c563` of
the same repository on 2026-12-14.

| ID   | Source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-1  | MCP 2026-07-28 Key Changes, `docs/specification/2026-07-28/changelog.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| R-2  | MCP 2026-07-28 Overview, `docs/specification/2026-07-28/basic/index.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| R-3  | MCP 2026-07-28 Versioning and Compatibility, `docs/specification/2026-07-28/basic/versioning.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| R-4  | MCP 2026-07-28 stdio, `docs/specification/2026-07-28/basic/transports/stdio.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| R-5  | MCP 2026-07-28 Streamable HTTP, `docs/specification/2026-07-28/basic/transports/streamable-http.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| R-6  | MCP 2026-07-28 Multi Round-Trip Requests, `docs/specification/2026-07-28/basic/patterns/mrtr.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| R-7  | MCP 2026-07-28 Subscriptions, `docs/specification/2026-07-28/basic/patterns/subscriptions.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| R-8  | MCP 2026-07-28 Discovery, `docs/specification/2026-07-28/server/discover.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| R-9  | MCP 2026-07-28 Caching, `docs/specification/2026-07-28/server/utilities/caching.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| R-10 | MCP 2026-07-28 Pagination, `docs/specification/2026-07-28/server/utilities/pagination.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| R-11 | GitHub release `2026-07-28` of `modelcontextprotocol/modelcontextprotocol`, `prerelease: false`, published 2026-07-28T16:47:49Z                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| R-12 | MCP 2026-07-28 schema, `schema/2026-07-28/schema.ts`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| R-13 | MCP Tasks extension overview, `https://modelcontextprotocol.io/extensions/tasks/overview.md`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| R-14 | Skills over MCP overview, `https://modelcontextprotocol.io/extensions/skills/overview.md`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| R-15 | MCP 2026-07-28 Authorization, `docs/specification/2026-07-28/basic/authorization/index.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| R-16 | MCP 2026-07-28 Cancellation, `docs/specification/2026-07-28/basic/patterns/cancellation.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| R-17 | MCP 2026-07-28 Progress, `docs/specification/2026-07-28/basic/patterns/progress.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| R-18 | MCP 2026-07-28 Tools, `docs/specification/2026-07-28/server/tools.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| R-19 | MCP 2026-07-28 Resources, `docs/specification/2026-07-28/server/resources.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| R-20 | MCP 2026-07-28 Prompts, `docs/specification/2026-07-28/server/prompts.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| R-21 | MCP 2026-07-28 Completion, `docs/specification/2026-07-28/server/utilities/completion.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| R-22 | MCP 2026-07-28 Elicitation, `docs/specification/2026-07-28/client/elicitation.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-23 | Claude Code documentation, MCP client runtimes and channels, `https://code.claude.com/docs/en/mcp.md`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| R-24 | MCP 2025-06-18 Key Changes, `docs/specification/2025-06-18/changelog.mdx` on `main`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| R-25 | MCP 2026-07-28 Authorization Server Discovery, `docs/specification/2026-07-28/basic/authorization/authorization-server-discovery.mdx`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| R-26 | Claude Code changelog, entry 2.1.292, `https://raw.githubusercontent.com/anthropics/claude-code/main/CHANGELOG.md`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| R-27 | Claude Code environment variables, `https://code.claude.com/docs/en/env-vars.md`, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| R-28 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-29 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-30 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-31 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-32 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-33 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-34 | RFC 9110, HTTP Semantics, §15.5.14, `https://www.rfc-editor.org/rfc/rfc9110.txt`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| R-35 | Claude Code documentation, sandboxing, `https://code.claude.com/docs/en/sandboxing`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| R-36 | Codex documentation, MCP, `https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| R-37 | Codex releases rust-v0.147.0 (2026-08-07) and rust-v0.174.0 (2026-12-04), `https://github.com/openai/codex/releases`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| R-38 | MCP TypeScript SDK v2, protocol versions, `https://ts.sdk.modelcontextprotocol.io/v2/protocol-versions.md`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| R-39 | Live probe of codex-cli 0.173.0 (`codex` on `PATH`, launched by `src/draive/codex/client.py:72`) against a Streamable HTTP stub on 127.0.0.1, macOS arm64, 5 of 5 runs, reported by the coordinator on 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| R-40 | Claude Code release v2.1.274, published 2026-09-17, `https://api.github.com/repos/anthropics/claude-code/releases/tags/v2.1.274`, per WebExplorer, fetched 2026-12-07                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| R-41 | Probe of this revision, run on 2026-12-14 with haiway 0.72.0 and repeated with haiway 0.73.0 (one endpoint, a `starlette.testclient.TestClient`, same outcomes) from `.venv` (`.venv/bin/python -I <script>` run from a scratch directory outside the repository, as `uv run --frozen` refuses the installed uv 0.13.15 against the pinned 0.13.12): an endpoint of `haiway.starlette.application(ServerContext(disposables=(a, b)))` read the state returned by the disposables and spawned a registered job with `Jobs.spawn`; with two disposables returning states of one type, both endpoints read the state of `b`; a request to an application not run with its lifespan answered 500 |
| R-42 | Live probe of Claude Code 2.1.346, launched as draive launches it with an `http` entry in the `initialize` control request, against a logging Streamable HTTP stub on 127.0.0.1, macOS, 10 runs, reported by the coordinator on 2026-12-14 (live probe 2026-12-14)                                                                                                                                                                                                                                                                                                                                                                                                                           |
| R-43 | Live probe of codex-cli 0.177.0 (`codex exec` and `codex app-server`) against the same stub, macOS, reported by the coordinator on 2026-12-14 (live probe 2026-12-14)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| R-44 | RFC 9110, HTTP Semantics, §5.1 Field Names, `https://www.rfc-editor.org/rfc/rfc9110.txt`, per WebExplorer, fetched 2026-12-14                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| R-45 | JSON Schema 2020-12 Core, draft-bhutton-json-schema-01, §10.2 Keywords for Applying Subschemas in Place and §11.3 `unevaluatedProperties`, `https://json-schema.org/draft/2020-12/json-schema-core.html`, fetched 2026-12-18                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
