# TDS-001 — MCP core

- Status: proposed
- Version: 0.9 (round 9: the core changes TDS-002 requires applied as D-64)
- Date: 2026-12-07
- Author: not given by the brief
- Grounded at: d1e0390 (branch `feature/mcp-rewrite`, plus uncommitted changes to `AGENTS.md`,
    `Makefile` and `README.md`; C-2 cites the uncommitted `AGENTS.md:59`)
- Related: [TDS-002](TDS-002-mcp-skills.md) (MCP skills, built on this core; its "Required from
    TDS-001" table is applied here as D-64); [TDS-003](TDS-003-mcp-tasks.md) (MCP Tasks extension)

## Purpose

This specification defines a from-scratch implementation of the Model Context Protocol (MCP)
revision `2026-07-28` in `src/draive/mcp/`: protocol types, the HTTP transport, client and server,
with a client authentication hook, written in draive and haiway idioms. It replaces the `mcp` Python
SDK dependency entirely, specifies the migration of every current consumer, and defines the
extension points the MCP Tasks and Skills extensions plug into, with the core changes the skills
specification requires (D-64). Its audience are the draive maintainers who implement it.

The document is `proposed`: every question is resolved (see [Open questions](#open-questions)).

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals. Quotations of the MCP specification and of RFCs keep their own capitalised keywords; they
bind the protocol, not this document.

## Glossary

| Term                  | Definition                                                                                                                                                                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MCP                   | Model Context Protocol, revision `2026-07-28` unless a revision is named ([R-1](#references)).                                                                                                                        |
| Supported version     | The only protocol version this implementation speaks: `2026-07-28` (D-6).                                                                                                                                             |
| Modern revision       | An MCP revision that carries version, identity and capabilities in per-request `_meta` (`2026-07-28` and later), per [R-3](#references).                                                                              |
| Legacy revision       | An MCP revision that establishes a session with an `initialize` handshake (`2025-11-25` and earlier), per [R-3](#references).                                                                                         |
| Legacy peer           | A client or server that speaks only legacy revisions. Unsupported (D-6).                                                                                                                                              |
| Message               | One JSON-RPC 2.0 request, notification, result response or error response.                                                                                                                                            |
| Peer                  | The client end or the server end of one transport.                                                                                                                                                                    |
| Transport             | The component moving messages between two peers; `draive.mcp` has only the HTTP transport (D-20).                                                                                                                     |
| HTTP transport        | Streamable HTTP: each client message is its own POST to the MCP endpoint, answered with one JSON body or an SSE stream ([R-5](#references)).                                                                          |
| MCP endpoint          | The single URL of a server's HTTP transport ([R-5](#references)).                                                                                                                                                     |
| Request metadata      | The `_meta` keys `io.modelcontextprotocol/protocolVersion`, `io.modelcontextprotocol/clientCapabilities` and `io.modelcontextprotocol/clientInfo` carried by every client request ([R-2](#references)).               |
| Input-required result | A result with `resultType: "input_required"` of the multi round-trip request pattern (MRTR), carrying `inputRequests`, `requestState` or both ([R-6](#references)).                                                   |
| Subscription          | One `subscriptions/listen` request and the notifications delivered for it, identified by the request's JSON-RPC ID ([R-7](#references)).                                                                              |
| Extension             | An optional protocol addition identified by a prefixed name such as `io.modelcontextprotocol/tasks`, negotiated through the `extensions` field of capabilities ([R-3](#references)).                                  |
| `MCPClient`           | The draive client of one MCP server. Name kept from the current API (`src/draive/mcp/client.py:162`).                                                                                                                 |
| `MCPClients`          | The draive aggregate of several `MCPClient`s (`src/draive/mcp/client.py:1311`).                                                                                                                                       |
| `MCPServer`           | The draive server exposing draive tools and resources over MCP (`src/draive/mcp/server.py:77`).                                                                                                                       |
| Model-visible failure | A tool failure whose text the model sees: `ToolError`, `ToolArgumentsException` and MCP `isError` results; any other exception is shown by its type name only (`src/draive/tools/toolbox.py:704-714`).                |
| Tools bridge          | `ClaudeCodeToolsBridge`, which serves draive tools to one Claude Code run; today over a Unix socket and a stdio relay (`src/draive/claude/tools.py:41-173`), after this change over a loopback HTTP listener (FR-82). |
| Server lifespan       | The period between entering and exiting `MCPServer.lifespan`, shared by every application of one `MCPServer` (FR-131).                                                                                                |
| Skill file            | A file of a skill an `MCPServer` serves, at `skill://<name>/<path>` (TDS-002 FR-3); readable through `resources/read`, never listed (FR-53).                                                                          |
| Bridge token          | The per-run bearer token that authenticates Claude Code to the tools bridge (FR-115).                                                                                                                                 |
| Authentication hook   | `MCPClientAuthentication`, the application-supplied functions that add headers to each request of an HTTP client and decide on retries after 401 and 403 (FR-122, FR-123).                                            |

## Decisions

| ID   | Question                                                                         | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Source                                             | Date       |
| ---- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ---------- |
| D-1  | brief                                                                            | MCP is implemented from scratch without the `mcp` SDK, in draive and haiway idioms: `State` for protocol messages and configuration, `ctx` scoping and disposables for connection lifecycles, `ctx.spawn` for concurrency, `ctx.log_*` and `ctx.record_*` for observability, typed exceptions, async everywhere.                                                                                                                                                                                                                                                                | brief                                              | 2026-12-07 |
| D-2  | brief                                                                            | The target is the latest stable MCP revision, verified from the official sources: `2026-07-28` ([R-1](#references), [R-11](#references)).                                                                                                                                                                                                                                                                                                                                                                                                                                       | brief                                              | 2026-12-07 |
| D-3  | brief                                                                            | The MCP Tasks extension (on haiway durable jobs) and the MCP Skills extension (`io.modelcontextprotocol/skills`) are specified separately; this core defines how extensions plug in.                                                                                                                                                                                                                                                                                                                                                                                            | brief                                              | 2026-12-07 |
| D-4  | brief                                                                            | The project is pre-release: no backward-compatibility guards or opt-in gating, new features on by default; consumers are migrated, the old API is not kept.                                                                                                                                                                                                                                                                                                                                                                                                                     | brief                                              | 2026-12-07 |
| D-5  | brief                                                                            | Project rules bind: model-visible failures stay visible and other exception messages are redacted to their type; public type-specific helpers are class or static methods; each layer releases its streams in an inline `try`/`finally`; no `from __future__ import annotations` in modules defining `State`; experimental protocol features stay off and are documented.                                                                                                                                                                                                       | brief                                              | 2026-12-07 |
| D-6  | [OQ-1](#oq-1--protocol-eras-per-side)                                            | Modern only, both sides: one protocol engine for `2026-07-28`; no `initialize` or legacy fallback on client or server, and no HTTP+SSE; legacy peers (MCP TypeScript SDK 1.x servers, legacy clients) are unsupported. The consequences for the Claude Code and Codex integrations are specified; if Codex cannot speak `2026-07-28` that is an open question.                                                                                                                                                                                                                  | user                                               | 2026-12-07 |
| D-7  | [OQ-2](#oq-2--elicitation-and-server-input-requests)                             | Neither side: no elicitation capability; the MRTR mechanics are kept only as far as the protocol requires.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                               | 2026-12-07 |
| D-8  | [OQ-3](#oq-3--prompts-and-completions)                                           | Neither: prompts and completions are out of scope.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                               | 2026-12-07 |
| D-9  | [OQ-4](#oq-4--deprecated-client-features)                                        | None of them: no Roots, Sampling or Logging.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                               | 2026-12-07 |
| D-10 | [OQ-5](#oq-5--authorization)                                                     | Superseded by D-34. Client OAuth in this spec: discovery (protected resource metadata, authorization server metadata), the authorization-code flow with PKCE, resource indicators, client ID metadata documents and token refresh, through an application-supplied redirect handler and pluggable token storage (a `State` or protocol in `ctx`; no secrets logged; the `Sensitive` serialization caveat noted). Server-side authorization is not asked for; its scope is stated and a question raised if one is needed.                                                        | user                                               | 2026-12-07 |
| D-11 | [OQ-6](#oq-6--http-stack)                                                        | Partly superseded by D-58 (request scopes). HTTPClient and Starlette: the `mcp` extra pulls `haiway[httpx]` and Starlette; `asgi()` returns a Starlette application with request scopes from haiway's `ContextMiddleware`.                                                                                                                                                                                                                                                                                                                                                      | user                                               | 2026-12-07 |
| D-12 | [OQ-7](#oq-7--json-schema-2020-12-validation)                                    | Translate and validate: `jsonschema` joins the `mcp` extra; the client validates arguments before sending and `structuredContent` on receipt; translation still feeds the model.                                                                                                                                                                                                                                                                                                                                                                                                | user                                               | 2026-12-07 |
| D-13 | [OQ-8](#oq-8--tool-name-collisions-across-servers)                               | Prefixed on collision: only colliding names become `<identifier>_<name>`; others keep their names.                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                               | 2026-12-07 |
| D-14 | [OQ-9](#oq-9--client-caching-and-change-notifications)                           | Cache by `ttlMs`, no subscription: reuse a fresh result.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-15 | [OQ-10](#oq-10--server-cache-fields)                                             | 0 and private, as constants: always stale, never shared.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-16 | [OQ-11](#oq-11--limits-and-default-durations)                                    | Accept as proposed; the stdio-only limits are dropped per D-20.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                               | 2026-12-07 |
| D-17 | [OQ-12](#oq-12--http-server-response-mode)                                       | JSON except subscriptions: one JSON body per request; SSE only for `subscriptions/listen`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                               | 2026-12-07 |
| D-18 | [OQ-13](#oq-13--structured-content)                                              | Map to artifacts: `structuredContent` maps to `ArtifactContent` on the client, and `ArtifactContent` returned by a served tool becomes `structuredContent` with its JSON text kept as a text block, with `outputSchema` left out.                                                                                                                                                                                                                                                                                                                                               | user                                               | 2026-12-07 |
| D-19 | [OQ-14](#oq-14--progress)                                                        | None: no progress tokens sent, no progress emitted.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                               | 2026-12-07 |
| D-20 | [OQ-15](#oq-15--stdio-standard-error-and-restarts)                               | "remove stdio support, use only HTTP": `draive.mcp` ships only the Streamable HTTP transport, on both client and server, with no stdio transport at all; the stdio requirements are withdrawn.                                                                                                                                                                                                                                                                                                                                                                                  | user                                               | 2026-12-07 |
| D-21 | [OQ-16](#oq-16--server-page-size)                                                | Single page: every list whole, no `nextCursor`; every cursor is invalid.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-22 | [OQ-17](#oq-17--metrics)                                                         | Per method and outcome: `mcp.requests` (count) and `mcp.request.duration` (ms), attributes `mcp.method`, `mcp.outcome`, `mcp.server`.                                                                                                                                                                                                                                                                                                                                                                                                                                           | user                                               | 2026-12-07 |
| D-23 | [OQ-18](#oq-18--claude-code-prerequisites)                                       | Override, no version check: the pins are applied after `config.env`; an older Claude Code fails at run start with FR-92.                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-24 | [OQ-19](#oq-19--server-side-authorization)                                       | Validation hook: `MCPServer.asgi(authorizing=...)` takes a function from the token to a principal `State` bound in the context; a rejected token gets 401 with `resource_metadata`; the metadata document is served from configuration. Partly superseded by D-34: bare `Bearer` challenge, no metadata document.                                                                                                                                                                                                                                                               | user                                               | 2026-12-07 |
| D-25 | [OQ-20](#oq-20--missing-token-store)                                             | Superseded by D-34. In memory per client: tokens live in the `MCPClient` instance and are dropped on exit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                               | 2026-12-07 |
| D-26 | [OQ-21](#oq-21--codex-live-fixture)                                              | Verify first: a live probe of the pinned Codex decides; the probe runs against a Streamable HTTP MCP server since stdio is gone, and OQ-21 stays open until its result. Applied 2026-12-07 with the probe result ([R-39](#references)): keep the fixture.                                                                                                                                                                                                                                                                                                                       | user                                               | 2026-12-07 |
| D-27 | [OQ-27](#oq-27--native-stdio-mcp-servers-of-the-agent-integrations)              | Also native entries: `CodexStdioMCPServer` and the stdio (command) entries of `ClaudeCodeConfig.mcp_servers` are removed with their tests and docs; `DRAIVE_MCP_*` stays for HTTP bearer tokens.                                                                                                                                                                                                                                                                                                                                                                                | user                                               | 2026-12-07 |
| D-28 | [OQ-24](#oq-24--http-server-for-the-tools-bridge)                                | uvicorn, in the `mcp` extra, driven without `Server.serve`: pre-bound sockets and `log_config=None`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | user                                               | 2026-12-07 |
| D-29 | [OQ-26](#oq-26--authentication-of-the-tools-bridge)                              | Static bearer header in the run's `mcp.json`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user                                               | 2026-12-07 |
| D-30 | [OQ-28](#oq-28--ending-subscriptions-before-the-host-drains-connections)         | Explicit close method: `MCPServer.close_subscriptions()`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                               | 2026-12-07 |
| D-31 | [OQ-22](#oq-22--several-artifacts-in-one-tool-result)                            | Only a single artifact: `structuredContent` only when exactly one artifact is returned; otherwise every artifact becomes a text block of its JSON.                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                               | 2026-12-07 |
| D-32 | [OQ-23](#oq-23--structured-content-on-the-client)                                | Artifact only, tool name: content blocks dropped when `structuredContent` is present; the artifact's category is the tool's name.                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                               | 2026-12-07 |
| D-33 | [OQ-25](#oq-25--where-the-server-publishes-protected-resource-metadata)          | Superseded by D-34. Under the mount path: `asgi(resource_metadata=...)` answers GET `<mount>/.well-known/oauth-protected-resource` and names that URL in the 401; required whenever `authorizing` is given.                                                                                                                                                                                                                                                                                                                                                                     | user                                               | 2026-12-07 |
| D-34 | change from the user, overriding D-10, D-25 and D-33                             | "postpone OAuth support": the core lets OAuth be applied later as a separate follow-up without changing the core. The client gets a pluggable authentication hook called per request to add headers and told about 401 and 403 responses so it can refresh and the client can retry a bounded number of times; static headers keep working. The server keeps the bearer validation hook of D-24 with a bare `Bearer` challenge and an optional extension point to announce `resource_metadata`; protected resource metadata is postponed. The OAuth limits of D-16 are dropped. | user                                               | 2026-12-07 |
| D-35 | [OQ-29](#oq-29--authentication-retry-limit)                                      | 1: one refresh per request; a second rejection fails it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-36 | [OQ-30](#oq-30--subscriptions-requested-after-closing)                           | Refuse with 503: no acknowledgement; the client sees the endpoint as temporarily unavailable, as for requests outside the lifespan (FR-114).                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                               | 2026-12-07 |
| D-37 | uvicorn version range (risk A-7)                                                 | `uvicorn~=0.55.0` (patch releases only).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-38 | native stdio servers outside the agents' own config (conflict raised in round 4) | Scope accepted: plugin, subagent and project-settings stdio servers are out of scope; FR-127 checks user entries only; kept stated in [Compatibility and migration](#compatibility-and-migration).                                                                                                                                                                                                                                                                                                                                                                              | user                                               | 2026-12-07 |
| D-39 | finding 1 of the review: lifespan of a mounted application                       | `MCPServer` exposes its lifespan publicly, as an async context manager usable as a Starlette `lifespan`, for a host to compose into its own lifespan when mounting; an application of `asgi()` run on its own runs it itself; without it entered the application answers 503 (FR-114). The bridge's routing serves `POST /mcp` with no redirect, and the documentation gives the same guidance for mounting.                                                                                                                                                                    | main agent (review triage)                         | 2026-12-07 |
| D-40 | finding 2: 4xx statuses on the discovery probe                                   | FR-89 excludes 401, 403, 413 and 429; FR-123 and the failure modes table govern them.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage)                         | 2026-12-07 |
| D-41 | finding 3: order of the endpoint's checks                                        | One requirement gives the full order: `Origin`; legacy `initialize` detected from the body (`-32022`); required headers (`-32020`); protocol version; authorization (FR-111); lifespan (503, FR-114); subscriptions after closing (503); method routing.                                                                                                                                                                                                                                                                                                                        | main agent (review triage)                         | 2026-12-07 |
| D-42 | finding 4: names of removed members in the documentation                         | A named migration section is exempt from the documentation check, and that section names the removed members.                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (review triage)                         | 2026-12-07 |
| D-43 | finding 7: `url` validation                                                      | Rejecting a `url` that is not an absolute `http` or `https` URL is new behavior with its own requirement and test.                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                         | 2026-12-07 |
| D-44 | finding 8: HTTP client, timeouts and redirects                                   | The HTTP client owns its own haiway `HTTPXClient` built from its settings; tests inject an `HTTPRequesting`-compatible client through an explicit parameter, never through a context lookup. `request_timeout` (60 s) applies to normal requests. `subscriptions/listen` uses a finite read timeout derived from the keep-alive interval (3× in the brief's example) and treats its expiry as a dead stream. Redirects are not followed and a 3xx raises `MCPHTTPError`, so hook headers never cross origins.                                                                   | main agent (review triage)                         | 2026-12-07 |
| D-45 | finding 9: context of the bridge's requests                                      | Each ASGI call of the bridge runs in the context captured when the bridge was entered, through an explicit wrapper as today's bridge does, not through `ContextMiddleware` with its default observability; the context and observability of a general `asgi()` application are specified.                                                                                                                                                                                                                                                                                       | main agent (review triage)                         | 2026-12-07 |
| D-46 | finding 15: proxies and the loopback bridge                                      | The launch environment of FR-90 adds `127.0.0.1` and `localhost` to `NO_PROXY` and `no_proxy`, merged with any inherited value.                                                                                                                                                                                                                                                                                                                                                                                                                                                 | main agent (review triage)                         | 2026-12-07 |
| D-47 | finding 16: `SystemExit` from uvicorn startup                                    | The bridge converts any startup failure, `SystemExit` included, into `ClaudeCodeUnavailable`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (review triage)                         | 2026-12-07 |
| D-48 | finding 17: ID of a resend after 401 or 403                                      | A resend of FR-123 keeps the JSON-RPC ID of the request it resends.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (review triage)                         | 2026-12-07 |
| D-49 | finding 17: graceful end of a subscription on the client                         | The client's subscription iterator ends normally on a graceful server end (empty result, then `notifications/cancelled`).                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (review triage)                         | 2026-12-07 |
| D-50 | finding 17: bound of `close_subscriptions`                                       | Superseded by D-56. The wait for closing messages is bounded by `request_timeout`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                         | 2026-12-07 |
| D-51 | finding 17: disposables and several applications                                 | Disposables are entered once per `MCPServer` lifespan, and the applications of one server share that single lifespan, with no concurrent re-entry.                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (review triage)                         | 2026-12-07 |
| D-52 | finding 21: uvicorn access log of the bridge                                     | The bridge sets `access_log=False`; the library log lines that remain are listed, as acceptable or suppressed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | main agent (review triage)                         | 2026-12-07 |
| D-53 | finding 25: requirements stronger than the MCP text                              | FR-21, FR-39 (no `notifications/cancelled`) and FR-59 (raise on an `outputSchema` failure) keep their choices, labelled derived design choices in their rationales.                                                                                                                                                                                                                                                                                                                                                                                                             | main agent (review triage)                         | 2026-12-07 |
| D-54 | [OQ-31](#oq-31--keep-alive-interval-of-the-client)                               | Client setting: `streamable_http(keep_alive_interval: float = 15.0)`, with a listen read timeout of 3× that.                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | user                                               | 2026-12-07 |
| D-55 | [OQ-32](#oq-32--observability-of-a-general-application)                          | Partly superseded by D-58 (the observability records the application's own request scopes). `observability` parameter: `asgi(observability: Observability \| Logger \| ObservabilityPreparing \| None = None)`, passed to the `ServerContext`.                                                                                                                                                                                                                                                                                                                                  | user                                               | 2026-12-07 |
| D-56 | [OQ-33](#oq-33--bound-of-the-wait-of-close_subscriptions), superseding D-50      | Server setting: `MCPServer(close_timeout: float = 60.0)`; streams still open at the bound are closed without their closing messages.                                                                                                                                                                                                                                                                                                                                                                                                                                            | user                                               | 2026-12-07 |
| D-57 | FR-89 reading of 413 and 429 (round 6 report)                                    | Confirmed: 413 and 429 always raise `MCPHTTPError` with their status, whatever the body.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                               | 2026-12-07 |
| D-58 | second review 1 and 2: request scopes of a general application                   | General `asgi()` applications use neither haiway's `ContextMiddleware` nor its `ServerContext` for request scopes. `MCPServer` owns its lifespan state (the disposables' states, entered once per D-51). Each application runs steps 1 to 10 of FR-138 outside any request scope, then opens its own `ctx.scope(...)` for routing and dispatch with the lifespan's states and that application's `observability` (D-55; the root logger when `None`), mirroring D-45's explicit wrapper for the bridge.                                                                         | main agent (review triage)                         | 2026-12-07 |
| D-59 | second review 3: timeout and redirects of an injected client                     | Every HTTP request passes `follow_redirects=False` and a `timeout` explicitly (`request_timeout`, or 3× `keep_alive_interval` for `subscriptions/listen`), whichever client is used.                                                                                                                                                                                                                                                                                                                                                                                            | main agent (review triage)                         | 2026-12-07 |
| D-60 | second review 5: teardown order                                                  | On exit, `MCPServer.lifespan` cancels in-flight handlers and awaits them bounded by `close_timeout`, then exits the disposables. The bridge constructs its `MCPServer` with `close_timeout` equal to the bridge `grace` and drops the separate post-shutdown grace wait.                                                                                                                                                                                                                                                                                                        | main agent (review triage)                         | 2026-12-07 |
| D-61 | second review 7: library log records of the bridge                               | The uvicorn records that remain on the pre-bound-socket path are accepted rather than suppressed, since suppressing them would change global logging configuration; FR-120 lists them.                                                                                                                                                                                                                                                                                                                                                                                          | main agent (review triage)                         | 2026-12-07 |
| D-62 | second review 8: HTTP methods other than POST                                    | Every HTTP method other than POST is answered with 405, as the protocol says for GET and DELETE.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage)                         | 2026-12-07 |
| D-63 | second review 8: POSTed JSON-RPC responses                                       | A POSTed JSON-RPC result or error is answered with 400 and an unaddressed `-32600`, since the client MUST NOT send responses.                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (review triage)                         | 2026-12-07 |
| D-64 | [TDS-002](TDS-002-mcp-skills.md), Required from TDS-001, RQ-1 to RQ-12           | Apply the core changes TDS-002 requires: `MCPServer(skills: Iterable[Skill] = ())` with its validation (TDS-002 D-11); skill entries prepared on entering the server lifespan (TDS-002 D-12); skill files sent as UTF-8 text, else as blobs (TDS-002 D-13); the derived skills extension with core fallback (TDS-002 D-14) and directory reads (TDS-002 D-23); skill files readable but not listed (TDS-002 D-18); the Claude Code bridge serving skills (TDS-002 D-26); and `MCPClient.identifier` kept in the interface table (TDS-002 D-27, the main agent's).               | user, via TDS-002 (RQ-8: main agent, TDS-002 D-27) | 2026-12-07 |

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
    (`src/draive/claude/tools.py:270-325`). When the `draive` server does not connect, the agent
    raises `ClaudeCodeUnavailable` (`src/draive/claude/agent.py:884-890`). Claude Code's environment
    is an allowlist of the parent's variables plus `inherit_env`, then fixed values, then
    `config.env` (`src/draive/claude/launch.py:89-106`, `580-635`).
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
- haiway 0.68.1 has no `ctx.spawn_background` (`rg spawn_background` over haiway and `src` finds
    nothing) although `AGENTS.md:59` names it; durable work goes through `haiway.context.jobs.Jobs`
    (`.venv/lib/python3.15/site-packages/haiway/context/jobs/__init__.py:1-48`). haiway's
    `HTTPRequesting` streams response bodies on request
    (`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:319`, `358-411`). Its
    `HTTPXClient` applies one timeout to each of the connect, read, write and pool phases, 5 s by
    default and never disabled, and follows no redirect by default
    (`.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`, `134-140`); today's
    `MCPClient` follows redirects (`src/draive/mcp/client.py:255-257`).
- Starlette's `Router` answers the ASGI lifespan itself and never passes it to a `Mount`ed
    application, and a `Mount` at `/mcp` matches only `/mcp/...`, so `POST /mcp` gets a 307 redirect
    to `/mcp/` (`.venv/lib/python3.15/site-packages/starlette/routing.py:373-410`, `652-692`,
    `718-733`); a `Route` whose endpoint is an ASGI application matches the exact path for every
    method (`starlette/routing.py:224-249`).
- uvicorn creates each request task without an explicit context
    (`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:248-254`). haiway's
    `ContextMiddleware` reads its `ServerContext`'s lifespan state before the application runs, and
    that read raises `ContextMissing` until the lifespan started, so a request before it gets 500
    (`.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-191`,
    `haiway/starlette/context.py:252-261`); a `ServerContext` fixes one observability at
    construction (`haiway/starlette/context.py:137-150`) and the middleware takes one
    `ServerContext` (`haiway/starlette/middleware.py:120-128`). D-58 therefore uses neither. A
    haiway observability factory is called per request with the request's W3C `traceparent` and
    `tracestate` (`haiway/starlette/context.py:299-314`).
- `HTTPRequesting` treats a request's `timeout` or `follow_redirects` of `None` as the client's
    default (`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:379-382`).
- uvicorn's `Server.shutdown` closes the listeners, pauses 0.1 s, waits for requests at most
    `timeout_graceful_shutdown` and then cancels them, and only then sends the lifespan shutdown
    (`.venv/lib/python3.15/site-packages/uvicorn/server.py:281-308`); its HTTP `send` waits only
    while the transport's writes are paused
    (`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:451-453`).
- uvicorn's `Server.startup` calls `sys.exit(STARTUP_FAILURE)` when the application's lifespan
    startup fails (`.venv/lib/python3.15/site-packages/uvicorn/server.py:115-117`).

### In scope

- Protocol types for every message of revision `2026-07-28` the implemented features exchange.
- The HTTP transport, client and Starlette server, as the only transport (D-20).
- The client and the server engines: request correlation, cancellation, timeouts, MRTR as far as
    required, subscriptions, `server/discover`, version checks, pagination, caching and metrics.
- The draive integration: `MCPClient`, `MCPClients`, `MCPServer`, tool and resource conversion,
    schema validation and structured content.
- The client authentication hook (D-34) and the server authorization hook (D-24).
- The extension interface for both peers, and the core's part of serving draive skills:
    `MCPServer(skills=...)`, its derived extension and skill files (D-64; the extension's behavior
    is TDS-002's).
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
    D-64.
- Experimental protocol features: the `experimental` capabilities stay empty (D-5).
- Keeping the current API or the `mcp` SDK alongside the new implementation (D-4).
- Changing how draive tools reach Codex, which uses dynamic tools and not `draive.mcp`
    ([Inventory and migration](#inventory-and-migration)).
- Icons: the server emits none and the client neither fetches nor exposes them.
- Opt-in fetching of network `$ref` schemas, which the protocol requires to be off by default
    ([R-2](#references), `$ref` Resolution).

### Assumptions and risks

| ID  | Assumption                                                                                                                                                                                                                                                                                                 | Risk if it fails                                                                                                                                                        |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A-1 | Claude Code 2.1.292 or later with `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` sends modern requests to an HTTP server, probing with `server/discover` ([R-23](#references), [R-26](#references); the probe method per WebExplorer from the TypeScript SDK, see [Unverified](#unverified)). | Claude Code sends `initialize`, the bridge rejects it (FR-88), and the agent fails with `ClaudeCodeUnavailable` (FR-92).                                                |
| A-2 | Anthropic does not pin the `draive` server to the earlier protocol with a feature flag ([R-23](#references)).                                                                                                                                                                                              | Same failure as A-1, outside draive's control.                                                                                                                          |
| A-3 | The MCP servers users connect to speak `2026-07-28` over HTTP.                                                                                                                                                                                                                                             | Entering `MCPClient` fails with `MCPIncompatiblePeer` (FR-89); stdio servers cannot be connected at all (D-20).                                                         |
| A-4 | Withdrawn by D-34 (it concerned OAuth).                                                                                                                                                                                                                                                                    | —                                                                                                                                                                       |
| A-5 | Claude Code makes its MCP connections outside the command sandbox, so the bridge needs no sandbox allowance ([R-35](#references), per WebExplorer).                                                                                                                                                        | Claude Code cannot reach the bridge and the run fails with `ClaudeCodeUnavailable` (FR-92).                                                                             |
| A-6 | The processes the bridge token (FR-115) has to keep out are other users' processes and sandboxed commands: processes of the same user outside the sandbox can read the run's `mcp.json`, as they can reach today's 0700 socket directory (`src/draive/claude/tools.py:141-144`).                           | A same-user process outside the sandbox calls draive tools; the token does not prevent it.                                                                              |
| A-7 | uvicorn patch releases admitted by FR-80 (`~=0.55.0`, that is `>=0.55.0, <0.56`, D-37) keep `Server.startup`, `main_loop`, `shutdown`, `should_exit`, `Config.load` and `Config.lifespan_class` as found in 0.55.0 (`uvicorn/server.py:92-130`, `281-310`).                                                | A patch release that changes them breaks the bridge (FR-117) at startup or teardown; the bridge tests of FR-117 fail on upgrade.                                        |
| A-8 | The MCP servers clients subscribe to send an SSE comment or event at least once per read timeout of FR-141; the protocol only encourages keep-alive comments ([R-5](#references), `streamable-http.mdx:148`).                                                                                              | A quiet subscription of a server sending no keep-alive ends with `MCPConnectionError` (FR-141) and the application resubscribes or raises `keep_alive_interval` (D-54). |

### Conflicts between sources

| ID  | Conflict                                                                                                                                                                                                                                                                                                              | How this document records it                                                                                                                                                                                                                                                                                                                                                |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C-1 | On server teardown of a subscription, the Subscriptions page says the server SHOULD send the empty `subscriptions/listen` result and then close the stream ([R-7](#references), Graceful Closure), while the Cancellation page says it MUST send `notifications/cancelled` for that request ID ([R-16](#references)). | Both are sent, the result first (FR-25); the two rules do not exclude each other.                                                                                                                                                                                                                                                                                           |
| C-2 | `AGENTS.md:59` at commit `d1e0390` names `ctx.spawn_background`, which haiway 0.68.1 does not provide (per CodeExplorer report, see [Unverified](#unverified)).                                                                                                                                                       | The uncommitted `AGENTS.md:59` already reads "Use `ctx.spawn` for concurrent work and haiway `Jobs` for durable or detached work"; this document uses only `ctx.spawn` and `Jobs`.                                                                                                                                                                                          |
| C-3 | `jsonschema` is a dev dependency only (`pyproject.toml:69`) while the schema validation rule is a MUST ([R-2](#references)).                                                                                                                                                                                          | Resolved by D-12: `jsonschema` joins the `mcp` extra (FR-80).                                                                                                                                                                                                                                                                                                               |
| C-4 | D-6 asks to rewrite the usage of `tests/_codex_mcp_server.py` and to raise a question only if Codex cannot speak 2026-07-28; whether it does by default is unverified.                                                                                                                                                | D-26 chose to verify first; the probe ([R-39](#references)) found codex-cli 0.173.0 sending legacy `initialize` by default, so the fixture stays (FR-113), then deleted under D-27.                                                                                                                                                                                         |
| C-5 | D-41 places authorization (FR-111) after the body is read and parsed and before the lifespan check, and D-58 runs it outside any request scope.                                                                                                                                                                       | Kept as decided (FR-138, FR-111): an unauthenticated client can make the endpoint read and parse a body of up to `message_limit` bytes; `authorizing` sees no state of the server's disposables and no request scope, so it reads only its own state; a request with a valid token to a server not serving gets 503 after authorization, and one with an invalid token 401. |
| C-6 | D-52 sets uvicorn's `access_log=False`, which clears the handlers of the `uvicorn.access` logger and turns off its propagation (`uvicorn/config.py:426-428`), while FR-120 forbade any change to the process' `logging` configuration.                                                                                | FR-120 lists the changes uvicorn makes as the only allowed ones.                                                                                                                                                                                                                                                                                                            |
| C-7 | D-50 bounds `close_subscriptions` by `request_timeout`, a setting of `MCPClient.streamable_http` that the server does not have.                                                                                                                                                                                       | Resolved by D-56: the server's own `close_timeout` bounds the wait (FR-121).                                                                                                                                                                                                                                                                                                |
| C-8 | D-44 derives the subscription read timeout from the keep-alive interval, a setting of `MCPServer.asgi` that the client cannot observe.                                                                                                                                                                                | Resolved by D-54: the client's own `keep_alive_interval` (FR-141).                                                                                                                                                                                                                                                                                                          |
| C-9 | The review placed `-32601` at `schema.ts:316`; at the `2026-07-28` tag line 314 is `METHOD_NOT_FOUND = -32601` and line 316 is `INTERNAL_ERROR = -32603` ([R-12](#references), read from the raw file).                                                                                                               | FR-5 keeps `schema.ts:314`.                                                                                                                                                                                                                                                                                                                                                 |

## Components and responsibilities

| Component               | Module                                              | Responsibility                                                                                                                  | Requirements                                                                                                                                                                  |
| ----------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Protocol types          | `draive/mcp/types.py`                               | `State` types of every message, capability, result and content block; JSON encoding and decoding; the exceptions.               | FR-1 to FR-5, FR-71                                                                                                                                                           |
| Peer engine             | `draive/mcp/peer.py`                                | Request IDs, correlation, timeouts, cancellation, dispatch of incoming requests, metrics.                                       | FR-3, FR-20, FR-21, FR-73, FR-141, NFR-5                                                                                                                                      |
| HTTP transport          | `draive/mcp/http.py`                                | Client POST and SSE handling with request headers; the Starlette endpoint with validation, lifespan and the authorization hook. | FR-2, FR-4, FR-22 to FR-25, FR-37 to FR-42, FR-76, FR-111, FR-114, FR-138 to FR-140, NFR-6                                                                                    |
| Client                  | `draive/mcp/client.py`                              | `MCPClient`, `MCPClients`, discovery, MRTR retry, caching, subscriptions, conversion and validation of tools and resources.     | FR-6, FR-9, FR-11, FR-13, FR-17, FR-19, FR-27 to FR-29, FR-58 to FR-63, FR-89, FR-130, FR-142, FR-143, FR-145, FR-152                                                         |
| Server                  | `draive/mcp/server.py`                              | `MCPServer`, handlers of the core methods, conversion from draive tools and resources.                                          | FR-7, FR-8, FR-10, FR-12, FR-14 to FR-16, FR-18, FR-25, FR-26, FR-48 to FR-54, FR-57, FR-88, FR-121, FR-131 to FR-134, FR-137, FR-144, FR-147, FR-148, FR-151, FR-153, FR-154 |
| Extensions              | `draive/mcp/extensions.py`                          | The extension interfaces and their registration on both peers.                                                                  | FR-65 to FR-70, FR-86, FR-87, FR-146, FR-150                                                                                                                                  |
| Client authentication   | `draive/mcp/http.py`                                | Calling the authentication hook per request and on 401 and 403, retries.                                                        | FR-122 to FR-124                                                                                                                                                              |
| Claude Code integration | `draive/claude/tools.py`, `draive/claude/launch.py` | The HTTP tools bridge: loopback listener, per-run token, server entry, lifecycle; the environment prerequisites.                | FR-82, FR-90 to FR-92, FR-115 to FR-120, FR-128, FR-129, FR-135, FR-136, FR-149                                                                                               |

Every module defining `State` omits `from __future__ import annotations` (NFR-2); every layer
releases its streams itself (NFR-6); public type-specific helpers are class or static methods
(NFR-7).

## Interfaces

All interfaces are asynchronous and bound to the asyncio event loop and the haiway context that
entered or created them; none is thread-safe, and calling them from another thread or loop is
unsupported. Names in `code` are public exports of `draive.mcp` unless marked private.

### `MCPClient`

| Member            | Signature                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Behavior                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `streamable_http` | `classmethod (identifier: str \| None = None, *, url: str, headers: Mapping[str, str] = {}, authentication: MCPClientAuthentication \| None = None, authentication_retry_limit: int = 1, request_timeout: float = 60.0, message_limit: int = 67_108_864, mrtr_retry_limit: int = 8, schema_depth_limit: int = 32, schema_subschema_limit: int = 1024, features: Collection[type[ResourcesRepository] \| type[ToolsProvider]] = (ResourcesRepository, ToolsProvider), keep_alive_interval: float = 15.0, extensions: Sequence[MCPClientExtension] = (), tags: MetaTags = (), http_client: HTTPRequesting \| None = None) -> Self` | Prepares an HTTP client of the MCP endpoint `url` (FR-37). Raises `ValueError` when `url` is not an absolute `http` or `https` URL (FR-130) or a setting is out of its range ([Settings](#settings)); authentication per FR-122 and FR-123; `http_client` per FR-139. `keep_alive_interval` sets the read timeout of FR-141.                                                                                                                                                                                                                |
| `__aenter__`      | `async () -> Sequence[ResourcesRepository \| ToolsProvider]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Opens the transport, calls `server/discover` (FR-13), and returns the states of the requested `features` the server declares (FR-58). Raises `MCPConnectionError`, `MCPTimeout`, `MCPIncompatiblePeer`, `MCPProtocolError`, `MCPHTTPError` or `MCPAuthenticationError`, `ValueError` for colliding authentication headers (FR-122) and any exception the authentication hook raises, unchanged (FR-71); on any failure the transport is released before the exception propagates. Raises `MCPException` when the client is already entered. |
| `__aexit__`       | `async (exc_type, exc, traceback) -> None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Fails in-flight requests with `MCPConnectionError`, closes open subscriptions and closes the HTTP client it created (FR-139). Never raises the transport's teardown errors; they are logged by type.                                                                                                                                                                                                                                                                                                                                        |
| `identifier`      | property `-> str`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | The routing name of FR-62: the `identifier` argument, or a generated UUID when it is `None` (kept from `src/draive/mcp/client.py:192`, `297`; D-64).                                                                                                                                                                                                                                                                                                                                                                                        |
| `description`     | property `-> MCPServerDescription`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | The `server/discover` result of the current entering. Raises `MCPException` when not entered.                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `tools_fetch`     | `async (**extra: Any) -> Sequence[Tool]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Lists the tools and converts them (FR-19, FR-59).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `resources_list`  | `async (pagination: Pagination \| None, **extra: Any) -> Paginated[ResourceReference]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Kept from `src/draive/mcp/client.py:322-405` (FR-62).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `resource_fetch`  | `async (uri: str, **extra: Any) -> Collection[ResourceReference] \| ResourceContent \| None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Reads a resource; `None` when the server reports it missing (FR-15, FR-62).                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `listen`          | `(filter: MCPSubscriptionFilter, /) -> AbstractAsyncContextManager[AsyncIterator[MCPServerNotification]]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Opens a subscription for the context's duration (FR-27).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `resource_upload` | `async (uri: str, content: ResourceContent, **extra: Any) -> Meta`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Kept from `src/draive/mcp/client.py:456-462`: raises `NotImplementedError`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `resource_delete` | `async (uri: str, **extra: Any) -> None`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Kept from `src/draive/mcp/client.py:464-470`: raises `NotImplementedError`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `request`         | `async (method: str, params: Mapping[str, BasicValue], /, *, timeout: float \| None = None) -> Mapping[str, BasicValue]`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Sends any request with request metadata and returns its final result object, for extensions (FR-69, FR-86).                                                                                                                                                                                                                                                                                                                                                                                                                                 |

`identifier` is the routing name of the client (FR-62) and the `mcp_server` value of logs and
metadata; it is not sent to the server. A client can be entered again after exiting; each entering
is a new connection with a new `server/discover`. The `**extra: Any` parameters are those of the
protocols the client implements: `ToolsProvider.load` (`src/draive/tools/provider.py:19-36`) and the
resource protocols (`src/draive/resources/types.py:329-362`).

### `MCPClients`

`MCPClients(client: MCPClient, *clients: MCPClient)` keeps the interface of
`src/draive/mcp/client.py:1311-1637`: it raises `ValueError` on duplicate identifiers, enters every
client concurrently, releases the entered ones when one fails, and aggregates `tools_fetch`
(collisions per FR-63) and resources (FR-62).

### `MCPServer`

| Member                | Signature                                                                                                                                                                                                                                                                                                                                                                                                      | Behavior                                                                                                                                                                                                                                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| constructor           | `(*, name: str, version: str \| None = None, title: str \| None = None, instructions: str \| None = None, resources: Iterable[ResourceTemplate[...] \| Resource] = (), tools: Toolbox \| Iterable[Tool] = Toolbox.empty, skills: Iterable[Skill] = (), extensions: Sequence[MCPServerExtension] = (), disposables: Collection[Disposable] = (), message_limit: int = 67_108_864, close_timeout: float = 60.0)` | Prepares the handlers. Raises `ValueError` for two extensions with one identifier, for the skills of FR-154, an extension method colliding with a core method, or a `Resource` whose content is not `ResourceContent` (kept from `src/draive/mcp/server.py:259-262`). `version` `None` is sent as `""` (kept from `src/draive/mcp/server.py:116`). |
| `lifespan`            | `(application: object \| None = None, /) -> AbstractAsyncContextManager[None]`                                                                                                                                                                                                                                                                                                                                 | The server lifespan (FR-131, FR-132), shared by every application of the server; usable as a Starlette `lifespan` or entered directly.                                                                                                                                                                                                             |
| `asgi`                | `(*, allowed_origins: Collection[str] = (), keep_alive_interval: float = 15.0, authorizing: MCPServerAuthorizing \| None = None, challenge: Mapping[str, str] = {}, observability: Observability \| Logger \| ObservabilityPreparing \| None = None) -> starlette.applications.Starlette`                                                                                                                      | The HTTP transport endpoint (FR-40, FR-41, FR-111, FR-138) as a Starlette application answering at every path it receives (FR-134), running the server lifespan when run on its own (FR-133), with request scopes per FR-137. Raises `ValueError` for an invalid `challenge` (FR-111) or a setting out of its range.                               |
| `close_subscriptions` | `async () -> None`                                                                                                                                                                                                                                                                                                                                                                                             | Ends every open subscription of the server's applications gracefully (FR-121), within `close_timeout`.                                                                                                                                                                                                                                             |

```python
class MCPServerAuthorizing(Protocol):
    async def __call__(self, token: str, /) -> State | None: ...  # None rejects the token
```

- `authorizing` receives the bearer token without the `Bearer ` prefix; the returned `State` is
    bound in the handler's context (FR-111). It is called once per POST and owns no state of the
    server.
- `challenge` holds the auth parameters appended to the `Bearer` challenge of a 401, the point where
    a later OAuth layer announces `resource_metadata` (FR-111, D-34).

`disposables` are entered once per server lifespan (FR-131), shared by every application of the
server; their states are bound in the context of every handler (kept from
`src/draive/mcp/server.py:90-93`).

Mounting in a host is done with an exact `Route`, `Route("/mcp", endpoint=server.asgi(...))`, and
`server.lifespan` composed into the host's lifespan; a `Mount` never forwards the lifespan and
redirects `POST /mcp` with 307 (see [The current system](#the-current-system)), which the client
does not follow (FR-140). The documentation says so (FR-84).

### Extensions

```python
class MCPRequest(State):
    method: str
    params: Mapping[str, BasicValue]  # without _meta
    meta: Mapping[str, BasicValue]  # the request's _meta, request metadata included
    protocol_version: str
    client_capabilities: MCPClientCapabilities
    client_info: MCPImplementation | None  # absent when the client sent none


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
- `MCPClientSession` is the protocol
    `request(method, params, /, *, timeout) -> Mapping[str, BasicValue]` of the entered client, the
    same as `MCPClient.request`, valid until the client exits.
- A method or wrapper returns the result object without `_meta.io.modelcontextprotocol/serverInfo`;
    the server adds it (FR-10). A returned object without `resultType` gets `"complete"`.
- A method or wrapper reports a protocol error by raising `MCPProtocolError(code, message, data)`;
    any other exception becomes `-32603` (FR-71).
- The current `MCPRequest` is also available as `ctx.state(MCPRequest)` inside every server handler
    and tool call (FR-67).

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
- Returned header values are secrets the client never logs or serializes (FR-124). `Sensitive` hides
    only representations, so an application storing tokens in `State` keeps them out of `to_json`
    and `to_mapping` itself.

### Exceptions

| Exception                | Base           | Attributes                                       | Raised when                                                                                                                                                                           |
| ------------------------ | -------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPException`           | `Exception`    | `server: str` (client identifier or server name) | Base of all; also misuse such as entering twice.                                                                                                                                      |
| `MCPConnectionError`     | `MCPException` | —                                                | The transport cannot be opened or ends before a response (refused connection, HTTP transport error, a subscription stream silent past its read timeout, FR-141).                      |
| `MCPTimeout`             | `MCPException` | `method: str`, `timeout: float` (seconds)        | A request exceeded its timeout (FR-20).                                                                                                                                               |
| `MCPProtocolError`       | `MCPException` | `code: int`, `data: BasicValue \| None`          | The peer answered with a JSON-RPC error not mapped to another exception.                                                                                                              |
| `MCPIncompatiblePeer`    | `MCPException` | `supported: Sequence[str]` (empty when unknown)  | The peer is a legacy peer or shares no protocol version (FR-9, FR-89).                                                                                                                |
| `MCPInvalidMessage`      | `MCPException` | —                                                | The peer sent a message that breaks the protocol: an undecodable result, an unrecognized `resultType`, input requests (FR-11, FR-29).                                                 |
| `MCPHTTPError`           | `MCPException` | `status: int`                                    | A 3xx (FR-140), a 401 or 403 without an authentication hook (FR-123), a 413 or 429 whatever its body (FR-89), or another status outside 2xx without a recognized JSON-RPC error body. |
| `MCPAuthenticationError` | `MCPException` | `status: Literal[401, 403]`                      | A request was rejected and the authentication hook declined to retry or the retries ran out (FR-123).                                                                                 |

No exception message contains a header value, a request body or a tool argument (FR-72, FR-124).

### Settings

| Setting                      | Owner                                    | Type and unit                                         | Range  | Default                                                                                                                     |
| ---------------------------- | ---------------------------------------- | ----------------------------------------------------- | ------ | --------------------------------------------------------------------------------------------------------------------------- |
| `request_timeout`            | `MCPClient.streamable_http`              | float, seconds                                        | > 0    | 60 (D-16)                                                                                                                   |
| `message_limit`              | `MCPClient.streamable_http`, `MCPServer` | int, bytes                                            | ≥ 1024 | 67 108 864 (64 MiB, D-16)                                                                                                   |
| `authentication_retry_limit` | `MCPClient.streamable_http`              | int, retries per request                              | ≥ 0    | 1 (D-35)                                                                                                                    |
| `mrtr_retry_limit`           | `MCPClient.streamable_http`              | int, retries per call                                 | ≥ 0    | 8 (D-16)                                                                                                                    |
| `schema_depth_limit`         | `MCPClient.streamable_http`              | int, nesting levels per schema                        | ≥ 1    | 32 (D-16)                                                                                                                   |
| `schema_subschema_limit`     | `MCPClient.streamable_http`              | int, subschemas per schema                            | ≥ 1    | 1024 (D-16)                                                                                                                 |
| `allowed_origins`            | `MCPServer.asgi`                         | collection of origin strings (`scheme://host[:port]`) | any    | empty; a request without `Origin` is accepted (D-16)                                                                        |
| `keep_alive_interval`        | `MCPServer.asgi`                         | float, seconds                                        | > 0    | 15 (D-16)                                                                                                                   |
| `keep_alive_interval`        | `MCPClient.streamable_http`              | float, seconds                                        | > 0    | 15 (D-54); the subscription read timeout is 3× it, 45 s by default (FR-141)                                                 |
| `close_timeout`              | `MCPServer`                              | float, seconds                                        | > 0    | 60 (D-56); bounds `close_subscriptions` (FR-121) and the wait for cancelled handlers when the lifespan exits (FR-131, D-60) |
| `ttlMs`, `cacheScope`        | `MCPServer`                              | constants                                             | —      | `0` and `"private"` (D-15, "as constants")                                                                                  |

The OAuth step-up limit, expiry skew and metadata limits that D-16 accepted are dropped with OAuth
(D-34). The concurrency limit and the stdio shutdown grace that D-16 accepted are dropped with the
stdio and stream transports they belonged to (D-20); the concurrency of HTTP requests is the ASGI
server's.

Constructors raise `ValueError` for a value outside its range.

## Data model

### Rules for every protocol type

- Every protocol type is a haiway `State`; Python field names are `snake_case` and wire names keep
    the schema's spelling through `Alias` ([R-12](#references)). Decoding ignores unknown fields;
    encoding omits fields whose value is absent and never writes `null` for an optional field.
- An optional field is `T | None` only where the schema makes the field optional and absence is the
    only other state; alternatives are separate `State` variants with a `Literal` tag field.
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
| `MCPError`                   | `code: int`, `message: str`, `data: BasicValue \| None`             | `data` omitted when `None`                                              |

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
| `MCPServerDescription`                                                                           | `DiscoverResult` (`schema.ts:678`)                                        | Plus `server_info: MCPImplementation \| None` from `_meta`.                                                                                                                                  |
| `MCPTool`                                                                                        | `Tool` (`schema.ts:1973`)                                                 | `input_schema`, `output_schema` kept as raw `Mapping[str, BasicValue]`.                                                                                                                      |
| `MCPToolAnnotations`                                                                             | `ToolAnnotations` (`schema.ts:1912`)                                      | Read and kept on the client, never trusted (FR-59).                                                                                                                                          |
| `MCPCallToolResult`                                                                              | `CallToolResult` (`schema.ts:1809`)                                       | `is_error: bool` defaults to `False`.                                                                                                                                                        |
| `MCPTextContent`, `MCPImageContent`, `MCPAudioContent`, `MCPResourceLink`, `MCPEmbeddedResource` | `ContentBlock` variants (`schema.ts:2305`)                                | Tagged by `type`; `annotations` read and ignored.                                                                                                                                            |
| `MCPTextResourceContents`, `MCPBlobResourceContents`                                             | `TextResourceContents`, `BlobResourceContents` (`schema.ts:1535`, `1548`) | —                                                                                                                                                                                            |
| `MCPResource`, `MCPResourceTemplate`                                                             | `Resource`, `ResourceTemplate` (`schema.ts:1441`, `1481`)                 | `icons` neither sent nor read.                                                                                                                                                               |
| `MCPSubscriptionFilter`                                                                          | `SubscriptionFilter` (`schema.ts:1270`)                                   | —                                                                                                                                                                                            |
| `MCPServerNotification`                                                                          | `ServerNotification` (`schema.ts:3174`)                                   | Variants: tools, resources and prompts list changed, resource updated, subscription acknowledged, progress, cancelled; any other method is kept as `MCPUnknownNotification(method, params)`. |
| `MCPInputRequiredResult`                                                                         | `InputRequiredResult` (`schema.ts:584`)                                   | `input_requests: Mapping[str, Mapping[str, BasicValue]] \| None`, `request_state: str \| None`; at least one present, otherwise the result is invalid (FR-28).                               |

### Results by `resultType`

A received result is classified before it is decoded: `"complete"` or absent decodes as the method's
result type; `"input_required"` decodes as `MCPInputRequiredResult`; a value registered by a
declared client extension goes to that extension (FR-86); any other value is invalid (FR-11).

### Client state

| State     | Entered by                   | Events and outcome                                                                                                                                                                                         |
| --------- | ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `closed`  | construction, completed exit | `enter` → `opening`; any request → `MCPException("not entered")`; `exit` → not possible (no context).                                                                                                      |
| `opening` | `enter`                      | `server/discover` succeeds → `open`; failure → the HTTP client it created closed (FR-139), `closed`, exception raised; caller cancelled → the HTTP client it created closed, `closed`, `CancelledError`.   |
| `open`    | discovery succeeded          | request → sent as its own POST; a failed POST fails only that request (`MCPConnectionError`, `MCPHTTPError`) and the client stays `open`; `exit` → `closing`; `enter` → `MCPException("already entered")`. |
| `closing` | `exit`                       | in-flight requests failed with `MCPConnectionError`, subscriptions closed, the HTTP client it created closed (FR-139), the cache of FR-17 dropped → `closed`.                                              |

The HTTP transport keeps no connection whose loss would break the client: the `broken` state of
round 2 is gone with the stdio transport (D-20).

### Server lifespan state

One state per `MCPServer`, shared by every application `asgi()` returns (FR-131).

| State      | Events and outcome                                                                                                                                                                                                                                                                   |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `idle`     | lifespan entered → disposables entered, then skill entries prepared (FR-131) → `serving`; a disposable fails, or preparing the skill entries fails and the disposables are exited → the entering raises, `stopped`; request → 503 (FR-114).                                          |
| `serving`  | request → steps 1 to 10 of FR-138, then routed and dispatched in the scope of FR-137 or, in the bridge, FR-136; client disconnect → handler cancelled (FR-22); lifespan entered again → `MCPException` (FR-132); lifespan exited → `stopping`.                                       |
| `stopping` | in-flight handlers cancelled and awaited at most `close_timeout`, those still running left to finish with failures logged by type, skill entries dropped, disposables exited → `stopped`; request → 503 (FR-114). Subscriptions end earlier, through `close_subscriptions` (FR-121). |
| `stopped`  | request → 503 (FR-114); lifespan entered → `MCPException` (FR-132).                                                                                                                                                                                                                  |

### Subscription state (both peers)

| State     | Events and outcome                                                                                                                                                                                                                                                                                                                                                                                                                   |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `opening` | server sends `notifications/subscriptions/acknowledged` → `active`; error response → `closed`, client raises it.                                                                                                                                                                                                                                                                                                                     |
| `active`  | notification → delivered tagged with the subscription ID; client cancels (closes the context) → `closed`; server ends it gracefully → empty result, then `notifications/cancelled`, then `closed` (FR-25), and the client iterator ends without raising and without yielding the cancellation (FR-142); transport ends, or no byte arrives within the read timeout (FR-141) → `closed`, client iterator raises `MCPConnectionError`. |
| `closed`  | no further notification for the ID is sent or delivered.                                                                                                                                                                                                                                                                                                                                                                             |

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

### FR-7 — Missing request metadata

**Statement:** A server MUST answer a request lacking `io.modelcontextprotocol/protocolVersion` or
`io.modelcontextprotocol/clientCapabilities` in `_meta` with error `-32602`, over HTTP with status
400\.

**Rationale:** Such a request is malformed. Its place among the endpoint's checks is FR-138.

**Acceptance:**

1. Given a server, when it receives `tools/list` with `_meta` lacking `clientCapabilities`, then it
    answers `-32602` and does not call the handler.

**Source:** [R-2](#references), `_meta`.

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

**Statement:** Within one entering, the client MUST answer `tools_fetch` from a previous complete
`tools/list` listing, and `resources_list` from a previous `resources/list` result for the same
cursor, without sending a request exactly while fewer than `ttlMs` milliseconds have passed since
that result was received (the smallest `ttlMs` of the pages of a listing; a result with `ttlMs`
absent or `0` is never reused), and send the request otherwise.

**Rationale:** D-14 chose caching by `ttlMs` without a subscription; a listing is only as fresh as
its stalest page.

**Acceptance:**

1. Given a server answering `tools/list` with `ttlMs` `60000`, when `tools_fetch` is called twice
    within one second, then the server receives one `tools/list` request.
1. Given a server answering `tools/list` with `ttlMs` `100`, when `tools_fetch` is called again
    after 200 ms, then the server receives a second `tools/list` request.
1. Given a server answering with `ttlMs` `0`, when `tools_fetch` is called twice, then the server
    receives two requests.
1. Given a cached listing, when the client exits and enters again, then the next `tools_fetch` sends
    `tools/list`.

**Source:** [R-9](#references); D-14; derived for the smallest `ttlMs` of a paginated listing: a
reused listing is stale once any of its pages is.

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
requested in the same listing.

**Rationale:** Kept from the current client, which stops on cycles.

**Acceptance:**

1. The current tests `test_mcp_tools_fetch_follows_pagination_cursor`,
    `test_mcp_tools_fetch_stops_on_repeated_cursor` and
    `test_mcp_tools_fetch_stops_on_cyclic_cursors` (`tests/test_mcp_tools.py:81-181`) pass against
    the new client.

**Source:** `src/draive/mcp/client.py:480-498`.

### FR-20 — Request timeout

**Statement:** The client MUST fail a request other than `subscriptions/listen` that has no complete
response `request_timeout` seconds (default 60) after its first POST was started, closing its
response per FR-21 and raising `MCPTimeout` with the method and the timeout.

**Rationale:** The protocol asks senders to time out requests ([R-16](#references), Timeouts). The
deadline is total and enforced by the client, because haiway's timeout applies to each phase of an
HTTP exchange and a server trickling bytes never trips it (`haiway/httpx/client.py:45-60`);
subscriptions are long-lived and get the read timeout of FR-141 instead (D-44).

**Acceptance:**

1. Given `request_timeout=0.1` and a server that never answers `tools/call`, when a tool is called,
    then `MCPTimeout` is raised after 0.1 s (± 0.05 s) and the server observes the response stream
    of that request closed.
1. Given an `MCPClient` constructed without `request_timeout`, then its timeout is 60 s.
1. Given `request_timeout=0.2` and a server that answers `tools/call` with an SSE stream carrying a
    comment line every 0.05 s and never a result, then `MCPTimeout` is raised after 0.2 s (± 0.05
    s).

**Source:** [R-16](#references), Timeouts; D-16; D-44;
`.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`.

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

**Statement:** A server MUST answer `subscriptions/listen` with an SSE stream whose first event is
`notifications/subscriptions/acknowledged`, tag that event and every later notification of the
subscription with `_meta.io.modelcontextprotocol/subscriptionId` equal to the request ID, and, when
it ends the subscription through `close_subscriptions` (FR-121), send the empty result tagged the
same way, then `notifications/cancelled` for the request ID, then end the stream.

**Rationale:** The subscribe-and-notify pattern is mandatory; the subscription page asks for the
empty result and the cancellation page for the notification (see
[Conflicts](#conflicts-between-sources)). uvicorn sends the lifespan shutdown only after open
connections close (`.venv/lib/python3.15/site-packages/uvicorn/server.py:281-310`), so D-30 makes
the end explicit.

**Acceptance:**

1. Given the ASGI endpoint, when it receives `subscriptions/listen` with ID 7, then the first SSE
    event is the acknowledgement with `subscriptionId` 7.
1. Given that subscription on `MCPServer(name="s", version="1")`, when `close_subscriptions()` is
    awaited, then the stream carries the result
    `{"resultType":"complete","_meta":{"io.modelcontextprotocol/subscriptionId":7,"io.modelcontextprotocol/serverInfo":{"name":"s","version":"1"}}}`
    for ID 7, then `notifications/cancelled` with `requestId` 7, and then ends.

**Source:** [R-7](#references); [R-16](#references); [R-2](#references), Overview; D-30.

### FR-26 — Acknowledged notification types

**Statement:** `MCPServer` MUST acknowledge every subscription with an empty `notifications` object
and declare neither `listChanged` nor `subscribe`.

**Rationale:** A server acknowledges only the notification types it can emit ([R-7](#references),
Acknowledgment), and the draive tools and resources of a server do not change while it runs.

**Acceptance:**

1. Given a server, when a client subscribes to `toolsListChanged` and resource `a://x`, then the
    acknowledgement has `notifications` `{}` and `server/discover` shows no `listChanged`.

**Source:** [R-7](#references), Acknowledgment; `src/draive/mcp/server.py:80-124` (fixed tools and
resources).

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
ID, the same params and the `requestState` echoed as `params.requestState`, at most
`mrtr_retry_limit` times (default 8), then raise `MCPInvalidMessage`.

**Rationale:** The client declares no input kinds (D-7), so only state-only results can be
completed; the limit is D-16's. The echoed state travels in the request's params,
`InputResponseRequestParams.requestState`, which `CallToolRequestParams` and the parameters of
`resources/read` extend ([R-12](#references), `schema.ts:600-608`, `1206`, `1863`).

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
`params.name` for `tools/call` and `params.uri` for `resources/read`, and the configured headers,
send a header value outside visible ASCII and space, with leading or trailing whitespace, or
matching `=?base64?…?=` as `=?base64?<Base64 of its UTF-8>?=`, and accept both a JSON body and an
SSE stream as the response.

**Rationale:** The transport's request metadata headers and value encoding.

**Acceptance:**

1. Given a call of tool `Grüße`, when it is sent, then `Mcp-Name` is `=?base64?R3LDvMOfZQ==?=`.
1. Given a server answering with an SSE stream holding one result event, then the call returns that
    result.

**Source:** [R-5](#references), Sending Messages, Request Metadata, Value Encoding.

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
or (for `tools/call` and `resources/read`) `Mcp-Name` after Base64 decoding, with 400 and `-32020`;
an unknown method with 404 and `-32601`; an accepted notification with 202 and no body. The default
`allowed_origins` is empty and a request without `Origin` is accepted; the default `message_limit`
is 64 MiB (67 108 864 bytes).

**Rationale:** The transport's security and validation rules; defaults per D-16. Its place among the
endpoint's checks is FR-138. The protocol names GET and DELETE ([R-5](#references),
`streamable-http.mdx:683-684`); D-62 extends the answer to every method other than POST.

**Acceptance:**

1. Given `Origin: https://evil.example`, when a POST arrives, then the response is 403 and no
    handler runs.
1. Given `Mcp-Name: a` for a body calling tool `b`, then the response is 400 with code `-32020`.
1. Given a GET, then the response is 405.
1. Given the default settings, when a POST without `Origin` carries a 67 108 865-byte body, then the
    response is 413.
1. Given a PUT, then the response is 405.

**Source:** [R-5](#references), Security & Endpoint, Server Validation, Protocol Version Header,
Earlier Streamable HTTP Revisions; 413 per [R-34](#references) (see [Unverified](#unverified));
D-11; D-16. D-62.

**Depends on:** FR-138

### FR-41 — HTTP response mode

**Statement:** The ASGI endpoint MUST answer `subscriptions/listen` with an SSE stream and every
other request with one `application/json` body, sending on every SSE response
`X-Accel-Buffering: no` and a `:` comment line every `keep_alive_interval` seconds (default 15)
without another event.

**Rationale:** D-17 chose JSON except subscriptions; proxies buffer without the header; the interval
is D-16's.

**Acceptance:**

1. Given `tools/call`, then the response has `Content-Type: application/json`.
1. Given `asgi(keep_alive_interval=0.1)` and `subscriptions/listen`, when no notification flows for
    0.35 s, then the client receives at least three comment lines and the response has
    `X-Accel-Buffering: no`.

**Source:** [R-5](#references), Sending Messages 6 and Receiving Messages; D-16; D-17.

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
`resources: {}` exactly when it has a resource, a template or a skill, `extensions` with each
registered extension's settings, the derived skills extension included (FR-153), and nothing else.

**Rationale:** Capabilities follow the configured features; experimental features stay off (D-5).
The skills extension requires the `resources` capability ([R-14](#references); D-64, TDS-002 FR-2).

**Acceptance:**

1. The current tests of `tests/test_mcp_server_capabilities.py` pass against `server/discover`.
1. Given a server with only skills, then `capabilities` holds `"resources": {}` and `extensions`
    holds `io.modelcontextprotocol/skills`.

**Source:** [R-12](#references), `schema.ts:793-890`; D-5; D-8; D-9. D-64; TDS-002 FR-2.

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
`"response"`, the server's name and description, and parameters translated into
`ModelToolParametersSpecification`; skip with a warning a tool whose schema cannot be translated,
declares a `$schema` dialect the validator does not implement, or exceeds the schema limits of
FR-75; validate call arguments against the raw `inputSchema` by its declared dialect, JSON Schema
2020-12 when none is declared, before sending, raising `ToolArgumentsException` naming the first
failing location and no argument value; raise `MCPInvalidMessage` when a result's
`structuredContent` fails the tool's `outputSchema`; and leave tool annotations out of all of these.

**Rationale:** D-12 adds validation to translation; schemas are validated by their dialect; an
argument error is visible to the model as `ToolArgumentsException` text. Raising on an
`outputSchema` failure is a derived design choice stronger than the protocol, where clients SHOULD
validate structured results ([R-18](#references), `tools.mdx:515`): a server breaking its own output
schema breaks the protocol (D-53).

**Acceptance:**

1. The current tests of `tests/test_mcp_tools.py` for `_tool_parameters` and
    `test_mcp_tools_fetch_skips_tools_with_unsupported_schemas` pass.
1. Given a tool whose `inputSchema` requires integer `n`, when the model calls it with `{"n": "x"}`,
    then no `tools/call` is sent and `ToolArgumentsException` is raised whose text names `n` and
    does not contain `"x"`.
1. Given a tool with `outputSchema` requiring property `a`, when the server returns
    `structuredContent` `{}`, then `MCPInvalidMessage` is raised.
1. Given a tool whose `inputSchema` has `$schema` `"https://example.com/custom"`, then the tool is
    skipped with a warning naming it.

**Source:** `src/draive/mcp/client.py:500-519`, `856-1307`; [R-18](#references), Tool and Structured
Content; [R-2](#references), JSON Schema Usage and Composition-Keyword Resource Use; D-12;
`src/draive/tools/types.py:45-52` (argument errors are safe for the model). `tools.mdx:514-515`;
D-53.

**Depends on:** FR-75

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
`src/draive/mcp/client.py:192`, `297`; D-64 (TDS-002 D-27).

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

**Rationale:** Extension identifiers follow the `_meta` key rules with a mandatory prefix.

**Acceptance:**

1. `io.modelcontextprotocol/tasks` is accepted; `tasks`, `/tasks` and `io.-x/tasks` raise
    `ValueError`.

**Source:** [R-3](#references), Extension Negotiation; [R-2](#references), `_meta`.

### FR-66 — Advertised extensions

**Statement:** A server MUST put every registered extension into `server/discover`
`capabilities.extensions` as `identifier: settings`.

**Rationale:** Extensions are advertised in capabilities.

**Acceptance:**

1. Given extension `x.example/e` with settings `{"a": true}`, then `capabilities.extensions` is
    `{"x.example/e": {"a": true}}`.

**Source:** [R-3](#references); [R-13](#references); [R-14](#references).

### FR-67 — Request context

**Statement:** A server MUST bind the current `MCPRequest` as context state for the handler, the
extension code and the tool calls of every request.

**Rationale:** The protocol is stateless; handlers read version and capabilities from the request.

**Acceptance:**

1. Given a tool reading `ctx.state(MCPRequest).client_capabilities.extensions`, when called with
    extension `x.example/e` declared, then it reads `{"x.example/e": {...}}`.

**Source:** [R-2](#references), Statelessness.

### FR-68 — Client extensions on the wire

**Statement:** The client MUST declare each configured extension as `identifier: settings` in
`clientCapabilities.extensions` of every request, treating an extension's result types as recognized
only for that client.

**Rationale:** Capabilities travel per request; extension result types exist only when advertised.

**Acceptance:**

1. Given extension `x.example/e`, then every request's capabilities hold
    `{"extensions": {"x.example/e": {...}}}`.

**Source:** [R-2](#references), `_meta` and ResultType.

### FR-69 — Extension methods

**Statement:** A server MUST dispatch a request whose method an extension registers to that
extension's method, after the checks of FR-138 and FR-14.

**Rationale:** Tasks and Skills add methods; the client side is FR-146.

**Acceptance:**

1. Given a server extension registering `x/echo`, when a POST carries `x/echo` with params
    `{"v": 1}`, then the result is what the method returned plus `resultType` and serverInfo.

**Source:** [R-13](#references); [R-14](#references).

**Depends on:** FR-14, FR-138

### FR-70 — Dispatch wrapping

**Statement:** For a core method an extension wraps, a server MUST call the wrapper with the request
and a callable that runs the core handler, and send the wrapper's return value as the result, for
requests whose client declares the extension.

**Rationale:** The Tasks extension creates the task durably before answering, so they wrap the
dispatch.

**Acceptance:**

1. Given a wrapper of `tools/call` that returns `{"resultType": "task", "taskId": "t1"}` without
    calling the core, when a declaring client calls a tool, then the result is that object and the
    tool does not run.
1. Given the same request from a client not declaring the extension, then the tool runs (FR-87).

**Source:** [R-13](#references) (durable task before the response, `resultType: "task"`).

### FR-71 — Exceptions

**Statement:** Every failure the client surfaces MUST be an instance of the exception table in
[Interfaces](#exceptions), except `ValueError` for invalid arguments or configuration
([Settings](#settings), FR-63, FR-65, FR-122, FR-130), `ToolArgumentsException` for invalid tool
arguments (FR-59), `NotImplementedError` from `resource_upload` and `resource_delete` (kept,
`src/draive/mcp/client.py:456-470`), and an exception raised by an application hook, which
propagates unchanged (FR-122, FR-123).

**Rationale:** Typed domain exceptions (D-1); the server side is FR-147.

**Acceptance:**

1. Given a URL on which nothing listens, when the client enters, then `MCPConnectionError` is
    raised.
1. Given an entered client, when `resource_upload` is called, then `NotImplementedError` is raised
    and nothing is sent.

**Source:** D-1; `src/draive/mcp/client.py:456-470`.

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
attributes `mcp.method` (the method), `mcp.server` (the client identifier or the server name) and
`mcp.outcome`, one of `complete` (a result), `error` (a JSON-RPC error), `timeout` (FR-20),
`cancelled` (FR-21, FR-22) and `failure` (any other exception).

**Rationale:** D-22 chose per-method and per-outcome metrics; the outcome classes partition how a
request can end under this document.

**Acceptance:**

1. Given a client calling a tool that succeeds, then one `mcp.requests` record with `mcp.outcome`
    `complete` and `mcp.method` `tools/call`, and one `mcp.request.duration` record, are observed
    through a test observability.
1. Given a server answering `-32602`, then its record has `mcp.outcome` `error`.

**Source:** D-22; `.venv/lib/python3.15/site-packages/haiway/context/observability.py:198` (metric
kinds); derived for the outcome values: they mirror the end states of FR-20 to FR-22 and FR-71.

**Depends on:** FR-20, FR-21, FR-22

### FR-74 — `$ref` resolution

**Statement:** The client MUST skip with a warning, without dereferencing it, a tool whose schema
holds a `$ref` that is not a local reference (`#...`).

**Rationale:** The protocol forbids fetching network references by default.

**Acceptance:**

1. Given a tool with `{"$ref": "https://evil.example/s.json"}`, then no network request is made and
    the tool is skipped.

**Source:** [R-2](#references), `$ref` Resolution.

### FR-75 — Schema limits

**Statement:** The client MUST skip with a warning a tool whose `inputSchema` or `outputSchema`
nests deeper than `schema_depth_limit` levels (default 32) or holds more than
`schema_subschema_limit` subschemas (default 1024).

**Rationale:** Composition keywords can make validation a denial-of-service vector; limits per D-16.

**Acceptance:**

1. Given a schema nested 33 levels, then the tool is skipped.
1. Given a schema with 1025 subschemas, then the tool is skipped.

**Source:** [R-2](#references), Composition-Keyword Resource Use; D-16.

### FR-76 — HTTP body limit

**Statement:** The HTTP client MUST fail a request with `MCPConnectionError` when a JSON response
body or one SSE event exceeds `message_limit` bytes, 64 MiB by default.

**Rationale:** An unbounded response exhausts the client; the default is D-16's.

**Acceptance:**

1. Given `message_limit=1024` and a 2048-byte JSON response, then `MCPConnectionError` is raised.

**Source:** derived: the same bound as the server's request limit of FR-40; D-16.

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
extra exactly `haiway[httpx]`, `haiway[starlette]`, `starlette~=1.10`, `jsonschema~=4.26` and
`uvicorn~=0.55.0`, with `uv.lock` regenerated.

**Rationale:** The SDK is replaced (D-1); D-11, D-12 and D-28 fix the HTTP stack, the validator and
the bridge's server; the versions are those of the existing `starlette` extra, the `jsonschema` dev
dependency and the uvicorn already locked; uvicorn is limited to patch releases because the bridge
drives its internals (D-37, A-7).

**Acceptance:**

1. `rg -n '"mcp~|mcp-types' pyproject.toml uv.lock` finds nothing.
1. The `mcp` extra lists `jsonschema~=4.26`, `starlette~=1.10` and `uvicorn~=0.55.0`.

**Source:** D-1; D-11; D-12; D-28; D-37; `pyproject.toml:46`, `53-55`, `69`; `uv.lock:2561-2570`.

### FR-81 — Import guard

**Statement:** `draive.mcp` MUST import without the `mcp` package, raising `ImportError` naming
`draive[mcp]` exactly when a dependency of the `mcp` extra is missing.

**Rationale:** The guard checks the SDK today.

**Acceptance:**

1. In an environment without `mcp` but with the extra's dependencies, `import draive.mcp` succeeds.
1. In an environment without `jsonschema`, `import draive.mcp` raises `ImportError` whose message
    contains `draive[mcp]`.

**Source:** `src/draive/mcp/__init__.py:1-6`; D-11; D-12.

### FR-82 — Tools bridge serving

**Statement:** For each run with draive tools or skills, the tools bridge MUST serve the endpoint of
`MCPServer(name="draive", tools=toolbox, skills=config.skills, close_timeout=grace)`, authenticated
per FR-115, at path `/mcp` (FR-135) of a uvicorn listener on a socket it binds itself to `127.0.0.1`
on a port the operating system assigns, its own modules importing none of `mcp`, `mcp_types` or
`anyio` directly.

**Rationale:** D-20 leaves HTTP as the only transport and D-28 chose uvicorn; servers running
locally SHOULD bind only to localhost; an assigned port cannot collide with another run. The context
of its requests is FR-136. Starlette itself imports `anyio`, so only direct imports are excluded.
`close_timeout=grace` gives the bridge its grace at teardown (D-60). Runs with skills and no tools
get the bridge too, and `ClaudeCodeToolsBridge.serve` takes the skills next to the toolbox (D-64;
TDS-002 FR-58, TDS-002 FR-59).

**Acceptance:**

1. Given an agent with tools, when a run starts, then the `draive` entry's URL is
    `http://127.0.0.1:<port>/mcp` with a port above 0, and a connection to that port on another
    local address is refused.
1. `rg -n "import (mcp|anyio)|mcp_types" src/draive/claude` finds nothing.
1. Given skills and no tools, when a run starts, then the run's `mcp.json` holds the `draive` entry
    and its `server/discover` declares `io.modelcontextprotocol/skills`.

**Source:** D-20; D-28; [R-5](#references), Security & Endpoint 2; `src/draive/claude/tools.py:140`,
`221-239`. D-60. D-64; TDS-002 FR-59.

**Depends on:** FR-115, FR-135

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
unsupported, the client authentication hook, the server authorization hook, mounting an application
with an exact Starlette `Route` and `MCPServer.lifespan` composed into the host's lifespan (a
`Mount` answers `POST <path>` with a 307 the client does not follow, FR-140),
`MCPServer.close_subscriptions()` and calling it before stopping the ASGI server, the HTTP tools
bridge, the Claude Code prerequisites of FR-90 and FR-91, and that Codex 0.173.0 cannot connect to a
draive `MCPServer` by default, with the removal of `MCPClient.stdio`, `MCPClient.sse`,
`MCPServer.run_stdio`, `MCPServer.prepare_asgi`, `MCPServer.prepare_streamable_http_asgi`,
`MCPServer.run` and the `_mcp_relay` described only in the section
`## Migrating from the SDK-based API` of `docs/cookbooks/BasicMCP.md`.

**Rationale:** Behavior and API changes are documented. The removed names appear in one named
migration section only, so the check below can tell a migration note from a stale example (D-42).

**Acceptance:**

1. `rg -n "MCPClient.stdio|MCPClient.sse|run_stdio|prepare_asgi|prepare_streamable_http_asgi|_mcp_relay" docs README.md skills AGENTS.md --glob '!docs/cookbooks/BasicMCP.md'`
    finds nothing.
1. In `docs/cookbooks/BasicMCP.md`, every line the same search finds lies between the heading
    `## Migrating from the SDK-based API` and the next `## ` heading, and that section names each
    of `MCPClient.stdio`, `MCPClient.sse`, `MCPServer.run_stdio` and `MCPServer.prepare_asgi`.
1. `make docs-lint` passes.

**Source:** `AGENTS.md` Documentation; `docs/cookbooks/BasicMCP.md:23-24`, `87-96`;
`docs/guides/ClaudeCode.md:714-745`; `skills/draive/references/providers-and-data.md:131-135`,
`166-180` (per CodeExplorer report). D-39; D-42.

**Depends on:** FR-90, FR-91, FR-121, FR-140

### FR-85 — Removed constructors

**Statement:** `MCPClient.sse`, `MCPClient.stdio`, `MCPServer.prepare_asgi`,
`MCPServer.prepare_streamable_http_asgi`, `MCPServer.run` and `MCPServer.run_stdio` MUST NOT exist,
nor any stdio or stream transport in `draive.mcp`; the HTTP replacements are
`MCPClient.streamable_http` and `MCPServer.asgi`.

**Rationale:** HTTP+SSE is out (D-6), stdio is out (D-20); no compatibility aliases (D-4).

**Acceptance:**

1. `hasattr(MCPClient, "sse")`, `hasattr(MCPClient, "stdio")`, `hasattr(MCPServer, "run_stdio")` and
    `hasattr(MCPServer, "prepare_asgi")` are false.

**Source:** D-4; D-6; D-20; [R-1](#references), Deprecated 2.

### FR-86 — Client result completion

**Statement:** When a result's `resultType` is registered by a declared client extension, the client
MUST call that extension's completion with the session, the sent request and the result, and process
the completion's return value as the request's result per FR-11.

**Rationale:** A `"task"` result reaches the final result only by polling.

**Acceptance:**

1. Given an extension registering `"task"` whose completion returns
    `{"resultType": "complete", "content": [], "isError": false}`, when a tool call returns
    `resultType` `"task"`, then the call returns empty content.

**Source:** [R-13](#references) (`tasks/get` polling after `resultType: "task"`).

**Depends on:** FR-11

### FR-87 — Extension fallback

**Statement:** When a request's `clientCapabilities.extensions` does not declare a server extension,
a server MUST treat that extension as inactive for the request when it has `unsupported="core"`, and
answer a request needing it with `-32021` (FR-14) when it has `unsupported="reject"`.

**Rationale:** The supporting party either reverts to core behavior or rejects; the client side is
FR-150.

**Acceptance:**

1. Given a server extension wrapping `tools/call` with `unsupported="core"`, when a client not
    declaring it calls a tool, then the tool runs without the wrapper.
1. Given a server extension `x.example/e` with `unsupported="reject"` registering `e/run`, when a
    client not declaring it sends `e/run`, then the error has code `-32021`.

**Source:** [R-3](#references), Extension Negotiation.

**Depends on:** FR-14

### FR-88 — `initialize` from legacy clients

**Statement:** A server MUST answer a request with method `initialize`, whatever its headers, with
status 400 and error `-32022` whose `data` is
`{"supported": ["2026-07-28"], "requested": <params.protocolVersion, or null when absent>}`.

**Rationale:** The protocol asks a modern-only server to name its supported versions in its answer
to `initialize`, the only diagnostic a legacy client can show. The check comes before the header
checks (FR-138), since a legacy client sends neither `Mcp-Method` nor the `2026-07-28`
`MCP-Protocol-Version` (D-41).

**Acceptance:**

1. Given the ASGI endpoint, when a POST carries `initialize` with protocol version `2025-11-25`,
    then the response is 400 with that error and no handler runs.
1. Given the same POST without `Mcp-Method` and with `MCP-Protocol-Version: 2025-11-25`, then the
    response is the same and not `-32020`.

**Source:** [R-3](#references), Backward Compatibility ("SHOULD name the protocol versions it
supports in any error it returns to an `initialize` request"); D-6. D-41.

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
`inherit_env` and `config.env` are applied, overriding any value they give.

**Rationale:** On the v2 runtime Claude Code asks HTTP servers whether they speak 2026-07-28;
without the pins it can connect the bridge with the earlier handshake, which the modern-only server
rejects (D-6); D-23 chose overriding. The other launch settings of a run with skills,
`CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1` kept and `--disable-slash-commands` decided by a live check,
are TDS-002 FR-60 and TDS-002 FR-61 (D-64).

**Acceptance:**

1. Given an agent with tools, when it launches, then the environment passed to Claude Code holds
    both values.
1. Given an agent with tools and `config.env={"MCP_PROTOCOL_NEGOTIATION": "legacy"}`, then the
    environment passed to Claude Code holds `auto`.
1. Given an agent with neither tools nor skills, then neither variable is set by draive.

**Source:** D-6; D-23; [R-23](#references), MCP client runtimes; [R-27](#references);
`src/draive/claude/launch.py:580-635`. D-64; TDS-002 FR-60.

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

**Source:** `src/draive/claude/agent.py:884-890`; D-6.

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

**Statement:** The ASGI endpoint MUST treat the `Authorization` header at the step FR-138 gives it,
outside any request scope, as follows: without `authorizing`, ignore it; with `authorizing`, call
the function with the bearer token of each POST, answer a POST without an `Authorization: Bearer`
header, or whose token the function rejects by returning `None`, with 401 and
`WWW-Authenticate: Bearer` followed by the `challenge` parameters given to `asgi` (none by default),
bind the returned principal `State` in the request scope of FR-137, and, when the function raises,
record the exception type at error level in a scope opened with the application's `observability`
and answer with 500 and no body.

**Rationale:** D-24 chose a validation hook binding a principal; D-34 postpones protected resource
metadata and keeps a bare challenge, with `challenge` as the point where a later OAuth layer
announces `resource_metadata`; an exception says nothing about the token, so it is a server failure.
Its place after the body and header checks is D-41's (C-5). D-58 runs authorization before the
request scope exists, so a failure is recorded through a scope of its own with the application's
observability, the only one the application has at that step (derived). In the bridge, that step
runs in the copied context of FR-136, and the failure is recorded there.

**Acceptance:**

1. Given `authorizing` accepting only `"t1"`, when a POST carries `Authorization: Bearer t2`, then
    the response is 401 with `WWW-Authenticate: Bearer` and no handler runs.
1. Given `challenge={"resource_metadata": "https://s.example/prm"}`, then the 401 carries
    `WWW-Authenticate: Bearer resource_metadata="https://s.example/prm"`.
1. Given the same, when a POST carries `Bearer t1` and calls a tool reading `ctx.state(Principal)`,
    then the tool reads the returned principal.
1. Given `authorizing` raising `RuntimeError("x")`, then the response is 500 with no body and no log
    record contains `x`.
1. Given `challenge={"a b": "x"}` or `challenge={"realm": "x\"y"}`, then `asgi` raises `ValueError`.
1. Given an endpoint without `authorizing`, when a POST carries `Authorization: Bearer x`, then it
    is processed as without the header.

**Source:** D-24; D-34; [R-5](#references), Security & Endpoint 3; derived for the `challenge`
format: auth parameters are tokens with quoted-string values in a `WWW-Authenticate` header, and for
500 on exceptions: an exception is no verdict on the token. D-41. D-58.

**Depends on:** FR-138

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

### FR-114 — Application lifespan

**Statement:** Every application of an `MCPServer` MUST answer a request that reaches the lifespan
check of FR-138 while the server lifespan (FR-131) is not `serving` (`idle`, `stopping` or
`stopped`) with 503 and no body.

**Rationale:** Handlers need the disposables' states, which exist only within the server lifespan;
503 tells the client the endpoint is temporarily unable to serve, and tells a deployer who mounted
the application without composing `MCPServer.lifespan` what is missing (D-39).

**Acceptance:**

1. Given an application whose server lifespan was never entered, when a POST arrives, then the
    response is 503 and no handler runs.
1. Given a host `Starlette(routes=[Route("/mcp", endpoint=app)])` without
    `lifespan=server.lifespan`, run with its lifespan, when `POST /mcp` arrives, then the response
    is 503.
1. Given a server lifespan that has exited, when a POST arrives, then the response is 503.
1. Given a server lifespan exiting while a cancelled handler is still awaited, when a POST arrives,
    then the response is 503.

**Source:** `src/draive/mcp/server.py:90-93` (disposables bound for handlers); D-20; D-39; derived
for 503: no handler can run without its disposables.

**Depends on:** FR-131, FR-138

### FR-115 — Bridge token

**Statement:** For each run, the tools bridge MUST authenticate requests with a bearer token made of
32 octets from `secrets.token_bytes`, Base64url-encoded without padding, through the `authorizing`
function of FR-111 that compares it in constant time with `hmac.compare_digest` and passes no
`challenge`, keeping the token out of logs, exception messages and the command line.

**Rationale:** A loopback port, unlike the 0700 socket directory of today, is reachable by every
local process; D-29 chose a static bearer header; a bare challenge suits a token no authorization
server issues (D-34).

**Acceptance:**

1. Given a running bridge, when a POST carries no `Authorization` or a wrong token, then the
    response is 401 with `WWW-Authenticate: Bearer` and no tool runs.
1. Given two runs, then their tokens differ.
1. Given a run, then neither the Claude Code arguments nor any log record contains the token.

**Source:** D-24; D-29; D-34; `src/draive/claude/tools.py:141-144` (0700 directory today);
[R-5](#references), Security & Endpoint 3; derived for 32 octets: 256 bits, beyond guessing.

**Depends on:** FR-111

### FR-116 — Claude Code server entry

**Statement:** The run's `mcp.json` MUST hold, exactly for a run with draive tools or skills, the
`draive` entry
`{"type": "http", "url": <the bridge URL>, "headers": {"Authorization": "Bearer <token>"}}`.

**Rationale:** Claude Code reads an entry without `type` as stdio; D-29 chose the static header; a
configured `Authorization` header makes a 401 a failed connection instead of an OAuth attempt;
`mcp.json` lives in the run's launch directory, which sandboxed commands cannot read.

**Acceptance:**

1. Given an agent with tools, when the run's `mcp.json` is read, then the `draive` entry has exactly
    the keys `type`, `url` and `headers`, and `type` is `"http"`.
1. Given an agent with neither tools nor skills, then no bridge starts and the run's `mcp.json` has
    no `draive` entry.

**Source:** D-29; [R-23](#references), HTTP servers and authentication (per WebExplorer);
`src/draive/claude/launch.py:425-436`, `485`, `943-944`; `src/draive/claude/workspace.py:216` ("the
sandbox never reads it"); `src/draive/claude/_settings.py:285-304`. D-64; TDS-002 FR-59.

**Depends on:** FR-115

### FR-117 — Bridge lifecycle

**Statement:** The tools bridge of a run with draive tools or skills MUST bind its socket, build
`Config(app, log_config=None, access_log=False, lifespan="on", timeout_graceful_shutdown=0)` with
the application of FR-135 and no `log_level`, call `config.load()`, set the server's `lifespan` to
`config.lifespan_class(config)`, run uvicorn's `Server.startup` with that socket and run `main_loop`
in a task before Claude Code is launched, and on the run's exit await the server's
`close_subscriptions()`, set `should_exit`, await `Server.shutdown` with the socket, which closes
the listener, pauses 0.1 s, cancels the requests in flight and sends the lifespan shutdown, during
which `MCPServer.lifespan` awaits the cancelled tool calls at most `close_timeout` (the bridge
`grace`, FR-82) and leaves the ones still cleaning up to finish with failures logged by type
(FR-131), and then close the socket.

**Rationale:** D-28 chose uvicorn without `Server.serve`. uvicorn sends the lifespan shutdown only
after cancelling the requests (`uvicorn/server.py:281-308`), so the grace is applied inside the
server lifespan's exit (D-60) instead of after `Server.shutdown`, keeping the socket bridge's
semantics (`grace`, cleanup left running, failures by type); subscriptions end first (D-30).
`Server._serve`, not `startup`, loads the configuration and creates the lifespan object
(`uvicorn/server.py:96-99`), and `startup` calls `self.lifespan.startup()`
(`uvicorn/server.py:116`), so the bridge repeats those two steps; this relies on uvicorn internals
(A-7). `access_log=False` keeps the request lines of the bridge out of the application's logs
(D-52); without `log_level`, `Config` leaves the levels of the `uvicorn.*` loggers alone
(`uvicorn/config.py:214`, `418-425`); failures at startup are FR-129.

**Acceptance:**

1. Given a tool call in flight, when the run exits with `grace=0.1`, then the listener is closed
    within 0.5 s and connecting to its port is refused.
1. Given a socket that fails to bind, then the run fails with `ClaudeCodeUnavailable` before Claude
    Code is launched.
1. Given a bridge started as stated, then `startup` raises no `AttributeError` and a POST of
    `server/discover` to `/mcp` is answered with status 200.

**Source:** D-28; D-30; `.venv/lib/python3.15/site-packages/uvicorn/server.py:88-130`, `281-310`;
`src/draive/claude/tools.py:106-165`, `175-219`; `src/draive/claude/agent.py:505-515`. D-52.
`.venv/lib/python3.15/site-packages/uvicorn/config.py:214`, `386-428`. D-60. D-64.

**Depends on:** FR-82, FR-121, FR-131, FR-135

### FR-118 — No sandbox allowance for the bridge

**Statement:** Serving draive tools or skills MUST NOT add any network, local binding or Unix socket
entry to the generated sandbox settings.

**Rationale:** Claude Code's MCP connections run outside the sandbox, which covers shell commands
only; an allowance would let sandboxed commands reach the bridge.

**Acceptance:**

1. Given the same configuration with tools, with only skills and with neither, then the generated
    `settings.sandbox` is equal in all three.

**Source:** [R-35](#references) (per WebExplorer); `src/draive/claude/config.py:415-428`;
`src/draive/claude/_settings.py:363-372`.

### FR-119 — Relay removal

**Statement:** The change MUST delete `src/draive/claude/_mcp_relay.py`, the bridge socket and its
`mcp-*` directory, leaving a tools bridge that starts no process.

**Rationale:** The relay carried stdio to the socket; Claude Code reaches the HTTP bridge itself.

**Acceptance:**

1. `test -e src/draive/claude/_mcp_relay.py` fails, and
    `rg -n "start_unix_server|_RELAY" src/draive/claude` finds nothing.

**Source:** D-20; `src/draive/claude/tools.py:141-173`; `src/draive/claude/_mcp_relay.py:25-55`.

### FR-120 — Process-wide state of the bridge

**Statement:** Serving the tools bridge MUST leave the process' signal handlers and `logging`
configuration as they were, except the `TRACE` level name uvicorn registers
(`uvicorn/config.py:387`) and the `uvicorn.access` logger, whose handlers uvicorn clears and whose
propagation it turns off for `access_log=False` (`uvicorn/config.py:426-428`).

**Rationale:** The agent runs inside the application's process, which owns its signals and logging;
uvicorn's `Server.serve` replaces the `SIGINT` and `SIGTERM` handlers on the main thread, and its
`Config` configures `logging` unless `log_config` is `None`, so FR-117 avoids both. The two
remaining changes are made by `Config` itself whenever it is built (`uvicorn/config.py:302`) and are
accepted (D-52, C-6). On the pre-bound-socket path the address line is not logged
(`uvicorn/server.py:197-202`); the `uvicorn.error` records that remain are accepted (D-61), since
suppressing them would change global logging configuration, and none carries the token: the info
records of lifespan startup and shutdown (`uvicorn/lifespan/on.py:48`, `62`, `67`, `76`) and their
error records on failure, `Application startup failed. Exiting.` and
`Application shutdown failed. Exiting.` (`on.py:59`, `73`), the `lifespan.startup.failed` or
`lifespan.shutdown.failed` message, which holds the traceback the application formats (`on.py:121`,
`134`; `starlette/routing.py:672-676`), and `Exception in 'lifespan' protocol` with its traceback
(`on.py:97`); `Shutting down` (`uvicorn/server.py:282`), `Waiting for connections to close.` and
`Waiting for background tasks to complete.` (`server.py:313`, `319`), and the error record
`Cancel <n> running task(s), timeout graceful shutdown exceeded` (`server.py:299-302`), expected at
every teardown with a request in flight since `timeout_graceful_shutdown=0`; warnings for malformed
or unsupported requests (`uvicorn/protocols/http/h11_impl.py:155-232`) and
`Exception in ASGI application` with its traceback should the application raise
(`h11_impl.py:411-412`).

**Acceptance:**

1. Given a `SIGINT` handler installed by the test, when an agent with tools runs on the main thread,
    then `signal.getsignal(SIGINT)` returns that handler during and after the run.
1. Given a `logging` configuration set by the test, then after the run every logger that existed
    before it, other than `uvicorn.access`, has the level, handlers and propagation it had, and
    `TRACE` is the only level name added.
1. Given an agent with tools whose tool is called once, then no log record of the run comes from
    `uvicorn.access` and none contains the bridge token.

**Source:** D-28; D-52; D-61; `AGENTS.md` Logging & Observability;
`.venv/lib/python3.15/site-packages/uvicorn/server.py:88-90`, `197-202`, `282-319`, `329-346`;
`.venv/lib/python3.15/site-packages/uvicorn/config.py:302`, `386-389`, `426-428`;
`.venv/lib/python3.15/site-packages/uvicorn/lifespan/on.py:48-134`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:155-232`, `411-412`.

**Depends on:** FR-117

### FR-121 — Closing subscriptions

**Statement:** `MCPServer.close_subscriptions()` MUST end every subscription open on any application
of the server per FR-25 and return once each has written its closing messages or lost its
connection, at the latest after `close_timeout` seconds (default 60), when it closes the streams
still open without their closing messages, or at once when none is open.

**Rationale:** D-30 makes ending subscriptions an explicit call a deployer makes before stopping its
host; the server owns the registry of its open subscriptions. D-56 bounds the wait with a server
setting, so a client that stopped reading cannot hold the host's shutdown or the bridge's teardown
(FR-117); requests after the call are FR-151.

**Acceptance:**

1. Given two open subscriptions on two applications of one server, when `close_subscriptions()` is
    awaited, then both streams carry their closing messages and end before it returns.
1. Given no open subscription, then `close_subscriptions()` returns without writing anything.
1. Given `MCPServer(close_timeout=0.2)` and an application driven directly at the ASGI level whose
    `send` for an open subscription never completes, when `close_subscriptions()` is awaited, then
    it returns after 0.2 s (± 0.1 s) and the task serving that subscription has ended.
1. Given an `MCPServer` constructed without `close_timeout`, then its bound is 60 s.

**Source:** D-30; D-56.

**Depends on:** FR-25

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

**Rationale:** Header values carry credentials; haiway's `Sensitive` hides only the representation,
so the client keeps the values out of every other output itself.

**Acceptance:**

1. Given `headers={"X-Key": "s1"}` and `authorizing` returning `{"Authorization": "Bearer s2"}`,
    when a request fails with `MCPHTTPError`, then neither the exception's text, `repr(client)` nor
    any log or metric record contains `s1` or `s2`.

**Source:** D-34; `AGENTS.md` Security & Secrets; project note on `Sensitive` serialization (see
[Unverified](#unverified)).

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
`src/draive/codex/runtime.py:1032`, `1043-1061` (per CodeExplorer report, `config.py` lines opened
in part). `src/draive/codex/__init__.py:8`, `15`, `73`, `92`.

### FR-126 — Codex stdio tests and docs

**Statement:** The change MUST delete the stdio-only tests of `tests/test_codex_mcp_servers.py`
(lines 22, 76, 105, 112, 197), move its tests that use a stdio server only as a vehicle (lines 132,
147, 154, 177, 231) and `tests/test_codex_sandbox_live.py:320-334` to a `CodexHTTPMCPServer`, and
reduce `docs/guides/Codex.md` to HTTP MCP servers, without the stdio sandbox note of lines 610-614.

**Rationale:** D-27 removes the tests and docs of native stdio entries; the behaviors the vehicle
tests check (names, timeouts, staged configuration, secrets in errors) remain for HTTP servers.

**Acceptance:**

1. `rg -n -i "stdio" tests/test_codex_mcp_servers.py tests/test_codex_sandbox_live.py docs/guides/Codex.md`
    finds nothing that refers to an MCP server.

**Source:** D-27; the test classification and doc lines per CodeExplorer report.

### FR-127 — Claude Code MCP servers over HTTP only

**Statement:** Constructing a `ClaudeCodeConfig` MUST raise `ValueError` naming the server when an
entry of `mcp_servers` has a `command` key, has no `type`, or has `type` `"stdio"`; the check
applies to the user's entries only, before the tools bridge's entry is added.

**Rationale:** D-27 removes the stdio (command) entries; Claude Code reads an entry without `type`
as stdio; the bridge's own entry is HTTP after FR-116 and is not the user's.

**Acceptance:**

1. `ClaudeCodeConfig(mcp_servers={"x": {"command": "npx"}})` and
    `ClaudeCodeConfig(mcp_servers={"x": {"url": "https://a.example/mcp"}})` raise `ValueError`
    naming `x`.
1. `ClaudeCodeConfig(mcp_servers={"x": {"type": "http", "url": "https://a.example/mcp"}})` is
    accepted.
1. The Claude tests with `command` entries (`tests/test_claude_launch.py:189`, `206-208`, `288`,
    `1330-1339`; `tests/test_claude_connectors.py:181`, `199`, `207`, `257`, `296`, `316-320`;
    `tests/test_claude_sandbox_live.py:812-818`) use HTTP entries.

**Source:** D-27; `src/draive/claude/config.py:610-612`, `687-689`;
`src/draive/claude/launch.py:920-933`; [R-23](#references) (entry without `type` is stdio, per
WebExplorer); test lines per CodeExplorer report.

**Depends on:** FR-116

### FR-128 — Loopback proxy bypass

**Statement:** When the agent serves draive tools or skills, the Claude Code launch MUST set each of
`NO_PROXY` and `no_proxy`, after `inherit_env` and `config.env` are applied, to its own previous
value with `127.0.0.1` and `localhost` appended as comma-separated entries when not already present,
or to `127.0.0.1,localhost` when it was unset or empty.

**Rationale:** The launch inherits `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and their lower-case
forms (`src/draive/claude/launch.py:89-106`), which could route the loopback bridge, and its bearer
token, through a proxy (D-46); each variable keeps its own owner, so they are merged one by one.

**Acceptance:**

1. Given an agent with tools and neither variable set, when it launches, then both are
    `127.0.0.1,localhost` in the environment passed to Claude Code.
1. Given an inherited `NO_PROXY=corp.example` and no `no_proxy`, then `NO_PROXY` is
    `corp.example,127.0.0.1,localhost` and `no_proxy` is `127.0.0.1,localhost`.
1. Given `config.env={"no_proxy": "localhost"}`, then `no_proxy` is `localhost,127.0.0.1`.
1. Given an agent with neither tools nor skills, then draive sets neither variable.

**Source:** D-46; `src/draive/claude/launch.py:89-106`, `580-635`.

**Depends on:** FR-90

### FR-129 — Bridge startup failure

**Statement:** The tools bridge MUST raise `ClaudeCodeUnavailable`, chained to the cause, closing
its socket and before Claude Code is launched, when binding the socket or uvicorn's `Server.startup`
fails with an `Exception` or a `SystemExit`, while `asyncio.CancelledError` and `KeyboardInterrupt`
propagate unchanged.

**Rationale:** uvicorn's `Server.startup` calls `sys.exit(STARTUP_FAILURE)` when the lifespan
startup fails (`uvicorn/server.py:115-117`), and a `SystemExit` escaping into the application's
process would end it (D-47); cancellation is not a failure and keeps propagating, as structured
concurrency requires (derived). Preparing the skill entries is part of the lifespan startup
(FR-131), so its failure is a startup failure (D-64; TDS-002 FR-17).

**Acceptance:**

1. Given a server whose lifespan raises on entering, when an agent with tools runs, then the run
    raises `ClaudeCodeUnavailable`, no `SystemExit` escapes, Claude Code is not launched and the
    port is closed.
1. Given a socket that fails to bind, then the run raises `ClaudeCodeUnavailable` chained to the
    `OSError`.
1. Given a skill whose loader fails, then the run raises `ClaudeCodeUnavailable` chained to the
    loader's exception before Claude Code is launched.

**Source:** D-47; `.venv/lib/python3.15/site-packages/uvicorn/server.py:115-117`;
`src/draive/claude/agent.py:505-515`. D-64; TDS-002 FR-17.

**Depends on:** FR-117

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

### FR-131 — Server lifespan

**Statement:** `MCPServer.lifespan`, called with no argument or with one positional application
argument, MUST return an async context manager that on entering enters the server's `disposables`
once, then prepares the skill entries per TDS-002 FR-17, exiting the disposables and letting the
exception propagate when that preparation fails, and keeps the disposables' states as the server's
lifespan state for the request scopes of every application of the server, and on exiting cancels the
handlers in flight, awaits them at most `close_timeout` seconds, leaves those still running to
finish with their failures logged by exception type, drops the skill entries, and then exits the
disposables.

**Rationale:** D-39 makes the lifespan public so a host can compose it when mounting; D-51 shares
one lifespan among the server's applications, and D-58 makes the server the owner of its states
instead of a haiway `ServerContext`. D-60 bounds the wait for cancelled handlers by `close_timeout`,
so a host or the bridge gets its grace before the disposables go. The call form is that of a
Starlette `lifespan`. D-64 adds the skill entries (TDS-002 D-12): they are fixed while the server
serves, and an invalid skill fails the entering.

**Acceptance:**

1. Given a disposable recording entry and exit and two applications of one server, when
    `MCPServer.lifespan()` is entered, both applications serve one request each, and it is exited,
    then the disposable is entered once before the requests and exited once after them.
1. Given a host `Starlette(routes=[Route("/mcp", endpoint=app)], lifespan=server.lifespan)` run with
    its lifespan, when `POST /mcp` carries `server/discover`, then the response is 200.
1. Given a tool call in flight that ignores cancellation for 1 s and `close_timeout=0.2`, when the
    lifespan is exited, then the exit completes after 0.2 s (± 0.1 s), the disposables are exited,
    and the tool's later failure is logged by type only.
1. Given a skill whose loader fails and a disposable recording entry and exit, when
    `MCPServer.lifespan()` is entered, then the entering raises the loader's exception and the
    disposable is exited.

**Source:** D-39; D-51; D-58; D-60; `src/draive/mcp/server.py:90-93`. D-64; TDS-002 FR-17.

### FR-132 — Lifespan entered once

**Statement:** Entering `MCPServer.lifespan` while it is entered or after it has exited MUST raise
`MCPException` without entering any disposable.

**Rationale:** D-51 forbids concurrent re-entry. Re-entry after exit has one sound reading: the
disposables are the instances the server was constructed with, not a factory, and whether an
instance can be entered again after it exited is its own contract, which the server cannot know; so
a server serves one lifespan and a new run takes a new `MCPServer`, as the bridge does per run
(FR-82). The server guards this itself (D-58 uses no `ServerContext`).

**Acceptance:**

1. Given an entered server lifespan, when it is entered again, then `MCPException` is raised and no
    disposable is entered a second time.
1. Given an exited server lifespan, when it is entered again, then `MCPException` is raised.
1. Given two applications of one server each run on its own by a host with its lifespan, then the
    second lifespan startup fails and the first keeps serving.

**Source:** D-51; D-58; derived for re-entry after exit.

**Depends on:** FR-131

### FR-133 — Standalone application lifespan

**Statement:** An application returned by `MCPServer.asgi` MUST answer the ASGI lifespan protocol by
entering `MCPServer.lifespan` on `lifespan.startup` and exiting it on `lifespan.shutdown`, reporting
`lifespan.startup.failed` when entering raises.

**Rationale:** D-39: an application run on its own runs the server lifespan itself; mounted in a
host, it receives no lifespan messages, since Starlette's `Router` keeps them
(`starlette/routing.py:652-692`), and the host composes `MCPServer.lifespan` instead (FR-131).

**Acceptance:**

1. Given an application run by an ASGI server with its lifespan, then a disposable of the server is
    entered before the first request is served and exited after shutdown.
1. Given a server whose lifespan is already entered, when an application of it receives
    `lifespan.startup`, then it reports `lifespan.startup.failed`.

**Source:** D-39; `.venv/lib/python3.15/site-packages/starlette/routing.py:652-692`.

**Depends on:** FR-131, FR-132

### FR-134 — Path-independent application

**Statement:** An application returned by `MCPServer.asgi` MUST process every HTTP request it
receives as a request to the MCP endpoint, whatever its path, without answering with a redirect.

**Rationale:** A host mounts the application with an exact `Route`, which passes the full path on
(`starlette/routing.py:224-249`); an application routing on its own path would answer that path with
404 or a redirect (`starlette/routing.py:718-733`), and the client follows no redirect (FR-140).
Derived from D-39, which has `POST /mcp` served without a redirect wherever the application is
mounted.

**Acceptance:**

1. Given an application run on its own, when `POST /anything` carries `server/discover`, then the
    response is 200.
1. Given the host of FR-131, acceptance 2, when `POST /mcp` carries `server/discover`, then the
    response is 200 and not 307.

**Source:** D-39; `.venv/lib/python3.15/site-packages/starlette/routing.py:224-249`, `718-733`.

### FR-135 — Bridge routing

**Statement:** The tools bridge MUST give uvicorn an application that serves the server's MCP
endpoint for HTTP requests whose path is exactly `/mcp`, answers every other path with 404 and no
redirect, and answers the ASGI lifespan by entering `MCPServer.lifespan` on startup and exiting it
on shutdown.

**Rationale:** `POST /mcp` is the URL of the run's `mcp.json` (FR-116) and has to be served without
the 307 a `Mount` gives (D-39); the bridge runs the server lifespan itself, as a standalone
application does (FR-133).

**Acceptance:**

1. Given a running bridge, when `POST /mcp` with the bridge token carries `server/discover`, then
    the response is 200.
1. Given a running bridge, when `POST /mcp/` or `POST /other` arrives, then the response is 404 and
    has no `Location` header.

**Source:** D-39; FR-116; `.venv/lib/python3.15/site-packages/starlette/routing.py:373-410`,
`718-733`.

**Depends on:** FR-131

### FR-136 — Bridge request context

**Statement:** The tools bridge MUST run each ASGI HTTP call of its application in an asyncio task
created with a copy of the `contextvars.Context` captured when the bridge was entered, calling the
server's MCP endpoint without haiway's `ContextMiddleware`.

**Rationale:** Tools see the agent's state and observability as today, where every connection runs
in a copy of the context that entered the bridge (`src/draive/claude/tools.py:154-158`); uvicorn
creates request tasks without an explicit context (`uvicorn/protocols/http/h11_impl.py:248-254`).
Steps 1 to 10 of FR-138 run in that copy, and the endpoint, which `MCPServer` provides to the bridge
as a private member, then opens the request scope of FR-137 nested in it, without an `observability`
of its own, so the scope records through the agent's (D-45, D-58). The bridge's server has no
disposables, so the lifespan states are empty.

**Acceptance:**

1. Given a tool reading a state bound around the agent, when Claude Code calls it, then the tool
    reads that state.
1. Given an agent run under a test observability, when a tool logs through `ctx.log_info`, then the
    record reaches that observability and not the root logger.

**Source:** D-45; `src/draive/claude/tools.py:154-158`;
`.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:248-254`;
`.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:182-190`. D-58.

**Depends on:** FR-82

### FR-137 — Request scopes of an application

**Statement:** Every application returned by `MCPServer.asgi` MUST route and dispatch each request
that passes steps 1 to 10 of FR-138 in a haiway scope it opens itself, holding the server's lifespan
states, the principal of FR-111 and the `MCPRequest` (FR-67), and recording through the
application's `observability`: an `Observability` as given, a `Logger` through haiway's logger
observability, an `ObservabilityPreparing` called for the request with its W3C `traceparent` and
`tracestate`, and the root logger when `None`.

**Rationale:** D-58 replaces haiway's `ContextMiddleware` and `ServerContext`: the middleware reads
the lifespan state before the application runs and fails with 500 before the lifespan started
(`haiway/starlette/middleware.py:184-191`, `haiway/starlette/context.py:252-261`), and one
`ServerContext` carries one observability (`context.py:137-150`) while D-55 gives one per
application. The three observability forms are handled as `ServerContext` handles them
(`context.py:299-314`). Steps 1 to 10 run outside the scope. The core binds no haiway `Jobs`
runtime; the Tasks extension specifies its own (D-3). The bridge opens this scope inside the agent's
context (FR-136).

**Acceptance:**

1. Given a server with a disposable providing state `X`, when a tool of a request to its application
    reads `ctx.state(X)`, then it reads the disposable's state.
1. Given `asgi()` without `observability`, the root logger at level `DEBUG` and a handler installed
    on it by the test, when a tool logs through `ctx.log_info`, then that handler receives the
    record.
1. Given `asgi(observability=<a test observability>)`, when a tool logs through `ctx.log_info`, then
    the test observability receives the record and the root logger does not.
1. Given an application whose server lifespan was never entered, when a POST with valid headers
    arrives, then the response is 503 and not 500.

**Source:** D-11; D-55; D-58;
`.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-191`;
`.venv/lib/python3.15/site-packages/haiway/starlette/context.py:137-150`, `252-261`, `299-314`.

**Depends on:** FR-131, FR-138

### FR-138 — Order of endpoint checks

**Statement:** The ASGI endpoint MUST check each POST in this order and answer the first failing
check, processing nothing further: (1) a present `Origin` not in `allowed_origins`, 403 (FR-40); (2)
any HTTP method other than POST, 405 (FR-40); (3) a body over `message_limit`, 413 (FR-40); (4) a
body that is not JSON, `-32700` (FR-2); (5) a JSON array, a value that is no message form, or a
JSON-RPC result or error, `-32600` (FR-4, FR-2); (6) a request with method `initialize`, `-32022`
(FR-88); (7) a missing `MCP-Protocol-Version` or `Mcp-Method`, a `Mcp-Method` unequal to the body's
method, an `MCP-Protocol-Version` unequal to the body's
`_meta.io.modelcontextprotocol/protocolVersion` when the body has one, or a mismatching `Mcp-Name`,
`-32020` (FR-40); (8) for a request, missing request metadata, `-32602` (FR-7), then an unsupported
protocol version, `-32022` (FR-8); (9) authorization, 401 or 500 (FR-111); (10) the server lifespan
not entered, 503 (FR-114); (11) a `subscriptions/listen` after `close_subscriptions`, 503 (FR-151);
(12) routing: a notification, 202 (FR-40, FR-23); an unknown method, `-32601` with 404 (FR-5,
FR-40); then the method's own checks and dispatch (FR-14, FR-18, FR-69, FR-87); steps 1 to 10 run
outside any request scope, and step 11 onwards inside the scope of FR-137.

**Rationale:** D-41 gives the order of the decided checks. The checks of steps 2 to 5 come before
step 6 because legacy `initialize` is detected from the parsed body, and a GET carries none
(derived). Step 7 checks presence and consistency only, so a client speaking another version
consistently gets `-32022` with `data.supported` from step 8 (FR-9), not `-32020`. The consequences
of placing authorization after the body and before the lifespan are C-5. D-62 answers every method
other than POST like GET and DELETE, and D-63 a POSTed response like an invalid request. D-58 keeps
steps 1 to 10 outside the request scope, so a request before the lifespan gets 401 or 503 and not a
failure of the scope.

**Acceptance:**

1. Given `allowed_origins=()` and `authorizing`, when a POST carries `Origin: https://evil.example`
    and no token, then the response is 403.
1. Given a POST of `initialize` without `Mcp-Method` and without a token to an endpoint with
    `authorizing`, then the error is `-32022`, not `-32020` or 401.
1. Given `tools/list` without `Mcp-Method`, then the error is `-32020`.
1. Given `server/discover` with `MCP-Protocol-Version: 2027-01-01` and the same `_meta` version,
    then the error is `-32022` with `data.supported` `["2026-07-28"]`.
1. Given `authorizing` and a server lifespan not entered, when a POST carries a wrong token, then
    the response is 401; with the right token, it is 503.
1. Given a PATCH or OPTIONS request, then the response is 405.

**Source:** D-41; derived for steps 2 to 5 and for the content of step 7; [R-5](#references), Server
Validation. D-58; D-62; D-63; [R-5](#references), `streamable-http.mdx:80-81`, `683-684`.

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
`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:319`, `358-411`. D-59;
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
listen request is this bound, and a server's keep-alive comments (FR-41) reset it. The factor 3 is
the brief's example (D-44); the interval is the client's own setting (D-54), since the client cannot
observe the server's; servers that send no keep-alive are risk A-8. The read timeout is passed on
the listen request itself (FR-139, D-59).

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

**Rationale:** Tasks and Skills add methods that client extensions send.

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
and treat the extension as inactive for that entering when it has `unsupported="core"`.

**Rationale:** The supporting party either reverts to core behavior or rejects.

**Acceptance:**

1. Given a client extension `x.example/e` with `unsupported="reject"` and a server not advertising
    it, when the client enters, then `MCPIncompatiblePeer` is raised.
1. Given the same extension with `unsupported="core"`, then entering succeeds and no request
    declares `x.example/e`'s result types as recognized.

**Source:** [R-3](#references), Extension Negotiation.

**Depends on:** FR-13

### FR-151 — Subscriptions requested after closing

**Statement:** After `close_subscriptions()` was called, every application of the server MUST answer
a `subscriptions/listen` that reaches step 11 of FR-138 with 503 and no body, without an
acknowledgement.

**Rationale:** D-36 refuses late subscriptions; other requests are still served until the host
stops.

**Acceptance:**

1. Given `close_subscriptions()` has returned, when a `subscriptions/listen` POST arrives, then the
    response is 503 with no body, and a `tools/list` POST on the same application is answered with
    status 200.

**Source:** D-36; FR-114.

**Depends on:** FR-121, FR-138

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
them as if it were passed in `extensions`: identifier `io.modelcontextprotocol/skills`, settings
`{"directoryRead": true}` (FR-66), methods `skills/list`, `skills/get` and
`resources/directory/read` (FR-69) with the behavior of TDS-002, and `unsupported="core"` (FR-87).

**Rationale:** D-64: the server derives the extension from its skills, with the skills as the one
owner of the data (TDS-002 D-11), serves directory reads (TDS-002 D-23), and falls back to the core
for clients not declaring it (TDS-002 D-14), so those clients get `-32601` for its methods (FR-138
step 12) and still read skill files through `resources/read` (FR-53).

**Acceptance:**

1. Given a server with skill `a` and a client not declaring the extension, then `skills/list` is
    answered with `-32601` and `resources/read` of `skill://a/SKILL.md` returns the file.
1. Given the same server, then `server/discover` holds `capabilities.extensions`
    `{"io.modelcontextprotocol/skills": {"directoryRead": true}}`.

**Source:** D-64; TDS-002 FR-1, TDS-002 FR-11, TDS-002 FR-12.

**Depends on:** FR-66, FR-69, FR-87

### FR-154 — Skills of a server

**Statement:** Constructing an `MCPServer` MUST raise `ValueError` for two skills with one name, for
a skill file URI equal to the URI of a `Resource` in `resources`, and for an extension with
identifier `io.modelcontextprotocol/skills` in `extensions` while `skills` is not empty.

**Rationale:** Skill names identify skills and their URIs (TDS-002 FR-3); a skill file and a
`Resource` at one URI would make `resources/read` ambiguous; an explicit skills extension would
duplicate the derived one (FR-153, the duplicate identifier rule of the constructor) (D-64; TDS-002
FR-15).

**Acceptance:**

1. Given two skills named `a`, then the constructor raises `ValueError`.
1. Given a `Resource` at `skill://a/SKILL.md` and skill `a`, then the constructor raises
    `ValueError`.
1. Given skill `a` and an extension with identifier `io.modelcontextprotocol/skills`, then the
    constructor raises `ValueError`.

**Source:** D-64; TDS-002 FR-15.

**Depends on:** FR-153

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

| Boundary                       | Trusted side                                      | Untrusted input                                                                 | Controls                                                                                                                                                                                                                                                                                      |
| ------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Client ← server                | the draive application                            | every message, tool schema, annotation, content block, `requestState`, redirect | FR-2, FR-11, FR-29, FR-59, FR-74, FR-75, FR-76, FR-140 (no redirect followed)                                                                                                                                                                                                                 |
| Server ← client                | the draive application and its tools              | every message, header, argument, URI and bearer token                           | FR-2, FR-4, FR-7, FR-8, FR-40, FR-50, FR-51, FR-53, FR-111, FR-138 (order of the checks)                                                                                                                                                                                                      |
| Server ← browser               | —                                                 | requests from web pages (DNS rebinding)                                         | FR-40 (`Origin`); local binding is the deployer's (see below)                                                                                                                                                                                                                                 |
| Client → authentication hook   | the application's hook                            | 401 and 403 challenges, passed to the hook unparsed                             | FR-122 (header ownership), FR-123 (bounded retries), FR-124 (no secret output)                                                                                                                                                                                                                |
| Tools bridge ← local processes | the agent process and the Claude Code it launched | any connection to the loopback port                                             | FR-82 (loopback only), FR-115 (per-run token), FR-116 (token only in the launch directory, unreadable to sandboxed commands; readable to same-user processes outside the sandbox, A-6), FR-118 (no sandbox allowance), FR-40 (`Origin`), FR-128 (no proxy between Claude Code and the bridge) |

`MCPServer.asgi` returns an application and binds no socket; binding to `127.0.0.1` for local use is
the responsibility of whoever runs it, and `docs/cookbooks/BasicMCP.md` says so (FR-84). The tools
bridge is the one place draive binds a socket (FR-82).

### Failure modes

| Failure                                | Detection                                                                  | Behavior                                       | Caller observes                                                                             |
| -------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Server unreachable                     | connection error                                                           | request failed                                 | `MCPConnectionError` from entering or the request                                           |
| Server is legacy                       | probe outcome                                                              | connections closed                             | `MCPIncompatiblePeer` (FR-89)                                                               |
| Version mismatch                       | `-32022`                                                                   | no retry                                       | `MCPIncompatiblePeer` (FR-9)                                                                |
| Server hangs                           | timeout                                                                    | response closed                                | `MCPTimeout` (FR-20)                                                                        |
| Oversized response                     | length check                                                               | request failed                                 | `MCPConnectionError` (FR-76)                                                                |
| Oversized request                      | length check                                                               | 413                                            | `MCPHTTPError` with status 413 (FR-40, FR-89)                                               |
| Server rate-limits                     | status 429                                                                 | request failed                                 | `MCPHTTPError` with status 429 (FR-89)                                                      |
| Server redirects                       | status 3xx                                                                 | not followed                                   | `MCPHTTPError` with the status (FR-140)                                                     |
| Subscription stream silent             | read timeout                                                               | stream closed                                  | `MCPConnectionError` from the iterator (FR-141)                                             |
| Protocol violation in a result         | classification                                                             | request failed                                 | `MCPInvalidMessage` (FR-11, FR-29, FR-59)                                                   |
| HTTP error without JSON-RPC body       | status                                                                     | request failed                                 | `MCPHTTPError` ([Exceptions](#exceptions))                                                  |
| Request rejected (401, 403)            | status                                                                     | hook asked, bounded retries                    | `MCPAuthenticationError`, or `MCPHTTPError` without a hook (FR-123)                         |
| Token rejected (server)                | `authorizing` returns `None`                                               | 401                                            | client's hook decides, or the client fails (FR-111, FR-123)                                 |
| Authorization hook raises              | server                                                                     | 500, logged by type                            | `MCPHTTPError` (FR-111)                                                                     |
| Request outside the server lifespan    | server lifespan state (also a mount without `MCPServer.lifespan` composed) | 503                                            | `MCPHTTPError` with status 503 (FR-114)                                                     |
| Server lifespan entered twice          | server lifespan state                                                      | entering refused                               | `MCPException`; a standalone application reports `lifespan.startup.failed` (FR-132, FR-133) |
| Tool raises                            | handler                                                                    | `isError` result                               | model sees text per FR-49; client raises `ToolError` (FR-60)                                |
| Handler raises                         | server                                                                     | `-32603`                                       | `MCPProtocolError` (FR-71)                                                                  |
| Bridge listener cannot bind or start   | bind error, startup error or `SystemExit`                                  | run not launched, socket closed                | `ClaudeCodeUnavailable` (FR-129)                                                            |
| Claude Code connects with `initialize` | FR-88 answer, Claude Code reports the server failed                        | run fails                                      | `ClaudeCodeUnavailable` (FR-92)                                                             |
| Claude Code sends a wrong token        | FR-115                                                                     | 401, Claude Code reports the connection failed | `ClaudeCodeUnavailable` (FR-92)                                                             |

## Compatibility and migration

### Public API changes

| Before                                                                                                    | After                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Requirement                                         |
| --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `MCPClient.stdio(...)`                                                                                    | removed; stdio servers are unsupported, with no shim (D-4, D-20)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | FR-85                                               |
| `MCPClient.streamable_http(..., timeout, sse_read_timeout, terminate_on_close, ...)`                      | same name; `timeout`, `sse_read_timeout`, `terminate_on_close` removed; `request_timeout` `float \| None = None` becomes `float = 60.0`; `headers` `Mapping[str, Any] \| None` becomes `Mapping[str, str]`; `features` and `tags` take defaults instead of `None`; adds `authentication`, `authentication_retry_limit`, `message_limit`, `mrtr_retry_limit`, `schema_depth_limit`, `schema_subschema_limit`, `keep_alive_interval`, `extensions`, `http_client`; `url` is validated; redirects are no longer followed (`src/draive/mcp/client.py:234-277`) | FR-20, FR-37, FR-75, FR-122, FR-130, FR-139, FR-140 |
| `MCPClient.resource_upload`, `resource_delete` (`src/draive/mcp/client.py:456-470`)                       | kept; raise `NotImplementedError`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | FR-71                                               |
| `MCPClient.identifier` (`src/draive/mcp/client.py:297`)                                                   | kept; now in the interface table                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | FR-62                                               |
| `MCPClient.sse(...)`                                                                                      | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | FR-85                                               |
| `MCPClient.__init__(identifier, *, session_manager, features, tags)` (`src/draive/mcp/client.py:288-295`) | private                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | FR-85                                               |
| `MCPServer.run_stdio()`, `run(read_stream, write_stream, ...)`                                            | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | FR-85                                               |
| `MCPServer.prepare_streamable_http_asgi(path, json_response, stateless)`                                  | `asgi(allowed_origins, keep_alive_interval, authorizing, challenge, observability)`, mounted by the caller with an exact `Route`, and `lifespan`                                                                                                                                                                                                                                                                                                                                                                                                           | FR-40, FR-41, FR-85, FR-111, FR-131 to FR-134       |
| `MCPServer.prepare_asgi(...)`                                                                             | removed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | FR-85                                               |
| —                                                                                                         | `MCPServer(title=..., skills=..., extensions=..., message_limit=..., close_timeout=...)`                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | [Interfaces](#mcpserver), FR-131, FR-153, FR-154    |
| —                                                                                                         | protocol types, extensions, authentication types and exceptions exported from `draive.mcp`                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | [Interfaces](#interfaces)                           |
| `claude_code_agent(tools=...)` bridge over the relay and a Unix socket                                    | bridge over loopback HTTP with a per-run token, for runs with draive tools or skills; served by uvicorn (D-28, D-64)                                                                                                                                                                                                                                                                                                                                                                                                                                       | FR-82, FR-115 to FR-120                             |
| `CodexStdioMCPServer`, `CodexMCPServer`                                                                   | removed; `CodexConfig.mcp_servers` takes `CodexHTTPMCPServer` values                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | FR-125                                              |
| `ClaudeCodeConfig.mcp_servers` with `command` entries                                                     | rejected with `ValueError`; HTTP entries only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | FR-127                                              |

There are no deprecation aliases (D-4). Applications that connect to stdio MCP servers through
`draive.mcp` lose that ability without replacement, and those that reach an MCP server through a
redirect now get `MCPHTTPError` and configure the final URL (FR-140); the documentation says so
(FR-84). Applications serving `MCPServer` compose `MCPServer.lifespan` when they mount it (FR-131).
Data stored by applications is not affected: draive keeps no MCP state on disk.

### Inventory and migration

| Item                                                                                                                                                       | Current use                                                                           | Migration                                                                      | Requirement                   |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------- |
| `pyproject.toml:46`, `uv.lock`                                                                                                                             | `mcp` extra pulls `mcp~=2.3`, `httpx2~=2.18`                                          | drop `mcp`; extra per D-11, D-12 and D-28                                      | FR-80                         |
| `src/draive/mcp/__init__.py:1-15`                                                                                                                          | guard on `import mcp`, three exports                                                  | guard on the extra's dependencies; new exports                                 | FR-81                         |
| `src/draive/mcp/client.py`, `server.py`                                                                                                                    | SDK-based, with stdio and SSE                                                         | rewritten as the components above, HTTP only                                   | all                           |
| `src/draive/claude/tools.py:106-325`                                                                                                                       | `MCPServer` over a Unix socket and SDK framing                                        | HTTP listener, token, lifecycle                                                | FR-82, FR-115, FR-117, FR-119 |
| `src/draive/claude/_mcp_relay.py`                                                                                                                          | stdio relay Claude Code starts                                                        | deleted                                                                        | FR-119                        |
| `src/draive/claude/launch.py:425-436`, `580-635`, `928-933`                                                                                                | `draive` stdio entry; no MCP variables                                                | HTTP entry with header; negotiation pins; loopback proxy bypass                | FR-90, FR-116, FR-128         |
| `src/draive/claude/agent.py:884-890`                                                                                                                       | unconnected tools server check                                                        | message names the prerequisites                                                | FR-92                         |
| `tests/test_mcp_client_lifecycle.py`                                                                                                                       | fake SDK session managers                                                             | in-process HTTP server; same behaviors                                         | FR-83                         |
| `tests/test_mcp_pagination.py`, `test_mcp_tools.py`                                                                                                        | `client._session` stubs                                                               | in-process HTTP test server                                                    | FR-83, FR-19, FR-59           |
| `tests/test_mcp_resource_*.py` (3 files)                                                                                                                   | `mcp.types`, `clients._resources`, `MCPClient.stdio(command="true")` as a constructor | new types; `MCPClient.streamable_http`                                         | FR-83, FR-62                  |
| `tests/test_mcp_server_*.py` (3 files)                                                                                                                     | `server._server._request_handlers`, `prepare_asgi`                                    | requests to the in-process application                                         | FR-83, FR-48 to FR-57         |
| `tests/test_tools_toolbox_tool_error.py:150-172`                                                                                                           | `MCPServer._tool_handlers`                                                            | `tools/call` to the in-process application                                     | FR-83, FR-49                  |
| `tests/test_claude_tools.py`                                                                                                                               | `MCPClient.stdio` through the relay (lines 114, 165, 252, 386)                        | `MCPClient.streamable_http` with the token                                     | FR-83, FR-115                 |
| `tests/test_claude_agent.py:218-228`, `tests/test_claude_launch.py:1262-1339`, `tests/test_claude_connectors.py:199-218`, `tests/_claude_cli.py:61`, `237` | stdio `draive` entry and a fake CLI reading it                                        | HTTP entry; the fake CLI POSTs to the bridge                                   | FR-83, FR-116                 |
| `tests/_codex_mcp_server.py`, `tests/test_codex_live.py:579-640`                                                                                           | stdlib stdio server for Codex, configured natively                                    | deleted with the two stdio-only tests                                          | FR-113                        |
| `src/draive/codex/config.py:68-74`, `393-470`, `533-561`, `__init__.py:8`, `15`, `73`, `92`                                                                | stdio server type, union and secrets                                                  | removed; bearer-token handling kept                                            | FR-125                        |
| `tests/test_codex_mcp_servers.py`, `tests/test_codex_sandbox_live.py:320-334`, `docs/guides/Codex.md:545-615`                                              | stdio servers and their secrets                                                       | deleted or moved to HTTP servers                                               | FR-126                        |
| `src/draive/claude/config.py:610-612`, `687-689` and the Claude tests with `command` entries                                                               | unvalidated entries, stdio examples                                                   | validation; HTTP entries                                                       | FR-127                        |
| `docs/cookbooks/BasicMCP.md`, `mkdocs.yml:126`                                                                                                             | old API with stdio and SSE                                                            | new API, HTTP only, authentication and authorization hooks, local binding note | FR-84                         |
| `docs/guides/ClaudeCode.md`, `docs/guides/BasicToolsUse.md:147`, `docs/getting-started/installation.md:64`, `README.md:213`                                | relay and `draive[mcp]` mentions                                                      | HTTP bridge, prerequisites, extra contents                                     | FR-84, FR-91                  |
| `skills/draive/references/providers-and-data.md:131-181`                                                                                                   | relay and old API                                                                     | new API                                                                        | FR-84                         |
| `AGENTS.md:35`                                                                                                                                             | package line                                                                          | new modules                                                                    | FR-84                         |

The Codex integration does not use `draive.mcp`: draive tools reach Codex as dynamic tools
(`src/draive/codex/runtime.py:474-483`), and `CodexConfig.mcp_servers` is Codex's own configuration,
HTTP only after FR-125, with bearer tokens passed as `DRAIVE_MCP_<index>_TOKEN` variables that
commands never inherit (`src/draive/codex/config.py:29`, `53-54`, `537-561`;
`src/draive/codex/runtime.py:1043-1060`). No draive path serves tools to Codex over MCP, so D-6
breaks no draive feature there; a user who configures a `CodexHTTPMCPServer` pointing at a draive
`MCPServer` gets a failed server, since codex-cli 0.173.0 sends `initialize` and, in the probe, sent
nothing else after an error answer ([R-39](#references)); `docs/guides/Codex.md` says so (FR-84).
MCP servers that Claude Code plugins, subagents or project settings bring are Claude Code's own
configuration, which draive does not inspect (`src/draive/claude/launch.py:825-830`); D-27 names
only `ClaudeCodeConfig.mcp_servers`, so they are out of scope, and FR-127 checks user entries only
(D-38).

### Rollout and rollback

The change ships as one pre-release change on `feature/mcp-rewrite` (D-4). Rollback is reverting it;
no data migration exists in either direction.

## Coverage

Columns: **N** normal path; **In** input classes (empty, bounds, malformed, duplicate, wrong type);
**Err** errors and failures; **Conc** concurrency and ordering; **Int** interruption, crash and
restart; **St** states and transitions; **Lim** limits and capacity; **Sec** security; **Cfg**
configuration; **Obs** observability; **Mig** compatibility and migration; **Life** resource
lifecycle. "I" refers to [Interfaces](#interfaces), "DM" to [Data model](#data-model).

| Row                              | N                                                 | In                                                      | Err                                                | Conc                                                               | Int                                       | St                                            | Lim                                              | Sec                                            | Cfg                                                             | Obs                                             | Mig                                      | Life                                                |
| -------------------------------- | ------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------ | ----------------------------------------- | --------------------------------------------- | ------------------------------------------------ | ---------------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------- | ---------------------------------------- | --------------------------------------------------- |
| Message codec                    | FR-1                                              | FR-2, FR-4                                              | FR-2, FR-138                                       | N/A: pure function                                                 | N/A: holds no state                       | N/A: stateless                                | FR-40, FR-76                                     | FR-72                                          | FR-40, FR-76 (`message_limit`)                                  | FR-72                                           | FR-83                                    | N/A: allocates nothing                              |
| Request metadata and versions    | FR-6                                              | FR-7, FR-8                                              | FR-8, FR-9, FR-88                                  | N/A: per request                                                   | N/A: per request                          | N/A: stateless by R-2                         | N/A: fixed size                                  | FR-14                                          | N/A: version is a constant                                      | FR-72                                           | FR-88, FR-89                             | N/A: allocates nothing                              |
| `server/discover` and entering   | FR-12, FR-13                                      | FR-13, FR-130                                           | FR-9, FR-13, FR-89, FR-140                         | FR-3 (first request)                                               | FR-13, DM client state                    | DM client state                               | FR-20                                            | FR-10 (self-reported, display only), FR-140    | FR-16, FR-130                                                   | FR-72, FR-73                                    | FR-85                                    | DM client state, FR-139                             |
| `tools/list` (server)            | FR-48                                             | FR-18                                                   | FR-71, FR-147                                      | N/A: read-only over a fixed toolbox                                | FR-22                                     | N/A: tools fixed per server                   | FR-18 (single page)                              | FR-111                                         | FR-16                                                           | FR-72, FR-73                                    | FR-83                                    | N/A: allocates nothing beyond the response          |
| `tools/call` (server)            | FR-61, FR-52                                      | FR-50, FR-51                                            | FR-49, FR-147                                      | NFR-5                                                              | FR-22, FR-114                             | N/A: no call state                            | FR-40                                            | FR-49, FR-72, FR-111                           | N/A: no setting                                                 | FR-72, FR-73                                    | FR-83                                    | FR-67, FR-131                                       |
| Tools (client)                   | FR-59, FR-60, FR-61, FR-145                       | FR-38, FR-59, FR-74, FR-75                              | FR-11, FR-29, FR-59, FR-60                         | FR-3, NFR-5                                                        | FR-21                                     | FR-17                                         | FR-28, FR-75, FR-76                              | FR-59, FR-74                                   | FR-20, FR-75                                                    | FR-72, FR-73                                    | FR-83                                    | FR-17 (cache dropped on exit), FR-152               |
| Collisions (`MCPClients`)        | FR-63                                             | FR-63                                                   | FR-63                                              | N/A: computed per fetch                                            | N/A: no state                             | N/A: computed per fetch, no state             | N/A: no limit                                    | N/A: names only                                | N/A: no setting                                                 | FR-72                                           | FR-63                                    | N/A: allocates nothing                              |
| Resources (server)               | FR-53, FR-54                                      | FR-18, FR-53                                            | FR-15, FR-53, FR-147                               | NFR-5                                                              | FR-22                                     | N/A: fixed per server                         | FR-40                                            | FR-53 (exact or template match only)           | FR-16                                                           | FR-72, FR-73                                    | FR-83                                    | FR-131                                              |
| Resources (client)               | FR-62                                             | FR-143                                                  | FR-71, FR-143                                      | FR-62                                                              | FR-21                                     | FR-17                                         | FR-19, FR-76                                     | FR-62 (URIs scoped to the client)              | N/A: no setting                                                 | FR-72, FR-73                                    | FR-83                                    | FR-17                                               |
| Subscriptions                    | FR-25, FR-27, FR-121                              | FR-26                                                   | FR-27, FR-141, FR-151                              | FR-25 (acknowledgement first), FR-121 (bounded by `close_timeout`) | FR-25, FR-27, FR-141, FR-142, FR-151      | DM subscription state                         | FR-41 (keep-alive), FR-141                       | N/A: carries no data beyond notification types | FR-41, FR-121 (`close_timeout`), FR-141 (`keep_alive_interval`) | FR-72                                           | N/A: new                                 | FR-121 (the server owns the registry), FR-27, NFR-6 |
| Cancellation                     | FR-21, FR-22                                      | FR-23                                                   | FR-23                                              | FR-22 (race with completion)                                       | N/A: is the interruption                  | N/A: no state of its own                      | N/A: one close per request                       | N/A: affects only the sender's requests        | N/A: no setting                                                 | FR-73 (`cancelled`)                             | N/A: new                                 | FR-22                                               |
| Progress                         | FR-24, FR-144                                     | FR-144                                                  | N/A: never sent                                    | N/A: never sent                                                    | N/A: never sent                           | N/A: none (D-19)                              | N/A: none                                        | N/A: none                                      | N/A: none                                                       | N/A: none                                       | N/A: new                                 | N/A: allocates nothing                              |
| MRTR                             | FR-28                                             | FR-29                                                   | FR-28, FR-29                                       | FR-28 (new ID)                                                     | FR-21                                     | N/A: state travels in `requestState`          | FR-28                                            | FR-29                                          | I (`mrtr_retry_limit`), FR-28                                   | FR-72                                           | N/A: new                                 | N/A: allocates nothing                              |
| HTTP client transport            | FR-37, FR-139                                     | FR-37, FR-38, FR-130                                    | FR-89, FR-123, FR-140                              | NFR-5                                                              | FR-20, FR-21, FR-39, FR-141               | DM client state                               | FR-76, FR-141                                    | FR-122, FR-124, FR-140                         | I (`streamable_http`), FR-139, FR-141 (`keep_alive_interval`)   | FR-72, FR-73                                    | FR-85, FR-140                            | DM client state (`closing`), FR-139, NFR-6          |
| HTTP server transport            | FR-41, FR-134                                     | FR-2, FR-4, FR-40, FR-138                               | FR-40, FR-114, FR-138                              | NFR-5                                                              | FR-22, FR-114                             | DM server lifespan state                      | FR-40                                            | FR-40, FR-111, FR-138                          | FR-40, FR-41, FR-137 (`observability`)                          | FR-72, FR-73, FR-137                            | FR-42, FR-85                             | FR-131, NFR-6                                       |
| Server lifespan and applications | FR-131, FR-133                                    | FR-134 (any path)                                       | FR-114, FR-132, FR-133                             | FR-132 (no concurrent re-entry)                                    | FR-131 (handlers cancelled on exit)       | DM server lifespan state                      | N/A: one lifespan per server                     | FR-137 (scopes per request)                    | I (`disposables`)                                               | FR-137 (`observability`)                        | FR-84 (mounting guidance), FR-131        | FR-131, FR-132                                      |
| Server authorization hook        | FR-111                                            | FR-111 (missing, malformed header; invalid `challenge`) | FR-111 (raises)                                    | N/A: called per request, no shared state                           | N/A: per request                          | N/A: stateless                                | N/A: no limit                                    | FR-111, FR-138 (its place)                     | FR-111 (`challenge`)                                            | FR-111 (logged by type)                         | N/A: new                                 | N/A: owns nothing                                   |
| Client authentication hook       | FR-122, FR-123                                    | FR-122 (colliding or transport header names)            | FR-122 (hook raises), FR-123 (declined, exhausted) | I (hook called concurrently; the application serializes)           | FR-123 (resend after 401 or 403, same ID) | N/A: the client keeps no authentication state | FR-123 (`authentication_retry_limit`, default 1) | FR-124, FR-140                                 | I (`authentication`)                                            | FR-124 (no values in logs or metrics)           | N/A: new                                 | I (the application owns the hook)                   |
| Server extensions                | FR-66, FR-69, FR-70, FR-153                       | FR-65                                                   | FR-14, FR-87, FR-147                               | NFR-5                                                              | FR-22                                     | N/A: stateless per request                    | N/A: no own limit                                | FR-67 (capabilities per request)               | FR-66                                                           | FR-72, FR-73                                    | N/A: new                                 | I (extension states live with the server)           |
| Skills plug-in (server)          | FR-53, FR-54, FR-153                              | FR-154                                                  | FR-129, FR-131, FR-154                             | N/A: entries fixed while the server serves (TDS-002 FR-17)         | FR-131 (entries dropped on exit)          | DM server lifespan state                      | N/A: size limits are TDS-002 FR-13               | FR-53 (exact match only), FR-154               | I (`skills`)                                                    | N/A: logging of skill failures is TDS-002 FR-16 | FR-82 (the bridge serves skills), FR-116 | FR-131 (entries prepared on entry, dropped on exit) |
| Client extensions                | FR-68, FR-86, FR-146                              | FR-65                                                   | FR-11, FR-150                                      | NFR-5                                                              | FR-21                                     | N/A: no state beyond the client's             | N/A: no own limit                                | N/A: run in the client's trust domain          | FR-68                                                           | FR-72                                           | N/A: new                                 | I (session valid until exit)                        |
| `MCPClients`                     | FR-62, FR-63                                      | I (duplicate identifiers)                               | I (failed entering releases)                       | I (concurrent entering)                                            | I (failed entering releases)              | DM client state                               | N/A: no limit of its own                         | N/A: as each client                            | N/A: no setting of its own                                      | FR-72                                           | FR-83                                    | I (enters and exits its clients)                    |
| Capabilities                     | FR-57, FR-78, FR-148                              | N/A: fixed by configuration                             | N/A: no failure path                               | N/A: computed per request                                          | N/A: no state                             | N/A: no state                                 | N/A: fixed size                                  | FR-78, FR-148                                  | FR-57                                                           | N/A: nothing to report                          | FR-78, FR-148                            | N/A: allocates nothing                              |
| Tools bridge                     | FR-82, FR-116, FR-135                             | FR-115 (missing or wrong token), FR-135 (other paths)   | FR-92, FR-117, FR-129                              | FR-136 (each call in a copy of the agent's context)                | FR-117, FR-129                            | DM server lifespan state                      | FR-40 (`message_limit`)                          | FR-82, FR-115, FR-116, FR-118, FR-128, A-6     | FR-90, FR-91, FR-128, FR-149 (no version check)                 | FR-92, FR-120, FR-136                           | FR-82, FR-84, FR-119                     | FR-117, FR-119, FR-120                              |
| Native MCP entries of the agents | FR-125, FR-127                                    | FR-127 (`command`, missing or `stdio` type)             | FR-127                                             | N/A: run by Codex or Claude Code                                   | N/A: run by Codex or Claude Code          | N/A: configuration only                       | N/A: no limit                                    | FR-125 (`DRAIVE_MCP_*` kept for tokens)        | FR-125, FR-127                                                  | N/A: configuration only                         | FR-125, FR-126, FR-127                   | N/A: owned by the agent process                     |
| Codex live fixture               | FR-113                                            | N/A: deleted                                            | N/A: deleted                                       | N/A: deleted                                                       | N/A: deleted                              | N/A: deleted                                  | N/A: deleted                                     | N/A: deleted                                   | N/A: deleted                                                    | N/A: deleted                                    | FR-113                                   | N/A: deleted                                        |
| Packaging, docs and code rules   | FR-80, FR-81, FR-84, NFR-1 to NFR-3, NFR-6, NFR-7 | N/A: no input                                           | FR-81                                              | N/A: build time                                                    | N/A: build time                           | N/A: no state                                 | N/A: no limit                                    | N/A: no runtime boundary                       | FR-80                                                           | N/A: build time                                 | FR-84, FR-85                             | NFR-6                                               |

## Open questions

[OQ-1](#oq-1--protocol-eras-per-side) to [OQ-30](#oq-30--subscriptions-requested-after-closing) are
resolved and kept as asked; OQ-5, OQ-20 and OQ-25 are superseded or moot through D-34.
[OQ-31](#oq-31--keep-alive-interval-of-the-client) to
[OQ-33](#oq-33--bound-of-the-wait-of-close_subscriptions), raised in round 6, are resolved by D-54
to D-56. No question is open.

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
    (`src/draive/claude/tools.py:140`), and `MCPClient`'s cookbook example connects to the reference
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
    (`src/draive/claude/launch.py:87-106`), so it can pin the negotiation, and it declares no
    minimum Claude Code version (no such check found in `src/draive/claude/`), so older or
    v1-runtime Claude Code would still send `initialize`.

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
    (`.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:319`, `358-411`), so both
    options use it for the client and SSE parsing. The extras exist as `httpx = ["haiway[httpx]"]`
    and `starlette = ["haiway[starlette]", "starlette~=1.10"]` (`pyproject.toml:53-55`).
- **Options:**
    - **HTTPClient and Starlette** — the `mcp` extra pulls `haiway[httpx]` and Starlette; `asgi()`
        returns a Starlette application with request scopes from haiway's `ContextMiddleware`.
    - **HTTPClient and plain ASGI** — the `mcp` extra pulls only `haiway[httpx]`; `asgi()` returns an
        ASGI callable mountable in any framework; context scoping is written in the transport.

### OQ-7 — JSON Schema 2020-12 validation

**Resolved** by [D-12](#decisions) on 2026-12-07. The question as asked:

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
    names within the 128 characters Claude Code accepts (`src/draive/claude/tools.py:33`).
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
    (`src/draive/claude/tools.py:36`;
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
    (`src/draive/claude/launch.py:580-635`); with it Claude Code keeps every server on the earlier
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
        (`uvicorn/server.py:88-90`, `329-346`), so it drives `startup`, `main_loop` and `shutdown`
        itself, binds the socket itself (`serve(sockets=...)`, `startup(sockets=...)`), and passes
        `log_config=None` (`uvicorn/config.py:386-389`), as FR-120 requires; shutdown waits for open
        connections up to `timeout_graceful_shutdown`, set from the bridge `grace`, before the
        lifespan shutdown (`uvicorn/server.py:281-310`). Recommended because uvicorn 0.55.0 is already
        resolved in `uv.lock:2561` and offers these entry points.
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
    today (`src/draive/claude/tools.py:141-144`), a loopback port is reachable by every local
    process. Claude Code accepts static `headers` and a `headersHelper` shell command run on each
    connection with a 10 s limit, and with a configured `Authorization` header it reports a 401 as a
    failed connection instead of starting OAuth ([R-23](#references), per WebExplorer). `mcp.json`
    lives in the launch directory, which the command sandbox never reads
    (`src/draive/claude/workspace.py:216`); processes of the same user outside the sandbox can read
    it under either option (A-6).
- **Options:**
    - **Static bearer header (Recommended)** — the token is a value in `mcp.json`; no extra process
        per connection. Recommended because the file is already private to the run and the header
        disables the OAuth fallback (`workspace.py:216`; [R-23](#references)).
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
    `src/draive/claude/config.py:610-612`), and the `DRAIVE_MCP_*` variables carry the secrets of
    both stdio and HTTP Codex servers (`src/draive/codex/config.py:29`, `53-54`, `473-531`). Codex
    0.173.0 speaks only the earlier revision by default ([R-39](#references)), so stdio and HTTP
    entries to legacy servers are what Codex users connect to today.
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
    (`uvicorn/server.py:281-310`); a subscription cancelled by that timeout ends without either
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
    (`haiway/starlette/context.py:142`).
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

## Unverified

- The inventory of current behavior beyond the lines cited above (absence of prompts, notifications,
    `structuredContent` and metrics; test contents) comes from a CodeExplorer report and was not
    re-read line by line.
- haiway facts not opened here: `ctx.spawn` binding to the enclosing scope
    (`haiway/context/access.py:360`), the absence of `ctx.spawn_background` in 0.68.1, and
    `Sensitive` serialization (`haiway/types/sensitive.py`: only `repr` is hidden), per CodeExplorer
    report.
- The Tasks and Skills extension facts are from the live pages [R-13](#references) and
    [R-14](#references), which have no revision tag.
- Which request Claude Code sends first to an HTTP server under `MCP_PROTOCOL_NEGOTIATION=auto`: its
    documentation says the v2 runtime asks HTTP servers whether they support revision 2026-07-28
    ([R-23](#references)) without naming the method; the TypeScript SDK it is built on probes with
    `server/discover` in `auto` mode ([R-38](#references)), per WebExplorer through a summarizing
    fetch.
- Claude Code's HTTP server entries (`type`, `url`, `headers`, `headersHelper`) and its reporting of
    a 401 as a failed connection when `Authorization` is configured ([R-23](#references)), and that
    MCP servers run outside its command sandbox ([R-35](#references)), per WebExplorer through a
    summarizing fetch; that the Claude Code process itself, which connects to HTTP servers, is
    outside the sandbox is inferred from `src/draive/claude/config.py:419-420` and
    [R-35](#references).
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
    `tests/test_claude_agent.py:218-228`; `tests/_claude_cli.py:61`, `237`), the docs line ranges
    cited in FR-84, and the Codex secret exclusion (`src/draive/codex/runtime.py:1043-1060`).
- `-32601` at `schema.ts:314` and `requestState` at `schema.ts:600-608` were read from the raw file
    of the tag fetched on 2026-12-07, not from a WebExplorer report (C-9).
- RFC 9110 §15.5.14 per WebExplorer through a summarizing fetch: 413 means the server refuses a
    request whose content is larger than it is willing to process (FR-40, FR-76,
    [R-34](#references)); only the opening of the definition returned verbatim.

## Traceability

Each requirement with its source, the number of its acceptance criteria and the requirements it
depends on. Decisions D-1 to D-5 trace to the brief, D-6 to D-38 and D-54 to D-57 to the user's
answers of 2026-12-07, D-64 to the user's decisions in TDS-002 (its RQ-8 to the main agent's TDS-002
D-27), and D-39 to D-53 and D-58 to D-63 to the main agent's triage of the two independent reviews
of 2026-12-07, not to the user ([Decisions](#decisions)).

| ID                                                              | Title                                         | Source                                                                                                                                                                                                                                                                                                                                                                                                  | Acceptance criteria | Depends on                    |
| --------------------------------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ----------------------------- |
| [FR-1](#fr-1--message-format)                                   | Message format                                | [R-2](#references), Messages.                                                                                                                                                                                                                                                                                                                                                                           | 1                   | —                             |
| [FR-2](#fr-2--malformed-input)                                  | Malformed input                               | [R-12](#references), `schema.ts:312-316`; [R-2](#references), Error Responses; [R-5](#references), Sending Messages 5. D-63.                                                                                                                                                                                                                                                                            | 3                   | FR-138                        |
| [FR-3](#fr-3--unique-outstanding-request-ids)                   | Unique outstanding request IDs                | [R-2](#references), Requests; derived: a per-entering counter is the one scheme that needs no reuse check. D-48.                                                                                                                                                                                                                                                                                        | 2                   | —                             |
| [FR-4](#fr-4--batches)                                          | Batches                                       | [R-24](#references) (batching removed); [R-5](#references), Sending Messages 4 (one message per POST).                                                                                                                                                                                                                                                                                                  | 1                   | FR-138                        |
| [FR-5](#fr-5--unknown-methods)                                  | Unknown methods                               | [R-12](#references), `schema.ts:314`; D-8.                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                             |
| [FR-6](#fr-6--request-metadata)                                 | Request metadata                              | [R-2](#references), `_meta`; derived for clientInfo: the implementation name and version are what `Implementation` describes.                                                                                                                                                                                                                                                                           | 1                   | FR-68, FR-78                  |
| [FR-7](#fr-7--missing-request-metadata)                         | Missing request metadata                      | [R-2](#references), `_meta`.                                                                                                                                                                                                                                                                                                                                                                            | 1                   | FR-138                        |
| [FR-8](#fr-8--unsupported-protocol-version)                     | Unsupported protocol version                  | [R-3](#references), Protocol Version Negotiation; D-6.                                                                                                                                                                                                                                                                                                                                                  | 1                   | FR-138                        |
| [FR-9](#fr-9--no-mutual-version)                                | No mutual version                             | [R-3](#references), Protocol Version Negotiation; D-6.                                                                                                                                                                                                                                                                                                                                                  | 1                   | —                             |
| [FR-10](#fr-10--result-envelope)                                | Result envelope                               | [R-2](#references), Responses and `_meta`.                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                             |
| [FR-11](#fr-11--result-types-on-the-client)                     | Result types on the client                    | [R-2](#references), ResultType.                                                                                                                                                                                                                                                                                                                                                                         | 2                   | FR-28                         |
| [FR-12](#fr-12--serverdiscover)                                 | `server/discover`                             | [R-3](#references); [R-8](#references).                                                                                                                                                                                                                                                                                                                                                                 | 1                   | FR-16, FR-57                  |
| [FR-13](#fr-13--discovery-on-entering)                          | Discovery on entering                         | [R-5](#references), Backward Compatibility; [R-14](#references) (features only after the server's declaration); D-6.                                                                                                                                                                                                                                                                                    | 2                   | FR-9, FR-20, FR-71, FR-89     |
| [FR-14](#fr-14--missing-client-capability)                      | Missing client capability                     | [R-2](#references), `_meta`; [R-3](#references), Extension Negotiation.                                                                                                                                                                                                                                                                                                                                 | 1                   | —                             |
| [FR-15](#fr-15--retired-error-codes)                            | Retired error codes                           | [R-2](#references), Error Codes; [R-19](#references), Error Handling.                                                                                                                                                                                                                                                                                                                                   | 1                   | —                             |
| [FR-16](#fr-16--cache-fields)                                   | Cache fields                                  | [R-1](#references), Minor 5; [R-12](#references), `schema.ts:1081-1110`; D-15.                                                                                                                                                                                                                                                                                                                          | 1                   | —                             |
| [FR-17](#fr-17--client-caching)                                 | Client caching                                | [R-9](#references); D-14; derived for the smallest `ttlMs` of a paginated listing: a reused listing is stale once any of its pages is.                                                                                                                                                                                                                                                                  | 4                   | —                             |
| [FR-18](#fr-18--server-pagination)                              | Server pagination                             | [R-10](#references); D-21.                                                                                                                                                                                                                                                                                                                                                                              | 2                   | —                             |
| [FR-19](#fr-19--client-pagination)                              | Client pagination                             | `src/draive/mcp/client.py:480-498`.                                                                                                                                                                                                                                                                                                                                                                     | 1                   | —                             |
| [FR-20](#fr-20--request-timeout)                                | Request timeout                               | [R-16](#references), Timeouts; D-16; D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`.                                                                                                                                                                                                                                                                                           | 3                   | FR-21                         |
| [FR-21](#fr-21--caller-cancellation)                            | Caller cancellation                           | [R-16](#references), Transport-Specific Cancellation; [R-5](#references), Sending Messages (Note); D-53.                                                                                                                                                                                                                                                                                                | 1                   | —                             |
| [FR-22](#fr-22--server-side-cancellation)                       | Server-side cancellation                      | [R-16](#references), Behavior Requirements; [R-5](#references), Cancellation; ASGI HTTP connection scope (`http.disconnect` message, see [Unverified](#unverified)).                                                                                                                                                                                                                                    | 1                   | —                             |
| [FR-23](#fr-23--cancellation-notifications-over-http)           | Cancellation notifications over HTTP          | [R-5](#references), Sending Messages 5 and Note; [R-16](#references).                                                                                                                                                                                                                                                                                                                                   | 1                   | —                             |
| [FR-24](#fr-24--progress)                                       | Progress                                      | [R-17](#references); D-19.                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                             |
| [FR-25](#fr-25--subscriptionslisten-on-the-server)              | `subscriptions/listen` on the server          | [R-7](#references); [R-16](#references); [R-2](#references), Overview; D-30.                                                                                                                                                                                                                                                                                                                            | 2                   | —                             |
| [FR-26](#fr-26--acknowledged-notification-types)                | Acknowledged notification types               | [R-7](#references), Acknowledgment; `src/draive/mcp/server.py:80-124` (fixed tools and resources).                                                                                                                                                                                                                                                                                                      | 1                   | —                             |
| [FR-27](#fr-27--subscriptions-on-the-client)                    | Subscriptions on the client                   | [R-7](#references); [R-2](#references), Overview; D-14.                                                                                                                                                                                                                                                                                                                                                 | 1                   | FR-21                         |
| [FR-28](#fr-28--input-required-results)                         | Input-required results                        | [R-6](#references), Client Requirements; D-7; D-16. [R-12](#references), `schema.ts:600-608`, `1206`, `1863`.                                                                                                                                                                                                                                                                                           | 2                   | —                             |
| [FR-29](#fr-29--undeclared-input-requests)                      | Undeclared input requests                     | [R-6](#references), Server Requirements 6-7; D-7.                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                             |
| [FR-30](#fr-30--server-side-mrtr-for-draive-tools-withdrawn)    | Server-side MRTR for draive tools (withdrawn) | Withdrawn by [D-7](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-31](#fr-31--stream-framing-withdrawn)                       | Stream framing (withdrawn)                    | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-32](#fr-32--stdio-client-process-withdrawn)                 | stdio client process (withdrawn)              | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-33](#fr-33--stdio-client-shutdown-withdrawn)                | stdio client shutdown (withdrawn)             | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-34](#fr-34--unexpected-server-exit-withdrawn)               | Unexpected server exit (withdrawn)            | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-35](#fr-35--stream-server-withdrawn)                        | Stream server (withdrawn)                     | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-36](#fr-36--end-of-input-withdrawn)                         | End of input (withdrawn)                      | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-37](#fr-37--http-client-requests)                           | HTTP client requests                          | [R-5](#references), Sending Messages, Request Metadata, Value Encoding.                                                                                                                                                                                                                                                                                                                                 | 2                   | —                             |
| [FR-38](#fr-38--x-mcp-header)                                   | `x-mcp-header`                                | [R-5](#references), Custom Headers from Tool Parameters; [R-18](#references), x-mcp-header.                                                                                                                                                                                                                                                                                                             | 2                   | FR-37                         |
| [FR-39](#fr-39--http-client-cancellation)                       | HTTP client cancellation                      | [R-5](#references), Cancellation; [R-16](#references). D-53.                                                                                                                                                                                                                                                                                                                                            | 1                   | FR-21                         |
| [FR-40](#fr-40--http-server-validation)                         | HTTP server validation                        | [R-5](#references), Security & Endpoint, Server Validation, Protocol Version Header, Earlier Streamable HTTP Revisions; 413 per [R-34](#references) (see [Unverified](#unverified)); D-11; D-16. D-62.                                                                                                                                                                                                  | 5                   | FR-138                        |
| [FR-41](#fr-41--http-response-mode)                             | HTTP response mode                            | [R-5](#references), Sending Messages 6 and Receiving Messages; D-16; D-17.                                                                                                                                                                                                                                                                                                                              | 2                   | —                             |
| [FR-42](#fr-42--legacy-http-headers)                            | Legacy HTTP headers                           | [R-5](#references), Earlier Streamable HTTP Revisions; D-6.                                                                                                                                                                                                                                                                                                                                             | 1                   | —                             |
| [FR-43](#fr-43--http-disconnect-withdrawn)                      | HTTP disconnect (withdrawn)                   | Withdrawn by [D-20](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-44](#fr-44--dual-era-stdio-client-withdrawn)                | Dual-era stdio client (withdrawn)             | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-45](#fr-45--dual-era-http-client-withdrawn)                 | Dual-era HTTP client (withdrawn)              | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-46](#fr-46--dual-era-server-withdrawn)                      | Dual-era server (withdrawn)                   | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-47](#fr-47--httpsse-withdrawn)                              | HTTP+SSE (withdrawn)                          | Withdrawn by [D-6](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-48](#fr-48--toolslist)                                      | `tools/list`                                  | [R-18](#references), Listing Tools, Tool; `src/draive/mcp/server.py:359-376`, `640-670`.                                                                                                                                                                                                                                                                                                                | 2                   | —                             |
| [FR-49](#fr-49--toolscall-failures)                             | `tools/call` failures                         | D-5; [R-18](#references), Error Handling; `src/draive/tools/toolbox.py:743-749`.                                                                                                                                                                                                                                                                                                                        | 2                   | —                             |
| [FR-50](#fr-50--unknown-tool)                                   | Unknown tool                                  | [R-18](#references), Error Handling.                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |
| [FR-51](#fr-51--argument-errors)                                | Argument errors                               | [R-18](#references), Error Handling; `src/draive/mcp/server.py:386-397`.                                                                                                                                                                                                                                                                                                                                | 1                   | —                             |
| [FR-52](#fr-52--structured-content)                             | Structured content                            | [R-18](#references), Structured Content; D-18; D-31; `src/draive/multimodal/artifact.py:12-50`.                                                                                                                                                                                                                                                                                                         | 2                   | —                             |
| [FR-53](#fr-53--resources)                                      | Resources                                     | `src/draive/mcp/server.py:231-352`; [R-19](#references), Error Handling. D-64; TDS-002 FR-9.                                                                                                                                                                                                                                                                                                            | 2                   | —                             |
| [FR-54](#fr-54--resource-contents)                              | Resource contents                             | `src/draive/mcp/server.py:462-529`. D-64; TDS-002 FR-9.                                                                                                                                                                                                                                                                                                                                                 | 3                   | —                             |
| [FR-55](#fr-55--prompts-on-the-server-withdrawn)                | Prompts on the server (withdrawn)             | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-56](#fr-56--completions-withdrawn)                          | Completions (withdrawn)                       | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-57](#fr-57--server-capabilities)                            | Server capabilities                           | [R-12](#references), `schema.ts:793-890`; D-5; D-8; D-9. D-64; TDS-002 FR-2.                                                                                                                                                                                                                                                                                                                            | 2                   | —                             |
| [FR-58](#fr-58--client-features)                                | Client features                               | `src/draive/mcp/client.py:636-698`; [R-14](#references) (use only declared features).                                                                                                                                                                                                                                                                                                                   | 1                   | —                             |
| [FR-59](#fr-59--remote-tool-conversion)                         | Remote tool conversion                        | `src/draive/mcp/client.py:500-519`, `856-1307`; [R-18](#references), Tool and Structured Content; [R-2](#references), JSON Schema Usage and Composition-Keyword Resource Use; D-12; `src/draive/tools/types.py:45-52` (argument errors are safe for the model). `tools.mdx:514-515`; D-53.                                                                                                              | 4                   | FR-75                         |
| [FR-60](#fr-60--remote-tool-errors)                             | Remote tool errors                            | D-5; `src/draive/mcp/client.py:531-541`; `src/draive/tools/toolbox.py:704-714`.                                                                                                                                                                                                                                                                                                                         | 1                   | —                             |
| [FR-61](#fr-61--content-conversion)                             | Content conversion                            | `src/draive/mcp/client.py:416`, `753-825`; `src/draive/mcp/server.py:532-637`.                                                                                                                                                                                                                                                                                                                          | 2                   | —                             |
| [FR-62](#fr-62--resource-uris-and-routing)                      | Resource URIs and routing                     | `src/draive/mcp/client.py:322-454`, `552-613`, `1336-1512`. `src/draive/mcp/client.py:192`, `297`; D-64 (TDS-002 D-27).                                                                                                                                                                                                                                                                                 | 2                   | —                             |
| [FR-63](#fr-63--tool-name-collisions)                           | Tool name collisions                          | [R-18](#references), Tool Names; D-13; derived for the remaining clash: D-13 keeps non-colliding names.                                                                                                                                                                                                                                                                                                 | 2                   | —                             |
| [FR-64](#fr-64--prompts-on-the-client-withdrawn)                | Prompts on the client (withdrawn)             | Withdrawn by [D-8](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-65](#fr-65--extension-identifiers)                          | Extension identifiers                         | [R-3](#references), Extension Negotiation; [R-2](#references), `_meta`.                                                                                                                                                                                                                                                                                                                                 | 1                   | —                             |
| [FR-66](#fr-66--advertised-extensions)                          | Advertised extensions                         | [R-3](#references); [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                           | 1                   | —                             |
| [FR-67](#fr-67--request-context)                                | Request context                               | [R-2](#references), Statelessness.                                                                                                                                                                                                                                                                                                                                                                      | 1                   | —                             |
| [FR-68](#fr-68--client-extensions-on-the-wire)                  | Client extensions on the wire                 | [R-2](#references), `_meta` and ResultType.                                                                                                                                                                                                                                                                                                                                                             | 1                   | —                             |
| [FR-69](#fr-69--extension-methods)                              | Extension methods                             | [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-14, FR-138                 |
| [FR-70](#fr-70--dispatch-wrapping)                              | Dispatch wrapping                             | [R-13](#references) (durable task before the response, `resultType: "task"`).                                                                                                                                                                                                                                                                                                                           | 2                   | —                             |
| [FR-71](#fr-71--exceptions)                                     | Exceptions                                    | D-1; `src/draive/mcp/client.py:456-470`.                                                                                                                                                                                                                                                                                                                                                                | 2                   | —                             |
| [FR-72](#fr-72--logging)                                        | Logging                                       | D-1; `AGENTS.md` Security & Secrets.                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |
| [FR-73](#fr-73--metrics)                                        | Metrics                                       | D-22; `.venv/lib/python3.15/site-packages/haiway/context/observability.py:198` (metric kinds); derived for the outcome values: they mirror the end states of FR-20 to FR-22 and FR-71.                                                                                                                                                                                                                  | 2                   | FR-20, FR-21, FR-22           |
| [FR-74](#fr-74--ref-resolution)                                 | `$ref` resolution                             | [R-2](#references), `$ref` Resolution.                                                                                                                                                                                                                                                                                                                                                                  | 1                   | —                             |
| [FR-75](#fr-75--schema-limits)                                  | Schema limits                                 | [R-2](#references), Composition-Keyword Resource Use; D-16.                                                                                                                                                                                                                                                                                                                                             | 2                   | —                             |
| [FR-76](#fr-76--http-body-limit)                                | HTTP body limit                               | derived: the same bound as the server's request limit of FR-40; D-16.                                                                                                                                                                                                                                                                                                                                   | 1                   | —                             |
| [FR-77](#fr-77--authorization-withdrawn)                        | Authorization (withdrawn)                     | Withdrawn by [D-10](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-78](#fr-78--declared-client-capabilities)                   | Declared client capabilities                  | D-5; D-7; D-9.                                                                                                                                                                                                                                                                                                                                                                                          | 1                   | —                             |
| [FR-79](#fr-79--elicitation-on-the-client-withdrawn)            | Elicitation on the client (withdrawn)         | Withdrawn by [D-7](#decisions).                                                                                                                                                                                                                                                                                                                                                                         | 0                   | —                             |
| [FR-80](#fr-80--packaging)                                      | Packaging                                     | D-1; D-11; D-12; D-28; D-37; `pyproject.toml:46`, `53-55`, `69`; `uv.lock:2561-2570`.                                                                                                                                                                                                                                                                                                                   | 2                   | —                             |
| [FR-81](#fr-81--import-guard)                                   | Import guard                                  | `src/draive/mcp/__init__.py:1-6`; D-11; D-12.                                                                                                                                                                                                                                                                                                                                                           | 2                   | —                             |
| [FR-82](#fr-82--tools-bridge-serving)                           | Tools bridge serving                          | D-20; D-28; [R-5](#references), Security & Endpoint 2; `src/draive/claude/tools.py:140`, `221-239`. D-60. D-64; TDS-002 FR-59.                                                                                                                                                                                                                                                                          | 3                   | FR-115, FR-135                |
| [FR-83](#fr-83--tests)                                          | Tests                                         | inventory in [Compatibility and migration](#compatibility-and-migration); D-20.                                                                                                                                                                                                                                                                                                                         | 2                   | FR-115, FR-123                |
| [FR-84](#fr-84--documentation)                                  | Documentation                                 | `AGENTS.md` Documentation; `docs/cookbooks/BasicMCP.md:23-24`, `87-96`; `docs/guides/ClaudeCode.md:714-745`; `skills/draive/references/providers-and-data.md:131-135`, `166-180` (per CodeExplorer report). D-39; D-42.                                                                                                                                                                                 | 3                   | FR-90, FR-91, FR-121, FR-140  |
| [FR-85](#fr-85--removed-constructors)                           | Removed constructors                          | D-4; D-6; D-20; [R-1](#references), Deprecated 2.                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                             |
| [FR-86](#fr-86--client-result-completion)                       | Client result completion                      | [R-13](#references) (`tasks/get` polling after `resultType: "task"`).                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-11                         |
| [FR-87](#fr-87--extension-fallback)                             | Extension fallback                            | [R-3](#references), Extension Negotiation.                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-14                         |
| [FR-88](#fr-88--initialize-from-legacy-clients)                 | `initialize` from legacy clients              | [R-3](#references), Backward Compatibility ("SHOULD name the protocol versions it supports in any error it returns to an `initialize` request"); D-6. D-41.                                                                                                                                                                                                                                             | 2                   | FR-138                        |
| [FR-89](#fr-89--legacy-servers)                                 | Legacy servers                                | [R-5](#references), Backward Compatibility; D-6. D-40. D-57.                                                                                                                                                                                                                                                                                                                                            | 4                   | FR-123                        |
| [FR-90](#fr-90--claude-code-negotiation-pins)                   | Claude Code negotiation pins                  | D-6; D-23; [R-23](#references), MCP client runtimes; [R-27](#references); `src/draive/claude/launch.py:580-635`. D-64; TDS-002 FR-60.                                                                                                                                                                                                                                                                   | 3                   | —                             |
| [FR-91](#fr-91--claude-code-version-floor)                      | Claude Code version floor                     | [R-40](#references); [R-23](#references), MCP client runtimes; [R-26](#references), 2.1.292; D-6; D-23.                                                                                                                                                                                                                                                                                                 | 1                   | FR-90                         |
| [FR-92](#fr-92--legacy-claude-code-failure)                     | Legacy Claude Code failure                    | `src/draive/claude/agent.py:884-890`; D-6.                                                                                                                                                                                                                                                                                                                                                              | 1                   | FR-88, FR-90                  |
| [FR-93](#fr-93--authorization-configuration-withdrawn)          | Authorization configuration (withdrawn)       | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-94](#fr-94--unauthorized-responses-withdrawn)               | Unauthorized responses (withdrawn)            | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-95](#fr-95--protected-resource-metadata-withdrawn)          | Protected resource metadata (withdrawn)       | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-96](#fr-96--canonical-server-uri-withdrawn)                 | Canonical server URI (withdrawn)              | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-97](#fr-97--authorization-server-selection-withdrawn)       | Authorization server selection (withdrawn)    | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-98](#fr-98--authorization-server-metadata-withdrawn)        | Authorization server metadata (withdrawn)     | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-99](#fr-99--pkce-withdrawn)                                 | PKCE (withdrawn)                              | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-100](#fr-100--registration-selection-withdrawn)             | Registration selection (withdrawn)            | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-101](#fr-101--authorization-request-withdrawn)              | Authorization request (withdrawn)             | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-102](#fr-102--authorization-response-withdrawn)             | Authorization response (withdrawn)            | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-103](#fr-103--token-request-withdrawn)                      | Token request (withdrawn)                     | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-104](#fr-104--token-storage-withdrawn)                      | Token storage (withdrawn)                     | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-105](#fr-105--token-use-withdrawn)                          | Token use (withdrawn)                         | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-106](#fr-106--refresh-withdrawn)                            | Refresh (withdrawn)                           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-107](#fr-107--step-up-withdrawn)                            | Step-up (withdrawn)                           | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-108](#fr-108--one-flow-at-a-time-withdrawn)                 | One flow at a time (withdrawn)                | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-109](#fr-109--https-endpoints-withdrawn)                    | HTTPS endpoints (withdrawn)                   | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-110](#fr-110--oauth-secrets-withdrawn)                      | OAuth secrets (withdrawn)                     | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-111](#fr-111--server-authorization)                         | Server authorization                          | D-24; D-34; [R-5](#references), Security & Endpoint 3; derived for the `challenge` format: auth parameters are tokens with quoted-string values in a `WWW-Authenticate` header, and for 500 on exceptions: an exception is no verdict on the token. D-41. D-58.                                                                                                                                         | 6                   | FR-138                        |
| [FR-112](#fr-112--metadata-fetch-limits-withdrawn)              | Metadata fetch limits (withdrawn)             | Withdrawn by [D-34](#decisions).                                                                                                                                                                                                                                                                                                                                                                        | 0                   | —                             |
| [FR-113](#fr-113--codex-live-fixture)                           | Codex live fixture                            | D-26; D-27; `tests/test_codex_live.py:579-640`, `670` (per CodeExplorer report).                                                                                                                                                                                                                                                                                                                        | 1                   | —                             |
| [FR-114](#fr-114--application-lifespan)                         | Application lifespan                          | `src/draive/mcp/server.py:90-93` (disposables bound for handlers); D-20; D-39; derived for 503: no handler can run without its disposables.                                                                                                                                                                                                                                                             | 4                   | FR-131, FR-138                |
| [FR-115](#fr-115--bridge-token)                                 | Bridge token                                  | D-24; D-29; D-34; `src/draive/claude/tools.py:141-144` (0700 directory today); [R-5](#references), Security & Endpoint 3; derived for 32 octets: 256 bits, beyond guessing.                                                                                                                                                                                                                             | 3                   | FR-111                        |
| [FR-116](#fr-116--claude-code-server-entry)                     | Claude Code server entry                      | D-29; [R-23](#references), HTTP servers and authentication (per WebExplorer); `src/draive/claude/launch.py:425-436`, `485`, `943-944`; `src/draive/claude/workspace.py:216` ("the sandbox never reads it"); `src/draive/claude/_settings.py:285-304`. D-64; TDS-002 FR-59.                                                                                                                              | 2                   | FR-115                        |
| [FR-117](#fr-117--bridge-lifecycle)                             | Bridge lifecycle                              | D-28; D-30; `.venv/lib/python3.15/site-packages/uvicorn/server.py:88-130`, `281-310`; `src/draive/claude/tools.py:106-165`, `175-219`; `src/draive/claude/agent.py:505-515`. D-52. `.venv/lib/python3.15/site-packages/uvicorn/config.py:214`, `386-428`. D-60. D-64.                                                                                                                                   | 3                   | FR-82, FR-121, FR-131, FR-135 |
| [FR-118](#fr-118--no-sandbox-allowance-for-the-bridge)          | No sandbox allowance for the bridge           | [R-35](#references) (per WebExplorer); `src/draive/claude/config.py:415-428`; `src/draive/claude/_settings.py:363-372`.                                                                                                                                                                                                                                                                                 | 1                   | —                             |
| [FR-119](#fr-119--relay-removal)                                | Relay removal                                 | D-20; `src/draive/claude/tools.py:141-173`; `src/draive/claude/_mcp_relay.py:25-55`.                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |
| [FR-120](#fr-120--process-wide-state-of-the-bridge)             | Process-wide state of the bridge              | D-28; D-52; D-61; `AGENTS.md` Logging & Observability; `.venv/lib/python3.15/site-packages/uvicorn/server.py:88-90`, `197-202`, `282-319`, `329-346`; `.venv/lib/python3.15/site-packages/uvicorn/config.py:302`, `386-389`, `426-428`; `.venv/lib/python3.15/site-packages/uvicorn/lifespan/on.py:48-134`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:155-232`, `411-412`. | 3                   | FR-117                        |
| [FR-121](#fr-121--closing-subscriptions)                        | Closing subscriptions                         | D-30; D-56.                                                                                                                                                                                                                                                                                                                                                                                             | 4                   | FR-25                         |
| [FR-122](#fr-122--client-authentication-headers)                | Client authentication headers                 | D-34; [R-5](#references), Request Metadata; derived for the collision rule (one owner per header) and for the parameter (per-server credentials).                                                                                                                                                                                                                                                       | 3                   | FR-37                         |
| [FR-123](#fr-123--rejected-requests)                            | Rejected requests                             | D-34; D-35 (default limit 1); [R-15](#references) (401 and 403 carry the challenges an OAuth client acts on). D-48.                                                                                                                                                                                                                                                                                     | 3                   | FR-3, FR-122                  |
| [FR-124](#fr-124--authentication-secrets)                       | Authentication secrets                        | D-34; `AGENTS.md` Security & Secrets; project note on `Sensitive` serialization (see [Unverified](#unverified)).                                                                                                                                                                                                                                                                                        | 1                   | FR-122                        |
| [FR-125](#fr-125--codex-mcp-servers-over-http-only)             | Codex MCP servers over HTTP only              | D-27; `src/draive/codex/config.py:29`, `53-54`, `68-74`, `393-470`, `533-561`; `src/draive/codex/runtime.py:1032`, `1043-1061` (per CodeExplorer report, `config.py` lines opened in part). `src/draive/codex/__init__.py:8`, `15`, `73`, `92`.                                                                                                                                                         | 3                   | —                             |
| [FR-126](#fr-126--codex-stdio-tests-and-docs)                   | Codex stdio tests and docs                    | D-27; the test classification and doc lines per CodeExplorer report.                                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |
| [FR-127](#fr-127--claude-code-mcp-servers-over-http-only)       | Claude Code MCP servers over HTTP only        | D-27; `src/draive/claude/config.py:610-612`, `687-689`; `src/draive/claude/launch.py:920-933`; [R-23](#references) (entry without `type` is stdio, per WebExplorer); test lines per CodeExplorer report.                                                                                                                                                                                                | 3                   | FR-116                        |
| [FR-128](#fr-128--loopback-proxy-bypass)                        | Loopback proxy bypass                         | D-46; `src/draive/claude/launch.py:89-106`, `580-635`.                                                                                                                                                                                                                                                                                                                                                  | 4                   | FR-90                         |
| [FR-129](#fr-129--bridge-startup-failure)                       | Bridge startup failure                        | D-47; `.venv/lib/python3.15/site-packages/uvicorn/server.py:115-117`; `src/draive/claude/agent.py:505-515`. D-64; TDS-002 FR-17.                                                                                                                                                                                                                                                                        | 3                   | FR-117                        |
| [FR-130](#fr-130--endpoint-url-validation)                      | Endpoint URL validation                       | D-43; `src/draive/mcp/client.py:234-277`, `1328`.                                                                                                                                                                                                                                                                                                                                                       | 2                   | —                             |
| [FR-131](#fr-131--server-lifespan)                              | Server lifespan                               | D-39; D-51; D-58; D-60; `src/draive/mcp/server.py:90-93`. D-64; TDS-002 FR-17.                                                                                                                                                                                                                                                                                                                          | 4                   | —                             |
| [FR-132](#fr-132--lifespan-entered-once)                        | Lifespan entered once                         | D-51; D-58; derived for re-entry after exit.                                                                                                                                                                                                                                                                                                                                                            | 3                   | FR-131                        |
| [FR-133](#fr-133--standalone-application-lifespan)              | Standalone application lifespan               | D-39; `.venv/lib/python3.15/site-packages/starlette/routing.py:652-692`.                                                                                                                                                                                                                                                                                                                                | 2                   | FR-131, FR-132                |
| [FR-134](#fr-134--path-independent-application)                 | Path-independent application                  | D-39; `.venv/lib/python3.15/site-packages/starlette/routing.py:224-249`, `718-733`.                                                                                                                                                                                                                                                                                                                     | 2                   | —                             |
| [FR-135](#fr-135--bridge-routing)                               | Bridge routing                                | D-39; FR-116; `.venv/lib/python3.15/site-packages/starlette/routing.py:373-410`, `718-733`.                                                                                                                                                                                                                                                                                                             | 2                   | FR-131                        |
| [FR-136](#fr-136--bridge-request-context)                       | Bridge request context                        | D-45; `src/draive/claude/tools.py:154-158`; `.venv/lib/python3.15/site-packages/uvicorn/protocols/http/h11_impl.py:248-254`; `.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:182-190`. D-58.                                                                                                                                                                                         | 2                   | FR-82                         |
| [FR-137](#fr-137--request-scopes-of-an-application)             | Request scopes of an application              | D-11; D-55; D-58; `.venv/lib/python3.15/site-packages/haiway/starlette/middleware.py:184-191`; `.venv/lib/python3.15/site-packages/haiway/starlette/context.py:137-150`, `252-261`, `299-314`.                                                                                                                                                                                                          | 4                   | FR-131, FR-138                |
| [FR-138](#fr-138--order-of-endpoint-checks)                     | Order of endpoint checks                      | D-41; derived for steps 2 to 5 and for the content of step 7; [R-5](#references), Server Validation. D-58; D-62; D-63; [R-5](#references), `streamable-http.mdx:80-81`, `683-684`.                                                                                                                                                                                                                      | 6                   | —                             |
| [FR-139](#fr-139--http-client-of-mcpclient)                     | HTTP client of `MCPClient`                    | D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`, `134-140`; `.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:319`, `358-411`. D-59; `.venv/lib/python3.15/site-packages/haiway/helpers/http_client.py:379-382`.                                                                                                                                                | 3                   | FR-20                         |
| [FR-140](#fr-140--redirects)                                    | Redirects                                     | D-44; `src/draive/mcp/client.py:255-257`.                                                                                                                                                                                                                                                                                                                                                               | 2                   | FR-139                        |
| [FR-141](#fr-141--subscription-read-timeout)                    | Subscription read timeout                     | D-44; `.venv/lib/python3.15/site-packages/haiway/httpx/client.py:45-60`; [R-5](#references), `streamable-http.mdx:148`. D-54.                                                                                                                                                                                                                                                                           | 3                   | FR-27, FR-139                 |
| [FR-142](#fr-142--graceful-end-of-a-subscription-on-the-client) | Graceful end of a subscription on the client  | D-49; [R-7](#references), Graceful Closure.                                                                                                                                                                                                                                                                                                                                                             | 1                   | FR-25, FR-27                  |
| [FR-143](#fr-143--retired-error-codes-on-the-client)            | Retired error codes on the client             | [R-2](#references), Error Codes; [R-19](#references), Error Handling; `src/draive/resources/types.py:329-365` (`None` means missing).                                                                                                                                                                                                                                                                   | 2                   | —                             |
| [FR-144](#fr-144--progress-on-the-server)                       | Progress on the server                        | [R-17](#references); D-19.                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                             |
| [FR-145](#fr-145--structured-content-on-the-client)             | Structured content on the client              | [R-18](#references), Structured Content; D-18; D-32; `src/draive/multimodal/artifact.py:12-50`.                                                                                                                                                                                                                                                                                                         | 1                   | —                             |
| [FR-146](#fr-146--extension-methods-on-the-client)              | Extension methods on the client               | [R-13](#references); [R-14](#references).                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-6, FR-11                   |
| [FR-147](#fr-147--handler-exceptions-on-the-server)             | Handler exceptions on the server              | D-1; D-5.                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                             |
| [FR-148](#fr-148--capabilities-a-server-declares)               | Capabilities a server declares                | D-5; D-8; D-9.                                                                                                                                                                                                                                                                                                                                                                                          | 1                   | FR-57                         |
| [FR-149](#fr-149--no-version-check)                             | No version check                              | D-23.                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-91                         |
| [FR-150](#fr-150--extension-fallback-on-the-client)             | Extension fallback on the client              | [R-3](#references), Extension Negotiation.                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-13                         |
| [FR-151](#fr-151--subscriptions-requested-after-closing)        | Subscriptions requested after closing         | D-36; FR-114.                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | FR-121, FR-138                |
| [FR-152](#fr-152--no-subscriptions-from-fetched-states)         | No subscriptions from fetched states          | D-14.                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | FR-58                         |
| [FR-153](#fr-153--derived-skills-extension)                     | Derived skills extension                      | D-64; TDS-002 FR-1, TDS-002 FR-11, TDS-002 FR-12.                                                                                                                                                                                                                                                                                                                                                       | 2                   | FR-66, FR-69, FR-87           |
| [FR-154](#fr-154--skills-of-a-server)                           | Skills of a server                            | D-64; TDS-002 FR-15.                                                                                                                                                                                                                                                                                                                                                                                    | 3                   | FR-153                        |
| [NFR-1](#nfr-1--strict-typing)                                  | Strict typing                                 | `AGENTS.md` Typing & Immutability; `src/draive/tools/provider.py:19-36`; `src/draive/resources/types.py:329-362`.                                                                                                                                                                                                                                                                                       | 2                   | —                             |
| [NFR-2](#nfr-2--no-postponed-annotations)                       | No postponed annotations                      | D-5.                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |
| [NFR-3](#nfr-3--non-blocking-io)                                | Non-blocking I/O                              | `AGENTS.md` Concurrency & Async.                                                                                                                                                                                                                                                                                                                                                                        | 1                   | —                             |
| [NFR-4](#nfr-4--offline-unit-tests)                             | Offline unit tests                            | `AGENTS.md` Testing & CI.                                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-139                        |
| [NFR-5](#nfr-5--no-head-of-line-blocking)                       | No head-of-line blocking                      | [R-2](#references), Statelessness.                                                                                                                                                                                                                                                                                                                                                                      | 1                   | —                             |
| [NFR-6](#nfr-6--inline-stream-release)                          | Inline stream release                         | D-5.                                                                                                                                                                                                                                                                                                                                                                                                    | 3                   | —                             |
| [NFR-7](#nfr-7--type-specific-helpers-on-the-class)             | Type-specific helpers on the class            | D-5.                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                             |

## References

All MCP pages were fetched on 2026-12-07 from the `2026-07-28` tag of
`github.com/modelcontextprotocol/modelcontextprotocol` unless stated otherwise. Line citations of
`schema.ts`, `cancellation.mdx`, `tools.mdx` and `streamable-http.mdx` refer to the raw files at
that tag, read in round 6.

| ID   | Source                                                                                                                                                                                                            |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-1  | MCP 2026-07-28 Key Changes, `docs/specification/2026-07-28/changelog.mdx`                                                                                                                                         |
| R-2  | MCP 2026-07-28 Overview, `docs/specification/2026-07-28/basic/index.mdx`                                                                                                                                          |
| R-3  | MCP 2026-07-28 Versioning and Compatibility, `docs/specification/2026-07-28/basic/versioning.mdx`                                                                                                                 |
| R-4  | MCP 2026-07-28 stdio, `docs/specification/2026-07-28/basic/transports/stdio.mdx`                                                                                                                                  |
| R-5  | MCP 2026-07-28 Streamable HTTP, `docs/specification/2026-07-28/basic/transports/streamable-http.mdx`                                                                                                              |
| R-6  | MCP 2026-07-28 Multi Round-Trip Requests, `docs/specification/2026-07-28/basic/patterns/mrtr.mdx`                                                                                                                 |
| R-7  | MCP 2026-07-28 Subscriptions, `docs/specification/2026-07-28/basic/patterns/subscriptions.mdx`                                                                                                                    |
| R-8  | MCP 2026-07-28 Discovery, `docs/specification/2026-07-28/server/discover.mdx`                                                                                                                                     |
| R-9  | MCP 2026-07-28 Caching, `docs/specification/2026-07-28/server/utilities/caching.mdx`                                                                                                                              |
| R-10 | MCP 2026-07-28 Pagination, `docs/specification/2026-07-28/server/utilities/pagination.mdx`                                                                                                                        |
| R-11 | GitHub release `2026-07-28` of `modelcontextprotocol/modelcontextprotocol`, `prerelease: false`, published 2026-07-28T16:47:49Z                                                                                   |
| R-12 | MCP 2026-07-28 schema, `schema/2026-07-28/schema.ts`                                                                                                                                                              |
| R-13 | MCP Tasks extension overview, `https://modelcontextprotocol.io/extensions/tasks/overview.md`, fetched 2026-12-07                                                                                                  |
| R-14 | Skills over MCP overview, `https://modelcontextprotocol.io/extensions/skills/overview.md`, fetched 2026-12-07                                                                                                     |
| R-15 | MCP 2026-07-28 Authorization, `docs/specification/2026-07-28/basic/authorization/index.mdx`                                                                                                                       |
| R-16 | MCP 2026-07-28 Cancellation, `docs/specification/2026-07-28/basic/patterns/cancellation.mdx`                                                                                                                      |
| R-17 | MCP 2026-07-28 Progress, `docs/specification/2026-07-28/basic/patterns/progress.mdx`                                                                                                                              |
| R-18 | MCP 2026-07-28 Tools, `docs/specification/2026-07-28/server/tools.mdx`                                                                                                                                            |
| R-19 | MCP 2026-07-28 Resources, `docs/specification/2026-07-28/server/resources.mdx`                                                                                                                                    |
| R-20 | MCP 2026-07-28 Prompts, `docs/specification/2026-07-28/server/prompts.mdx`                                                                                                                                        |
| R-21 | MCP 2026-07-28 Completion, `docs/specification/2026-07-28/server/utilities/completion.mdx`                                                                                                                        |
| R-22 | MCP 2026-07-28 Elicitation, `docs/specification/2026-07-28/client/elicitation.mdx`                                                                                                                                |
| R-23 | Claude Code documentation, MCP client runtimes and channels, `https://code.claude.com/docs/en/mcp.md`, fetched 2026-12-07                                                                                         |
| R-24 | MCP 2025-06-18 Key Changes, `docs/specification/2025-06-18/changelog.mdx` on `main`, fetched 2026-12-07                                                                                                           |
| R-25 | MCP 2026-07-28 Authorization Server Discovery, `docs/specification/2026-07-28/basic/authorization/authorization-server-discovery.mdx`                                                                             |
| R-26 | Claude Code changelog, entry 2.1.292, `https://raw.githubusercontent.com/anthropics/claude-code/main/CHANGELOG.md`, fetched 2026-12-07                                                                            |
| R-27 | Claude Code environment variables, `https://code.claude.com/docs/en/env-vars.md`, fetched 2026-12-07                                                                                                              |
| R-28 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-29 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-30 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-31 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-32 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-33 | Withdrawn by D-34: cited only by the postponed OAuth requirements.                                                                                                                                                |
| R-34 | RFC 9110, HTTP Semantics, §15.5.14, `https://www.rfc-editor.org/rfc/rfc9110.txt`, per WebExplorer, fetched 2026-12-07                                                                                             |
| R-35 | Claude Code documentation, sandboxing, `https://code.claude.com/docs/en/sandboxing`, per WebExplorer, fetched 2026-12-07                                                                                          |
| R-36 | Codex documentation, MCP, `https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli`, per WebExplorer, fetched 2026-12-07                                                                                         |
| R-37 | Codex releases rust-v0.147.0 (2026-08-07) and rust-v0.174.0 (2026-12-04), `https://github.com/openai/codex/releases`, per WebExplorer, fetched 2026-12-07                                                         |
| R-38 | MCP TypeScript SDK v2, protocol versions, `https://ts.sdk.modelcontextprotocol.io/v2/protocol-versions.md`, per WebExplorer, fetched 2026-12-07                                                                   |
| R-39 | Live probe of codex-cli 0.173.0 (`codex` on `PATH`, launched by `src/draive/codex/client.py:72`) against a Streamable HTTP stub on 127.0.0.1, macOS arm64, 5 of 5 runs, reported by the coordinator on 2026-12-07 |
| R-40 | Claude Code release v2.1.274, published 2026-09-17, `https://api.github.com/repos/anthropics/claude-code/releases/tags/v2.1.274`, per WebExplorer, fetched 2026-12-07                                             |
