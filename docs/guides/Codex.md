# Codex agents

`draive.codex` runs the [Codex app-server](https://learn.chatgpt.com/docs/app-server) as a draive
`Agent`. It speaks the executable's bidirectional JSON protocol directly and needs no additional
Python dependency. The implementation is verified with codex-cli 0.173.0; dynamic tools and
externally managed ChatGPT tokens use its experimental API. A POSIX platform and the `codex`
executable are required.

```python
from draive import TextContent, ctx
from draive.codex import Codex, CodexConfig, codex_agent


async def answer() -> str:
    async with ctx.scope(
        "assistant",
        CodexConfig(),
        disposables=(Codex(),),  # CODEX_API_KEY or OPENAI_API_KEY
    ):
        assistant = codex_agent("assistant", instructions="Answer briefly.")
        parts: list[str] = []
        async with ctx.closing(assistant.call(input="Explain structured concurrency.")) as stream:
            async for chunk in stream:
                if isinstance(chunk, TextContent):
                    parts.append(chunk.text)
        return "".join(parts)
```

## Bare defaults

Each call starts its own managed process with private home, Codex configuration and temporary
directories. Without `sessions`, its workspace is temporary too and is removed when the stream
closes. User configuration, credentials and environment variables are not inherited, apart from
PATH, locale variables, and the proxy and certificate authority variables (`HTTP_PROXY`,
`HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY` in either case, `SSL_CERT_FILE`, `SSL_CERT_DIR` and
`CODEX_CA_CERTIFICATE`) needed to reach the model provider. Project Codex settings and project
instructions are off by default.

The default configuration selects read-only sandboxing, blocks sandboxed network access and uses the
`never` approval policy. Shell execution, web search, planning, user-input tools, account apps,
plugins, memory, hooks, subagents, browser/computer tools, image generation, remote model discovery
and skill catalog instructions are disabled through Codex configuration. So are the features which
start background processes, reach services other than the model API, share state between sessions or
act without the caller:

- daemons and updaters (`daemon_auto_start`, `daemon_updates`, `in_app_updates`,
    `in_app_local_automation`),
- the system proxy fallback, remote plugins and plugin sharing (`system_proxy_fallback`,
    `remote_plugin`, `plugin_sharing`), the in-app browser, voice, dictation and chat, the external
    and full-CDP browser use, the browser annotation API and the cyber access programs of API keys,
- MCP connection sharing and OAuth refresh coordination across sessions,
- `multi_agent` (together with `agents.enabled = false`) and `guardian_approval`, so no approval
    comes from anywhere but the caller,
- `unbounded_connection_retries`, so connection retries end with the invocation deadline.

Codex 0.173.0 deprecates `[features].multi_agent` - it only controls the V1 fallback, while
`[agents].enabled = false` disables the subagent tools - and can report it with a `configWarning`
notification. Draive keeps both disabled and ignores notifications it does not handle, so the
warning is not surfaced.

Commands of the shell get no inherited environment and a fixed search path,
`PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin`, so tools installed elsewhere (a Homebrew
prefix, a version manager) are not found. Override it through `settings`, a dotted key changes the
path and keeps the rest of the policy:

```python
CodexConfig(
    shell=True,
    settings={"shell_environment_policy.set.PATH": "/opt/homebrew/bin:/usr/bin:/bin"},
)
```

A `shell_environment_policy` table in `settings` replaces the whole default table, including
`inherit = "none"` and the path. Draive adds its run marker and `TMPDIR`, the private temporary
directory of the run, to `set` either way. Setting either of them in
`settings["shell_environment_policy"]["set"]` raises `ValueError` when the run starts.

Codex enables some tools per model rather than per feature flag: current models run in code mode and
advertise patching and experimental tools from their catalog entry. Each call therefore reads the
executable's bundled model catalog and stages a copy in the private Codex home that selects direct
tool mode and removes experimental tools from every model, and `apply_patch` unless the shell is
enabled - `shell=True`, or `features.shell_tool` set to true through `settings` - in which case each
model keeps the patching its catalog entry declares. Codex keeps its native model instructions,
which can still mention tools that are not offered. Setting `settings["model_catalog_json"]`
replaces the staged catalog, including these restrictions. These defaults are verified with
codex-cli 0.173.0.

Host-managed Codex policy is outside this isolation. Codex merges `/etc/codex/config.toml`,
`/etc/codex/managed_config.toml`, `/etc/codex/requirements.toml` and macOS managed preferences
regardless of the private home, and managed layers take precedence over Draive's configuration. The
minimal surface holds on hosts without such policy.

The sandbox confines Codex's native commands. The app-server itself still connects to its model
provider outside that command sandbox. Draive tools and request handlers execute in your Python
process with its permissions, so pass only capabilities the agent may use. A sandbox is not a
container and read-only sandboxing does not promise to hide readable host files.

## Sandbox settings

Use the typed sandbox variants to choose the execution boundary:

| Variant                                      | Behavior                                                                        |
| -------------------------------------------- | ------------------------------------------------------------------------------- |
| `CodexReadOnlySandbox(network_access=False)` | Read-only command filesystem access, command network blocked by default.        |
| `CodexWorkspaceSandbox(...)`                 | Writes in the working directory and additional absolute roots.                  |
| `CodexExternalSandbox(network_access=False)` | Execution is confined by your external sandbox, rather than Codex's OS sandbox. |
| `CodexNoSandbox()`                           | Full host access without a Codex sandbox.                                       |

```python
from draive.codex import CodexConfig, CodexWorkspaceSandbox

config = CodexConfig(
    directory="/srv/project",
    shell=True,
    sandbox=CodexWorkspaceSandbox(
        writable_roots=("/srv/cache",),
        network_access=True,
        exclude_slash_tmp=True,
        exclude_tmpdir=True,
    ),
)
```

The working directory must exist. `writable_roots` add directories to the workspace; they do not
replace it. The two exclusion settings keep `/tmp` and the process's `TMPDIR` from being added as
writable roots automatically. Set them to `False` when those locations should also be writable.
Commands get the private temporary directory of the run as `TMPDIR`, but whether it is writable is
still decided by `exclude_tmpdir`. Sandbox restrictions are sent explicitly for every turn,
including resumed conversations.

Codex's
[protected paths](https://learn.chatgpt.com/docs/agent-approvals-security#protected-paths-in-writable-roots)
remain read-only even inside writable roots.

`CodexExternalSandbox` delegates enforcement to the enclosing environment. Its network flag reports
that environment's policy; it does not install a network filter. A host run with
`CodexExternalSandbox(network_access=False)` can still reach the network unless your external
sandbox blocks it. Use the read-only or workspace variants for Codex's own OS confinement.

`approval_policy` accepts `never`, `untrusted` and `on-request`. Approval requests are declined
unless `Codex(handling=...)` supplies a handler. Selecting an interactive policy alone never grants
an approval. The handler receives the server method and parameters and must return the result shape
specified by the app-server protocol:

```python
from collections.abc import Mapping

from haiway import BasicValue


async def deny_requests(
    method: str, parameters: Mapping[str, BasicValue], /
) -> Mapping[str, BasicValue] | None:
    if method in (
        "item/commandExecution/requestApproval",
        "item/fileChange/requestApproval",
    ):
        return {"decision": "decline"}
    return None  # use the built-in reply
```

A handler returns `None` for requests it does not handle. Those, and every request when no handler
is set, get the built-in replies: approvals are declined, permission requests grant no permissions,
user-input requests return no answers, MCP elicitations are cancelled and unknown client requests
receive a protocol error response. A handler exception fails the invocation. Handlers run inside the
calling scope and share the run's deadline.

## Configuration and advanced control

`CodexConfig` can be passed as `config=` to the factory or bound in the scope. It controls the
model, reasoning effort, working directory, sandbox, approvals, timeout, `stop_grace`, output byte
limit and explicit process environment. `shell=True` enables shell tools; `web_search="live"`
enables live search. `directory` must be an absolute path.

`project` selects how much of the project Codex sees:

| Variant                                   | Behavior                                                                 |
| ----------------------------------------- | ------------------------------------------------------------------------ |
| `CodexIsolatedProject()`                  | Default. Project instructions and project Codex settings are ignored.    |
| `CodexProjectInstructions()`              | Draive reads instruction files; project Codex settings stay untrusted.   |
| `CodexTrustedProject()`                   | Codex trusts the project and loads its settings and instructions itself. |
| `CodexTrustedProject(instructions=False)` | Codex trusts the project and loads its settings, without instructions.   |

Trust covers the working directory and its project root, resolved with `project_root_markers`, so a
working directory inside a repository still loads the repository's `.codex/config.toml`. A workspace
managed by Draive, i.e. when `directory` is not set, is its own project root and trust: Draive does
not walk its parents for markers, and it hands Codex an empty `project_root_markers`, which a
configured value can not override, so whatever encloses it - i.e. a repository holding the state
directory - is neither trusted nor read for instructions or `.codex/config.toml`.

`CodexProjectInstructions` reads regular `AGENTS.override.md` or `AGENTS.md` files from the
repository root down to the working directory. Outside a repository, only the working directory is
searched. Symlinks and special files are skipped. The `project_doc_fallback_filenames`,
`project_root_markers` and `project_doc_max_bytes` settings control discovery and the byte budget
(32 KiB by default). File and marker names must not contain path components. This reads guidance
without trusting `.codex/config.toml`.

This instruction-only mode stores a snapshot in the first user message of a native thread. Resuming
does not append another copy or reload modified files; start a new Draive thread to refresh it.
Native sessions also keep their initial agent instructions: resuming a thread with different
resolved instructions raises `ValueError`, so start a new Draive thread when changing them.

Two escape hatches expose Codex configuration that Draive does not model:

- `settings` overlays top-level Codex configuration last; nested tables replace the corresponding
    default table. It also accepts dotted CLI setting keys, which change a single value and keep the
    rest of its table, for example `{"features.view_image": True}` for one feature flag. Values must
    be TOML-compatible; `None` is not a TOML value.
- `thread_options` and `turn_options` overlay native app-server parameters last. Use these for model
    providers, base instructions, output schemas, permission profiles and other protocol options.
    Top-level thread identity, persistence, `cwd` and `config` fields are managed by Draive; use
    `sessions`, `directory` and `settings` to control them. Instructions are fixed for the lifetime
    of a native thread: on resume Draive does not send them, and an explicit
    `thread_options["developerInstructions"]` raises `ValueError`; start a new Draive thread to
    change them. Raw native environment options can affect the working directory used by commands.
    Parameters and capabilities must be supported by the installed executable. Set
    `experimental_api=True` when an option requires it.

Raw overrides can replace the default isolation and sandbox settings. Selecting a native
`permissions` profile automatically omits the corresponding derived `sandbox` or `sandboxPolicy`
field, unless you explicitly override that field too. Unlike CLI settings, protocol parameters
support JSON null.

A permissions profile and a sandbox policy are mutually exclusive within one native request. Choose
one; explicitly passing both non-null fields is rejected by Codex.

Named permission profiles require `experimental_api=True` in the targeted CLI. For example,
`CodexConfig(experimental_api=True, thread_options={"permissions": ":read-only"})` selects the
built-in read-only profile and preserves it for subsequent turns.

```python
config = CodexConfig(
    model="your-model",
    effort="high",
    settings={"features.view_image": True, "tool_output_token_limit": 4096},
    turn_options={
        "outputSchema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
)
```

`HOME`, `TMPDIR` and every name starting with `CODEX_` or `OPENAI_` are reserved in `environment`,
so credentials, endpoints and runtime directories cannot be redirected through it. Configure
credentials on `Codex` and model providers through `settings`. Overrides are forwarded to Codex,
whose managed policies may impose additional restrictions; they cannot grant capabilities the
account or host does not provide.

## Authentication

`Codex()` resolves `CODEX_API_KEY`, then `OPENAI_API_KEY`. Supply an explicit
`CodexApiKey(value=...)` to override them. The executable is resolved from `binary=`, `CODEX_BINARY`
and PATH. Credentials go through the private protocol stream, never command arguments. Codex's
credential storage is ephemeral by default, including when native thread state is persistent.

For application-managed ChatGPT authentication, pass
`CodexChatGPTToken(access_token=..., account_id=..., plan_type=...)`. The application owns token
refresh. A `handling` callback can answer `account/chatgptAuthTokens/refresh` with the protocol's
replacement token fields. This adapter does not read or refresh the interactive user's local login.

## Draive tools

```python
from draive import tool
from draive.codex import codex_agent


@tool(description="Look up an order status.")
async def order_status(order: str) -> str:
    # Replace this example response with your application's order lookup.
    return f"Order {order}: pending"


support = codex_agent("support", tools=(order_status,))
```

The factory exposes response-handled Draive tools in the `draive` namespace using Codex dynamic
tools. There is no MCP relay or `mcp` extra. Tools run in the calling Haiway context. Names must
contain 1-64 letters, digits, underscores or hyphens. Invalid tool arguments return the argument
validation message, so the model can correct its call. Other tool exceptions return a generic
failure without their exception text, and logs record only their type. Native MCP servers can
instead be configured through `settings["mcp_servers"]`.

## Threads, output and stopping

Without sessions each invocation creates an ephemeral native thread. To preserve Codex's own
history, tool interactions and compaction, use `CodexSessions(state_directory="/var/lib/my-agent")`
as the factory's `sessions=` argument. Keep the directory on persistent storage; replicas sharing a
thread must share that storage and support `flock` locks between processes, which rules out NFS. Use
a dedicated private directory. Calls for the same agent and Draive thread are serialized, so a tool
that calls the same agent in the same thread waits for that lock until the timeout. Different agent
identities have separate mappings. This native memory is separate from `AgentMemory`.

Each session runs in its own owner-only directories under the state directory. All sessions share
the same operating-system user, so Codex's sandbox does not hide one session's files from shell
commands of another: read-only sandboxing confines writes, not reads. Keep the shell disabled, or
confine each tenant externally, when sessions belong to different users.

Reuse the same Draive thread UUID across calls; `Agent.call()` creates a new UUID when neither
`thread=` nor a scoped `AgentThread` is provided:

```python
from uuid import uuid4

from draive import ctx
from draive.codex import Codex, CodexSessions, codex_agent


async def conversation() -> None:
    thread = uuid4()
    assistant = codex_agent(
        "assistant", sessions=CodexSessions(state_directory="/var/lib/my-agent")
    )
    async with ctx.scope("conversation", disposables=(Codex(),)):
        for prompt in ("First question", "Follow-up question"):
            async with ctx.closing(assistant.call(thread=thread, input=prompt)) as stream:
                async for chunk in stream:
                    print(chunk)
```

Codex assigns the native thread ID. Draive stores its mapping before starting the first turn, so
failed and interrupted conversations can resume when Codex has persisted their state. A mapping
records the hashes of the tools and of the instructions of its thread, both are required: a record
which lacks either is treated as changed and raises `ValueError` until a new Draive thread is
started. Codex does not immediately persist a new, empty thread: a fresh mapping remains pending
until Draive receives a successful `turn/start` response. On resume, finding native state commits
the mapping before the next turn starts. If a pending thread has no native rollout, Draive creates a
fresh native thread on retry. Missing state for a committed mapping fails instead of silently
discarding history. Dynamic tool declarations and instructions are persisted by Codex: changing
either requires a new Draive thread, and the adapter rejects a mismatch.

Text streams as `TextContent`; completed items do not repeat already streamed deltas. Processing
events report `codex.started`, `codex.tool_use`, `codex.tool_result`, `codex.item_started`,
`codex.item_completed`, `codex.commentary`, `codex.usage` and `codex.result`. Native tool activity
(commands, file changes, MCP and subagent calls, web search, image viewing and generation) uses the
tool events; other native items, such as plans or context compaction, use the item events. Tool and
item events carry `tool`, `identifier`, `status` and `failed`, without complete native request or
response bodies. `codex.commentary` reports the progress narration of the model, an agent message of
the commentary phase, once it is completed, with its `identifier` and `text` as meta - it is not
streamed as `TextContent` and is not part of the answer. Token usage is also recorded through the
standard model usage metrics with provider `codex`. A stream that ends without `codex.result` fails
with `CodexFailed`. Inputs and Draive tool outputs support text and inline images; hidden artifacts
are skipped.

`CodexUnavailable` reports missing setup, rejected app-server login or rejected thread
configuration. `CodexFailed` reports execution failure, including provider authentication errors
during a turn, and carries `thread_id` when known. Its variants distinguish `CodexTimedOut`,
`CodexProtocolError` and `CodexOutputTooLarge`. Provider payloads and stderr are not included in
exception messages.

Agents created with `codex_agent` emit a `codex.failed` processing event before raising a
`CodexException`. The event contains the exception type, without provider payloads or callback error
text. Input validation errors (`ValueError`) and failures raised while the consumer closes the
stream propagate without the event; `CodexRunner.running` itself never emits it.

Closing the execution stream stops the app-server and what it started. Cancellation while awaiting
its next chunk triggers the same cleanup. Use `ctx.closing` as in the first example to also close
the stream when the consumer leaves iteration early or is cancelled elsewhere in its own code. The
invocation deadline includes template resolution, session-lock setup and waiting, process
preparation, and application callbacks. It runs even when a consumer pauses between chunks. Teardown
takes the steps in order, giving each up to `stop_grace` to end:

1. `turn/interrupt` of the active turn, waiting for the turn to complete (skipped when no turn is
    active),
1. the end of the app-server input (stdin EOF), waiting for it to exit,
1. SIGTERM to the process group, waiting for it to exit,
1. SIGKILL to the process group, then SIGKILL to the snapshotted descendants of the app-server and,
    on Linux, to every process carrying the run marker, and the removal of ephemeral directories.

Codex runs its commands in sessions or process groups of their own, which a signal to the group of
the app-server never reaches. Draive snapshots the descendants of the app-server before each step,
while it is still their parent, and kills them once it is gone. The marker reaches every command
through the shell environment policy. On macOS platform binaries hide their environment, so only the
snapshots are used there: a command which detaches after the last snapshot, or whose spawner exits
before any snapshot, can outlive the invocation. Use an external container when the whole workload
must be disposable.

`stop_grace` (2 seconds by default) is the time each teardown step above is given, and also the time
cancelled application callbacks have to finish their cleanup.

On timeout or cancellation, application callbacks are cancelled in their own context scope, and the
invocation waits up to `stop_grace` for their cleanup. Cleanup finishing within that period
completes while the caller's scope and its resources are still open. Slower cleanup continues under
background supervision, so native process cleanup and session-lock release are delayed by at most
`stop_grace`. Callbacks and their spawned tasks must cooperate with cancellation and stop using
caller-owned resources; Python cannot forcibly terminate arbitrary application code. Cleanup that
exceeds the grace period can outlive the invocation and overlap a resumed session, but cannot send
late app-server replies. Callback exceptions, including those raised during background cleanup, are
logged and reported by exception type only; their messages and causes never reach logs. The native
sandbox does not constrain these Python callbacks.

## Live smoke tests

Run the opt-in tests against an installed Codex CLI:

```bash
DRAIVE_CODEX_SMOKE=1 uv run --frozen pytest -q tests/test_codex_live.py tests/test_codex_sandbox_live.py
```

These tests run the real app-server with dummy credentials and a scripted local Responses API
endpoint. They inspect actual model requests and force native tool calls, then verify file contents
and local HTTP traffic. They do not call a remote model or use your login. The sandbox tests need to
run outside another restrictive sandbox: macOS Seatbelt can refuse nested sandbox creation.

On macOS with codex-cli 0.173.0 the checks cover bare tool exposure, configuration overrides,
instruction loading, native persistence, Draive tools, permission profiles, workspace and additional
roots, temporary-directory controls, network access, symlink/relative-path attempts, and denied or
explicitly approved escalation. The external-sandbox and unsandboxed cases are controls with host
access, limited to disposable test paths. Ordinary unit-test runs skip these live cases.
