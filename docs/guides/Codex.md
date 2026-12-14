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
`[agents].enabled = false` disables the subagent tools - but still enables it by default, so Draive
keeps disabling it. This deprecation is caused by Draive's own settings, so notices (`configWarning`
or `warning`) carrying its text are only logged at debug level and produce no `codex.warning` event.
Other notices surface as `codex.warning` events and log warnings (see
[Threads, output and stopping](#threads-output-and-stopping)).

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
`inherit = "none"` and the path. Draive adds the marker of the run (`HAIWAY_SUBPROCESS`, Linux
only), `TMPDIR`, `HOME` and `TMPPREFIX` to `set` either way. Setting the marker (on Linux), `TMPDIR`
or `HOME` in `settings["shell_environment_policy"]["set"]` raises `ValueError` when the run starts.
With an include list (`include_only`, or `filters` with an include rule), Draive adds its managed
variables (`HOME`, `TMPDIR`, `TMPPREFIX` and the process marker on Linux) to it, because Codex
applies the list after `set`; an empty `include_only` is left empty. Draive also always excludes the
`DRAIVE_MCP_*` variables, which carry the secrets of [MCP servers](#mcp-servers), from the
environment of commands - even with `inherit = "all"`. It adds the exclusion to the form the caller
uses, `filters` or the legacy `exclude` array.

Commands get `HOME=<root>/shell-home` and `TMPDIR=<root>/shell-tmp`, both separate from the `home`
and `tmp` of the app-server in the same root, which commands can not write. The app-server runs
outside of the sandbox and reads files of its own home (git configuration, shell startup files) and
temporary directory, so the real home of the user, their startup files (`~/.zshenv`) and those files
are not used by commands. `TMPPREFIX` defaults to `<root>/shell-tmp/zsh`, so zsh can write the
temporary files of heredocs (`/tmp/zsh` is not writable); a caller can override it by setting
`TMPPREFIX` in `set`. Under `CodexWorkspaceSandbox` with `approval_policy="never"` the shell home is
a writable root, so tools keep their caches and configuration (`~/.npm`, `~/.cache`, `~/.cargo`)
within it. With any other approval policy the shell home stays read-only, because an approved
command runs outside of the sandbox with that home and would read a planted `~/.zshenv` or
`.gitconfig`. The shell temporary directory is writable unless `exclude_tmpdir=True` - heredocs of
zsh fail again then. The directories are added to the sandbox policy of every turn, unless
`turn_options` replaces `sandboxPolicy` or a permissions profile is used - they are not writable
then. The shell home is private to the run and persisted with the session for runs of a session, the
shell temporary directory is cleared before every run.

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
provider outside that command sandbox. Draive tools, approval handlers and the token refresh
callback execute in your Python process with its permissions, so pass only capabilities the agent
may use. A sandbox is not a container and read-only sandboxing does not promise to hide readable
host files.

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
        exclude_tmpdir=False,
    ),
)
```

The working directory must exist. `writable_roots` add directories to the workspace; they do not
replace it. The two exclusion settings keep `/tmp` and the process's `TMPDIR` from being added as
writable roots automatically. `exclude_slash_tmp` is `True` and `exclude_tmpdir` is `False` by
default: commands can write their private `TMPDIR`, a directory Draive clears before every run, but
not the shared `/tmp`. Set `exclude_tmpdir=True` to make `TMPDIR` read-only (zsh heredocs then fail,
see [Bare defaults](#bare-defaults)), or `exclude_slash_tmp=False` to also allow `/tmp`. The private
`HOME` of commands is added to the writable roots of the workspace sandbox when `approval_policy` is
`"never"`, unless `turn_options` replaces `sandboxPolicy` or a permissions profile is used; with
another approval policy it stays read-only, and the other sandboxes only get the variable. Sandbox
restrictions are sent explicitly for every turn, including resumed conversations.

Codex's
[protected paths](https://learn.chatgpt.com/docs/agent-approvals-security#protected-paths-in-writable-roots)
remain read-only even inside writable roots.

`CodexExternalSandbox` delegates enforcement to the enclosing environment. Its network flag reports
that environment's policy; it does not install a network filter. A host run with
`CodexExternalSandbox(network_access=False)` can still reach the network unless your external
sandbox blocks it. Use the read-only or workspace variants for Codex's own OS confinement.

`approval_policy` accepts `never`, `untrusted` and `on-request`. Approval requests are declined
unless `Codex(handling=...)` supplies a handler. Selecting an interactive policy alone never grants
an approval. The handler receives a typed request and returns a typed decision:

- `CodexCommandApproval` - a command to run, with `item_id`, `command`, `cwd`, `reason`, `kind` (the
    kind of action as Codex gives it: `command`, `writeStdin` for input sent to a running command,
    or `humanCommand` for a checkpoint which accepts a plain accept or decline only - not sent
    today, draive does not enable the experimental `requiredHumanApproval` capability), `network` (a
    `CodexNetworkApproval` with `host` and `protocol` for a managed-network prompt, set only for
    such a prompt) and `additional_permissions` (the raw permission profile the command asks for,
    set only when it asks for any, which accepting grants), and `accept_for_session` (whether
    `for_session=True` is offered for the request, so a handler can tell before returning it).
    Proposed execution policy and network policy amendments are not exposed, they apply only through
    amendment decisions which are never sent,
- `CodexFileChangeApproval` - file changes to apply, with `item_id`, `reason` and `grant_root` (set
    when Codex asks for write access under that root for the rest of the session),
- `CodexApprovalAccept(for_session=False)` - approve, and with `for_session=True` similar requests
    for the rest of the native session too,
- `CodexApprovalDecline(interrupt=False)` - decline and let Codex continue the turn, or with
    `interrupt=True` end the turn, which fails the run with `CodexErrored` of the kind
    `interrupted`.

`CodexApprovalRequest` and `CodexApprovalDecision` are the unions of these types, and
`CodexApprovalHandling` is the protocol of the handler. The legacy `execCommandApproval` and
`applyPatchApproval` requests are mapped to the same types.

```python
import shlex

from draive import ctx
from draive.codex import (
    Codex,
    CodexApprovalAccept,
    CodexApprovalDecision,
    CodexApprovalDecline,
    CodexApprovalRequest,
    CodexCommandApproval,
    CodexConfig,
    codex_agent,
)


ALLOWED = {("ls",), ("ls", "-la"), ("git", "status")}
SHELLS = {"bash", "sh", "zsh"}


def arguments(command: str) -> tuple[str, ...]:
    # the command is the text Codex reports, it may be wrapped by a shell as `zsh -lc "<script>"`
    words = shlex.split(command)
    if len(words) == 3 and words[0].rsplit("/", 1)[-1] in SHELLS and words[1] in ("-c", "-lc"):
        words = shlex.split(words[2])

    return tuple(words)


async def approve_listing(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
    if not isinstance(request, CodexCommandApproval):
        return CodexApprovalDecline()  # file changes and anything else

    if request.network is not None or request.additional_permissions is not None:
        return CodexApprovalDecline()  # network access and extra permissions are not granted

    try:
        # the whole command has to be one of the allowed ones - a prefix check would accept
        # `ls ; touch /outside/marker` as well
        if arguments(request.command or "") in ALLOWED:
            return CodexApprovalAccept()

    except ValueError:  # not a command line at all
        pass

    return CodexApprovalDecline()


async def inspect() -> None:
    async with ctx.scope(
        "inspection",
        CodexConfig(shell=True, approval_policy="on-request"),
        disposables=(Codex(handling=approve_listing),),
    ):
        agent = codex_agent("inspector")
        async with ctx.closing(agent.call(input="List the files here.")) as stream:
            async for chunk in stream:
                print(chunk)
```

Only approvals reach the handler. Calls of Draive tools go to the tools and token refresh requests
to `refreshing` of `CodexChatGPTToken`. The rest of the server requests get a built-in reply:
permission requests grant no permissions, user-input requests return no answers, MCP elicitations
are cancelled and unknown client requests receive a protocol error response. Without a handler
approvals are declined. A handler exception, a return value which is not a decision, or an accept
which Codex did not offer for the request (for example `for_session=True` for a `humanCommand`)
fails the invocation as `CodexFailed` without exposing its text. Declines are always sent, even when
Codex lists no decline for the request. Handlers run inside the calling scope and share the run's
deadline.

## Developer tools in the sandbox

The recipes below show what the workspace sandbox needs for common developer tools. They were
verified live on macOS with codex-cli 0.173.0 (`tests/test_codex_toolchains_live.py`, see
[Live smoke tests](#live-smoke-tests)), and on Linux (Debian 13 arm64, bubblewrap 0.12.0): all of
them pass there except swift (not installed) and gh and glab (not run, no credentials). Every recipe
uses `shell=True` and `CodexWorkspaceSandbox`. On Linux, Chromium works without `--single-process`
and blocked writes report `Read-only file system`.

What commands get: writes to the working directory, `writable_roots`, and the private `HOME` and
`TMPDIR` of the run (see [Bare defaults](#bare-defaults)). The network is one switch -
`network_access=True` opens all hosts, there is no domain list - and it is also needed to bind a
local server (`PermissionError: Operation not permitted` otherwise - observed manually, the live
test only runs the server with the network enabled). Reads are not confined: Codex's sandboxes let
commands read the whole filesystem (the raw login keychain file was readable, although looking up
its items through the Security API failed - observed manually, not covered by the live tests). Do
not place secrets where commands can read them, or run within an external sandbox.

### Environment, PATH and credentials

The environment of commands is set only through `settings` with `shell_environment_policy.set.NAME`
keys. `environment` of `CodexConfig` reaches the app-server, not the commands. Nothing is scrubbed,
so any name works, `GITLAB_TOKEN` included. Credentials of the host are not visible: `gh` without a
token is not logged in. Values set this way are visible to commands, which means the model can read
them - use narrowly scoped tokens.

The fixed `PATH` does not include Homebrew, `~/.local/bin`, `~/.cargo/bin` or `/usr/local/go/bin`.
Override it as shown in [Bare defaults](#bare-defaults) to include the ones needed:
`/opt/homebrew/bin` (`gh`, `glab`, `node`, `npm`), `~/.local/bin` (`uv`), `~/.cargo/bin` (`cargo`)
and `/usr/local/go/bin` (`go`). Write them as absolute paths:

```python
CodexConfig(
    shell=True,
    sandbox=CodexWorkspaceSandbox(network_access=True),
    settings={
        "shell_environment_policy.set.PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        "shell_environment_policy.set.GH_TOKEN": github_token,
    },
)
```

### Network tools

- **curl** needs `network_access=True`.
- **gh** needs the network, a `PATH` with its location and `GH_TOKEN`.
- **glab** needs the network, a `PATH`, `GITLAB_HOST` and `GITLAB_TOKEN`:

```python
CodexConfig(
    shell=True,
    sandbox=CodexWorkspaceSandbox(network_access=True),
    settings={
        "shell_environment_policy.set.PATH": "/opt/homebrew/bin:/usr/bin:/bin",
        "shell_environment_policy.set.GITLAB_HOST": "gitlab.example.com",
        "shell_environment_policy.set.GITLAB_TOKEN": gitlab_token,
    },
)
```

- **git** clones over `https` with the network only, a plain `git clone` works.

### Package managers

- **npm** needs the network and a `PATH` with `node` and `npm`.
- **uv** needs the network and `~/.local/bin` in the `PATH`.
- **pip** needs the network.

### Compilers and build tools

- **clang** needs nothing.
- **go** needs the network and `/usr/local/go/bin` in the `PATH`.
- **cargo** needs the network, `~/.cargo/bin` in the `PATH` and `RUSTUP_HOME` pointing to
    `~/.rustup`. The live tests create projects with `cargo new --vcs none`:

```python
from pathlib import Path

home = Path.home()
CodexConfig(
    shell=True,
    sandbox=CodexWorkspaceSandbox(network_access=True),
    settings={
        "shell_environment_policy.set.PATH": f"{home}/.cargo/bin:/usr/bin:/bin",
        "shell_environment_policy.set.RUSTUP_HOME": f"{home}/.rustup",
    },
)
```

- **swift** needs both flags, `swift build --disable-sandbox --build-system native`.

### Browsers

Playwright with Chromium (headless) runs only with `--single-process` on macOS; in the normal mode
the browser fails with
`bootstrap_check_in org.chromium.Chromium.MachPortRendezvousServer...: Permission denied (1100)`
(the live test asserts this). On Linux the normal multi-process mode works. It needs
`network_access=True`, a `PATH` with `node`, and `NODE_PATH` and `PLAYWRIGHT_BROWSERS_PATH` set
through `shell_environment_policy.set`. No proxy is involved. Observed manually, not covered by the
live tests: Firefox ends with `SIGABRT` and WebKit with `Abort trap: 6`, so neither works.

### Web search

`web_search="live"` returned current results in a manual run with a ChatGPT login on 2026-12-03, not
covered by the live tests. The search runs server-side, so it is independent of `network_access` of
the sandbox.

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
    providers, base instructions, permission profiles and other protocol options. Top-level thread
    identity, persistence, `cwd` and `config` fields are managed by Draive; use `sessions`,
    `directory` and `settings` to control them. Instructions are fixed for the lifetime of a native
    thread: on resume Draive does not send them. The developer instructions belong to the
    `instructions` of the agent, so `thread_options["developerInstructions"]` is rejected when the
    configuration is created; start a new Draive thread to change them. Raw native environment
    options can affect the working directory used by commands. Parameters and capabilities must be
    supported by the installed executable. Set `experimental_api=True` when an option requires it.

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
    turn_options={"serviceTier": "your-tier"},
)
```

`reasoning_summary` (`auto`, `concise`, `detailed` or `none`) requests reasoning summaries from the
model, and sends the setting as the `summary` parameter of the turn. Summaries of completed
reasoning items are reported as `codex.reasoning` events. `turn_options` cannot contain `summary` or
`outputSchema`.

### Structured output

`output_schema` constrains the final message of a turn with a JSON Schema, which has to be an object
schema (`"type": "object"`). The agent yields the decoded message as one `ArtifactContent` of the
category `codex.structured_output`, after the text and before the `codex.result` event of a
completed turn. A final message which is missing or not a JSON object, or one using `NaN` or
`Infinity`, fails with `CodexProtocolError`.

```python
from draive import ArtifactContent, ctx
from draive.codex import Codex, CodexConfig, codex_agent


async def extract() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    async with ctx.scope(
        "extraction", CodexConfig(output_schema=schema), disposables=(Codex(),)
    ):
        agent = codex_agent("extractor", instructions="Answer with the schema.")
        async with ctx.closing(agent.call(input="What is two plus two?")) as stream:
            async for chunk in stream:
                if isinstance(chunk, ArtifactContent):
                    print(chunk.artifact["answer"])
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
refresh: set `refreshing=` to a `CodexTokenRefreshing`, an async callable taking the native reason
and the previous account identifier and returning a fresh `CodexChatGPTToken`, and Codex calls it
when the provider rejects the token. It runs inside the calling scope within the run's deadline; a
failure fails the invocation as `CodexFailed` without exposing its text. Without it the refresh
request receives a protocol error response. The refreshed token applies to the current invocation
only, it is sent to the running app-server. Draive does not keep it: the application stores it and
supplies it in the `Codex` credentials of later invocations. The `refreshing` of the returned token
is ignored. This adapter does not read or refresh the interactive user's local login.

```python
from draive import ctx
from draive.codex import Codex, CodexChatGPTToken, CodexConfig, codex_agent


async def refreshed(reason: str, previous_account_id: str | None, /) -> CodexChatGPTToken:
    # Replace this example with your application's token store, keep the new token there.
    return CodexChatGPTToken(access_token="new-token", account_id="your-account")


async def answer() -> None:
    # supply the token the application stored last
    credential = CodexChatGPTToken(
        access_token="current-token", account_id="your-account", refreshing=refreshed
    )
    async with ctx.scope("assistant", CodexConfig(), disposables=(Codex(credential=credential),)):
        assistant = codex_agent("assistant", instructions="Answer briefly.")
        async with ctx.closing(assistant.call(input="Hello.")) as stream:
            async for chunk in stream:
                print(chunk)
```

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
validation message, so the model can correct its call, and a `ToolError` returns its message. Other
tool exceptions return `Tool <name> call failed with <ExceptionType>` without their exception text,
and logs record only their type. Native MCP servers are configured through
[`mcp_servers`](#mcp-servers) of `CodexConfig`.

## MCP servers

`CodexConfig.mcp_servers` maps a server name (letters, digits, `_` and `-`) to a
`CodexStdioMCPServer` (a local process speaking over its standard streams) or a `CodexHTTPMCPServer`
(streamable HTTP, `http` or `https` URL only). Both accept `startup_timeout` and `tool_timeout` in
seconds (finite, positive), and `enabled_tools` and `disabled_tools` lists.

```python
from draive import ctx
from draive.codex import (
    Codex,
    CodexConfig,
    CodexHTTPMCPServer,
    CodexStdioMCPServer,
    codex_agent,
)


async def research(token: str) -> None:
    config = CodexConfig(
        mcp_servers={
            "files": CodexStdioMCPServer(
                command="/usr/local/bin/files-mcp",
                arguments=("--root", "/srv/docs"),
                environment={"MODE": "readonly"},
                directory="/srv/docs",
                startup_timeout=20,
            ),
            "tracker": CodexHTTPMCPServer(
                url="https://tracker.example.com/mcp",
                bearer_token=token,
                disabled_tools=("delete_issue",),
            ),
        }
    )
    async with ctx.scope("research", config, disposables=(Codex(),)):
        async for chunk in codex_agent("researcher").call(input="Summarize open issues."):
            print(chunk)
```

The servers are written to the private `config.toml` Draive stages for the run, as the Codex keys
`mcp_servers.<name>.command`, `args`, `env`, `cwd` (stdio), `url`, `bearer_token_env_var`,
`http_headers` (HTTP), `startup_timeout_sec`, `tool_timeout_sec`, `enabled_tools` and
`disabled_tools`. Static `headers` and the stdio `environment` are stored in that file, so keep
secrets out of them; an `Authorization` header is rejected, `bearer_token` is the only
authentication channel of an HTTP server.

Secrets travel through the environment of the app-server instead. The `bearer_token` of an HTTP
server is passed in `DRAIVE_MCP_<index>_TOKEN` (the index is the position of the server in
`mcp_servers`), which the staged file only references. The `secrets` of a stdio server, a mapping of
valid variable names to values, are passed as `DRAIVE_MCP_<index>_<NAME>` and the staged file lists
them in the `env_vars` allow list of the server. Codex cannot rename variables, so the server
receives them under these `DRAIVE_MCP_` names, and no other secret of another server or the
credentials of Draive; a server which expects `API_KEY` has to be started through a wrapper which
maps it. The secrets are excluded from representations and from the environment of commands, and
redacted from the error output and from the `codex.mcp_server` events. They are not excluded from
`CodexConfig.to_mapping()` and `to_json()`: Haiway marks them as sensitive for rendering only, so do
not persist a serialized configuration which holds them. The `DRAIVE_MCP_` prefix is reserved in
`CodexConfig.environment`, and `settings` cannot contain `mcp_servers`. Codex 0.173.0 ignores
`mcp_servers` (and `shell_environment_policy`) inside `profiles`, reporting them as unrecognized
settings. A `CodexTrustedProject` lets Codex load `.codex/config.toml` of the project itself, which
can add MCP servers outside of the handling described here. Codex defers MCP tools behind its tool
search, and a server which fails to start is reported as a `codex.mcp_server` event.

MCP stdio servers are not confined by the native command sandbox of `CodexConfig.sandbox`. The Codex
documentation does not say how they are executed with regard to the sandbox, and in a live run with
codex-cli 0.173.0 on macOS under the default read-only sandbox a stdio server wrote a file outside
of the workspace. Treat a configured server as running with the permissions of the Codex process,
and confine it yourself where that matters. Servers started by Codex are not covered by the
`network_access` setting either.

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
until Draive receives a successful `turn/start` response. On resume, a mapping which is still
pending stays pending until `turn/start` succeeds as well; finding native state alone does not
commit it. If a pending thread has no native rollout, Draive creates a fresh native thread on retry.
Missing state for a committed mapping fails instead of silently discarding history. Dynamic tool
declarations and instructions are persisted by Codex: changing either requires a new Draive thread,
and the adapter rejects a mismatch.

Text streams as `TextContent`; completed items do not repeat already streamed deltas. Processing
events report:

- `codex.started` when the turn started, with `thread`,
- `codex.tool_use` when a tool item started, with `tool`, `identifier`, `arguments` (JSON text) and
    `server` for MCP calls,
- `codex.tool_result` when a tool item completed, with `tool`, `identifier`, `failed`, and
    `exit_code` and `duration_ms` where reported,
- `codex.reasoning` when a reasoning item with a summary completed, with `identifier`; the summary
    is the content of the event,
- `codex.commentary` when a commentary message completed, with `identifier` and `text`,
- `codex.item_started` and `codex.item_completed` for other native items, with `tool`, `identifier`,
    `status` and `failed`,
- `codex.usage` for the token usage of a request, with the counts of the last request under their
    native camelCase names (`inputTokens`, `cachedInputTokens`, `outputTokens` and the other integer
    counts Codex reports),
- `codex.warning` when Codex warned, with `source`, `message`, and `details` and `path` where
    reported,
- `codex.mcp_server` when an MCP server failed to start, with `name`, `status`, and `error` and
    `failure_reason` where reported,
- `codex.model_rerouted` when Codex changed the model, with `to_model`, and `from_model` and
    `reason` where reported,
- `codex.result` only when the turn completed (a failed or interrupted turn raises without it), with
    `thread`, `turn` and `status`, and `duration_ms`, the token totals and `model_context_window`
    where reported.

Native tool activity (commands, file changes, MCP and subagent calls, web search, image viewing and
generation) and calls of Draive tools use the tool events, in the order they happen: a Draive tool's
`codex.tool_use` reaches the consumer before the tool runs. The `arguments` of a command are its
`command` and `cwd`, of a file change its `changes` (`path` and `kind`), of an MCP call its
arguments, of a web search its `query`, of a Draive tool its arguments. The content of
`codex.tool_result` is the command output, the text of an MCP result or error, or the output of a
Draive tool; `failed` is set for failed and declined items. Other native items, such as plans or
context compaction, use the item events. `codex.commentary` reports the progress narration of the
model, an agent message of the commentary phase, once it is completed - it is not streamed as
`TextContent` and is not part of the answer. `codex.reasoning` is emitted for reasoning items with a
summary, see `reasoning_summary`. `codex.warning` reports `warning`, `configWarning` and
`deprecationNotice` notifications, and each of them and each failed MCP server is also logged as a
warning. The token totals of `codex.result`, which use snake_case names unlike `codex.usage`
(`thread_input_tokens`, `thread_cached_input_tokens`, `thread_cache_write_input_tokens`,
`thread_output_tokens`, `thread_reasoning_output_tokens`, `thread_total_tokens`) are cumulative for
the whole native thread, including earlier turns of a resumed one. Token usage is also recorded
through the standard model usage metrics with provider `codex`, labelled with the rerouted model
after a `codex.model_rerouted`. A stream that ends without `codex.result` and without another
failure fails with `CodexFailed`. Inputs and Draive tool outputs support text and inline images
(`ResourceContent`, sent as `data:` URLs); hidden artifacts are skipped. A `ResourceReference`,
including an `https` image, is rejected with `ValueError`: codex-cli 0.173.0 refuses remote image
URLs (`remote image URLs are not supported; use an inline data URL instead`), so Draive does not
forward them, and it never sends a local image path either, because message content must not make
the app-server read files. Fetch the image and pass it as `ResourceContent`.

`CodexUnavailable` reports missing setup, rejected app-server login or rejected thread
configuration. `CodexFailed` reports execution failure and carries `thread_id` when known. Its
variants distinguish `CodexTimedOut`, `CodexProtocolError`, `CodexOutputTooLarge`, `CodexEnded` and
`CodexErrored`. Provider payloads are not included in exception messages, and rejected requests
report their JSON-RPC error code.

`CodexErrored` is raised for an error Codex reports for a turn. Its `kind` (a `CodexErrorKind`)
tells what to do about it, and `native` is the `codexErrorInfo` tag it was mapped from.
`CodexAuthenticationFailed` is the variant for a credential the model provider rejected. Connection
failures of the provider (`httpConnectionFailed`, `responseStreamConnectionFailed`,
`responseStreamDisconnected` and `responseTooManyFailedAttempts`) are told apart by their HTTP
status: 401 is `authentication`, 429 `rate_limit`, 5xx `overloaded`, anything else `other`.

- `authentication`: `unauthorized`, status 401,
- `rate_limit`: `rateLimitExceeded`, status 429,
- `usage_limit`: `usageLimitExceeded`, `sessionBudgetExceeded`, `apiKeySpendLimitExceeded`,
    `projectSpendLimitExceeded`, `organizationSpendLimitExceeded`,
- `context_overflow`: `contextWindowExceeded`,
- `model_unavailable`: `modelNotFound`,
- `overloaded`: `serverOverloaded`, `internalServerError`, `flexUnavailable`,
    `policyCapacityUnavailable`, status 5xx,
- `sandbox`: `sandboxError`,
- `interrupted`: an interrupted turn, not a native error,
- `other`: the rest (`cyberPolicy`, `bioPolicy`, `misalignmentPolicyViolation`,
    `inferenceHookDenied`, `tooManyDenials`, `badRequest`, `threadRollbackFailed`,
    `activeTurnNotSteerable`, `other`), a turn error without information and members added by later
    Codex releases.

A turn which ended interrupted, for example by `CodexApprovalDecline(interrupt=True)`, fails as
`CodexErrored` of the kind `interrupted` and no `native`. Cancellation and timeouts of the run
itself still surface as `CancelledError` and `CodexTimedOut`. A turn with an unknown status fails as
a plain `CodexFailed`.

`CodexEnded` is raised when the app-server process ends or closes its streams during a run. It
carries the `exit_code` and the last 8 KiB of the process's stderr as `stderr`, with the credentials
of the run redacted. The tail is not part of the exception message and can still hold other
sensitive information, so log it with care.

Agents created with `codex_agent` emit a `codex.failed` processing event before raising a
`CodexException`. The event contains the exception type and, for `CodexErrored`, its `kind`, without
provider payloads or callback error text. Input validation errors (`ValueError`) and failures raised
while the consumer closes the stream propagate without the event; `CodexRunner.running` itself never
emits it.

Closing the execution stream stops the app-server and what it started. Cancellation while awaiting
its next chunk triggers the same cleanup. Use `ctx.closing` as in the first example to also close
the stream when the consumer leaves iteration early or is cancelled elsewhere in its own code. The
invocation deadline includes template resolution, session-lock setup and waiting, process
preparation, and application callbacks. It runs even when a consumer pauses between chunks. Stopping
takes the steps in order:

1. recording the child processes of the app-server, then `turn/interrupt` of the active turn,
    waiting up to `stop_grace` for the turn to complete (both skipped when no turn is active),
1. releasing the process to haiway, which snapshots the descendants, closes the app-server input
    (stdin EOF) and waits up to `stop_grace`, sends SIGTERM to the process group and waits up to
    `stop_grace`, sends SIGKILL to what remains, and kills the recorded and the discovered
    descendants, each verified by its start time. Every wait and read of the process table is
    bounded by `stop_grace`, which is the `grace` of haiway. See the Shutdown section of the haiway
    documentation of processes.

The worst case of a stop is therefore longer than one `stop_grace`, and is the sum of the steps,
each bounded by it:

- draive records the children of the app-server (a read of the process table), then sends
    `turn/interrupt` and waits for the turn to end, both within one bound: 2 steps,
- haiway snapshots the descendants, waits for the process to exit after its input is closed,
    snapshots again, waits for the process group after SIGTERM, snapshots once more when it
    survived, on Linux finds the processes carrying the marker, kills the recorded and the
    discovered descendants, and waits for the process to exit: 8 steps on Linux, 7 on macOS, which
    has no marker.

That is up to about 10 × `stop_grace` on Linux and 9 on macOS, as a ceiling: each wait ends as soon
as what it waits for happens. The ephemeral directories are removed afterwards.

Codex runs its commands in sessions or process groups of their own, which a signal to the group of
the app-server never reaches. Draive records the descendants of the app-server before the interrupt,
while it is still their parent, and they are killed once it is gone. On Linux the commands also
carry the marker `HAIWAY_SUBPROCESS` of the run, which draive copies into the shell environment
policy (`inherit = "none"` would drop it), so a command which was detached and orphaned before the
record is found by it. The marker is visible to the app-server and its commands and is not a secret.
On macOS haiway sets no marker, so only the records are used there: a command which detaches after
the last snapshot, or whose spawner exits before any, can outlive the invocation, as one which drops
the marker on Linux can. Use an external container when the whole workload must be disposable.

When the invocation delivered its result and only stopping the process, or what it left running,
fails, it raises `CodexUnavailable`. When it failed or was cancelled already, the failure of the
stop is only logged and recorded as the haiway event `subprocess.stop_failed`.

`stop_grace` (2 seconds by default, positive) is the time each teardown wait above is given, and
also the time cancelled application callbacks have to finish their cleanup.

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

### Managing sessions

Beside its native state every session has a record, `<state_directory>/threads/<mapping key>.json`.
Besides the native `thread_id`, the hashes and the pending flag it holds the `agent_uri` and the
`thread` it belongs to and `created` and `updated` times (ISO 8601, UTC), written atomically under
the session lock once the native thread started - `created` is kept, `updated` is refreshed by every
run, and `threads()` lists only sessions which reached the native thread. A record is trusted only
when its identifier matches its own file name, any other is skipped with a warning - records written
before these fields existed are not listed. A missing record or directory is empty or nothing, any
other failure of the storage - a record which can not be read, a lock the filesystem refuses - is
`CodexUnavailable`.

`CodexSessions` lists, deletes and forks the sessions of its state directory:

```python
from uuid import UUID

from draive import ctx
from draive.codex import Codex, CodexSessions, codex_agent

sessions = CodexSessions(state_directory="/var/lib/my-agent")
assistant = codex_agent("assistant", sessions=sessions)


async def manage(thread: UUID) -> None:
    async with ctx.scope("manage", disposables=(Codex(),)):
        # the threads of an agent, the most recently updated first
        for info in await sessions.threads(assistant.identity.uri):
            print(info.thread, info.updated)

        # the copy continues where the thread is and diverges from there
        fork = await sessions.fork(assistant.identity.uri, thread)
        async for chunk in assistant.call(thread=fork.thread, input="Try another approach"):
            print(chunk)

        await sessions.delete(assistant.identity.uri, thread)
```

- `threads(agent_uri=None)` reads the records without taking any lock, so a session being created or
    deleted may be missing or still listed.
- `delete(agent_uri, thread)` waits for the lock of the session - `CodexSessionBusy` after `timeout`
    (30 seconds, never negative, a lock which is free is taken also with `0`) - removes the root
    with its native home, then the record, then the lock file. Deleting what does not exist does
    nothing, and a call which waited for the lock meanwhile starts a new session. A configured
    `directory` is never removed.
- `fork(agent_uri, thread, into=None)` takes the locks of both sessions and copies the root to a
    temporary directory beside it, then renames it and writes the record of the new thread last, so
    a fork is complete or absent. The record keeps the native `thread_id` and the hashes - both
    threads continue the same native thread from its rollout files, each in its own native home -
    and is never pending. The local database of the native home (`*.sqlite*`) and the temporary
    directories (`tmp`, `shell-tmp`) are not copied: the database holds the absolute path of the
    rollout of the source and would make the threads share one history, Codex rebuilds it from the
    rollout. The text of the files of the copied native home is rewritten to point at the root of
    the new thread. `CodexSessionMissing` is raised when the thread has no record, or its native
    thread did not start yet (a pending record), `CodexSessionExists` when the new thread has a
    record or a root already. Sockets and pipes are not copied, and what the agent made unreadable
    in the source is made accessible to its owner to be copied. The call cleans up after itself: the
    copy of a failed or cancelled fork and the lock files it made for sessions which do not exist
    are removed, and the temporaries of processes which were killed (`.fork-<pid>-*`,
    `.thread-<pid>-*`) are swept by the next fork or delete. A native home which is a link is
    refused. A call cancelled after the fork was committed still raises `CancelledError` - pass `into`
    to know the thread of the copy then.

A fork is a snapshot of the managed workspace. A configured `directory` is shared between the
threads and never copied. Absolute paths and symbolic links inside of a copied workspace - virtual
environments, scripts with a shebang - still point at the root of the source, and dangle once it is
deleted. A fork depends on how Codex stores its threads on disk, verified for codex-cli 0.173.0 (the
session tests of `tests/test_codex_live.py`). Storage failures are `CodexUnavailable`.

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
roots, forking and deleting sessions, temporary-directory controls, the private home and temporary
directory of commands (writable, separate from the ones of the app-server, which are not), zsh
heredocs, network access, symlink/relative-path attempts, and denied or explicitly approved
escalation. The external-sandbox and unsandboxed cases are controls with host access, limited to
disposable test paths. Ordinary unit-test runs skip these live cases.

`tests/test_codex_toolchains_live.py` runs the recipes of
[Developer tools in the sandbox](#developer-tools-in-the-sandbox) against real registries and
GitHub, so it needs `DRAIVE_TOOLCHAINS_SMOKE=1` as well. `DRAIVE_TOOLCHAINS_GITLAB_HOST=<host>` adds
the `glab` check against that host:

```bash
DRAIVE_CODEX_SMOKE=1 DRAIVE_TOOLCHAINS_SMOKE=1 uv run --frozen pytest -q tests/test_codex_toolchains_live.py
```
