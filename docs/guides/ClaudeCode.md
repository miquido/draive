# Claude Code agents

`draive.claude` runs [Claude Code](https://code.claude.com) as a draive `Agent`. Every call starts
the `claude` executable as a managed process, streams its work as agent output and stops it whatever
way the call ends. Nothing of the Claude Code SDK is imported - the protocol is spoken directly, so
there is no extra to install, only the `claude` executable itself. It requires a POSIX platform -
Linux, macOS, or WSL on Windows. Native Windows is not supported. Directory initialization requires
Claude Code 2.1.336 or newer; runs are verified with 2.1.339.

```python
from draive import ctx
from draive.claude import ClaudeCode, ClaudeCodeConfig, claude_code_agent

async with ctx.scope(
    "coding",
    ClaudeCodeConfig(
        model="sonnet",
        tools=("Read", "Grep", "Glob", "Edit"),
        directory="/path/to/project",  # the project, a temporary empty directory when not set
    ),
    disposables=(ClaudeCode(),),  # ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN, or credential=
):
    coder = claude_code_agent(
        "coder",
        description="Fixes bugs in the project",
        instructions="Fix the bug, change as little as possible.",
    )
    # the call is closed with the block - also when the loop is left early or fails
    async with ctx.closing(coder.call(input="The parser fails on empty input, fix it.")) as stream:
        async for chunk in stream:
            print(chunk)
```

## Authentication

Runs authenticate with the key or the token you give - never with the login of the user, unless you
give a `ClaudeCodeLocalLogin` (see
[Account connectors and local login](#account-connectors-and-local-login)). A key or a token is
passed through a file descriptor, so it is not part of the arguments or the environment of the
process, and the process has its own private home, so the sessions, keychain and settings of a
logged in Claude Code are out of its reach - a local login is the one exception, its store is
reached on purpose. When Claude Code reports to authenticate in any other way the run is stopped,
and entering the scope without a credential fails.

The built-in plugins of Claude Code are disabled. A plugin which the organization of the account
enforces can not be disabled by any setting - it is logged as enforced, not as a leak of the
isolation. A built-in plugin which the isolating settings do not know is logged as a warning.

| Source                                                                        | Meaning                                                          |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `ClaudeCode(credential=ClaudeCodeApiKey(...))`, `ANTHROPIC_API_KEY`           | Anthropic API key (`sk-ant-api...`)                              |
| `ClaudeCode(credential=ClaudeCodeOAuthToken(...))`, `CLAUDE_CODE_OAUTH_TOKEN` | OAuth token of `claude setup-token` (`sk-ant-oat...`)            |
| `ClaudeCode(credential=ClaudeCodeLocalLogin(...))`                            | local Claude Code login (`claude /login`), see below             |
| `ClaudeCode(base_url=...)`                                                    | custom API endpoint, i.e. a gateway - it can take any credential |

A credential is exactly one of the kinds - there is no pair of keys to choose between. Keys and
tokens can not be empty or larger than 4096 bytes, so they fit the pipe they are handed over
through.

The `claude` executable is resolved from `binary=`, `CLAUDE_CODE_BINARY` and the `PATH`.

## Account connectors and local login

The connectors of a claude.ai account (cloud MCP servers such as Slack or Drive, their tools are
named `mcp__claude_ai_<Name>__<tool>`) are off by default. `ClaudeCodeConfig(connectors=...)` turns
them on per run, so the same application can have them on for some runs and off for others:

- `ClaudeCodeNoConnectors()` - the default, only `mcp_servers` of the configuration are loaded.
- `ClaudeCodeAccountConnectors(wait=True)` - the connectors of the account are loaded in addition to
    the configured servers. With `wait` Claude Code waits (for a limited time, which it caps) for
    them to connect, otherwise the model does not see the tools of connectors which are not
    connected yet.

Nothing allows the tools of connectors for you - add them to `allowed_tools`, i.e.
`mcp__claude_ai_Slack__*`. Connectors the account never authenticated are reported by Claude Code as
`needs-auth` and are not counted as MCP servers which failed to connect, so they raise no warning.

Connectors need a token with the `user:mcp_servers` scope. API keys and `claude setup-token` tokens
never have it, so a run which asks for connectors with them fails with `ClaudeCodeUnavailable`
instead of silently seeing no tools. A `claude /login` login of a claude.ai account does have it,
`ClaudeCodeLocalLogin` uses it. Nothing about the login is checked before the run - connectors which
the account can not use (a login without the scope included) are reported by Claude Code once the
run has started, as unavailable connectors (see below):

```python
from draive import ctx
from draive.claude import (
    ClaudeCode,
    ClaudeCodeAccountConnectors,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    claude_code_agent,
)

async with ctx.scope(
    "assistant",
    ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(),
        allowed_tools=("mcp__claude_ai_Slack__*",),
    ),
    disposables=(
        ClaudeCode(credential=ClaudeCodeLocalLogin()),
    ),
):
    assistant = claude_code_agent("assistant", instructions="Summarize my unread messages.")
    async with ctx.closing(assistant.call(input="What did I miss?")) as stream:
        async for chunk in stream:
            print(chunk)
```

`allowed_tools` replaces the allowed set derived from `tools`, list the configured tools there too
if they are wanted.

The login has to be made on this machine, as the user the process runs as. draive never reads,
validates, copies or watches it - no token of it is ever within draive. Each run points its Claude
Code at the store of the login with `CLAUDE_SECURESTORAGE_CONFIG_DIR`, set in the environment of
that run only, while the run keeps its private home and its own configuration directory. Claude Code
itself reads the login there, renews it (the refresh) and locks it, so a run which starts near the
expiry of the token renews the login for everyone, and concurrent runs share one refresh (verified
with Claude Code 2.1.353 on macOS and Linux: two or three runs on a token about to expire sent
exactly one refresh request). The Claude Code of the user works on the same store and lock.

`config_directory` is `None` by default, the directory the Claude Code of the user uses -
`CLAUDE_CONFIG_DIR` of the environment, `~/.claude` otherwise. An empty `CLAUDE_CONFIG_DIR` counts
as unset, as it does for Claude Code, and an empty `config_directory` is refused. The directory has
to be absolute once `~` is expanded - Claude Code would resolve a relative one against the working
directory of the run, which is not where draive protects it: a relative `config_directory` fails the
validation of the state, a relative `CLAUDE_CONFIG_DIR` fails the run with `ClaudeCodeUnavailable`.
Only `~` of `config_directory` is expanded, the directory is passed exactly as spelled - on macOS
Claude Code derives the name of the keychain item from the exact string
(`Claude Code-credentials-<suffix>`, where the suffix is the first 8 hexadecimal digits of the
SHA-256 of it), so the string has to be the same one the Claude Code of the user gets as
`CLAUDE_CONFIG_DIR`. A different spelling of the same directory, `/var/...` for `/private/var/...`
or an explicit `"~/.claude"` for the default, selects another item and the run is not logged in
(verified with Claude Code 2.1.353).

On macOS the home of the run gets a link `Library/Keychains` to the keychains of the user, and for
the default store a link `.claude` to `~/.claude`, where Claude Code keeps the lock of the default
item, and the run gets `USER` of the environment, the account Claude Code looks the item up for
(without it the run is not logged in, verified with Claude Code 2.1.353). On Linux the login lives
in the store directory (the absolute `~/.claude` by default), so no link is made. The links are
removed when the run ends - only while they still point where they were put, the targets are never
touched. A home of a session which outlives its run loses the stale links of an earlier run, and
forked sessions never copy them. A `.claude` directory an earlier sandboxed run of the session left
in its home, where the link of the default store belongs, is removed and replaced by the link

- only that directory of the run home, never followed into a link.

**Protection.** The directory of the login, and on macOS `~/Library/Keychains` (and `~/.claude` for
the default store), are denied to the sandboxed `Bash` and to the file tools, under their real paths
and their spellings within the home of the run. With `ClaudeCodeSandbox` a path the configuration
allows the run (see [Sandboxing](#sandboxing)) which is one of them, lies within one or is a glob
pattern which may match a path there fails with `ClaudeCodeUnavailable` before Claude Code starts -
an allowed path at or within a denied one would open it to commands. An allowed ancestor, such as
the home of the user, keeps them denied. On macOS paths are compared ignoring their case and unicode
form, as its file systems do; on Linux they are compared exactly as written, so keep the store on a
case-sensitive file system there. On a case-insensitive one - Windows drives under WSL (drvfs),
vfat, CIFS shares, ext4 directories with casefold - an allowed path naming the store in another
letter case or unicode form is not refused and opens the store to commands. Commands which are not
sandboxed - `Bash` under `ClaudeCodeNoSandbox`, and the commands excluded from the sandbox - are
allowed with a local login and **can reach the login, its long-lived refresh token included**,
wherever the permissions of the user allow it. Do not give them to a run with a local login unless
the model and its commands are trusted with the account.

Two side effects of Claude Code on the store are not prevented. On macOS every run creates or keeps
an item `Claude Code-write-check` (its value is `not a secret`) in the login keychain of the user.
And a sandboxed run creates empty directories (`bridge-spawn`, `cache/model-catalog`, `child-logs`,
`daemon`, `debug`, `file-history`, `ssh` and `telemetry`) in the `.claude` of its home, which with
the default store on macOS is the `~/.claude` of the user (observed with Claude Code 2.1.353 after
short runs, only their creation was checked).

Entering the `ClaudeCode` scope does not check the login. A run whose Claude Code reports that it
can not use the login fails with `ClaudeCodeLoginUnusable`, detected from the
`authentication_failed` message of Claude Code (of the run itself, not of a subagent), which gives
its text as the reason - Claude Code 2.1.353 sends it for a store without a login, a login which
expired and could not be renewed, and a token the API rejects - see [Output](#output). Nothing is
renewed by draive: log in again with `claude /login`, as the user of the login and with the same
configuration directory. `timeout` of the configuration bounds a run, and a run may take longer
while it is being stopped, see [Stopping runs](#stopping-runs). A launch of your own
(`ClaudeCodeLaunch` with `runner.running`) works with a local login when the workspace was prepared
with a login (`ClaudeCodeWorkspace.prepare(..., login=...)`), whose store the run then uses: a local
login with a workspace prepared without one, or another credential with a workspace prepared with
one, fails with `ClaudeCodeUnavailable` before the process starts.

### Filtering connectors

A run can use a part of the connectors only. `ClaudeCodeAccountConnectors` takes:

- `excluded` - display names as the account shows them (`"Slack"`, not `"claude.ai Slack"`), sent as
    `deniedMcpServers` entries named `claude.ai <name>` (Claude Code matches connectors by that name
    only),
- `excluded_urls` - URL patterns of connectors to remove, i.e. `https://mcp.atlassian.com/*`,
- `allowed` - `ClaudeCodeAllConnectors()` (default), or `ClaudeCodeConnectorsAt(urls=...)` with at
    least one URL pattern, the only connectors which are loaded.

```python
ClaudeCodeConfig(
    connectors=ClaudeCodeAccountConnectors(
        allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",)),
    ),
    mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}},
)
```

`mcp_servers` accepts HTTP entries only (`type` of `http` or `sse` with a `url`): an entry with
`command`, without `type` or of the type `stdio` is refused with a validation error naming the
server. A run with `mcp_servers` sets `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto`
unless `env` or `inherit_env` give them (the `env` of `settings` applies over them too), so that
Claude Code asks each server for the current MCP revision first, the only one a draive `MCPServer`
speaks, and falls back to the earlier handshake for servers which do not speak it.

An allowlist keeps only the connectors matching it and the servers of `mcp_servers`. It drops every
other MCP server - including the ones brought by plugins or subagents, which draive does not look
for. A connector can not be allowed by its name: an `allowedMcpServers` entry by `serverName` makes
Claude Code drop every connector. Hence the allowlist is by URL, and the servers of `mcp_servers`
are added to it by their names automatically, so a name has to be made of letters, digits, `_` and
`-` (the run fails with `ClaudeCodeUnavailable` otherwise). A list of URL patterns and names
together keeps both the matching connectors and the named servers - verified with Claude Code
2.1.334, while a list of URLs only drops the configured servers too. Claude Code prints a harmless
"blocked by enterprise policy" warning on its error output for every connector the filters remove.
Entries of `allowedMcpServers` and `deniedMcpServers` within `settings` are added to the derived
ones and have to be lists.

A connector which fails to connect or needs an authorization does not fail the run, and its tools
are missing. Both are recorded as the `claude_code.connectors_unavailable` attribute (naming at most
ten of them), and only the ones which failed raise a warning (`ClaudeCodeStarted.failed_connectors`)
\- most connectors which need an authorization were never authorized by the account, so a warning
about them would come with every run, while an expired grant of the account shows in the attribute.
Connectors removed by the filters are not reported by Claude Code at all, so they are not among
them.

## CLAUDE.md of the working directory

A run loads no `CLAUDE.md` by default - not the one of the working directory, nor the user's.
`setting_sources=("project",)` loads it together with the project settings, which can add hooks and
MCP servers. `claude_md=ClaudeCodeProjectClaudeMd()` loads the file without them:

```python
ClaudeCodeConfig(
    directory="/srv/project",
    claude_md=ClaudeCodeProjectClaudeMd(),
)
```

It reads `<directory>/CLAUDE.md` and `<directory>/.claude/CLAUDE.md` of the working directory. The
`directory` of the configuration is required - a temporary one holds no files, and a run without it
fails with `ClaudeCodeUnavailable`. It is done by passing the working directory as an additional one
with `CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD=1`, which makes Claude Code read the files of
additional directories - nothing of `.claude/settings.json` is applied. It does not load the
`CLAUDE.md` of the directories above the working one, `CLAUDE.local.md`, the user's memory and files
in subdirectories (not even once the agent reads a file of one). The file permissions of the run are
not changed, the working directory is not added twice when it is among `additional_directories`.
Directories are compared as given and never resolved, so pass real paths - a symlink to the working
directory would be added again.

The same variable makes the files of every additional directory load, so they are excluded by
default (`additional_directories=ClaudeCodeSkipAdditionalClaudeMd()`) through `claudeMdExcludes` of
the settings, listing `CLAUDE.md` and `.claude/CLAUDE.md` of each by absolute path. How glob
characters within those paths are escaped is not verified, so a run with an additional directory
containing `*?[]{}` fails with `ClaudeCodeUnavailable` - its file would load. Whether
`.claude/rules/*.md` or `CLAUDE.local.md` of additional directories load with that variable as well
is not verified. Use `ClaudeCodeLoadAdditionalClaudeMd()` to load the files of additional
directories. Entries of `claudeMdExcludes` within `settings` are added to the derived ones (it has
to be a list).

## Isolation and permissions

A run is isolated by default and has no tools. It has no user, project or local settings (and no
`CLAUDE.md` of the working directory, `claude_md` or `setting_sources=("project",)` opts in), no
auto memory, plugins or skills of the installation, no MCP servers beyond the configured ones
(unless account connectors are on), and no built-in tools - `tools` makes them available. The
environment is built from scratch - only `PATH`, locale, proxy and certificate variables are
inherited, anything else of the parent process (especially the markers of a Claude Code running the
parent) is left out. Claude Code never asks the user for a permission. By default
(`permission_mode="dontAsk"`) what the rules do not allow is denied. Other modes decide it
differently: `"default"` hands it to the permission handler of `ClaudeCode`, `"auto"` to a model
classifier, which may approve beyond the rules, and `acceptEdits` and `bypassPermissions` allow more
than the rules do (see [Permission handling](#permission-handling)).

Nothing which grows with the configuration or can carry credentials is an argument of the process,
nor a file on disk: the settings, MCP servers, subagents, instructions, output schema and plugin
directories are sent within the `initialize` request (below), through the input of the process. A
request longer than the 268,435,456 characters Claude Code reads as its first line raises
`ClaudeCodeUnavailable` before launch. The only file of a launch is the environment file of `Bash`
commands. What remains an argument has no other form, verified with Claude Code 2.1.339: the model
(it overrides `ANTHROPIC_MODEL` of the environment and of loaded settings only as an argument), the
tools, the setting sources, the permission prompts of the host, `--strict-mcp-config`,
`--no-chrome`, `--disable-slash-commands`, the protocol, the session and the turn and budget limits.
`verbose` is always set in the settings, `stream-json` output needs it, and `settings` can not
change it. `effort` and `fallback_model` are settings (`effortLevel` and `fallbackModel`); when
provided, the configuration fields override those in `settings`.

The first input is an `initialize` control request containing the `settings`, `disallowedTools`,
`additionalDirectories` and `forwardSubagentText: true`, and when set the `mcpServers`, the `agents`
of `subagents`, the instructions (`appendSystemPrompt`, or `systemPrompt` when they replace it), the
`plugins` of `plugin_directories` and the `jsonSchema` of `output_schema`. The directories include
the working directory when needed to load its `CLAUDE.md`. The file tool denials keep the tools out
of paths hidden from sandboxed commands; they can be numerous. The prompt is sent only after
`settings_applied`, `disallowed_tools_applied` and `additional_directories_applied` are literally
`true`, `plugins_applied` and `mcp_servers_applied` as well when plugins or servers are given, and
the response lists every configured subagent among its `agents`. Claude Code confirms neither the
instructions nor the output schema. A missing or negative confirmation, a premature successful
result or control request, or an exit without a result before confirmation fails with
`ClaudeCodeUnavailable`. An error result before confirmation is returned as the run result. A
response arriving after the run deadline fails with `ClaudeCodeTimedOut`. Arbitrary stderr is not
used as the exception reason. Claude Code 2.1.336 or newer is required for directory initialization;
2.1.339 is verified.

Custom runners must send the initialization request and wait for its confirmations before the
prompt. Direct constructors of `ClaudeCodeLaunch` must provide the content of the request,
`settings`, `mcp_servers`, `subagents`, `instructions`, `system_prompt`, `additional_directories`,
`denied_tools`, `plugin_directories` and `output_schema`, which
`ClaudeCodeLaunch.initialize_request` encodes; `ClaudeCodeLaunch.of` derives them. The file tool
denials are not settings rules: Claude Code also applies settings deny rules to the `Bash` sandbox,
where their size and character classes can break it.

`CLAUDE_CODE_MCP_ALLOWLIST_ENV` limits the environment passed to MCP servers, and Bash commands have
inherited credential variables removed (see [Sandboxing](#sandboxing)).
`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB` is not set: Claude Code forces the permission mode to `default`
whenever it is, which would ignore `dontAsk`, `acceptEdits` and `bypassPermissions`.

`allowed_tools` and `disallowed_tools` are rules of the settings (`permissions.allow` and
`permissions.deny`), followed by the ones of `settings`. Claude Code applies the rules of its
settings to the sandbox of `Bash` as well, so they reach further than the tools: an `Edit(...)`
allow widens where commands may write, a `WebFetch(domain:...)` allow which domains they reach, and
a `Read(...)` or `Edit(...)` deny denies the path to commands too. The default rules are scoped to
the working and additional directories and keep `Bash` and the files of the run working. The
protected directories are denied to commands as writes whatever rule allows the file tools to edit
them. The roots of the other runs are not: an `Edit(...)` allow covering the root of all runs lets
commands write into the others, as the own root lies within it. `permission_mode` is
`permissions.defaultMode` of the settings, and `settings` can not set it nor `model` (the
configuration refuses them, use `permission_mode` and `model`).

`ClaudeCodeConfig` is a regular configuration state. It refuses what can not work when it is created
(`ValidationError`) - non-positive limits, relative directories, reserved environment variables,
reserved settings, `NaN` or infinite limits and an `output_schema` which does not describe an object
\- so a run never starts with an invalid one. `settings` refuses the keys which run commands of the
host or take the credentials over: `hooks`, `statusLine`, `fileSuggestion`, `apiKeyHelper`,
`awsAuthRefresh`, `awsCredentialExport`, `gcpAuthRefresh`, `otelHeadersHelper`, `proxyAuthHelper`,
`forceLoginMethod` and `forceLoginOrgUUID`. `settings["env"]` reaches the process like `env` does,
so it has to be a mapping of names to strings and is validated like `env`:

| Field                                                        | Default                    |                                                                                                                                                                                                          |
| ------------------------------------------------------------ | -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`, `effort`                                            | `sonnet`, model default    | model alias or name, reasoning effort                                                                                                                                                                    |
| `permission_mode`                                            | `dontAsk`                  | `default`, `dontAsk`, `acceptEdits`, `plan`, `bypassPermissions`, `auto` (a model classifier decides what the rules do not)                                                                              |
| `tools`, `allowed_tools`, `disallowed_tools`                 | none                       | available tools, allowed ones (the available when not set, file tools within the directories of the run only), denied rules (settings, see above)                                                        |
| `max_turns`, `max_budget_usd`                                | none                       | limits of a run                                                                                                                                                                                          |
| `fallback_model`                                             | none                       | model Claude Code falls back to when the main one is busy or unavailable                                                                                                                                 |
| `output_schema`                                              | none                       | JSON Schema of the structured output of a run, see [Structured output](#structured-output)                                                                                                               |
| `timeout`, `stop_grace`                                      | 30 min, 10 s               | the call is stopped after the deadline, preparation included, the stop of a process takes several steps, each bounded by the grace, which must be positive                                               |
| `directory`, `additional_directories`                        | temporary directory        | working directory (removed after the run when temporary) and more accessible directories                                                                                                                 |
| `mcp_servers`, `subagents`, `plugin_directories`, `settings` | none                       | what Claude Code is given, nothing else is loaded (unless account connectors are on)                                                                                                                     |
| `connectors`                                                 | `ClaudeCodeNoConnectors()` | account connectors, see [Account connectors and local login](#account-connectors-and-local-login)                                                                                                        |
| `setting_sources`                                            | none                       | `project` loads the `CLAUDE.md` and `.claude` settings of the working directory                                                                                                                          |
| `claude_md`                                                  | `ClaudeCodeNoClaudeMd`     | `ClaudeCodeProjectClaudeMd` loads the `CLAUDE.md` of the working directory without its settings                                                                                                          |
| `env`, `inherit_env`                                         | none                       | extra variables, `CLAUDE*`, `ANTHROPIC_*`, `OTEL_*`, `HAIWAY_SUBPROCESS` and similar are reserved, also within `settings["env"]`                                                                         |
| `sandbox`                                                    | `ClaudeCodeSandbox()`      | `ClaudeCodeSandbox(...)` tunes it, `ClaudeCodeNoSandbox()` runs `Bash` unsandboxed, see [Sandboxing](#sandboxing)                                                                                        |
| `max_output_bytes`                                           | 64 MiB                     | limit of the standard output of a run as a whole and of each of its lines (tool results come as one line), `ClaudeCodeOutputTooLarge` beyond it - the error output is not counted, only its tail is kept |
| `stream_deltas`                                              | `False`                    | stream the text and the reasoning while they are generated - a run streams them always for the usage of its requests, the setting decides only whether they reach the caller                             |
| `system_prompt`                                              | `append`                   | whether instructions append to the system prompt (it keeps the tool guidance) or replace it                                                                                                              |

With `setting_sources=("project",)` Claude Code loads the `CLAUDE.md` and the `.claude/rules` of the
working directory and of each of its parents, like it does for a monorepo - the ones of the user
(`~/CLAUDE.md`, `~/CLAUDE.local.md` and everything within `~/.claude`) are excluded. Outside of a
git repository it also loads the subagents of the `.claude` directories of the parents, which
reaches the ones of the user when the working directory is within the home - no setting excludes
them, so the run logs a warning then. Keep such a working directory within a git repository, or
outside of the home.

File tools are confined to the working and the additional directories by default - a symlink or `..`
leading out of them is refused, so the agent can not read the keys or the files of the user. `Bash`
is not confined to them by permissions, like any tool which is not about files - its sandbox is (see
[Sandboxing](#sandboxing)). Use `bypassPermissions` and `Bash` without the sandbox only within an
environment which is safe to be modified.

### Permission handling

With `permission_mode="default"` Claude Code asks to approve every tool use the permission rules do
not decide, and draive passes the question to the handler of `ClaudeCode(handling=...)`. The tools
of `allowed_tools` are never asked about - it defaults to all of `tools`, so narrow it to leave
something to decide.

Other modes change what the rules leave undecided. `acceptEdits` also accepts file edits and
`bypassPermissions` allows every tool, so both allow beyond the rules, and neither asks the handler
for what it allows. With `auto` a model classifier decides what the rules do not, so it may approve
beyond the rules. According to the
[Claude Code documentation](https://code.claude.com/docs/en/permission-modes.md) it can fall back to
asking, and as draive starts the process with `--permission-prompt-tool stdio` such a question
reaches the handler. `auto` depends on the model and the plan of the account, see that
documentation.

```python
from draive import ctx
from draive.claude import (
    ClaudeCode,
    ClaudeCodeConfig,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDecision,
    ClaudeCodePermissionDeny,
    ClaudeCodePermissionRequest,
    claude_code_agent,
)


async def approve(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
    if request.tool_name == "Write":
        return ClaudeCodePermissionAllow()

    return ClaudeCodePermissionDeny(message="Only writing files is approved here.")


async with ctx.scope(
    "reviewed",
    ClaudeCodeConfig(
        directory="/path/to/project",
        tools=("Read", "Write", "Bash"),
        allowed_tools=("Read",),  # Write and Bash are decided by the handler
        permission_mode="default",
    ),
    disposables=(ClaudeCode(handling=approve),),
):
    agent = claude_code_agent("writer", instructions="Write the notes the user asks for.")
    async with ctx.closing(agent.call(input="Write notes.md with a summary.")) as stream:
        async for chunk in stream:
            print(chunk)
```

The process asks and is answered over the control protocol of its `stream-json` input and output,
which stays open for the turn. The handler gets a `ClaudeCodePermissionRequest` - the `tool_name`,
its `input`, and the `tool_use_id`, `description`, `decision_reason`, `suggested_rules`,
`blocked_path`, `title`, `display_name` and `agent_id` (the subagent using the tool) when Claude
Code reports them (`suggested_rules` is empty when Claude Code asks not to offer a persistent rule)
\- and returns a `ClaudeCodePermissionDecision`: `ClaudeCodePermissionAllow`, optionally with
`updated_input` to run the tool with other arguments and `session_rules` (`ClaudeCodePermissionRule`
of a `tool`, a `behavior` and its `content`, i.e. the `suggested_rules` of the request) to apply
permission rules along with the approval - for the session of the run only, nothing is written to
the settings files and no other permission update is ever sent - or `ClaudeCodePermissionDeny` with
the `message` the model is told. A denial with `interrupt=True` also ends the turn of the model,
which then reports a failed result. Without a handler every request is denied. An allow grants the
permission of the tool use and nothing more - it does not lift the sandbox, which keeps confining
`Bash` (a blocked command is never rerun outside of it, see [Sandboxing](#sandboxing)) - and the
handler runs in Python with the permissions of the scope.

The handler runs inside the agent context and shares the deadline of the run. It is cancelled when
Claude Code withdraws the request (`control_cancel_request`) or the run ends, and has up to
`stop_grace` to clean up, slower cleanup is left to a background task. A handler which raises, or
returns anything else than a decision, stops the run with `ClaudeCodeHandlerFailed`, which carries
the type of the exception only (`InvalidDecision` for a wrong return) - never its text. Each request
and each decision are recorded as the events `claude_code.permission.requested` and
`claude_code.permission.decided` with the tool, its `tool_use_id` and the decision, never its input,
which can carry sensitive content. Requests of any other kind are answered with an error.

## Sandboxing

The sandbox of Claude Code confines the commands of `Bash` at the OS level - Seatbelt on macOS,
bubblewrap on Linux. It is on by default for runs which have `Bash` among `tools`, nothing has to be
configured:

```python
ClaudeCodeConfig(tools=("Bash",))  # sandboxed, same as sandbox=ClaudeCodeSandbox()
```

The commands themselves are allowed by the permission rules - `allowed_tools` of the config, the
sandbox does not auto-approve them. Narrow them with Bash rules and the sandbox confines what the
allowed commands touch:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    allowed_tools=("Bash(git:*)", "Bash(uv run:*)"),
)
```

Commands write within the working and the additional directories and their own home - writes to the
parent of the working directory and to anything else are refused by the OS
(`operation not permitted` on macOS, `Read-only file system` on Linux), `rm -rf` included. The home
of commands, `<root>/shell-home`, is where toolchains keep their caches and configuration
(`~/.cache`, `~/.npm`, `~/.cargo`...). Draive sets it through `CLAUDE_ENV_FILE`: a file in the
launch directory, which commands can neither read nor write, and which Claude Code runs inside of
the sandbox before each command. The home is writable and readable by commands, private to the run
and persisted with the session for runs of a session. It is not the home of the process,
`<root>/home`, which the CLI, its hooks, MCP servers and git use outside of the sandbox - commands
can not write it, nor the private configuration directory. Whatever commands write is never read by
an unsandboxed process, i.e. no startup file of a shell or `.gitconfig` they leave is ever run or
applied outside of the sandbox. This applies when `Bash` is sandboxed, with `ClaudeCodeNoSandbox()`
commands use the home of the CLI. Network is blocked unless `allowed_domains` are given.

Reads are confined as well: the default sandbox denies `/` and allows explicit runtime executable,
library and device roots and exact public OS configuration paths, as well as the run's own
directories, plugin directories, `allowed_reads` and `allowed_writes`. Absolute paths in configured
`sandbox.filesystem.allowRead`, `allowWrite` and `permissions.additionalDirectories` are also
allowed. None of them, nor the configured working directory, may be the private directory of the
runs (`/tmp/drv-<uid>`) or lie within it, in any spelling, nor be a glob pattern which may match a
path there (such as `/tmp/drv-*` or `/tmp/**`, any glob syntax but `*` and `?` is taken to match):
it holds the launch directories and the homes of the runs, and such a configuration fails with
`ClaudeCodeUnavailable` before Claude Code starts - the spelling through the data volume of macOS
(`/System/Volumes/Data/private/tmp/drv-<uid>`) included, and so does a path with a NUL byte. The
same holds for the store of a local login, see
[Account connectors and local login](#account-connectors-and-local-login). An allowed ancestor such
as `/`, `/tmp` or the parent of the home keeps the private directory and the home hidden within it,
from the commands and from the file tools, which refuse the `/System/Volumes/Data` spelling of a
denied path as well (verified with Claude Code 2.1.346 on macOS and Linux). Other host files are not
readable by default. On macOS commands may also read the time zone database and the developer tools
\- `/usr/bin/git`, `python3`, `make` and similar are `xcrun` shims reading the selected developer
directory through `/var/select`, so the selected Xcode or Command Line Tools are readable (`xcrun`
still warns it can not write its cache within the temporary directory of the user, the commands
run). The links of the root (`/etc`, `/var`, `/tmp`) are readable as links only, `/var` does not
make `/private/var` readable, and every allowed path is spelled through them as well. Toolchains
outside the runtime roots, such as `/opt/homebrew`, need an explicit `allowed_reads` entry. The
default rules of `Read`, `Grep` and `Glob` cover plugin directories and `allowed_reads` as well;
editing tools stay scoped to the working and additional directories. Use `denied_reads` to narrow
access or a container for additional isolation. `ClaudeCodeSandbox` opens up or narrows the
defaults, every field is empty by default:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    allowed_tools=("Bash(git:*)", "Bash(docker:*)"),
    sandbox=ClaudeCodeSandbox(
        allowed_writes=("/var/cache/build",),  # writable besides the working directories
        allowed_reads=("/home/agent/.bun/bin",),  # readable within the hidden home
        denied_reads=("/srv/secrets",),  # not readable (`allowed_reads` re-allows within)
        allowed_domains=("pypi.org", "*.github.com"),  # the only reachable domains
        excluded_commands=("docker:*",),  # run outside of the sandbox
    ),
)
```

The paths are absolute, `denied_writes` is available as well, and `denied_domains` blocks domains.
`excluded_commands` is a convenience and not a security boundary: the commands still go through the
permission rules and have to be allowed by `allowed_tools`. A matching command runs without any
filesystem or network restriction - it can write anywhere the user can and reach the network without
the proxy - even though `allowUnsandboxedCommands` is `False`. Excluded commands run with the home
of the Claude Code process (`<root>/home`) and outside of the sandbox, so they are as powerful as
unsandboxed execution: an excluded `git` can run any command through its options. List only commands
you would allow to run unsandboxed.

The sandbox is strict: a blocked command is never rerun outside of it (`allowUnsandboxedCommands` is
`False`) and a run fails when the sandbox can not start (`failIfUnavailable`) instead of running the
commands unsandboxed. Configured `settings` win over these: with
`settings={"sandbox": {"allowUnsandboxedCommands": True}}` Claude Code may rerun a blocked command
outside of the sandbox, where it runs without any filesystem or network restriction and can reach
the store of a local login, as an excluded command can. The draive tools keep working - Claude Code
connects to the bridge of [draive tools](#draive-tools) itself, not through a command, and the
sandbox confines the commands of `Bash` only.

Linux needs `bubblewrap` and `socat` (Claude Code uses it for the network proxy of the sandbox)
installed, and unprivileged user namespaces. `bwrap` and `socat` must be found within the `PATH` of
the run, otherwise the run is refused before launch with `ClaudeCodeUnavailable`. Hosts and
containers which restrict user namespaces, i.e. Ubuntu 23.10 and newer with the AppArmor restriction
or hardened kernels, can not start the sandbox and the run fails there, at its first `Bash` command,
with `ClaudeCodeUnavailable` carrying the reason Claude Code gives. Opt out with
`sandbox=ClaudeCodeNoSandbox()` within a container which isolates the run already:

```python
ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox())
```

A sandbox which can not start is detected from the failure messages of Claude Code. Claude Code
gives no reliable signal when an installed `bwrap` fails in some other way, i.e. a broken binary
which just exits with 1: such a command fails as an ordinary tool error and the run is not refused.
It never runs unsandboxed.

Additional keys of the sandbox are given in `settings["sandbox"]` (a mapping). It is merged over the
derived keys one by one, the configured ones win - `{"enabled": False}` switches the sandbox off,
prefer `ClaudeCodeNoSandbox()` for that. Within `filesystem` and `network` the configured lists are
added to the derived ones. `filesystem` must be a mapping, and its path lists must contain absolute
strings; invalid values are rejected:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    settings={"sandbox": {"network": {"allowLocalBinding": True}}},
)
```

Without the sandbox, `Bash` commands run as the same user and can reach the loopback port of the
draive tools. Only the token of the run guards it, and draive hands the token to Claude Code in its
initialize request alone - never as an argument or in a file - but pass only the tools the run may
use, `disallowed_tools` rules for draive tools are not a boundary for an unsandboxed `Bash`.

The sandbox does not replace a container for agents which must not reach anything else of the
machine. Run agents which have `Bash` within a container or a disposable environment, as
[Stopping runs](#stopping-runs) recommends.

The sandboxed `Bash` takes its temporary files from a directory which Claude Code derives from
`CLAUDE_CODE_TMPDIR` only when the path is at most 44 bytes, and from `/tmp/claude-<uid>` - shared
by all runs and the interactive Claude Code of the user - otherwise. Each run with `Bash` within the
default `ClaudeCodeSandbox` therefore gets a short directory under the canonical temporary path
(`/tmp/drv-<uid>/<random>` on Linux, `/private/tmp/drv-<uid>/<random>` on macOS), owner only, and is
refused with `ClaudeCodeUnavailable` if the path would exceed the limit, which draive enforces for
the current version of Claude Code. The parent `/tmp/drv-<uid>` is created when missing and verified
before every use - a link, or a directory of another user, is refused, as `/tmp` is writable by
everybody. Only the directory of the run is removed with it, also when it fails or is cancelled.
Runs of a session get such a directory as well, as Claude Code creates the Unix sockets of the Linux
sandbox within it and the path of a socket is limited in length; the state of a session persists
only within its home and configuration directories, not within the temporary one.

The same parent holds the other directories of a run which have to be short or private: the root of
a run without a session (`run-*`, with its home, configuration, temporary and - unless `directory`
is configured - working directories) and the files handed to the process (`launch-*`, always, with a
run with a session as well) and the temporary directory of the process (`tmp-*` for a run with a
session, `tmp` within the root otherwise). The launch directory belongs to a single run and is
removed with it. A prepared `ClaudeCodeWorkspace` is meant for one run: the launch files, which are
written only when `Bash` is among the tools, are written exclusively, so a second `run_process` on
it which writes them raises `ClaudeCodeUnavailable`. The sandbox never allows reading it. The root
of a run with a session stays in the state directory.

The runs are of one user, so only the sandbox keeps their temporary files apart: it denies reading
`/tmp/drv-<uid>` except for the private directories of the run, reading `/tmp/claude-<uid>`, and -
outside of Linux, where the sandbox mounts `/tmp` read-only - writing the fixed `/tmp/claude`. With
the default sandbox, the temporary files of other sessions and of Claude Code itself are out of
reach of the sandboxed `Bash`, and in reach of `Bash` without the sandbox. Writes to other runs'
short directories are refused only because `/tmp` is not writable by default: `allowed_writes`
covering `/tmp` makes them, and the parent `/tmp/drv-<uid>`, writable, though still unreadable,
since Claude Code applies denied writes after allowed ones and the parent can not be denied without
denying the run's own directory.

`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB` is not set on any platform. On Linux its profile lets sandboxed
commands write the host's `/tmp`, `/var`, `/opt`, `/home` and others and makes concurrent runs race;
without it the host filesystem is read-only to sandboxed commands except for the directories of the
run, and the sandbox mounts private, empty in-memory directories over the home of the user and
`/tmp/claude-<uid>`, which accept writes that never reach the host and are gone with the command.
Draive uses a Bash environment file for every command, including excluded commands and commands run
with `ClaudeCodeNoSandbox()`. It unsets the names in `inherit_env` unless `env` explicitly gives the
same name, as well as `CLAUDE_CONFIG_DIR` and `CLAUDE_CODE_MESSAGING_TOKEN`. Configured
`sandbox.credentials.envVars` entries are also added to the sandbox settings. Explicit `env` values
reach commands intact. Environment names must be shell identifiers. The environment file changes
`HOME` only when `SANDBOX_RUNTIME=1`, so excluded and unsandboxed commands keep the CLI home. API
keys and OAuth tokens are handed over through a file descriptor.

When `directory` is given, Claude Code leaves a `.claude/` directory in it (`.claude/.cc-writes` on
Linux). A working directory managed by draive is removed with the run.

## Developer tools in the sandbox

The recipes below were verified live on macOS with Claude Code 2.1.355
(`tests/test_claude_toolchains_live.py`, see [Live tests](#live-tests)), except glab (not run).
Toolchains outside the runtime roots, such as the ones of Homebrew under `/opt/homebrew`, need an
explicit `allowed_reads`. On Linux (Debian 13 arm64, bubblewrap 0.12.0) they were verified before
the current read restrictions: all of them passed there except swift (not installed) and gh and glab
(not run, no credentials). Every recipe needs `Bash` in `tools`; `allowed_tools` defaults to all of
`tools`, so no permission rule is required. Linux differs in a few points:

- go needs no `enableWeakerNetworkIsolation` (gh and glab were not tried there).
- Chromium works without `--single-process`.
- Blocked writes report `Read-only file system`.
- The sandbox mounts an empty in-memory directory per command over the real home of the user, so
    writes there vanish after the command.

What the sandbox gives a command: writes to the working and additional directories,
`allowed_writes`, the private temporary directory and its own home (`<root>/shell-home`, see
[Sandboxing](#sandboxing)), where tool caches (npm, uv, cargo registry, go module cache, glab
configuration) land without configuration. The network is blocked unless the domain is in
`allowed_domains`; commands reach it through the proxy of Claude Code, which sets `HTTP_PROXY` and
`HTTPS_PROXY` with credentials. The login keychain of the user is not readable (observed manually,
not covered by the live tests).

### Network and credentials

**Environment.** Draive does not enable the environment scrub of Claude Code (see
[Isolation and permissions](#isolation-and-permissions)), so the variables of `env` reach sandboxed
commands intact, whatever their names - `GITLAB_TOKEN` included. The variables of `inherit_env` do
not, see [Sandboxing](#sandboxing). Logins of the host, such as a keyring of `gh` or `glab`, are not
visible to commands - their home is private - so pass tokens explicitly. Values of `env` are visible
to sandboxed commands, which means the model can read them: use narrowly scoped tokens.

**Weaker network isolation.** Go-based tools (`gh`, `glab`, `go`) fail TLS verification with
`x509: OSStatus -26276` in the sandbox (observed manually, not covered by the live tests - the tests
only run the recipes with the setting). `enableWeakerNetworkIsolation` lets commands reach the macOS
trust service (`com.apple.trustd.agent`) - a weaker isolation, enable it only for the tools which
need it:

A `gh` installed with Homebrew needs `allowed_reads` of the directory holding its link and of the
one holding the binary:

```python
from pathlib import Path

gh = Path("/opt/homebrew/bin/gh")  # as `which gh` reports it
ClaudeCodeConfig(
    tools=("Bash",),
    env={"GH_TOKEN": github_token},
    sandbox=ClaudeCodeSandbox(
        allowed_reads=(str(gh.parent), str(gh.resolve().parent)),
        allowed_domains=("api.github.com",),  # add "github.com" if needed
    ),
    settings={"sandbox": {"enableWeakerNetworkIsolation": True}},
)
```

For `glab` allow the host of the GitLab instance and pass the token, naming the host for `glab`
inline in the command, and add `allowed_reads` of its install when it is outside the runtime roots:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    env={"GITLAB_TOKEN": gitlab_token},
    sandbox=ClaudeCodeSandbox(allowed_domains=("gitlab.example.com",)),
    settings={"sandbox": {"enableWeakerNetworkIsolation": True}},
)
# the command: GITLAB_HOST=gitlab.example.com glab api user
```

`curl` needs only the domain, `ClaudeCodeSandbox(allowed_domains=("api.github.com",))`.

**git.** Keep the git directory elsewhere with `--separate-git-dir` (the one the live test uses),
and allow `github.com`. Observed manually, not covered by the live tests: Claude Code refuses writes
to `.git/hooks` and `.git/config`, so a plain `git clone` or `git init` fails
(`cannot copy ... templates/hooks/...: Operation not permitted`).

```python
ClaudeCodeConfig(
    tools=("Bash",),
    sandbox=ClaudeCodeSandbox(allowed_domains=("github.com",)),
)
# the command:
# git clone --separate-git-dir=$PWD/hello.git https://github.com/octocat/Hello-World.git hello
```

Only `https` remotes are covered, ssh remotes are not.

### Package managers

Each needs the registry domains, the caches go to the home of the commands. A tool installed outside
the runtime roots or under the home needs `allowed_reads` as well:

| Tool                                      | `allowed_domains`                    |
| ----------------------------------------- | ------------------------------------ |
| `npm`                                     | `registry.npmjs.org`                 |
| `uv`                                      | `pypi.org`, `files.pythonhosted.org` |
| `pip` (`python3 -m venv` + `pip install`) | `pypi.org`, `files.pythonhosted.org` |

```python
ClaudeCodeConfig(
    tools=("Bash",),
    sandbox=ClaudeCodeSandbox(allowed_domains=("pypi.org", "files.pythonhosted.org")),
)
```

`node` of Homebrew links libraries of other packages, so `npm` needs the whole prefix. This makes
everything under it readable, the configuration and data of its services (`etc`, `var`) included:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    sandbox=ClaudeCodeSandbox(
        allowed_reads=("/opt/homebrew",),
        allowed_domains=("registry.npmjs.org",),
    ),
)
```

`uv` fails to verify certificates through the system trust service of macOS, which the sandbox
blocks, so make it use its bundled ones. The example reads a `uv` installed in `~/.local/bin`:

```python
from pathlib import Path

ClaudeCodeConfig(
    tools=("Bash",),
    env={"UV_TLS_CA_STORE": "bundled"},
    sandbox=ClaudeCodeSandbox(
        allowed_reads=(str(Path.home() / ".local" / "bin"),),
        allowed_domains=("pypi.org", "files.pythonhosted.org"),
    ),
)
```

A toolchain installed under the home of the user is not readable unless it is in `allowed_reads`,
and the inherited `PATH` may then resolve another install of the tool, i.e. an older `uv` found
elsewhere on it. List the directories of the toolchain and check which binary the command runs.
Observed: the `PATH` lookup silently skips the binaries of the hidden home and may run another copy
found later on it.

Commands get `HOME=<run>/shell-home`, so `git config --global` does not see the `~/.gitconfig` of
the user. Setting `GIT_CONFIG_GLOBAL` through `env` to that file, with its directory in
`allowed_reads`, should make it visible (a suggestion, not verified).

### Compilers and build tools

- **clang** needs nothing.
- **go** needs `allowed_domains=("proxy.golang.org", "sum.golang.org")` and the weaker network
    isolation above.
- **cargo and rustup** installed in the real home need absolute `allowed_reads` of `~/.cargo` and
    `~/.rustup`, `RUSTUP_HOME` (otherwise rustup reports no default toolchain) and the crates
    domains. Create projects with `cargo new --vcs none`, as the sandbox refuses `.git/config`:

```python
from pathlib import Path

home = Path.home()
ClaudeCodeConfig(
    tools=("Bash",),
    env={"RUSTUP_HOME": str(home / ".rustup")},
    sandbox=ClaudeCodeSandbox(
        allowed_reads=(str(home / ".cargo"), str(home / ".rustup")),
        allowed_domains=("index.crates.io", "static.crates.io"),
    ),
)
```

- **swift** (macOS, not verified on Linux) needs `swift build --disable-sandbox`, as the sandbox of
    SwiftPM can not nest (`sandbox-exec: sandbox_apply: Operation not permitted`), and
    `allowed_writes=(<output of getconf DARWIN_USER_TEMP_DIR>,)`, as it writes to the per-user
    temporary directory. Mind that this opens the whole per-user temporary directory of the user to
    every command of the run. The default module cache of the compiler is in the per-user cache
    directory, which commands can not use, so start the command with
    `export CLANG_MODULE_CACHE_PATH="$PWD/.modules"`.

### Local servers and browsers

A command can bind `127.0.0.1` with `allowLocalBinding`. Start the server and the client within the
same command, and make the client bypass the proxy, i.e. `curl --noproxy '*'`:

```python
ClaudeCodeConfig(
    tools=("Bash",),
    settings={"sandbox": {"network": {"allowLocalBinding": True}}},
)
```

**Playwright with Chromium (headless)** runs only with `--single-process` on macOS; in the normal
mode the browser dies with
`bootstrap_check_in org.chromium.Chromium.MachPortRendezvousServer...: Permission denied (1100)`
(the live test asserts this). On Linux the normal multi-process mode works. It needs:

- `allowed_reads` of the browser cache (`~/Library/Caches/ms-playwright`) and of the `node` install
    with its global `node_modules` when they are outside the runtime roots (`/opt/homebrew` for
    Homebrew, as for `npm` above) or under the home (i.e. nvm), with `NODE_PATH` and
    `PLAYWRIGHT_BROWSERS_PATH` in `env`,
- `allowLocalBinding` for local pages,
- for external sites, the site in `allowed_domains` and the proxy passed to `launch`, because
    Chromium ignores the proxy variables. Split the credentials out of `HTTPS_PROXY`:

```javascript
const u = new URL(process.env.HTTPS_PROXY);
const proxy = {
  server: `${u.protocol}//${u.host}`,
  username: decodeURIComponent(u.username),
  password: decodeURIComponent(u.password),
  bypass: "127.0.0.1,localhost",
};
const browser = await chromium.launch({ args: ["--single-process"], proxy });
```

Observed manually, not covered by the live tests: in `--single-process` mode the browser runs with a
single page; open further pages in it rather than calling `newPage()` again, which closes the
browser. Firefox and WebKit do not work: Firefox crashes its first page (`Target crashed`) and
WebKit times out at launch.

### Web search and fetch

`WebSearch` and `WebFetch` are tools of Claude Code, add them to `tools`. Observed manually with a
real login on 2026-12-03, not covered by the live tests: both returned current results. They run in
the Claude Code process - `WebSearch` server-side at Anthropic - and not in the sandbox of `Bash`,
so `allowed_domains` does not limit them. The documentation of Claude Code says that `WebFetch`
sends the hostname to `api.anthropic.com` for a safety check unless the `skipWebFetchPreflight`
setting is true; this was not verified here.

## draive tools

`tools=` gives the run draive tools, the ones of `ClaudeCodeConfig.tools` stay the built-in tools of
Claude Code. They need the `mcp` extra (`draive[mcp]`):

```python
from draive import tool

@tool(description="Look up the status of an order.")
async def order_status(order: str) -> str:
    return await orders.status(order)

support = claude_code_agent("support", tools=[order_status])
```

Claude Code starts its MCP servers on its own, while the tools live in your process. Each call
serves the tools as the MCP server `draive` for that run only: an HTTP server of the process, which
listens on the loopback address `127.0.0.1` at a port the operating system assigns, under the path
`/mcp`, and is closed with the run. Any other path is answered with 404. The tools run within the
agent's process and context, so the state of the scope is visible to them. They are named
`mcp__draive__<tool>` within the tool events and allowed automatically, `disallowed_tools` still
applies. The name `draive` is reserved among `mcp_servers`.

Every local process can reach a loopback port, so a token guards it. Each run makes a new one of 256
random bits. It reaches Claude Code in the server entry of its initialize request (an
`Authorization: Bearer` header), never as an argument of the process nor in a file, and requests
without it are answered with 401. The server serves the tools, the [skills](#configured-skills) of
`ClaudeCodeConfig.skills` and MCP tasks, and is started when a run has tools or skills, with or
without the other. `NO_PROXY` and `no_proxy` of the run name `127.0.0.1` and `localhost` besides the
entries they hold already, so a proxy configured for the process never sees the loopback requests
and the token. The run also sets `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` - the
bridge speaks only the current MCP revision, which Claude Code negotiates with it on its v2 runtime.
Unlike for the `mcp_servers` alone, these values replace the ones `env` and `inherit_env` give. An
agent with neither tools nor skills starts no server and sets none of these, except the two `MCP_*`
variables when it has `mcp_servers`.

The bridge limits slow clients so that they can not hold its connections open:

- the whole body of a request must arrive within 10 seconds from its headers, otherwise the request
    is answered with 408 and its connection is closed - the duration of a tool call is not limited
    by it,
- a connection must send the headers of its next request within 10 seconds from when it began
    waiting for them, otherwise it is closed,
- when the run ends the port is closed, the calls in flight are waited for at most `stop_grace` (10
    seconds by default) and the ones still running are cancelled.

Draive tools need Claude Code 2.1.292 or newer. Draive does not check the installed version: an
older Claude Code can not connect to the server, the run then fails with `ClaudeCodeUnavailable`
instead of continuing without the tools, and its message names 2.1.292 and the two variables above.
The run fails the same way whenever Claude Code does not report the `draive` server as connected.

The settings Claude Code loads itself can override what draive sets for a run with draive tools or
skills. Through `setting_sources` Claude Code reads the settings files of the user, the project or
the directory, and their `env` can set `MCP_PROTOCOL_NEGOTIATION` (and `MCP_SDK_GENERATION`) or
`NO_PROXY` to other values. Draive adjusts only the settings it generates itself - when the `env` of
the `settings` of the configuration names any of these variables it receives the same values as the
environment of the process - and it does not control the files of `setting_sources`. Keep them from
setting these variables for runs with draive tools or skills.

A tool which fails is reported to the model as an error result of the call, without the message of
its exception, which can carry secrets. `ToolArgumentsException` (invalid arguments) and `ToolError`
are reported with their own messages - the first never contains the arguments, the second is written
for the model by the author of the tool. Any other failure is reported as
`Tool <name> call failed with <ExceptionType>`. A call of an unknown tool is a protocol error,
`Unknown tool: <name>`. Only the type of the exception is logged. This is the behavior of
`MCPServer` in general. The calls in flight are cancelled when the run ends, and waited for at most
`stop_grace`: a tool which still cleans up then is left to a background task, which reports its
failure by type, instead of holding the call back. Such a cleanup can outlive the call, and with it
the lock of the session - it may overlap a resumed session.

The bridge serves MCP tasks with a key made for the run, so task identifiers of one run mean nothing
to another, and keeps them in the in-memory jobs store of the run, which suits its single client.
That runtime holds the MCP tasks only: the tools see the jobs runtime of the agent's context, or
none, in plain calls and when the agent has a jobs runtime also within task runs. Without one, a
tool run as a task still sees the runtime of the run, and the jobs it starts end with the run. With
Claude Code 2.1.349 task tools (`execution="task"`) still run synchronously within the call, because
it does not declare the tasks extension on tool calls; see [MCP tasks](MCPTasks.md). Should it run
them as tasks, the bridge runs two at once, and a cancelled task tool which never checks
`MCPServerTasks.cancel_requested()` keeps its place until it ends, up to the time limit of a task.

### Configured skills

`ClaudeCodeConfig.skills` takes [skills](Skills.md) which the bridge serves to Claude Code as MCP
skills, with or without draive tools. It has no effect for now: Claude Code 2.1.348, the version of
the last live check, never asks the bridge for skills. The check is repeated when draive moves to a
newer Claude Code. A configuration holding skills can not be converted to JSON.

A skill the server can not serve is a configuration error: two skills with one name, a dynamic skill
(one of an `MCPSkillsClient`), a description holding a control character other than whitespace, or a
file path holding a control, space or bidirectional character. A run raises it as a plain
`ValueError` from the call, before Claude Code is launched, i.e. `Two skills are named notes` or
`Skill notes is dynamic, a server serves listed files only`. A skill whose entries can not be
prepared at the start of the run fails it with `ClaudeCodeUnavailable` instead.

Only tools with `response` handling are supported, as only the results returned to the model map to
MCP - other tools are refused when the agent is created. So are names with characters other than
letters, digits, `_` and `-`, and names longer than 115 characters - Claude Code silently drops the
tools with longer ones.

## Stopping runs

`timeout` limits the whole call, not only the process: it starts with the call and covers resolving
the instructions template, waiting for the session of the thread, preparing the directories, serving
the draive tools and resolving the credential. The process gets what is left, so the call takes
`timeout`, plus the time of stopping the process - up to about 10 × `stop_grace` in the worst case
derived below -, up to `stop_grace` for the cleanup of the tool calls in flight and a brief local
cleanup. A step which does not finish in time raises `ClaudeCodeTimedOut` before the process is
started. A loader or a resolution which blocks the event loop can not be interrupted.

A run ends with its result. Everything else - the deadline, abandoning the call, cancelling the
task, a failure of the consumer, a failing permission handler - stops the process. The deadline does
it also while the consumer is paused. Draive first records the current child processes of the
process, then sends the interrupt of the turn, a control request which lets Claude Code stop the
commands of its tools, and waits up to `stop_grace` for the result of the interrupted turn. It then
releases the process to haiway, which snapshots its descendants, closes its input (stdin EOF) and
waits up to `stop_grace`, sends `SIGTERM` to its process group and waits up to `stop_grace`, sends
`SIGKILL` to what remains, and kills the recorded and the discovered descendants, each verified by
its start time before the signal. See the Shutdown section of the haiway documentation of processes
for the details; the `grace` of haiway is `stop_grace`.

A stop therefore takes longer than one `stop_grace` in the worst case. Each of these steps is
bounded by it, and the worst case is their sum:

- draive records the children of the process (a read of the process table), then writes the
    interrupt and waits for the result of the turn, both within one `stop_grace`: 2 steps. The
    interrupt first waits for the input to be free - a reply to a control request which draive does
    not know, to a malformed permission request, or of a permission handler which still returns a
    decision after the stop cancelled it can be written first - and that wait counts against the
    same `stop_grace`. When the input stays taken within it, the interrupt is not written; when the
    process does not read its input, the interrupt may arrive late or not at all. The process is
    released either way, and its session may then not be resumable,
- haiway snapshots the descendants, waits for the process to exit after its input is closed,
    snapshots again, waits for the process group after `SIGTERM`, snapshots once more when it
    survived, finds the processes carrying the marker, kills the recorded and the discovered
    descendants, and waits for the process to exit: 8 steps.

That is up to about 10 × `stop_grace`. It is a ceiling: each wait ends as soon as what it waits for
happens.

The result of the turn, when it arrives, ends the stopping. An interrupted or timed out run leaves
its session resumable, the next call of the thread continues it. The output is read until the
result: children of the process which keep its output open do not hold the call back, and the output
of a process which exited is complete a second later: once the process exited, reads which wait for
more output get one second in total, and a consumer which resumes later still receives everything
the process wrote, as long as it is within `max_output_bytes` - beyond it the consumer gets
`ClaudeCodeOutputTooLarge` instead.

The call is an async generator, and the run is released when it is closed. Leaving the loop early,
or failing within it, does not close it - the generator, and with it the run, stays open until it is
finalized, though the deadline stops the process meanwhile. Close it explicitly, `ctx.closing(...)`
or `contextlib.aclosing(...)` do, as the example above does. Cancelling the consuming task while it
waits for the next chunk stops the run on its own.

What the tools left running is stopped with the run. The descendants of the process are recorded
before the interrupt, while the process still is their parent, and killed (`SIGKILL`, their own
process groups included) once it is gone - also the commands which run in sessions or process groups
of their own, which a signal to the group of the process never reaches, and the ones the interrupt
left without a parent. Every process the CLI starts also carries the marker `HAIWAY_SUBPROCESS` in
its environment, which is not a secret, and the processes carrying it are killed as well, i.e. a
`nohup` or a `setsid` command of the agent which was orphaned before the record. A command which
drops the marker is not found by it. On macOS the marker is read from the environment of each
process, which Apple system binaries (such as `/bin/sh` or `/bin/sleep`) do not reveal, and a
process which rewrote its arguments in place (as the process title of Node.js does) is missed, so
such a process which leaves the tree before any snapshot can outlive the run there. Run agents which
have `Bash` within a container or a disposable environment.

When the run delivered a successful result and only stopping the process, or what it left running,
fails, the call raises `ClaudeCodeUnavailable`. When the run failed - also by its result, such as
reaching the maximum of turns or an error of the API, which raises `ClaudeCodeErrored` - or was
cancelled already, the failure of the stop is only logged and recorded as the haiway event
`subprocess.stop_failed`.

## Output

The text of the agent is streamed as text parts, its blocks apart as paragraphs. Everything else is
reported as `ProcessingEvent`s, with details in their `meta`:

| Event                       | When                                                                                     | Meta                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `claude_code.tool_use`      | each tool use                                                                            | `tool`, `identifier`, `arguments` (JSON), `parent` for a subagent                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `claude_code.tool_result`   | each tool result, the content is the text of the result                                  | `identifier`, `failed`, `parent` for a subagent                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `claude_code.subagent_text` | text of a subagent (`--forward-subagent-text`)                                           | `parent`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `claude_code.reasoning`     | a thinking block, its text is the content                                                | `parent` for a subagent. With `stream_deltas` also its fragments as they are generated, with `delta` set - the complete block of streamed fragments is not repeated. Blocks with redacted or empty text are skipped                                                                                                                                                                                                                                                                                                                                                                                            |
| `claude_code.usage`         | each API request of the main agent, when its message is complete - subagents report none | `model`, `message_id`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `ttft_ms` when reported                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `claude_code.compaction`    | the context of the session was compacted                                                 | `trigger` (`auto` or `manual`), `pre_tokens`, `post_tokens` when reported                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `claude_code.retry`         | an API request failed and is retried                                                     | `attempt`, `max_retries`, `delay_ms`, `error_status` and `error` when reported                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `claude_code.rate_limit`    | Claude Code reports the rate limit state of a subscription                               | `status`, and `rate_limit_type`, `resets_at`, `utilization`, `overage_status` when reported                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `claude_code.result`        | at the end of a successful run                                                           | `session`, `turns`, `duration_ms`, `permission_denials` (their count), `denied_tools` (the names of the denied tools, never their input), the totals of all models `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `thinking_tokens`, `web_search_requests`, and `models` - the same per model name, with `cost_usd`, `context_window` and `max_output_tokens` when reported. When reported also `cost_usd` (the sum of the models), `stop_reason`, `ttft_ms`, `terminal_reason`, `session_cost_usd`, `session_duration_api_ms`, and `model` and `version` of the start of the run |
| `claude_code.failed`        | before a failed call raises                                                              | `error` (the type of the exception), `kind` for a `ClaudeCodeErrored` (`structured_output` for `ClaudeCodeStructuredOutputMissing`) - these two also with everything `claude_code.result` reports                                                                                                                                                                                                                                                                                                                                                                                                              |

The tokens and the cost of `claude_code.result`, `claude_code.failed` and `ClaudeCodeResult` are of
the call only - a call which resumes a session does not count its earlier calls again, those are
only within the cumulative `session_cost_usd` and `session_duration_api_ms` of the whole session.
They include what the subagents of the call consumed, which `claude_code.usage` does not report - it
reports only the API requests of the main agent which streamed a complete message, so it is a live
view, not a substitute for the totals. To report it, Claude Code always streams the fragments of the
messages, also without `stream_deltas`, and they count toward `max_output_bytes`.

The token usage of each model of a call is also recorded as usage metrics, with the tokens written
to the cache and the thinking tokens as reasoning tokens, and its cost as the
`agent.claude_code.cost` counter with the `model.provider`, `model.name` and
`claude_code.terminal_reason` attributes. They are recorded from the result of the run, a cancelled
call records none. What Claude Code reports about the start of the run - the `mcp_server_errors`
(configured servers which were skipped by its validation) and the `plugin_errors` - is available on
`ClaudeCodeStarted` and recorded with a warning. The descriptions of the errors can echo the
configuration which failed to load, the credential and the other secrets of the launch are redacted
from them.

A failed run raises a variant of `ClaudeCodeFailed`, while a run which can not start -
authentication, connectors, a missing `ClaudeCode` disposable - raises `ClaudeCodeUnavailable`
instead. Its variant `ClaudeCodeLoginUnusable` is raised for a run with a `ClaudeCodeLocalLogin`
once Claude Code reports it can not use the login - it is not logged in, the login expired and could
not be renewed, or the API rejected it - with the text of Claude Code as its reason, so logging in
again (`claude /login` as the user of the login) is what helps. Each variant of `ClaudeCodeFailed`
carries only what is known of its kind: `ClaudeCodeErrored` for an error the run reported - an API
failure, an exhausted limit - with its `failure` (`reason`, `kind`, `subtype`, `api_error_status`,
`api_error_type`, `terminal_reason`) and its variant `ClaudeCodeAuthenticationFailed` when the API
rejected the credential (HTTP 401 or `authentication_error`) - an API key or a token which was
revoked fails like that, `ClaudeCodeTimedOut`, `ClaudeCodeEnded` for a process which ended without a
result (`exit_code` and a redacted tail of the error output), `ClaudeCodeUnfinished` for an output
which ended without a result while no exit of the process is known - it kept running, or a custom
runner ended its stream (a redacted tail of the error output), `ClaudeCodeHandlerFailed` when the
permission handler failed (`error` is the type of its exception, see
[Permission handling](#permission-handling)), `ClaudeCodeStructuredOutputMissing` when a run with an
`output_schema` succeeded without its output (it is not a `ClaudeCodeErrored`, but the failure event
reports its `kind` as `structured_output` all the same)

- and `ClaudeCodeOutputTooLarge` (the standard output of the run exceeded `max_output_bytes`, as a
    whole or in a single line). All have the `session_id` when the run reported one. See
    [Input](#input) for the accepted input.

`ClaudeCodeErrored.kind` (a `ClaudeCodeErrorKind`) tells what failed, derived once from what Claude
Code reported:

| Kind                | Reported as                                              |
| ------------------- | -------------------------------------------------------- |
| `authentication`    | HTTP 401 or the API error `authentication_error`         |
| `rate_limit`        | HTTP 429 or the API error `rate_limit_error`             |
| `overloaded`        | HTTP 529 or the API error `overloaded_error`             |
| `context_overflow`  | the terminal reason `prompt_too_long`                    |
| `max_turns`         | the result subtype `error_max_turns`                     |
| `max_budget`        | the result subtype `error_max_budget_usd`                |
| `structured_output` | the result subtype `error_max_structured_output_retries` |
| `other`             | anything else                                            |

Before a `ClaudeCodeException` is raised by the call, the failure is recorded (`claude_code.failed`)
and yielded as the `ProcessingEvent` `claude_code.failed`. A call which is closed while its cleanup
fails raises the failure without the event.

### Structured output

`output_schema` makes Claude Code return an object matching a JSON Schema. The agent then yields it
as one `ArtifactContent` of the category `claude_code.structured_output`, before the
`claude_code.result` event, and a run which succeeds without it fails with
`ClaudeCodeStructuredOutputMissing` (the failure event has the `kind` `structured_output`), and one
which exhausts the retries of Claude Code with `ClaudeCodeErrored` of the kind `structured_output`.
The schema has to describe an object (`"type": "object"`), which is checked when the configuration
is created. Draive does not check that it is a valid JSON Schema otherwise: an invalid one surfaces
when the process fails to start.

```python
from draive import ArtifactContent, ctx
from draive.claude import ClaudeCode, ClaudeCodeConfig, claude_code_agent

async with ctx.scope(
    "extraction",
    ClaudeCodeConfig(
        output_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "tags"],
        },
    ),
    disposables=(ClaudeCode(),),
):
    agent = claude_code_agent("extractor", instructions="Extract the title and the tags.")
    async with ctx.closing(agent.call(input="Draive is a framework for Gen-AI apps.")) as stream:
        async for chunk in stream:
            if (
                isinstance(chunk, ArtifactContent)
                and chunk.category == "claude_code.structured_output"
            ):
                print(chunk.get_str("title"), chunk.artifact["tags"])
```

## Input

The message of a call is built of these parts, anything else - and a message without nonblank text,
an image or a document - is refused with a `ValueError` before the process starts. Text which is
empty or whitespace only does not make a message on its own, it needs a nonblank text, an image or a
document:

| Part                                                         | Sent as                                   |
| ------------------------------------------------------------ | ----------------------------------------- |
| `TextContent`                                                | text                                      |
| `ResourceContent` of PNG, JPEG, GIF or WebP                  | image, inline                             |
| `ResourceContent` of `application/pdf`                       | document, inline                          |
| `ResourceContent` of `text/plain` (UTF-8)                    | text document, inline                     |
| `ResourceReference` of PNG, JPEG, GIF or WebP, `http(s)` URI | image, fetched by the API from its URL    |
| `ResourceReference` of `application/pdf` with `http(s)` URI  | document, fetched by the API from its URL |
| hidden `ArtifactContent`                                     | left out                                  |

A reference is accepted with an `http` or `https` URI only, any other scheme - `file://` included -
is refused: the content of a message never makes the agent read a local file. The API fetches the
URL, the agent does not. Media types are compared without parameters and case, images of any other
type are refused with a `ValueError`. Inline blocks reach the API with the normalized media type.

## Context and memory

Claude Code manages its own context and compacts it when it grows. `compaction` tunes that:
`ClaudeCodeAutoCompaction(percent=, window=)` lowers the point of compaction,
`ClaudeCodeNoCompaction()` turns it off. What stays between calls is the `sessions` of the agent.
Without them every call is a fresh session and nothing is kept.

With `ClaudeCodeSessions` the session of each thread is kept in the state directory and resumed by
its next call, with the whole context Claude Code had - tool use, compaction and prompt caching
included. The session of an interrupted run is resumed too.

Every session - an agent and its thread - runs within directories of its own, under
`<state_directory>/runs/<session key>/`: `home`, `claude` (the configuration directory with the
transcripts), `tmp` and `workspace` (the working directory unless `directory` is configured), all
accessible only by their owner. Nothing is shared between threads or agents, so what a run leaves in
its home, temporary or working directory is not placed within another thread's. The sessions run as
one user though: the isolation between them holds for the file tools and for `Bash` within the
default `ClaudeCodeSandbox`, which denies reading `<state_directory>/runs` except for the root of
the session. Runs which are not of that state directory - runs without a session and the ones of
another state directory - do not deny it: a state directory within the home is hidden from their
`Bash` with the home, one outside of it, and the transcripts of its sessions with it, stays readable
to them unless it is listed in their `denied_reads`. With `ClaudeCodeNoSandbox` a `Bash` command can
read every session of the state directory. A configured `directory` is yours and shared by every run
which uses it. The state directory itself is not changed by draive, a call records the
`claude_code.state_directory_open` attribute when it is accessible by its group or others. The
session key is `ClaudeCodeSessions.identifier(agent_uri, thread)`.

Calls of the same session wait for each other - an exclusive `flock` of
`<state_directory>/runs/<session key>.lock` is held for the whole call, the wait counts into
`timeout`. Calls of other sessions run concurrently. The lock works between processes sharing the
state directory, which has to be on a filesystem with a working `flock` - not NFS. A call which runs
the same agent in the same thread from within a run, i.e. a tool delegating to it, waits for the
lock of its own caller until `timeout`.

```python
coder = claude_code_agent("coder", sessions=ClaudeCodeSessions(state_directory="/var/lib/agent"))
```

The state directory has to be stable and persistent, as the sessions are files of Claude Code under
it. With several replicas a thread has to run where its directory is, or the directory has to be on
a shared, persistent volume. Injecting an arbitrary history into a session is not possible with
Claude Code. Draive reports the size of the context only when it is compacted (`pre_tokens` and
`post_tokens` of `claude_code.compaction`), not how much of it is used continuously.

### Managing sessions

Beside the root of every session lies its record, `<state_directory>/runs/<session key>.json`, which
a run writes under the lock of the session once Claude Code reports its session - a run which fails
before that leaves no record, and `threads()` lists only sessions which reached it. It holds the
`agent_uri` and the `thread` it belongs to, and `created` and `updated` times (ISO 8601, UTC) - the
first is kept, the second is refreshed by every run. It is outside of the root, so the sandbox which
hides `runs` hides it as well. A record is trusted only when its identifier matches its own file
name, any other is skipped with a warning - sessions stored before records existed are not listed. A
missing record or directory is empty or nothing, any other failure of the storage - a record which
can not be read, a lock the filesystem refuses - is `ClaudeCodeUnavailable`.

`ClaudeCodeSessions` lists, deletes and forks the sessions of its state directory, the same calls in
a process other than the one running the agents:

```python
from uuid import UUID

from draive import ctx
from draive.claude import ClaudeCode, ClaudeCodeSessions, claude_code_agent

sessions = ClaudeCodeSessions(state_directory="/var/lib/agent")
coder = claude_code_agent("coder", sessions=sessions)


async def manage(thread: UUID) -> None:
    async with ctx.scope("manage", disposables=(ClaudeCode(),)):
        # the threads of an agent, the most recently updated first
        for info in await sessions.threads(coder.identity.uri):
            print(info.thread, info.updated)

        # the copy continues where the thread is and diverges from there
        fork = await sessions.fork(coder.identity.uri, thread)
        async for chunk in coder.call(thread=fork.thread, input="Try another approach"):
            print(chunk)

        await sessions.delete(coder.identity.uri, thread)
```

- `threads(agent_uri=None)` reads the records without taking any lock, so a session being created or
    deleted may be missing or still listed.
- `delete(agent_uri, thread)` waits for the lock of the session - `ClaudeCodeSessionBusy` after
    `timeout` (30 seconds, finite and never negative - `ValueError` otherwise, a lock which is free
    is taken also with `0`) - removes the root, then the record, then the lock file. Deleting what
    does not exist does nothing, and a call which waited for the lock meanwhile starts a new
    session. A configured `directory` is never removed.
- `fork(agent_uri, thread, into=None)` takes the locks of both sessions and copies the root - the
    managed workspace, the home and the configuration with the transcript - to a temporary directory
    beside it, renames it to the new thread (the identifier of the session is a part of its project
    directory, `session-env` and the transcript, where only the `sessionId` and the `cwd` of the
    records are rewritten, the history in them is kept as it is), and writes the record last, so a
    fork is complete or absent. `into` is the identifier of the new thread, a random one by default.
    `ClaudeCodeSessionMissing` is raised when the thread has no record or no transcript,
    `ClaudeCodeSessionExists` when the new thread has a record or a root already. Sockets and pipes
    are not copied, and what the agent made unreadable in the source is made accessible to its owner
    to be copied. The call cleans up after itself: the copy of a failed or cancelled fork and the
    lock files it made for sessions which do not exist are removed, and the temporaries of processes
    which were killed (`.fork-<pid>-*`, `.record-<pid>-*`) are swept by the next fork or delete. A
    configuration directory or its `projects` which is a link is refused. A call cancelled after the
    fork was committed still raises `CancelledError` - pass `into` to know the thread of the copy
    then.

A fork is a snapshot of the managed workspace. A configured `directory` is shared between the
threads and never copied, what one writes the other sees. Absolute paths and symbolic links inside
of a copied workspace - virtual environments, scripts with a shebang - still point at the root of
the source, and dangle once it is deleted. A fork depends on how Claude Code stores its sessions on
disk (`projects/<project>/<session id>.jsonl` with the identifier inside), which was verified for
Claude Code 2.1.335 (`tests/test_claude_sessions_live.py`); a session that its next run does not
find fails that run, and the fork fails with `ClaudeCodeUnavailable` when the transcript could not
be moved. Storage failures are `ClaudeCodeUnavailable`.

### Sessions with your own identifiers

An application which keeps its own session identifiers runs Claude Code through the low-level API
instead of `claude_code_agent`. `ClaudeCodeSessions.opened(identifier)` prepares the root of the
session within the state directory (`<state_directory>/runs/<identifier>`, owned by the user only)
and holds its lock until the context exits, so calls of the same session wait for each other, also
across processes. The identifier has to be a UUID, `ValueError` otherwise. `timeout` bounds the wait
for the lock and raises `ClaudeCodeSessionBusy` when it expires, without it the wait is not bounded.
No record is written, records belong to the sessions of agent threads - `threads()` does not list
these ones. `has_session(identifier)` tells whether Claude Code stored a transcript of the session,
also of a run which was interrupted or failed: such a session is resumed, it can not be started
again.

```python
from uuid import uuid4

from haiway import Missing

from draive import ctx
from draive.claude import (
    ClaudeCode,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    ClaudeCodeNewSession,
    ClaudeCodeResumedSession,
    ClaudeCodeRunner,
    ClaudeCodeSessions,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.workspace import ClaudeCodeWorkspace

sessions = ClaudeCodeSessions(state_directory="/var/lib/agent")
config = ClaudeCodeConfig(tools=("Read", "Bash"))
# the rules allowed when `allowed_tools` is not set, extended with an own one
config = config.updating(allowed_tools=(*config.default_allowed_tools, "Bash(git status:*)"))


async def run(identifier: str, text: str) -> None:
    async with ctx.scope("session", disposables=(ClaudeCode(),)):
        runner = ctx.state(ClaudeCodeRunner)
        credential = runner.credential
        async with (
            sessions.opened(identifier, timeout=30) as root,
            # a local login is reached in its own store, so the workspace is prepared with it
            ClaudeCodeWorkspace.prepare(
                config,
                root,
                login=credential if isinstance(credential, ClaudeCodeLocalLogin) else None,
            ) as workspace,
        ):
            launch = ClaudeCodeLaunch.of(
                config,
                binary=runner.binary,
                prompt=({"type": "text", "text": text},),
                workspace=workspace,
                session=(
                    ClaudeCodeResumedSession(identifier=identifier)
                    if await sessions.has_session(identifier)
                    else ClaudeCodeNewSession(identifier=identifier)
                ),
                credential=credential,
                base_url=None if runner.base_url is Missing else runner.base_url,
            ).updating(handling=runner.handling)
            async for event in runner.running(launch):
                print(event)


await run(str(uuid4()), "Hello")
```

`ClaudeCodeConfig.default_allowed_tools` returns the permission rules a run allows when
`allowed_tools` is not set - every file tool of `tools` scoped to the working and the additional
directories, other tools as they are - without a workspace, so an application can extend them rather
than replace them.

## Telemetry

Claude Code exports OpenTelemetry - metrics, events and, as a beta, traces. Set `telemetry` to send
them to the collector used by the rest of the application. A run continues the trace of the agent
which called it, so its spans nest under the span of the agent.

```python
from draive.claude import ClaudeCodeConfig, ClaudeCodeTelemetry

ClaudeCodeConfig(
    telemetry=ClaudeCodeTelemetry.from_env(  # OTEL_EXPORTER_OTLP_* of the process
        signals={"metrics", "logs", "traces"},
    ),
)
```

`signals` choose what is exported - metrics and events by default, traces are a beta of Claude Code.
At least one is required. Prompts, tool details and tool content are not exported unless
`log_prompts`, `log_tool_details` and `log_tool_content` are set. Exports are short-lived like the
runs, so `export_interval_ms` is short by default. The result of each run is also recorded by draive
itself - the token usage as the usual `model.*` metrics (provider `claude_code`) and the cost as
`agent.claude_code.cost`.

## Testing

`ClaudeCodeRunner` is the installed capability, replace its `running` to fake the process (a runner
made with a `ClaudeCodeLocalLogin` credential still points each run of `claude_code_agent` at the
login of the user, so leave the credential out in tests):

```python
from draive.claude import ClaudeCodeResult, ClaudeCodeRunner, ClaudeCodeSuccess, ClaudeCodeText

async def running(launch):  # a ClaudeCodeLaunch, its `workspace` is a ClaudeCodeWorkspace
    yield ClaudeCodeText(text="fixed")
    yield ClaudeCodeResult(session_id="s", outcome=ClaudeCodeSuccess(text="fixed"))


async with ctx.scope("test", ClaudeCodeRunner(binary="/fake", running=running)):
    ...
```

### Live tests

The opt-in live tests run the real `claude` executable and need to run outside another restrictive
sandbox:

```bash
DRAIVE_CLAUDE_SMOKE=1 uv run --frozen pytest -q tests/test_claude_sandbox_live.py
```

`tests/test_claude_local_login_live.py` runs fake local logins (a throwaway keychain on macOS) with
connections to anything but the stub refused. `tests/test_claude_sandbox_live.py` also covers the
home of commands and the private home of the process. `tests/test_claude_sessions_live.py` forks and
deletes sessions of real runs, and checks that the forks share their history until they diverge.
`tests/test_claude_toolchains_live.py` runs the recipes of
[Developer tools in the sandbox](#developer-tools-in-the-sandbox) against real registries and
GitHub, so it needs `DRAIVE_TOOLCHAINS_SMOKE=1` as well. `DRAIVE_TOOLCHAINS_GITLAB_HOST=<host>` adds
the `glab` check against that host:

```bash
DRAIVE_CLAUDE_SMOKE=1 DRAIVE_TOOLCHAINS_SMOKE=1 uv run --frozen pytest -q tests/test_claude_toolchains_live.py
```
