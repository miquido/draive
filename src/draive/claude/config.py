import re
from collections.abc import Iterable, Mapping, Sequence, Set
from os.path import isabs
from typing import Annotated, Final, Literal, Self, final

from haiway import (
    BasicValue,
    Configuration,
    Default,
    DefaultFactory,
    Missing,
    Sensitive,
    State,
    Verifier,
    getenv_str,
)

from draive.claude._rules import scoped_tools
from draive.claude._validation import (
    positive_integer,
    positive_number,
    unless_missing,
)
from draive.skills import Skill

__all__ = (
    "ClaudeCodeAccountConnectors",
    "ClaudeCodeAdditionalClaudeMd",
    "ClaudeCodeAllConnectors",
    "ClaudeCodeAllowedConnectors",
    "ClaudeCodeAutoCompaction",
    "ClaudeCodeClaudeMd",
    "ClaudeCodeCompaction",
    "ClaudeCodeConfig",
    "ClaudeCodeConnectors",
    "ClaudeCodeConnectorsAt",
    "ClaudeCodeLoadAdditionalClaudeMd",
    "ClaudeCodeNoClaudeMd",
    "ClaudeCodeNoCompaction",
    "ClaudeCodeNoConnectors",
    "ClaudeCodeNoSandbox",
    "ClaudeCodeProjectClaudeMd",
    "ClaudeCodeSandbox",
    "ClaudeCodeSandboxing",
    "ClaudeCodeSkipAdditionalClaudeMd",
    "ClaudeCodeTelemetry",
)

_RESERVED_ENV_PREFIXES: Final[tuple[str, ...]] = ("CLAUDE", "ANTHROPIC_", "DISABLE_", "OTEL_")
_RESERVED_ENV_NAMES: Final[tuple[str, ...]] = (
    "HOME",
    "TMPDIR",
    "TRACEPARENT",
    "TRACESTATE",
    "DO_NOT_TRACK",
    "NODE_OPTIONS",
    "MCP_CONNECTION_NONBLOCKING",
    # haiway finds what a run left running by this marker on Linux, where alone its marker names
    # it - a configured value would replace it in the commands, an inherited name removes it
    "HAIWAY_SUBPROCESS",
)
# settings which run commands of the host or take the credentials over, the credential of draive
# is the only one of a run
_RESERVED_SETTINGS: Final[tuple[str, ...]] = (
    "apiKeyHelper",
    "awsAuthRefresh",
    "awsCredentialExport",
    "gcpAuthRefresh",
    "otelHeadersHelper",
    "proxyAuthHelper",
    "forceLoginMethod",
    "forceLoginOrgUUID",
    "statusLine",
    "fileSuggestion",
    "hooks",
)
_CONNECTOR_PREFIX: Final[str] = "claude.ai "
# settings which are lists, merged with the ones derived from the configuration
_MERGED_SETTINGS: Final[tuple[str, ...]] = (
    "claudeMdExcludes",
    "allowedMcpServers",
    "deniedMcpServers",
)
_MAXIMAL_PERCENT: Final[int] = 100
_MINIMAL_COMPACTION_WINDOW: Final[int] = 100_000


def _settings(
    value: Mapping[str, BasicValue],
) -> Mapping[str, BasicValue]:
    for key in _RESERVED_SETTINGS:
        if key in value:
            raise ValueError(f"Setting '{key}' is reserved")

    if "model" in value:
        raise ValueError("Setting 'model' is reserved, use 'model' of the configuration")

    if "verbose" in value:
        raise ValueError("Setting 'verbose' is reserved, a run is always verbose")

    for key in _MERGED_SETTINGS:
        configured: BasicValue | Missing = value.get(key, Missing)
        if configured is not Missing and (
            not isinstance(configured, Sequence) or isinstance(configured, str | bytes)
        ):
            raise ValueError(f"Setting '{key}' has to be a list")

    excludes: BasicValue | Missing = value.get("claudeMdExcludes", Missing)
    if isinstance(excludes, Sequence) and not all(isinstance(pattern, str) for pattern in excludes):
        raise ValueError("Setting 'claudeMdExcludes' has to be a list of patterns")

    if "enabledPlugins" in value:
        plugins: BasicValue = value["enabledPlugins"]
        if not isinstance(plugins, Mapping) or not all(
            isinstance(enabled, bool) for enabled in plugins.values()
        ):
            raise ValueError("Setting 'enabledPlugins' has to be a mapping of names to booleans")

    _verified_permissions(value)

    _verified_sandbox(value)

    _unreserved_settings_environment(value)

    return value


def _http_servers(
    value: Mapping[str, Mapping[str, BasicValue]],
) -> Mapping[str, Mapping[str, BasicValue]]:
    for name, server in value.items():
        if "command" in server or server.get("type", "stdio") == "stdio":
            raise ValueError(
                f"MCP server '{name}' is not supported, only HTTP entries "
                '({"type": "http", "url": ...}) are'
            )

    return value


def _verified_sandbox(
    value: Mapping[str, BasicValue],
) -> None:
    sandbox: BasicValue | Missing = value.get("sandbox", Missing)
    if sandbox is not Missing and not isinstance(sandbox, Mapping):
        raise ValueError("Setting 'sandbox' has to be a mapping")

    if isinstance(sandbox, Mapping):
        filesystem: BasicValue | Missing = sandbox.get("filesystem", Missing)
        if filesystem is not Missing and not isinstance(filesystem, Mapping):
            raise ValueError("Setting 'sandbox.filesystem' has to be a mapping")

        if isinstance(filesystem, Mapping):
            for key in ("allowRead", "denyRead", "allowWrite", "denyWrite"):
                paths: BasicValue | Missing = filesystem.get(key, Missing)
                if paths is Missing:
                    continue

                if (
                    not isinstance(paths, Sequence)
                    or isinstance(paths, str | bytes)
                    or not all(isinstance(path, str) and isabs(path) for path in paths)
                ):
                    raise ValueError(
                        f"Setting 'sandbox.filesystem.{key}' has to be a list of absolute paths"
                    )


def _verified_permissions(
    value: Mapping[str, BasicValue],
) -> None:
    permissions: BasicValue | Missing = value.get("permissions", Missing)
    if permissions is Missing:
        return

    if not isinstance(permissions, Mapping):
        raise ValueError("Setting 'permissions' has to be a mapping")

    if "defaultMode" in permissions:
        raise ValueError("Setting 'permissions.defaultMode' is reserved, use 'permission_mode'")

    for key in ("allow", "deny", "additionalDirectories"):
        rules: BasicValue | Missing = permissions.get(key, Missing)
        if rules is not Missing and (
            not isinstance(rules, Sequence)
            or isinstance(rules, str | bytes)
            or not all(isinstance(rule, str) for rule in rules)
        ):
            raise ValueError(f"Setting 'permissions.{key}' has to be a list of rules")

        if key == "additionalDirectories" and rules is not Missing:
            for directory in rules:
                if isinstance(directory, str):
                    _absolute(directory)


def _unreserved_settings_environment(
    value: Mapping[str, BasicValue],
) -> None:
    # the environment of the settings reaches the process as well as `env` of the configuration
    environment: BasicValue | Missing = value.get("env", Missing)
    if environment is not Missing:
        if not isinstance(environment, Mapping) or not all(
            isinstance(item, str) for item in environment.values()
        ):
            raise ValueError("Setting 'env' has to be a mapping of names to strings")

        _unreserved_names(environment)


def _object_schema(
    value: Mapping[str, BasicValue],
) -> Mapping[str, BasicValue]:
    if value.get("type") != "object":
        raise ValueError("Output schema has to be a JSON Schema of an object")

    return value


def _percent(
    value: int,
) -> int:
    if not 1 <= value <= _MAXIMAL_PERCENT:
        raise ValueError(f"Percent has to be between 1 and {_MAXIMAL_PERCENT}")

    return value


def _compaction_window(
    value: int,
) -> int:
    if value < _MINIMAL_COMPACTION_WINDOW:
        raise ValueError(f"Window has to be at least {_MINIMAL_COMPACTION_WINDOW} tokens")

    return value


def _absolute(
    value: str,
) -> str:
    if not isabs(value):
        raise ValueError(f"Directory '{value}' has to be absolute")

    return value


def _absolute_directories(
    value: Sequence[str],
) -> Sequence[str]:
    for directory in value:
        _absolute(directory)

    return value


def _unreserved_names[Names: Iterable[str]](
    value: Names,
) -> Names:
    for name in value:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise ValueError("Environment variable names have to be shell identifiers")

        if name in _RESERVED_ENV_NAMES or name.startswith(_RESERVED_ENV_PREFIXES):
            raise ValueError(f"Environment variable '{name}' is reserved")

    return value


def _connector_names(
    value: Sequence[str],
) -> Sequence[str]:
    for name in value:
        if name.startswith(_CONNECTOR_PREFIX):
            raise ValueError(
                f"Connector '{name}' is named by its display name without '{_CONNECTOR_PREFIX}'"
            )

    return value


def _not_empty_urls(
    value: Sequence[str],
) -> Sequence[str]:
    if not value:
        raise ValueError("Allowed connectors need at least one URL pattern")

    return value


def _signals(
    value: Set[Literal["metrics", "logs", "traces"]],
) -> Set[Literal["metrics", "logs", "traces"]]:
    if not value:
        raise ValueError("Telemetry needs at least one signal to export")

    return value


def _protocol(
    value: str | None,
    /,
) -> Literal["grpc", "http/protobuf", "http/json"]:
    match value:
        case None | "":
            return "grpc"

        case "grpc" | "http/protobuf" | "http/json":
            return value

        case _:
            raise ValueError(f"Unsupported OTLP protocol '{value}'")


@final
class ClaudeCodeAutoCompaction(State, serializable=True):
    """Claude Code compacts the context of a session when it grows.

    Attributes
    ----------
    percent
        Share of the context window in percent which triggers compaction, lower than default.
    window
        Context window in tokens used to compute when to compact, at least 100000.
    """

    percent: Annotated[int | Missing, Verifier(unless_missing(_percent))] = DefaultFactory(
        lambda: Missing
    )
    window: Annotated[int | Missing, Verifier(unless_missing(_compaction_window))] = DefaultFactory(
        lambda: Missing
    )
    type: Literal["auto"] = "auto"


@final
class ClaudeCodeNoCompaction(State, serializable=True):
    """Claude Code does not compact the context of a session."""

    type: Literal["none"] = "none"


type ClaudeCodeCompaction = ClaudeCodeAutoCompaction | ClaudeCodeNoCompaction


@final
class ClaudeCodeNoConnectors(State, serializable=True):
    """Runs do not use the connectors of the claude.ai account, only the configured MCP servers."""

    type: Literal["none"] = "none"


@final
class ClaudeCodeAllConnectors(State, serializable=True):
    """Every connector of the account is loaded, besides the excluded ones."""

    type: Literal["all"] = "all"


@final
class ClaudeCodeConnectorsAt(State, serializable=True):
    """Only the connectors at the given URLs are loaded.

    A connector can not be allowed by its name - Claude Code then drops every connector, as their
    names never match the allowed ones.

    Attributes
    ----------
    urls
        URL patterns (``*`` matches any text) of the allowed connectors, i.e.
        ``https://mcp.slack.com/*``. Sent as ``allowedMcpServers`` entries by ``serverUrl``, at
        least one.
    """

    urls: Annotated[Sequence[str], Verifier(_not_empty_urls)]
    type: Literal["at"] = "at"


type ClaudeCodeAllowedConnectors = ClaudeCodeAllConnectors | ClaudeCodeConnectorsAt


@final
class ClaudeCodeAccountConnectors(State, serializable=True):
    """Runs use the connectors of the claude.ai account - its cloud MCP servers.

    Connectors are fetched at the start of every run and their tools are named
    ``mcp__claude_ai_<Name>__<tool>``, allow them with ``allowed_tools`` of the configuration -
    nothing allows them otherwise. They need a credential declaring the ``user:mcp_servers``
    scope, which is only a ``ClaudeCodeLocalLogin``. MCP servers of the configuration are still
    loaded.

    Attributes
    ----------
    wait
        Whether Claude Code waits (for a limited time, which it caps) for the connectors to
        connect before the model starts. Without it the tools of connectors which are not
        connected yet are not seen by the model.
    excluded
        Display names of connectors which are not loaded, as the account shows them (``Slack``,
        not ``claude_ai_Slack`` nor ``claude.ai Slack``, which would exclude nothing). Sent as
        ``deniedMcpServers`` entries by the name ``claude.ai <name>``, which is the only name
        Claude Code matches connectors by.
    excluded_urls
        URL patterns (``*`` matches any text) of connectors which are not loaded, i.e.
        ``https://mcp.atlassian.com/*``. Sent as ``deniedMcpServers`` entries by ``serverUrl``.
    allowed
        Which connectors are loaded - all of them, or only the ones at the given URLs. An allowlist
        keeps only the connectors matching it and the servers of ``mcp_servers`` of the
        configuration (allowed by their names automatically, which have to be made of letters,
        digits, ``_`` and ``-``), and drops every other MCP server - the ones brought by plugins
        and subagents too. Entries of ``allowedMcpServers`` and ``deniedMcpServers`` within
        ``settings`` of the configuration are added to the ones derived here.

    Connectors removed by the filters are not reported by Claude Code at all, they are not among the
    unavailable or failed ones. Claude Code prints a warning for every one of them, it is harmless.
    """

    wait: bool = True
    excluded: Annotated[Sequence[str], Verifier(_connector_names)] = ()
    excluded_urls: Sequence[str] = ()
    allowed: ClaudeCodeAllowedConnectors = ClaudeCodeAllConnectors()
    type: Literal["account"] = "account"


type ClaudeCodeConnectors = ClaudeCodeNoConnectors | ClaudeCodeAccountConnectors


@final
class ClaudeCodeNoClaudeMd(State, serializable=True):
    """Runs load no ``CLAUDE.md`` at all - not the one of the working directory, nor the user's."""

    type: Literal["none"] = "none"


@final
class ClaudeCodeLoadAdditionalClaudeMd(State, serializable=True):
    """The ``CLAUDE.md`` of every additional directory is loaded as well."""

    type: Literal["load"] = "load"


@final
class ClaudeCodeSkipAdditionalClaudeMd(State, serializable=True):
    """The ``CLAUDE.md`` of the additional directories is not loaded, only the working one."""

    type: Literal["skip"] = "skip"


type ClaudeCodeAdditionalClaudeMd = (
    ClaudeCodeLoadAdditionalClaudeMd | ClaudeCodeSkipAdditionalClaudeMd
)


@final
class ClaudeCodeProjectClaudeMd(State, serializable=True):
    """Runs load the ``CLAUDE.md`` of the working directory, without loading its settings.

    Loads ``<directory>/CLAUDE.md`` and ``<directory>/.claude/CLAUDE.md`` - the working directory
    is passed as an additional one with ``CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD`` set, which
    makes Claude Code read the files of additional directories. Nothing of ``.claude/settings.json``
    of the directory is applied, so its hooks and MCP servers stay off, unlike with
    ``setting_sources=("project",)``.

    Not loaded: the ``CLAUDE.md`` of the directories above the working one, ``CLAUDE.local.md``,
    the user's memory and files nested in subdirectories (not even once the agent reads a file of
    one). The working directory is the ``directory`` of the configuration, which is required - a
    temporary one has no files, and a run without it fails with ``ClaudeCodeUnavailable``. It is
    not added twice when it is among the additional directories, and the permissions of the file
    tools stay what they are without this. Directories are compared as given, not resolved - pass
    real paths, a symlink to the working directory is added again.

    Attributes
    ----------
    additional_directories
        Whether the ``CLAUDE.md`` of the additional directories is loaded as well. Claude Code
        loads the files of every additional directory with this enabled, so they are excluded
        by default - ``claudeMdExcludes`` of the settings lists each additional directory's
        ``CLAUDE.md`` and ``.claude/CLAUDE.md`` by their absolute paths. Escaping glob characters
        within those is not verified, so a run with a directory containing ``*?[]{}`` fails with
        ``ClaudeCodeUnavailable`` instead of loading its file. Whether ``.claude/rules/*.md`` or
        ``CLAUDE.local.md`` of additional directories load as well is not verified either.
        Entries of ``claudeMdExcludes`` within ``settings`` of the configuration are added to
        them.
    """

    additional_directories: ClaudeCodeAdditionalClaudeMd = ClaudeCodeSkipAdditionalClaudeMd()
    type: Literal["project"] = "project"


type ClaudeCodeClaudeMd = ClaudeCodeNoClaudeMd | ClaudeCodeProjectClaudeMd


@final
class ClaudeCodeSandbox(State, serializable=True):
    """Claude Code runs the commands of ``Bash`` within its sandbox.

    Commands are confined to the working and the additional directories and a home of their own,
    which caches and tool configuration go to - writes anywhere else are refused by the operating
    system. That home is separate from the private home of the process, which the CLI, its hooks,
    MCP servers and git use outside of the sandbox and commands can not write. Reads outside
    the OS runtime paths and explicit directories are refused. This includes the user home,
    local login and other runs. The readable directories of the run are the working and additional
    directories, the
    private home, configuration and temporary ones, and ``allowed_reads``. Whatever a command needs
    within the home, i.e. a toolchain, has to be listed there. The commands themselves are allowed
    by the permission rules of ``allowed_tools``, i.e. ``Bash(git:*)`` - the sandbox confines what
    they touch. Network is blocked unless ``allowed_domains`` are given. Without any field set the
    sandbox is minimal and restrictive.

    Attributes
    ----------
    allowed_writes
        Absolute paths writable in addition to the working and the additional directories and the
        home of the commands.
    denied_writes
        Absolute paths which are not writable.
    denied_reads
        Absolute paths which are not readable, reads of them are refused by permission rules too.
    allowed_reads
        Absolute paths readable in addition to the workspace and mandatory runtime paths.
    excluded_commands
        Command patterns in the syntax of ``Bash`` permission rules, i.e. ``docker:*``, which run
        outside of the sandbox. It is a convenience and not a security boundary - these commands
        still need to be allowed by the permission rules.
    allowed_domains
        Domains reachable by sandboxed commands, wildcards like ``*.example.com`` are supported.
        Network is blocked unless the domains are given.
    denied_domains
        Domains which are not reachable, even when allowed by a wildcard of ``allowed_domains``.
    """

    type: Literal["sandbox"] = "sandbox"
    allowed_writes: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    denied_writes: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    denied_reads: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    allowed_reads: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    excluded_commands: Sequence[str] = ()
    allowed_domains: Sequence[str] = ()
    denied_domains: Sequence[str] = ()


@final
class ClaudeCodeNoSandbox(State, serializable=True):
    """Claude Code runs the commands of ``Bash`` without a sandbox.

    Use it within a container which isolates the run already.
    """

    type: Literal["none"] = "none"


type ClaudeCodeSandboxing = ClaudeCodeSandbox | ClaudeCodeNoSandbox


@final
class ClaudeCodeTelemetry(State, serializable=True):
    """OpenTelemetry export of Claude Code, to the system collecting the telemetry of draive.

    Claude Code exports its metrics, events and - as a beta - traces over OTLP. A run continues the
    trace of the agent executing it, so everything lands under the span of the agent within the
    same trace.

    Attributes
    ----------
    endpoint
        OTLP collector endpoint, Claude Code defaults to a local collector without it.
    protocol
        OTLP protocol, ``grpc`` matches the exporters draive configures.
    headers
        OTLP headers as ``key=value`` pairs separated with commas, i.e. credentials.
    signals
        What is exported: ``metrics`` (``claude_code.token.usage``, ``claude_code.cost.usage``,
        ...), ``logs`` - the events (``claude_code.api_request``, ...) - and ``traces``, a beta of
        Claude Code (``claude_code.interaction``, ...).
    export_interval_ms
        Export interval of all signals, short as runs end before the defaults of Claude Code.
    resource_attributes
        Resource attributes of everything exported by the run, ``service.name`` is
        ``claude-code`` unless given.
    log_prompts
        Include the content of prompts and assistant responses.
    log_tool_details
        Include tool arguments such as commands and file paths.
    log_tool_content
        Include tool inputs and outputs on trace spans.
    propagate_trace
        Continue the trace of the executing agent, through ``TRACEPARENT``.
    """

    @classmethod
    def from_env(
        cls,
        **fields: object,
    ) -> Self:
        """Prepare telemetry using the standard ``OTEL_EXPORTER_OTLP_*`` environment variables.

        Parameters
        ----------
        **fields
            Any other field of the telemetry.

        Returns
        -------
        Self
            Telemetry exporting to the collector the process itself is configured with.
        """
        return cls(
            endpoint=getenv_str("OTEL_EXPORTER_OTLP_ENDPOINT") or Missing,
            protocol=_protocol(getenv_str("OTEL_EXPORTER_OTLP_PROTOCOL")),
            headers=getenv_str("OTEL_EXPORTER_OTLP_HEADERS") or Missing,
        ).updating(**fields)

    endpoint: str | Missing = Missing
    protocol: Literal["grpc", "http/protobuf", "http/json"] = "grpc"
    headers: Annotated[str | Missing, Sensitive()] = Missing
    signals: Annotated[Set[Literal["metrics", "logs", "traces"]], Verifier(_signals)] = frozenset(
        ("metrics", "logs")
    )
    export_interval_ms: Annotated[int, Verifier(positive_integer)] = 2000
    resource_attributes: Mapping[str, str] = Default(factory=dict[str, str])
    log_prompts: bool = False
    log_tool_details: bool = False
    log_tool_content: bool = False
    propagate_trace: bool = True


@final
class ClaudeCodeConfig(Configuration):
    """Configuration of Claude Code runs.

    Runs are isolated by default - no user, project or local settings, no auto memory,
    plugins or skills of the installation, only what is configured here. Claude Code has
    no built-in tools unless they are configured.

    Attributes
    ----------
    model
        Model alias (``sonnet``, ``opus``, ``haiku``) or a full model name.
    effort
        Reasoning effort, the default of the model when not set.
    permission_mode
        ``default`` asks the permission handler of ``ClaudeCode`` for everything which is not
        allowed, ``dontAsk`` denies everything which is not allowed without asking,
        ``acceptEdits`` also accepts file edits, ``plan`` only plans, ``bypassPermissions``
        allows every tool - use it only within an environment which is safe to be modified,
        ``auto`` lets a model classifier approve or deny what the rules do not decide.
    tools
        Built-in tools available to Claude Code, none when empty.
    allowed_tools
        Tools allowed without a permission, rules such as ``Bash(git status:*)`` narrow a tool
        down. When not set the available ``tools`` are allowed, the ones working with files
        (``Read``, ``Grep``, ``Glob``, ``Edit``, ``Write``, ``MultiEdit``, ``NotebookEdit``)
        within the working and the additional directories only, which includes symlinks and
        ``..`` leading out of them. Other tools, i.e. ``Bash``, are not confined to the
        directories. The rules reach Claude Code within the ``permissions.allow`` of its settings
        file, followed by the ones of ``settings``. Claude Code applies the rules of its settings
        to the sandbox of ``Bash`` as well: an ``Edit(...)`` rule widens where commands may write
        and a ``WebFetch(domain:...)`` rule which domains they reach.
    disallowed_tools
        Tools and rules which are always denied. They reach Claude Code within the
        ``permissions.deny`` of its settings file, followed by the ones of ``settings``, and
        Claude Code applies them to the sandbox of ``Bash`` as well: a ``Read(...)`` or
        ``Edit(...)`` rule also denies reading or writing the path to commands.
    fallback_model
        Model Claude Code falls back to when the main one is busy or unavailable, no fallback
        when not set.
    output_schema
        JSON Schema of the structured output of a run, which has to describe an object - a mapping
        with ``"type": "object"``, otherwise the configuration is refused. The agent then yields
        the output as an ``ArtifactContent`` of the category ``claude_code.structured_output``
        and a run which succeeds without it fails with ``ClaudeCodeStructuredOutputMissing``,
        while one which exhausts the retries of Claude Code fails with ``ClaudeCodeErrored`` of
        the kind ``structured_output``. The failure event of both has the kind
        ``structured_output``. The schema is sent within the initialize request of the
        process, never as an argument. No structured output when not set.
    max_turns
        Limit of the agentic turns of a run.
    max_budget_usd
        Limit of the cost of a run.
    timeout
        Limit of the run duration in seconds, the process is terminated after it.
    stop_grace
        Time in seconds a stopping process has for each step of its stop - the end of an
        interrupted turn, the exit after its input closed, the exit after a termination - before
        the next one, and a cancelled permission handler has to finish its cleanup. It has to be
        positive, it bounds each read of the process table while stopping too.
    max_output_bytes
        Limit of the standard output of the process in bytes, 64 MiB by default - of the whole
        output of a run and of each of its lines, tool results are reported within a single line.
        ``ClaudeCodeOutputTooLarge`` is raised when it is exceeded. The error output is not
        counted, only its tail is kept to report a failure.
    stream_deltas
        Yield the text and the reasoning while they are generated instead of complete blocks.
        The run streams them either way, for the usage of its API requests.
    system_prompt
        Whether the instructions ``append`` to the system prompt of Claude Code, which keeps
        its tool guidance, or ``replace`` it.
    mcp_servers
        MCP servers by name, i.e. ``{"type": "http", "url": ..., "headers": {...}}``, only HTTP
        entries are supported - an entry with ``command``, without ``type`` or with ``type``
        ``stdio`` is refused. Nothing else is loaded unless ``connectors`` are used.
    connectors
        Whether runs use the connectors of the claude.ai account, none by default.
    claude_md
        Whether runs load the ``CLAUDE.md`` of the working directory, none by default.
    subagents
        Subagents by name, with ``description`` and ``prompt`` at least.
    plugin_directories
        Absolute directories of plugins to load, skills and commands are disabled without them.
    skills
        Skills served to Claude Code through the draive MCP server of the run, which starts
        whenever a skill is configured, with or without draive tools. A configuration holding
        skills can not be converted to JSON, so it can not be stored in a configuration
        repository. Two skills of one name, a dynamic skill, as of an ``MCPSkillsClient``, a
        description holding a control character other than whitespace and a file path holding
        a control, space or bidirectional character are not checked here: a run raises
        ``ValueError`` at its start then, before Claude Code is launched.
    settings
        Additional settings of Claude Code, merged over the isolating ones. The lists
        ``claudeMdExcludes``, ``allowedMcpServers`` and ``deniedMcpServers``, ``allow`` and
        ``deny`` of the mapping ``permissions`` and the mapping ``enabledPlugins`` are the
        exception - they are added to the isolating entries and the ones derived from
        ``claude_md``, ``connectors``, ``allowed_tools`` and ``disallowed_tools``, so a filter
        of the configuration is never silently replaced. They have to be lists (of patterns for
        ``claudeMdExcludes``, of rules for ``permissions``) and a mapping of names to booleans
        then. The other keys of ``permissions`` are kept as given. ``model``,
        ``verbose`` and ``permissions.defaultMode`` are refused, ``model`` and
        ``permission_mode`` of the configuration are the ones to use, a run is always verbose.
        Settings which run commands of the host or take the credentials over are refused:
        ``hooks``, ``statusLine``, ``fileSuggestion``, ``apiKeyHelper``, ``awsAuthRefresh``,
        ``awsCredentialExport``, ``gcpAuthRefresh``, ``otelHeadersHelper``, ``proxyAuthHelper``,
        ``forceLoginMethod`` and ``forceLoginOrgUUID``.
    setting_sources
        Settings Claude Code loads besides the given ones, none by default. ``project`` loads
        the ``.claude`` settings of the working directory and the ``CLAUDE.md`` of it and of its
        parents, but the ones of the user (``~/CLAUDE.md``, ``~/CLAUDE.local.md``,
        ``~/.claude``) - use it when the agent works within a project which has its own rules.
        Outside of a git repository the subagents of the parent ``.claude`` directories are
        loaded too, also of ``~/.claude`` when the directory is within the home, which the run
        warns about. ``user`` and ``local`` load the ones of the private home
        and of the directory. Project settings can add hooks and
        MCP servers, which is what the isolation keeps out otherwise.
    directory
        Absolute working directory, a temporary one removed after each run when not set.
    additional_directories
        Absolute directories Claude Code can access besides the working one.
    env
        Environment variables of the process, ``CLAUDE*``, ``ANTHROPIC_*``, ``OTEL_*`` and
        similar are reserved, ``HAIWAY_SUBPROCESS`` on every platform - also within ``env`` of
        ``settings``, which has to be a mapping of names to strings. These variables also
        reach the commands of the sandboxed ``Bash``, intact, whatever their names.
    inherit_env
        Names of environment variables taken from the parent process, besides ``PATH``,
        locale, proxy and certificate ones which are always inherited. They are for the Claude Code
        process: the sandbox hides them from the commands of ``Bash``, unless ``env`` gives the
        same name to them. The shell environment file removes them from excluded and unsandboxed
        commands too. Names in ``env``, ``inherit_env`` and the settings environment must be
        shell identifiers, and ``HAIWAY_SUBPROCESS`` is reserved in all of them.
    compaction
        Whether Claude Code compacts the context of a session when it grows, and when.
    sandbox
        Whether Claude Code runs the commands of ``Bash`` within its sandbox, confined to the
        working and the additional directories. Applies when ``Bash`` is among ``tools``. It is
        strict - a blocked command is never rerun outside of the sandbox and a run fails with
        ``ClaudeCodeUnavailable`` when the sandbox can not start. Linux needs ``bwrap`` and
        ``socat`` within the ``PATH`` of the run, otherwise ``ClaudeCodeUnavailable`` is raised,
        and unprivileged user namespaces - hosts or containers without them need
        ``ClaudeCodeNoSandbox()``. Additional keys of the
        sandbox can be given in ``settings["sandbox"]`` (a mapping), merged over the derived ones.
    telemetry
        Export of the Claude Code telemetry, none when not set.
    """

    model: str = "sonnet"
    effort: Literal["low", "medium", "high", "xhigh", "max"] | Missing = Missing
    permission_mode: Literal[
        "default", "dontAsk", "acceptEdits", "plan", "bypassPermissions", "auto"
    ] = "dontAsk"
    tools: Sequence[str] = ()
    allowed_tools: Sequence[str] | Missing = Missing
    disallowed_tools: Sequence[str] = ()
    fallback_model: str | Missing = Missing
    output_schema: Annotated[
        Mapping[str, BasicValue] | Missing, Verifier(unless_missing(_object_schema))
    ] = DefaultFactory(lambda: Missing)
    max_turns: Annotated[int | Missing, Verifier(unless_missing(positive_integer))] = (
        DefaultFactory(lambda: Missing)
    )
    max_budget_usd: Annotated[float | Missing, Verifier(unless_missing(positive_number))] = (
        DefaultFactory(lambda: Missing)
    )
    timeout: Annotated[float, Verifier(positive_number)] = 1800.0
    stop_grace: Annotated[float, Verifier(positive_number)] = 10.0
    max_output_bytes: Annotated[int, Verifier(positive_integer)] = 67108864
    stream_deltas: bool = False
    system_prompt: Literal["append", "replace"] = "append"
    mcp_servers: Annotated[Mapping[str, Mapping[str, BasicValue]], Verifier(_http_servers)] = (
        Default(factory=dict[str, Mapping[str, BasicValue]])
    )
    connectors: ClaudeCodeConnectors = ClaudeCodeNoConnectors()
    claude_md: ClaudeCodeClaudeMd = ClaudeCodeNoClaudeMd()
    subagents: Mapping[str, Mapping[str, BasicValue]] = Default(
        factory=dict[str, Mapping[str, BasicValue]]
    )
    plugin_directories: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    skills: Sequence[Skill] = ()
    settings: Annotated[Mapping[str, BasicValue], Verifier(_settings)] = Default(
        factory=dict[str, BasicValue]
    )
    setting_sources: Sequence[Literal["user", "project", "local"]] = ()
    directory: Annotated[str | Missing, Verifier(unless_missing(_absolute))] = DefaultFactory(
        lambda: Missing
    )
    additional_directories: Annotated[Sequence[str], Verifier(_absolute_directories)] = ()
    env: Annotated[Mapping[str, str], Verifier(_unreserved_names)] = Default(factory=dict[str, str])
    inherit_env: Annotated[Sequence[str], Verifier(_unreserved_names)] = ()
    compaction: ClaudeCodeCompaction = ClaudeCodeAutoCompaction()
    sandbox: ClaudeCodeSandboxing = ClaudeCodeSandbox()
    telemetry: ClaudeCodeTelemetry | Missing = Missing

    @property
    def default_allowed_tools(self) -> Sequence[str]:
        """Permission rules allowed when ``allowed_tools`` is not set.

        Every available tool working with files (``Read``, ``Grep``, ``Glob``, ``Edit``,
        ``Write``, ``MultiEdit``, ``NotebookEdit``) is scoped to the working directory and the
        additional directories, other tools are allowed as they are. The read-only ones
        (``Read``, ``Grep``, ``Glob``) cover also the plugin directories and the
        ``allowed_reads`` of the sandbox, which is read-only for files as well, the editing ones
        never do.
        """
        return scoped_tools(
            self.tools,
            self.additional_directories,
            (
                *self.plugin_directories,
                *(
                    self.sandbox.allowed_reads
                    if isinstance(self.sandbox, ClaudeCodeSandbox)
                    else ()
                ),
            ),
        )

    @property
    def sandboxes_bash(self) -> bool:
        """Whether the commands of ``Bash`` run within the sandbox of Claude Code."""
        if not isinstance(self.sandbox, ClaudeCodeSandbox) or "Bash" not in self.tools:
            return False

        # the settings are merged over the derived ones, so they can switch the sandbox off
        configured: BasicValue | Missing = self.settings.get("sandbox", Missing)
        return not (isinstance(configured, Mapping) and configured.get("enabled") is False)
