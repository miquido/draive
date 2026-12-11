from collections.abc import Mapping, Sequence
from os.path import isabs
from re import fullmatch
from typing import Annotated, Final, Literal, NamedTuple, final
from urllib.parse import urlsplit

from haiway import BasicValue, Configuration, Default, Sensitive, State, Verifier

from draive.codex._validation import nonempty, positive_integer, positive_number, unless_none

__all__ = (
    "CodexConfig",
    "CodexExternalSandbox",
    "CodexHTTPMCPServer",
    "CodexIsolatedProject",
    "CodexMCPServer",
    "CodexNativeOptions",
    "CodexNoSandbox",
    "CodexProjectContext",
    "CodexProjectInstructions",
    "CodexReadOnlySandbox",
    "CodexSandboxing",
    "CodexStdioMCPServer",
    "CodexTrustedProject",
    "CodexWorkspaceSandbox",
)

_SHELL_PATH: Final[str] = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
MCP_TOKEN_PREFIX: Final[str] = "DRAIVE_MCP_"


def _absolute_roots(value: Sequence[str]) -> Sequence[str]:
    for root in value:
        if not isabs(root):
            raise ValueError(f"Writable root '{root}' has to be absolute")
    return value


def _absolute_directory(value: str) -> str:
    if not isabs(value):
        raise ValueError(f"Working directory '{value}' has to be absolute")
    return value


def _environment(value: Mapping[str, str]) -> Mapping[str, str]:
    for name in value:
        # credentials, endpoints and runtime directories are managed by Draive
        if name in ("HOME", "TMPDIR") or name.startswith(("CODEX_", "OPENAI_", MCP_TOKEN_PREFIX)):
            raise ValueError(f"Environment variable '{name}' is reserved")
    return value


def _secret_variable(index: int, name: str) -> str:
    return f"{MCP_TOKEN_PREFIX}{index}_{name}"


def _http_url(value: str) -> str:
    try:
        location = urlsplit(value)
        location.port  # noqa: B018 - validates the port
    except ValueError:
        raise ValueError("MCP server URL is not valid") from None
    if location.scheme.lower() not in ("http", "https") or not location.hostname:
        raise ValueError("MCP server URL has to be an absolute http or https URL")
    return value


def _secret_names(value: Mapping[str, str]) -> Mapping[str, str]:
    for name, secret in value.items():
        if fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) is None:
            raise ValueError("MCP server secret names must be valid environment variable names")
        if not secret:
            raise ValueError("MCP server secrets must not be empty")
    return value


def _headers(value: Mapping[str, str]) -> Mapping[str, str]:
    if any(name.strip().lower() == "authorization" for name in value):
        raise ValueError("MCP server authorization belongs in bearer_token")
    return value


def _tool_names(value: Sequence[str] | None) -> Sequence[str] | None:
    if value is not None and not all(name.strip() for name in value):
        raise ValueError("MCP tool names must not be empty")
    return value


def _mcp_servers(value: Mapping[str, CodexMCPServer]) -> Mapping[str, CodexMCPServer]:
    for name in value:
        if fullmatch(r"[a-zA-Z0-9_-]+", name) is None:
            raise ValueError("MCP server names must contain only letters, digits, _ and -")
    return value


def _settings(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key == "mcp_servers" or key.startswith("mcp_servers.") for key in value):
        raise ValueError("MCP servers belong in CodexConfig.mcp_servers")
    return value


def _thread_options(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key in value for key in ("threadId", "path", "history", "ephemeral", "cwd")):
        raise ValueError("Thread identity, persistence and working directory are managed by Draive")
    if "config" in value:
        raise ValueError("Codex configuration belongs in CodexConfig.settings")
    if "developerInstructions" in value:
        raise ValueError("Codex developer instructions are set by the instructions of the agent")
    return value


def _turn_options(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key in value for key in ("threadId", "cwd")):
        raise ValueError("Turn thread identity and working directory are managed by Draive")
    if "outputSchema" in value:
        raise ValueError("Codex output schema is set by CodexConfig.output_schema")
    if "summary" in value:
        raise ValueError("Codex reasoning summary is set by CodexConfig.reasoning_summary")
    return value


def _object_schema(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if value.get("type") != "object":
        raise ValueError("Codex output schema has to be a JSON object schema")
    return value


def _overlay(options: dict[str, BasicValue], overrides: Mapping[str, BasicValue]) -> None:
    for key, value in overrides.items():
        parts = key.split(".")
        if not all(parts):
            raise ValueError("Codex setting keys must contain nonempty path segments")
        table = options
        for segment in parts[:-1]:
            existing = table.get(segment)
            nested: dict[str, BasicValue] = dict(existing) if isinstance(existing, Mapping) else {}
            table[segment] = nested
            table = nested
        table[parts[-1]] = value


@final
class CodexReadOnlySandbox(State, serializable=True):
    """Confine writes and optionally allow network access.

    Attributes
    ----------
    network_access
        Whether sandboxed commands may use the network, disabled by default. This
        policy restricts writes, but permits reads of host files.
    """

    network_access: bool = False
    type: Literal["read-only"] = "read-only"

    @property
    def mode(self) -> Literal["read-only"]:
        """Return the native thread sandbox mode.

        Returns
        -------
        str
            ``read-only``.
        """
        return "read-only"

    def policy(self) -> Mapping[str, BasicValue]:
        """Build the native turn sandbox policy.

        Returns
        -------
        Mapping[str, BasicValue]
            Read-only policy with the configured command network access.
        """
        return {"type": "readOnly", "networkAccess": self.network_access}


@final
class CodexWorkspaceSandbox(State, serializable=True):
    """Allow writes in the workspace and specified absolute roots.

    Codex's native protected subtree rules still apply within writable roots. The private
    home commands get as ``HOME`` is writable as well when the approval policy is ``never``, Draive
    adds it to the writable roots of such turns, unless ``turn_options`` or permissions profiles
    replace the sandbox policy. With any other approval policy a command can be approved to run
    outside of the sandbox with that home, so it stays read-only.

    Attributes
    ----------
    writable_roots
        Additional absolute writable directories, besides the working directory.
    network_access
        Whether sandboxed commands can access the network.
    exclude_slash_tmp
        Exclude the system temporary directory from automatic writable roots;
        ``True`` by default.
    exclude_tmpdir
        Exclude the ``TMPDIR`` of commands from the writable roots; ``False`` by default.
        It is a private per-run directory of their own, separate from the temporary
        directory of the Codex app-server, which Draive clears before every run and
        which the policy of Draive never makes writable (``turn_options`` may replace the
        policy). Draive grants the directory of commands itself, as Codex derives its
        automatic temporary root from the app-server environment.

    Raises
    ------
    ValidationError
        When a writable root is not absolute.
    """

    writable_roots: Annotated[Sequence[str], Verifier(_absolute_roots)] = ()
    network_access: bool = False
    exclude_slash_tmp: bool = True
    exclude_tmpdir: bool = False
    type: Literal["workspace"] = "workspace"

    @property
    def mode(self) -> Literal["workspace-write"]:
        """Return the native thread sandbox mode.

        Returns
        -------
        str
            ``workspace-write``.
        """
        return "workspace-write"

    def policy(
        self,
        *,
        home: str | None = None,
        temporary: str,
    ) -> Mapping[str, BasicValue]:
        """Build the native turn sandbox policy.

        The temporary directory of the app-server is never writable through it, Codex derives it
        from the environment of the app-server - the one of commands is granted explicitly.

        Parameters
        ----------
        home
            Private home of commands, added to the writable roots when given.
        temporary
            Private temporary directory of commands, added to the writable roots unless
            ``exclude_tmpdir``.

        Returns
        -------
        Mapping[str, BasicValue]
            Workspace policy with additional roots, network access and temporary
            directory exclusions. The working directory is included among writable
            roots, subject to Codex's native protected subtree rules.
        """
        roots: list[str] = [*self.writable_roots]
        if home is not None:
            roots.append(home)

        if not self.exclude_tmpdir:
            roots.append(temporary)

        return {
            "type": "workspaceWrite",
            "writableRoots": roots,
            "networkAccess": self.network_access,
            "excludeSlashTmp": self.exclude_slash_tmp,
            "excludeTmpdirEnvVar": True,
        }


@final
class CodexExternalSandbox(State, serializable=True):
    """Use an externally supplied sandbox with optional network access.

    Attributes
    ----------
    network_access
        Whether the external environment allows network access. This declares its
        policy to Codex; setting ``False`` does not install a network filter. The
        caller must supply OS confinement in this mode.
    """

    network_access: bool = False
    type: Literal["external"] = "external"

    @property
    def mode(self) -> Literal["danger-full-access"]:
        """Return the startup mode used before applying the external turn policy.

        Returns
        -------
        str
            ``danger-full-access``. The external environment owns confinement.
        """
        return "danger-full-access"

    def policy(self) -> Mapping[str, BasicValue]:
        """Build the policy declaring an externally confined environment.

        Returns
        -------
        Mapping[str, BasicValue]
            External sandbox policy and declared network access. It does not
            enforce filesystem or network restrictions itself.
        """
        return {
            "type": "externalSandbox",
            "networkAccess": "enabled" if self.network_access else "restricted",
        }


@final
class CodexNoSandbox(State, serializable=True):
    """Run commands with the host permissions of the Codex process.

    Filesystem and network confinement must be supplied by the caller when needed.
    Approval policy is configured independently through ``CodexConfig``.
    """

    type: Literal["none"] = "none"

    @property
    def mode(self) -> Literal["danger-full-access"]:
        """Return the native thread sandbox mode.

        Returns
        -------
        str
            ``danger-full-access``.
        """
        return "danger-full-access"

    def policy(self) -> Mapping[str, BasicValue]:
        """Build the native policy disabling Codex sandbox confinement.

        Returns
        -------
        Mapping[str, BasicValue]
            Full host access policy. Approval handling remains independent.
        """
        return {"type": "dangerFullAccess"}


type CodexSandboxing = (
    CodexReadOnlySandbox | CodexWorkspaceSandbox | CodexExternalSandbox | CodexNoSandbox
)
"""Native command isolation policies accepted by ``CodexConfig.sandbox``."""


@final
class CodexIsolatedProject(State, serializable=True):
    """Ignore project instructions and project Codex settings."""

    type: Literal["isolated"] = "isolated"


@final
class CodexProjectInstructions(State, serializable=True):
    """Read project instruction files without trusting project Codex settings.

    Regular ``AGENTS.override.md`` or ``AGENTS.md`` files are read from the project
    root down to the working directory, and their guidance is stored once in the
    initial user message of a native thread.
    """

    type: Literal["instructions"] = "instructions"


@final
class CodexTrustedProject(State, serializable=True):
    """Trust the project and let Codex load its settings natively.

    Trust applies to the working directory and its project root, resolved with
    ``project_root_markers`` (``.git`` by default). The ``.codex/config.toml`` of the project can
    add MCP servers outside of ``CodexConfig.mcp_servers``. A workspace managed by Draive,
    used when no directory is configured, is always its own project root.

    Attributes
    ----------
    instructions
        Whether Codex also discovers project instruction files natively; enabled
        by default.
    """

    instructions: bool = True
    type: Literal["trusted"] = "trusted"


type CodexProjectContext = CodexIsolatedProject | CodexProjectInstructions | CodexTrustedProject
"""Project context policies accepted by ``CodexConfig.project``."""


@final
class CodexStdioMCPServer(State, serializable=True):
    """MCP server launched by Codex as a local process speaking over standard streams.

    Attributes
    ----------
    command
        Nonempty executable to launch.
    arguments
        Command arguments.
    environment
        Environment variables for the server, written to the private staged configuration - pass
        secrets through ``secrets`` instead.
    secrets
        Secret environment variables for the server by name, excluded from representations but
        not from ``to_mapping`` and ``to_json``, as Haiway marks them sensitive for rendering only.
        They
        reach Codex as environment variables of the app-server process and the server inherits
        them through the ``env_vars`` allow list of its table, they are never written to the
        staged configuration. Codex cannot rename variables, so the server receives each of them as
        ``DRAIVE_MCP_<index>_<name>``, where the index is the position of the server in
        ``CodexConfig.mcp_servers``.
    directory
        Absolute working directory of the server, the Codex default when unset.
    startup_timeout
        Seconds Codex waits for the server to start, the Codex default (10) when unset.
    tool_timeout
        Seconds Codex waits for a tool call, the Codex default (60) when unset.
    enabled_tools
        Allow list of exposed tool names, all tools when unset.
    disabled_tools
        Deny list applied after the allow list.

    Raises
    ------
    ValidationError
        When the command is empty, a secret name is not a valid environment variable name or a
        secret is empty, the directory is not absolute, a timeout is not finite and positive or a
        tool name is empty.
    """

    command: Annotated[str, Verifier(nonempty)]
    arguments: Sequence[str] = ()
    environment: Mapping[str, str] = Default(factory=dict[str, str])
    secrets: Annotated[Mapping[str, str], Sensitive(), Verifier(_secret_names)] = Default(
        factory=dict[str, str]
    )
    directory: Annotated[str | None, Verifier(unless_none(_absolute_directory))] = None
    startup_timeout: Annotated[float | None, Verifier(unless_none(positive_number))] = None
    tool_timeout: Annotated[float | None, Verifier(unless_none(positive_number))] = None
    enabled_tools: Annotated[Sequence[str] | None, Verifier(unless_none(_tool_names))] = None
    disabled_tools: Annotated[Sequence[str] | None, Verifier(unless_none(_tool_names))] = None
    type: Literal["stdio"] = "stdio"

    def options(self, *, secret_variables: Sequence[str] = ()) -> Mapping[str, BasicValue]:
        """Build the native table of the server.

        Parameters
        ----------
        secret_variables
            Names of the app-server environment variables holding the secrets, allowed to
            reach the server.

        Returns
        -------
        Mapping[str, BasicValue]
            Codex ``mcp_servers`` entry of the server, without the secrets themselves.
        """
        options: dict[str, BasicValue] = {"command": self.command}
        if self.arguments:
            options["args"] = list(self.arguments)
        if self.environment:
            options["env"] = dict(self.environment)
        if secret_variables:
            options["env_vars"] = list(secret_variables)
        if self.directory is not None:
            options["cwd"] = self.directory
        return _with_limits(options, self)


@final
class CodexHTTPMCPServer(State, serializable=True):
    """MCP server Codex connects to over streamable HTTP.

    Attributes
    ----------
    url
        Absolute ``http`` or ``https`` endpoint.
    bearer_token
        Bearer token, excluded from representations but not from ``to_mapping`` and ``to_json``,
        as Haiway marks it sensitive for rendering only. It reaches Codex through an environment
        variable of the app-server process and is never written to the staged configuration.
    headers
        Static request headers, written to the private staged configuration. ``Authorization`` is
        rejected, ``bearer_token`` is the only authentication channel.
    startup_timeout
        Seconds Codex waits for the server to start, the Codex default (10) when unset.
    tool_timeout
        Seconds Codex waits for a tool call, the Codex default (60) when unset.
    enabled_tools
        Allow list of exposed tool names, all tools when unset.
    disabled_tools
        Deny list applied after the allow list.

    Raises
    ------
    ValidationError
        When the URL is not an absolute http or https URL, the token is empty, a header is
        ``Authorization``, a timeout is not finite and positive or a tool name is empty.
    """

    url: Annotated[str, Verifier(_http_url)]
    bearer_token: Annotated[str | None, Sensitive(), Verifier(unless_none(nonempty))] = None
    headers: Annotated[Mapping[str, str], Verifier(_headers)] = Default(factory=dict[str, str])
    startup_timeout: Annotated[float | None, Verifier(unless_none(positive_number))] = None
    tool_timeout: Annotated[float | None, Verifier(unless_none(positive_number))] = None
    enabled_tools: Annotated[Sequence[str] | None, Verifier(unless_none(_tool_names))] = None
    disabled_tools: Annotated[Sequence[str] | None, Verifier(unless_none(_tool_names))] = None
    type: Literal["http"] = "http"

    def options(self, *, token_variable: str | None = None) -> Mapping[str, BasicValue]:
        """Build the native table of the server.

        Parameters
        ----------
        token_variable
            Name of the environment variable holding the bearer token, referenced when given.

        Returns
        -------
        Mapping[str, BasicValue]
            Codex ``mcp_servers`` entry of the server, without the token itself.
        """
        options: dict[str, BasicValue] = {"url": self.url}
        if token_variable is not None:
            options["bearer_token_env_var"] = token_variable
        if self.headers:
            options["http_headers"] = dict(self.headers)
        return _with_limits(options, self)


type CodexMCPServer = CodexStdioMCPServer | CodexHTTPMCPServer
"""MCP servers accepted by ``CodexConfig.mcp_servers``."""


def _mcp_servers_table(
    servers: Mapping[str, CodexMCPServer],
) -> tuple[Mapping[str, BasicValue], Mapping[str, str]]:
    # the only place assigning variables to secrets: the table refers to the variables, the
    # environment of the app-server carries their values
    table: dict[str, BasicValue] = {}
    secrets: dict[str, str] = {}
    for index, (name, server) in enumerate(servers.items()):
        match server:
            case CodexHTTPMCPServer(bearer_token=str() as token):
                variable = _secret_variable(index, "TOKEN")
                table[name] = server.options(token_variable=variable)
                secrets[variable] = token

            case CodexHTTPMCPServer():
                table[name] = server.options()

            case CodexStdioMCPServer():
                variables = {
                    _secret_variable(index, secret): value
                    for secret, value in server.secrets.items()
                }
                table[name] = server.options(secret_variables=tuple(variables))
                secrets.update(variables)
    return table, secrets


def _with_limits(
    options: dict[str, BasicValue], server: CodexStdioMCPServer | CodexHTTPMCPServer
) -> Mapping[str, BasicValue]:
    if server.startup_timeout is not None:
        options["startup_timeout_sec"] = server.startup_timeout
    if server.tool_timeout is not None:
        options["tool_timeout_sec"] = server.tool_timeout
    if server.enabled_tools is not None:
        options["enabled_tools"] = list(server.enabled_tools)
    if server.disabled_tools is not None:
        options["disabled_tools"] = list(server.disabled_tools)
    return options


@final
class CodexNativeOptions(NamedTuple):
    """Native Codex settings and the secrets they refer to.

    Attributes
    ----------
    settings
        Native settings, which refer to secrets by the name of an environment variable.
    secrets
        Secret values by the name of the environment variable of the app-server carrying them.
    """

    settings: Mapping[str, BasicValue]
    secrets: Mapping[str, str]

    def __repr__(self) -> str:
        # a tuple would print the secret values, only their names are shown
        return f"CodexNativeOptions(settings={self.settings!r}, secrets={tuple(self.secrets)!r})"


@final
class CodexConfig(Configuration):
    """Configure isolated Codex invocations, with optional capabilities disabled by default.

    The default policy is read-only, with sandboxed network access blocked and
    approvals denied. User configuration is not inherited. Application tools and
    request handlers execute in Python with the caller's permissions, independently
    of the native command sandbox.

    Attributes
    ----------
    model
        Model name, or the Codex default when unset.
    directory
        Existing absolute working directory. When unset, use a temporary workspace for an
        ephemeral call or a persistent workspace for a native session.
    effort
        Reasoning effort, or the model default when unset.
    sandbox
        Native command sandbox, read-only by default. Raw permission profiles and
        sandbox overrides can replace the derived native parameters.
    approval_policy
        ``never`` (default), ``untrusted`` or ``on-request``. Requests which reach
        Draive are denied unless ``Codex(handling=...)`` supplies an approval handler.
    timeout
        Invocation deadline in seconds, including template instruction resolution,
        waiting for a session lock, configuration staging, execution and client
        callbacks; defaults to 600.
    stop_grace
        Seconds granted to each teardown step, and to cancelled application callbacks
        to finish cleanup; defaults to 2. Teardown of an active turn records the
        descendants of the app-server and interrupts the turn, waiting for it to end.
        Teardown then closes the app-server input and waits for it to exit, sends SIGTERM
        to its process group and waits again, then kills the group and every recorded
        descendant, also one orphaned since, with the descendants recorded again before
        each step. On Linux the commands carrying the marker of the run are killed as well.
        A command can survive on macOS, which has no marker, when it detaches and loses its
        parent between two records, or was orphaned by an app-server crash; on Linux when it
        also drops the marker (``HAIWAY_SUBPROCESS``). Cleanup can extend beyond
        the invocation deadline. When the run succeeded but its process could not be
        stopped, it raises ``CodexUnavailable``.
    max_output_bytes
        Maximum cumulative app-server stdout bytes, including protocol messages;
        defaults to 16 MiB. Stderr is drained; its redacted tail is attached to ``CodexEnded``
        and never included in exception messages.
    project
        Project context policy, isolated by default: project instructions and
        project Codex settings are ignored. ``CodexProjectInstructions`` reads
        instruction files only; ``CodexTrustedProject`` trusts the project and lets
        Codex load its settings natively.
    shell
        Enable shell and unified execution tools, disabled by default. Raw
        ``settings`` can override these derived flags.
    web_search
        ``disabled`` (default), ``cached``, ``indexed`` or ``live`` search mode.
    mcp_servers
        MCP servers by name, letters, digits, ``_`` and ``-``. They are written to the staged
        configuration; the bearer token of an HTTP server and the secrets of a stdio server are
        passed through the environment of the app-server instead, which commands run by Codex
        never inherit. ``settings`` must not contain ``mcp_servers``, and ``mcp_servers`` of
        ``profiles`` are ignored by Codex.
    settings
        Raw Codex settings applied last. Nested tables replace the corresponding
        default table; dotted keys override individual nested values. Stored in a
        private configuration file rather than process arguments. ``TMPDIR`` and ``HOME``
        in ``shell_environment_policy.set`` are managed by Draive, as is the process marker
        of the run on Linux, setting them raises ``ValueError`` when the run starts. With an include
        list (``include_only`` or ``filters`` with an include rule), Draive adds its managed names
        to it, as Codex applies the list after ``set``.
    environment
        Explicit app-server environment variables. HOME, CODEX_HOME, TMPDIR,
        authentication names and the ``DRAIVE_MCP_`` prefix are reserved. Native shell
        inheritance is controlled separately by ``settings["shell_environment_policy"]``.
    thread_options
        Raw thread start/resume overrides. Top-level thread identity, persistence
        and ``cwd`` fields are managed by Draive, as are the developer instructions: set them
        through the instructions of the agent, ``developerInstructions`` is rejected. Native
        environment options can affect command locations.
    turn_options
        Raw turn start overrides; top-level ``threadId`` and ``cwd`` are reserved, as are
        ``outputSchema`` and ``summary``: set them through ``output_schema`` and
        ``reasoning_summary``.
    experimental_api
        Opt into experimental app-server parameters, including named permissions
        profiles. Dynamic tools and ChatGPT tokens enable this capability automatically.
    reasoning_summary
        Kind of reasoning summary Codex requests from the model, ``auto``, ``concise``,
        ``detailed`` or ``none``, or the model default when unset. Summaries of completed
        reasoning items are reported as ``codex.reasoning`` events.
    output_schema
        JSON Schema of the final message of the turn, a mapping with ``"type": "object"``.
        The agent then yields the decoded
        message as an ``ArtifactContent`` of the category ``codex.structured_output``
        before the result, and a final message which is not a JSON object fails with
        ``CodexProtocolError``. No structured output when unset.

    Raises
    ------
    ValidationError
        When limits are not finite and positive, effort is empty or only whitespace,
        environment names are reserved, protocol options replace fields managed by
        Draive, including the developer instructions, the output schema or the reasoning
        summary, or the output schema is not a JSON object schema.
    """

    model: str | None = None
    directory: Annotated[str | None, Verifier(unless_none(_absolute_directory))] = None
    effort: Annotated[str | None, Verifier(unless_none(nonempty))] = None
    sandbox: CodexSandboxing = CodexReadOnlySandbox()
    approval_policy: Literal["never", "untrusted", "on-request"] = "never"
    timeout: Annotated[float, Verifier(positive_number)] = 600.0
    stop_grace: Annotated[float, Verifier(positive_number)] = 2.0
    max_output_bytes: Annotated[int, Verifier(positive_integer)] = 16777216
    project: CodexProjectContext = CodexIsolatedProject()
    shell: bool = False
    web_search: Literal["disabled", "cached", "indexed", "live"] = "disabled"
    mcp_servers: Annotated[Mapping[str, CodexMCPServer], Verifier(_mcp_servers)] = Default(
        factory=dict[str, CodexMCPServer]
    )
    settings: Annotated[Mapping[str, BasicValue], Verifier(_settings)] = Default(
        factory=dict[str, BasicValue]
    )
    environment: Annotated[Mapping[str, str], Verifier(_environment)] = Default(
        factory=dict[str, str]
    )
    thread_options: Annotated[Mapping[str, BasicValue], Verifier(_thread_options)] = Default(
        factory=dict[str, BasicValue]
    )
    turn_options: Annotated[Mapping[str, BasicValue], Verifier(_turn_options)] = Default(
        factory=dict[str, BasicValue]
    )
    experimental_api: bool = False
    reasoning_summary: Literal["auto", "concise", "detailed", "none"] | None = None
    output_schema: Annotated[
        Mapping[str, BasicValue] | None, Verifier(unless_none(_object_schema))
    ] = None

    def options(self) -> Mapping[str, BasicValue]:
        """Build Codex settings with feature and raw-setting overrides applied.

        Returns
        -------
        Mapping[str, BasicValue]
            Fresh native settings containing the bare defaults and configured
            feature, nested-table and dotted-key overrides.

        Raises
        ------
        ValueError
            When a dotted setting key contains an empty path segment. Values which
            cannot be encoded as TOML are rejected when the invocation starts.
        """
        return self.native_options().settings

    def native_options(self) -> CodexNativeOptions:
        """Build Codex settings together with the secrets they refer to.

        Returns
        -------
        CodexNativeOptions
            Fresh native settings as ``options`` builds them and the secrets of MCP servers by
            name of the environment variable of the app-server which carries them, referenced
            by the settings without their values.

        Raises
        ------
        ValueError
            When a dotted setting key contains an empty path segment. Values which
            cannot be encoded as TOML are rejected when the invocation starts.
        """
        features: dict[str, BasicValue] = dict.fromkeys(
            (
                "shell_tool",
                "unified_exec",
                # background processes and daemons
                "daemon_auto_start",
                "daemon_updates",
                "in_app_updates",
                "in_app_local_automation",
                # services other than the model API, host configuration and proxies
                "system_proxy_fallback",
                "remote_plugin",
                "plugin_sharing",
                "api_key_cyber_access_programs",
                "in_app_browser",
                "in_app_voice",
                "in_app_dictation",
                "in_app_chat",
                "browser_use_external",
                "browser_use_full_cdp_access",
                "browser_annotation_api",
                # state shared across sessions
                "mcp_connection_sharing",
                "mcp_oauth_refresh_coordination",
                # additional tools and agents
                "multi_agent",
                # approvals which do not come from the caller
                "guardian_approval",
                # retries which do not end by the invocation deadline
                "unbounded_connection_retries",
                "apps",
                "plugins",
                "memories",
                "chronicle",
                "hooks",
                "multi_agent_v2",
                "computer_use",
                "browser_use",
                "image_generation",
                "view_image",
                "sleep_tool",
                "goals",
                "skill_mcp_dependency_install",
                "tool_suggest",
                "code_mode",
                "code_mode_host",
                "shell_snapshot",
                "workspace_dependencies",
                "api_key_model_discovery",
                "incremental_tools",
            ),
            False,
        )
        if self.shell:
            features.update(shell_tool=True, unified_exec=True)
        options: dict[str, BasicValue] = {
            "cli_auth_credentials_store": "ephemeral",
            "approvals_reviewer": "user",
            "agents": {"enabled": False},
            "features": features,
            "tools": {
                "update_plan": {"enabled": False},
                "experimental_request_user_input": {"enabled": False},
            },
            "web_search": self.web_search,
            # commands get no inherited environment, only a minimal fixed search path
            "shell_environment_policy": {"inherit": "none", "set": {"PATH": _SHELL_PATH}},
            "allow_login_shell": False,
            "skills": {"include_instructions": False, "bundled": {"enabled": False}},
            "memories": {"generate_memories": False, "use_memories": False},
        }
        match self.project:
            case CodexProjectInstructions() | CodexTrustedProject(instructions=True):
                pass

            case _:
                options["project_doc_max_bytes"] = 0
        servers, secrets = _mcp_servers_table(self.mcp_servers)
        if servers:
            options["mcp_servers"] = servers
        _overlay(options, self.settings)
        return CodexNativeOptions(settings=options, secrets=secrets)
