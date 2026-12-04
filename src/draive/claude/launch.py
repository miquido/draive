import json
import os
import re
import shlex
import shutil
from collections.abc import Callable, Mapping, Sequence
from os.path import join, normpath
from typing import Annotated, Any, Final, Self, final
from urllib.parse import quote
from uuid import uuid4

from haiway import BasicValue, Missing, Sensitive, State, Verifier

from draive.claude._json import json_value
from draive.claude._rules import file_pattern, hidden_patterns, scoped_tools
from draive.claude._settings import (
    BUILTIN_PLUGIN_PREFIX,
    all_spellings,
    builtin_key,
    derived_claude_md,
    derived_connectors,
    enabled_plugins,
    is_linux,
    project_settings,
    read_scopes,
    settings_json,
)
from draive.claude.config import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeAllConnectors,
    ClaudeCodeAutoCompaction,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeLoadAdditionalClaudeMd,
    ClaudeCodeNoClaudeMd,
    ClaudeCodeNoCompaction,
    ClaudeCodeNoConnectors,
    ClaudeCodeNoSandbox,
    ClaudeCodeProjectClaudeMd,
    ClaudeCodeSandbox,
    ClaudeCodeSkipAdditionalClaudeMd,
    ClaudeCodeTelemetry,
)
from draive.claude.credentials import (
    ClaudeCodeAccessToken,
    ClaudeCodeApiKey,
    ClaudeCodeOAuthToken,
    ClaudeCodeResolvedCredential,
)
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.claude.permissions import ClaudeCodePermissionHandling
from draive.claude.sessions import (
    ClaudeCodeNewSession,
    ClaudeCodeNoSession,
    ClaudeCodeResumedSession,
    ClaudeCodeSession,
)
from draive.claude.tools import TOOLS_SERVER_KEY, TOOLS_SERVER_RULE
from draive.claude.workspace import ClaudeCodeWorkspace

__all__ = ("ClaudeCodeLaunch",)

_CONNECTORS_SCOPE: Final[str] = "user:mcp_servers"
# what an allowlist of Claude Code accepts as the name of a server
_ALLOWED_SERVER_NAME: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_-]+$")
# not escaped within `claudeMdExcludes`, as escaping is not verified
_GLOB_CHARACTERS: Final[str] = "*?[]{}"

_NO_SESSION: Final[ClaudeCodeNoSession] = ClaudeCodeNoSession()


# what the sandbox of Claude Code runs on within Linux - the executable and its package
_SANDBOX_TOOLS: Final[Sequence[tuple[str, str]]] = (("bwrap", "bubblewrap"), ("socat", "socat"))

# files of a launch, written by the run to its private directory
_SETTINGS_FILE: Final[str] = "settings.json"
# the rules of the file tools hiding what the sandbox hides from commands, the ones of ``Edit``
# apply to every tool which changes files
_FILE_TOOL_RULES: Final[tuple[str, ...]] = ("Read", "Edit")
_MCP_FILE: Final[str] = "mcp.json"
_INSTRUCTIONS_FILE: Final[str] = "instructions.md"
_AGENTS_FILE: Final[str] = "agents.json"
# read by the CLI into the script of every ``Bash`` command, so it runs inside of the sandbox -
# gives the commands a home of their own while the process keeps its one
_SHELL_ENVIRONMENT_FILE: Final[str] = "shell-environment.sh"

# the process gets nothing of the parent environment but these, anything else of it, i.e. the
# markers of Claude Code running the parent, would change the behavior of the run
_INHERITED_ENV: Final[Sequence[str]] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
)

# variables of the environment which carry credentials, redacted from whatever is reported
_SENSITIVE_ENV: Final[Sequence[str]] = ("OTEL_EXPORTER_OTLP_HEADERS",)


def _marker(
    value: str,
) -> str:
    if not value:
        raise ValueError("A run needs a marker to be found by")

    return value


@final
class ClaudeCodeLaunch(State):
    """Everything needed to run a Claude Code process.

    Attributes
    ----------
    binary
        Absolute path of the executable.
    arguments
        Arguments of the executable, no credentials among them - the settings, the MCP servers
        and the instructions can carry some, they are handed over within ``files``.
    files
        Contents of the files within the launch directory of ``workspace`` which the arguments
        point to, by their
        names. The run writes them readable by the user only before starting the process and
        removes them after it, they are never a part of the representation.
    workspace
        Directories of the run - the working directory of the process and the launch directory
        of its files, which is private to the run and never readable by its sandbox.
    environment
        Environment of the process without the credential descriptor and the marker, which the
        run adds. Values such as telemetry headers can be sensitive, it is never a part of the
        representation.
    prompt
        The ``user`` message sent to the process within a single ``stream-json`` line.
    credential
        The only credential of the run, handed over through a file descriptor.
    marker
        Value of ``DRAIVE_CLAUDE_RUN`` within the environment of the process and of everything it
        starts - also of what detaches or outlives it, so a run can stop all of it.
    timeout
        Configured limit of the call in seconds, the one reported when it is exceeded.
    budget
        Limit of the process duration in seconds, what is left of ``timeout`` after the
        preparation.
    grace
        Time a stopping process has to take each step of its stop - the end of an interrupted turn,
        the exit after its input closed, the exit after a termination - before the next one, in
        seconds.
    max_output_bytes
        Limit of the output of the process in bytes, as a whole and for each of its lines.
    handling
        Handler of the permission requests of the process, every request is denied without it.
    """

    binary: str
    arguments: Sequence[str]
    files: Annotated[Mapping[str, str], Sensitive()]
    environment: Annotated[Mapping[str, str], Sensitive()]
    workspace: ClaudeCodeWorkspace
    prompt: str
    credential: ClaudeCodeResolvedCredential | Missing
    marker: Annotated[str, Verifier(_marker)]
    timeout: float
    budget: float
    grace: float
    max_output_bytes: int
    handling: ClaudeCodePermissionHandling | Missing = Missing

    @property
    def redactions(self) -> Sequence[str]:
        """Values redacted from anything reported out of the process output."""
        values: list[str] = [] if self.credential is Missing else [self.credential.value]
        values.extend(
            self.environment[name]
            for name in _SENSITIVE_ENV
            if self.environment.get(name)  # empty is not worth redacting
        )
        return tuple(values)

    @classmethod
    def of(
        cls,
        config: ClaudeCodeConfig,
        /,
        *,
        binary: str,
        prompt: Sequence[Mapping[str, Any]],
        workspace: ClaudeCodeWorkspace,
        instructions: str = "",
        session: ClaudeCodeSession = _NO_SESSION,
        credential: ClaudeCodeResolvedCredential | Missing = Missing,
        base_url: str | None = None,
        trace_context: Mapping[str, str] | None = None,
        resource_attributes: Mapping[str, str] | None = None,
        tools_server: Mapping[str, BasicValue] | None = None,
        budget: float | None = None,
    ) -> Self:
        """Prepare the launch of Claude Code for a single prompt.

        Parameters
        ----------
        config
            Configuration of the run.
        binary
            Absolute path of the executable.
        prompt
            Content blocks of the user message.
        workspace
            Directories of the run.
        instructions
            Instructions of the agent.
        session
            Persistence of the run within Claude Code sessions.
        credential
            The only credential of the run.
        base_url
            Custom API endpoint.
        trace_context
            Trace context of the executing agent.
        resource_attributes
            Resource attributes of the exported telemetry.
        tools_server
            MCP server entry of the draive tools, added under the reserved ``draive`` name and
            allowed.
        budget
            Limit of the process duration in seconds, ``timeout`` of the configuration when
            not given.

        Returns
        -------
        ClaudeCodeLaunch
            Launch ready to be run.

        Raises
        ------
        ClaudeCodeUnavailable
            When account connectors are enabled and the credential can not use them, the
            configuration of connectors or ``CLAUDE.md`` can not work, or the sandbox can not
            start for its tools missing.
        ValueError
            When ``tools_server`` is given and the configured MCP servers use the ``draive`` name.
        """
        cls.verify_connectors(config, credential)
        cls.verify_allowed_servers(config)
        cls.verify_claude_md(config)
        environment: Mapping[str, str] = cls.prepare_environment(
            config,
            workspace=workspace,
            base_url=base_url,
            trace_context=trace_context,
            resource_attributes=resource_attributes,
            credential=credential,
        )
        cls.verify_sandbox(config, environment)
        return cls(
            binary=binary,
            arguments=cls.prepare_arguments(
                config,
                instructions=instructions,
                session=session,
                tools_server=tools_server,
                workspace=workspace,
            ),
            files=cls.prepare_files(
                config,
                instructions=instructions,
                tools_server=tools_server,
                workspace=workspace,
            ),
            environment=environment,
            workspace=workspace,
            prompt=json.dumps(
                {"type": "user", "message": {"role": "user", "content": list(prompt)}},
                separators=(",", ":"),
            ),
            credential=credential,
            marker=uuid4().hex,
            timeout=config.timeout,
            budget=config.timeout if budget is None else budget,
            grace=config.stop_grace,
            max_output_bytes=config.max_output_bytes,
        )

    @staticmethod
    def leaked_plugins(
        config: ClaudeCodeConfig,
        plugins: Sequence[str],
        /,
    ) -> Sequence[str]:
        """Pick the built-in plugins a run loaded which its settings do not know.

        They come with a version of Claude Code newer than the isolating settings. Plugins
        which are disabled and loaded anyway are enforced by the organization of the
        account instead, see ``enforced_plugins``.

        Parameters
        ----------
        config
            Configuration of the run.
        plugins
            Names of the plugins the run reported.

        Returns
        -------
        Sequence[str]
            Names of the unknown built-in plugins.
        """
        enabled: Mapping[str, bool] = enabled_plugins(config)
        return tuple(
            name
            for name in plugins
            if name.startswith(BUILTIN_PLUGIN_PREFIX) and builtin_key(name) not in enabled
        )

    @staticmethod
    def enforced_plugins(
        config: ClaudeCodeConfig,
        plugins: Sequence[str],
        /,
    ) -> Sequence[str]:
        """Pick the plugins a run loaded although its settings disable them.

        No setting disables a plugin which the organization of the account enforces. Plugins
        enabled by the settings are not among them.

        Parameters
        ----------
        config
            Configuration of the run.
        plugins
            Names of the plugins the run reported.

        Returns
        -------
        Sequence[str]
            Names of the disabled plugins which were loaded.
        """
        enabled: Mapping[str, bool] = enabled_plugins(config)
        return tuple(name for name in plugins if enabled.get(builtin_key(name)) is False)

    @staticmethod
    def prepare_settings(
        config: ClaudeCodeConfig,
        /,
        *,
        workspace: ClaudeCodeWorkspace,
        tools_server: Mapping[str, BasicValue] | None = None,
    ) -> str:
        """Prepare the isolating ``--settings`` JSON, configured settings are merged over it.

        The lists ``claudeMdExcludes``, ``allowedMcpServers`` and ``deniedMcpServers`` derived
        from ``claude_md`` and ``connectors`` are not replaced by the configured settings, the
        entries of the configured ones are added to them instead. ``claudeMdExcludes`` always
        starts with the ``CLAUDE.md`` of the user. The ``sandbox`` derived from ``sandbox`` of
        the configuration, when ``Bash`` is among the tools, is merged with the configured one
        key by key, the configured keys win - except lists within its ``filesystem`` and
        ``network``, which the configured entries are added to. Reads of the home of the user,
        of the protected directories and of the directories of the other runs are denied by
        it, except for the directories of this run - the working and the additional ones, the
        private ones of ``workspace`` and the ``allowed_reads`` of the configuration.

        Parameters
        ----------
        config
            Configuration of the run.
        workspace
            Directories of the run, the working one among them. The sandbox of ``Bash`` denies
            reading the ones holding the roots of all runs except for the root of this one, and
            the protected ones.
        tools_server
            MCP server entry of the draive tools, allowed next to the configured servers when
            connectors are allowed by an allowlist.

        Returns
        -------
        str
            The JSON of the settings.
        """
        return settings_json(config, workspace, tools_server)

    @staticmethod
    def prepare_files(
        config: ClaudeCodeConfig,
        /,
        *,
        workspace: ClaudeCodeWorkspace,
        instructions: str = "",
        tools_server: Mapping[str, BasicValue] | None = None,
    ) -> Mapping[str, str]:
        """Prepare the contents of the files the arguments point to.

        They carry what the process list must not show - the settings, the MCP servers which
        can have headers and the instructions, which also exceed the limit of an argument.

        Parameters
        ----------
        config
            Configuration of the run.
        workspace
            Directories of the run, see ``prepare_settings``.
        instructions
            Instructions of the agent, no file is prepared without them.
        tools_server
            MCP server entry of the draive tools, added under the reserved ``draive`` name and
            allowed.

        Returns
        -------
        Mapping[str, str]
            Contents of the files by their names.

        Raises
        ------
        ValueError
            When ``tools_server`` is given and the configured MCP servers use the ``draive`` name.
        """
        builders: Mapping[str, Callable[[], str]] = {
            _SETTINGS_FILE: lambda: ClaudeCodeLaunch.prepare_settings(
                config,
                workspace=workspace,
                tools_server=tools_server,
            ),
            _MCP_FILE: lambda: json.dumps(
                {"mcpServers": _servers(config, tools_server)},
                separators=(",", ":"),
                default=json_value,
            ),
            _INSTRUCTIONS_FILE: lambda: instructions,
            _AGENTS_FILE: lambda: json.dumps(
                config.subagents, separators=(",", ":"), default=json_value
            ),
            _SHELL_ENVIRONMENT_FILE: lambda: _shell_environment(workspace),
        }
        return {name: builders[name]() for name in _file_names(config, instructions, tools_server)}

    @staticmethod
    def prepare_arguments(
        config: ClaudeCodeConfig,
        /,
        *,
        workspace: ClaudeCodeWorkspace,
        instructions: str = "",
        session: ClaudeCodeSession = _NO_SESSION,
        tools_server: Mapping[str, BasicValue] | None = None,
    ) -> Sequence[str]:
        """Prepare the arguments running Claude Code headless within the given configuration.

        Parameters
        ----------
        config
            Configuration of the run.
        workspace
            Directories of the run, see ``prepare_settings``. The files the arguments point to
            are within its launch directory, see ``prepare_files``.
        instructions
            Instructions of the agent, added to or replacing the system prompt.
        session
            Persistence of the run within Claude Code sessions.
        tools_server
            MCP server entry of the draive tools, added under the reserved ``draive`` name and
            allowed.

        Returns
        -------
        Sequence[str]
            Arguments of the executable. The prompt is not among them, it is sent to the input.

        Raises
        ------
        ValueError
            When ``tools_server`` is given and the configured MCP servers use the ``draive`` name.
        """
        names: Sequence[str] = _file_names(config, instructions, tools_server)
        files_directory: str = workspace.launch_directory
        arguments: list[str] = [
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--setting-sources",
            ",".join(config.setting_sources),
            "--settings",
            join(files_directory, _SETTINGS_FILE),
            *derived_connectors(config, tools_server).arguments,
            "--forward-subagent-text",
            "--no-chrome",
            # the host answers what the rules do not decide, see ``ClaudeCodePermissionHandling``
            "--permission-prompt-tool",
            "stdio",
            "--permission-mode",
            config.permission_mode,
            "--model",
            config.model,
            "--tools",
            ",".join(config.tools),
            *_plugin_arguments(config),
            *_permission_arguments(config, tools_server, workspace),
            *_extension_arguments(config, names, files_directory),
            *derived_claude_md(config, workspace).arguments,
            *_session_arguments(session),
        ]
        if _INSTRUCTIONS_FILE in names:
            flag: str = (
                "--system-prompt-file"
                if config.system_prompt == "replace"
                else "--append-system-prompt-file"
            )
            arguments.extend((flag, join(files_directory, _INSTRUCTIONS_FILE)))

        if config.max_turns is not Missing:
            arguments.extend(("--max-turns", str(config.max_turns)))

        if config.max_budget_usd is not Missing:
            arguments.extend(("--max-budget-usd", str(config.max_budget_usd)))

        if config.fallback_model is not Missing:
            arguments.extend(("--fallback-model", config.fallback_model))

        if config.output_schema is not Missing:
            arguments.extend(("--json-schema", json.dumps(config.output_schema)))

        if config.effort is not Missing:
            arguments.extend(("--effort", config.effort))

        if config.stream_deltas:
            arguments.append("--include-partial-messages")

        return tuple(arguments)

    @staticmethod
    def prepare_environment(
        config: ClaudeCodeConfig,
        /,
        *,
        workspace: ClaudeCodeWorkspace,
        base_url: str | None = None,
        trace_context: Mapping[str, str] | None = None,
        resource_attributes: Mapping[str, str] | None = None,
        parent: Mapping[str, str] | None = None,
        credential: ClaudeCodeResolvedCredential | Missing = Missing,
    ) -> Mapping[str, str]:
        """Prepare the environment of the process, nothing is taken from the parent besides a few
        connectivity variables.

        Parameters
        ----------
        config
            Configuration of the run.
        workspace
            Directories of the run, the process gets its private ones.
        base_url
            Custom API endpoint, i.e. a gateway.
        trace_context
            Trace context of the executing agent, ``traceparent`` and ``tracestate``.
        resource_attributes
            Resource attributes of the exported telemetry in addition to the configured ones.
        parent
            Environment inherited from, the one of the process by default.
        credential
            The credential of the run, an access token declares its scopes within the environment.

        Returns
        -------
        Mapping[str, str]
            Environment of the process, without the credential descriptor and the marker.
        """
        environment: dict[str, str] = dict(
            ClaudeCodeLaunch.inherited_environment(parent, extra=config.inherit_env),
        )
        environment.update(
            {
                "HOME": workspace.home,
                "TMPDIR": workspace.temporary_directory,
                "CLAUDE_CONFIG_DIR": workspace.config_directory,
                # sandboxed `Bash` takes its temporary directory from here, a short one
                # when it is sandboxed - the process itself keeps the private one
                "CLAUDE_CODE_TMPDIR": workspace.temporary_directory
                if workspace.sandbox_temporary is Missing
                else workspace.sandbox_temporary,
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
                "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
                "CLAUDE_CODE_MCP_ALLOWLIST_ENV": "1",
            }
        )
        if not is_linux():
            # the commands get no credentials of the process - not set on Linux, where the
            # scrubbing profile of the sandbox opens host-wide writable roots (/tmp, /var, /home...)
            environment["CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"] = "1"

        if base_url:
            environment["ANTHROPIC_BASE_URL"] = base_url

        environment.update(_credential_environment(credential))
        environment.update(derived_connectors(config, None).environment)
        environment.update(derived_claude_md(config, workspace).environment)

        match config.compaction:
            case ClaudeCodeAutoCompaction(percent=percent, window=window):
                if percent is not Missing:
                    environment["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(percent)

                if window is not Missing:
                    environment["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(window)

            case ClaudeCodeNoCompaction():
                pass  # disabled by the settings

        if config.telemetry is not Missing:
            environment.update(
                _telemetry_environment(config.telemetry, trace_context, resource_attributes)
            )

        if config.sandboxes_bash:
            # sandboxed commands of ``Bash`` run with a home of their own - the file is read by
            # the process, never by the commands, the launch directory is hidden from them
            environment["CLAUDE_ENV_FILE"] = join(
                workspace.launch_directory, _SHELL_ENVIRONMENT_FILE
            )

        environment.update(config.env)
        return environment

    @staticmethod
    def inherited_environment(
        parent: Mapping[str, str] | None = None,
        /,
        *,
        extra: Sequence[str] = (),
    ) -> Mapping[str, str]:
        """Pick the variables a process inherits - connectivity ones and the given extra names.

        Parameters
        ----------
        parent
            Environment inherited from, the one of the process by default.
        extra
            Names of additional variables to take.

        Returns
        -------
        Mapping[str, str]
            The inherited variables which are set.
        """
        source: Mapping[str, str] = os.environ if parent is None else parent
        return {name: source[name] for name in (*_INHERITED_ENV, *extra) if name in source}

    @staticmethod
    def verify_connectors(
        config: ClaudeCodeConfig,
        credential: ClaudeCodeResolvedCredential | Missing,
        /,
    ) -> None:
        """Refuse account connectors with a credential which can not use them.

        Parameters
        ----------
        config
            Configuration of the run.
        credential
            The resolved credential of the run.

        Raises
        ------
        ClaudeCodeUnavailable
            When connectors are enabled and the credential does not declare ``user:mcp_servers``.
        """
        match config.connectors:
            case ClaudeCodeNoConnectors():
                return

            case ClaudeCodeAccountConnectors():
                pass

        if credential is Missing:
            raise ClaudeCodeUnavailable("account connectors need a ClaudeCodeLocalLogin credential")

        match credential:
            case ClaudeCodeAccessToken(scopes=scopes) if _CONNECTORS_SCOPE in scopes:
                return

            case ClaudeCodeAccessToken():
                raise ClaudeCodeUnavailable(
                    f"the login has no '{_CONNECTORS_SCOPE}' scope, log in again with"
                    " `claude /login` on a claude.ai account"
                )

            case ClaudeCodeApiKey() | ClaudeCodeOAuthToken():
                raise ClaudeCodeUnavailable(
                    "account connectors need a ClaudeCodeLocalLogin, an API key or a token of"
                    f" `claude setup-token` has no '{_CONNECTORS_SCOPE}' scope"
                )

    @staticmethod
    def verify_sandbox(
        config: ClaudeCodeConfig,
        environment: Mapping[str, str],
        /,
    ) -> None:
        """Refuse a sandbox which can not start for its tools missing.

        Claude Code builds its sandbox of bubblewrap and relays the network of its commands with
        socat on Linux, and it fails every command - or itself - without either of them.

        Parameters
        ----------
        config
            Configuration of the run.
        environment
            Environment of the process, its ``PATH`` is where the tools are looked up.

        Raises
        ------
        ClaudeCodeUnavailable
            When the commands of ``Bash`` are sandboxed, on Linux, and ``bwrap`` or ``socat`` is
            not found within the ``PATH`` of the process.
        """
        if not is_linux() or not config.sandboxes_bash:
            return

        path: str = environment.get("PATH", os.defpath)
        for tool, package in _SANDBOX_TOOLS:
            if shutil.which(tool, path=path) is None:
                raise ClaudeCodeUnavailable(
                    f"the sandbox of Claude Code needs '{tool}' (package '{package}') within the"
                    " PATH of the process, install it or use ClaudeCodeNoSandbox()"
                )

    @staticmethod
    def verify_claude_md(
        config: ClaudeCodeConfig,
        /,
    ) -> None:
        """Refuse loading ``CLAUDE.md`` which can not work with the rest of the configuration.

        Parameters
        ----------
        config
            Configuration of the run.

        Raises
        ------
        ClaudeCodeUnavailable
            When ``CLAUDE.md`` of the working directory is loaded without the ``directory`` of the
            configuration, or the additional directories are excluded and one has glob characters.
        """
        match config.claude_md:
            case ClaudeCodeNoClaudeMd():
                return

            case ClaudeCodeProjectClaudeMd(additional_directories=additional):
                if config.directory is Missing:
                    raise ClaudeCodeUnavailable(
                        "loading CLAUDE.md of the working directory needs the directory of the"
                        " configuration"
                    )

                match additional:
                    case ClaudeCodeLoadAdditionalClaudeMd():
                        return

                    case ClaudeCodeSkipAdditionalClaudeMd():
                        for other in config.additional_directories:
                            if any(char in other for char in _GLOB_CHARACTERS):
                                raise ClaudeCodeUnavailable(
                                    f"additional directory '{other}' has glob characters, its"
                                    " CLAUDE.md can not be excluded"
                                )

    @staticmethod
    def verify_allowed_servers(
        config: ClaudeCodeConfig,
        /,
    ) -> None:
        """Refuse an allowlist of connectors which can not allow the configured MCP servers.

        Parameters
        ----------
        config
            Configuration of the run.

        Raises
        ------
        ClaudeCodeUnavailable
            When connectors are allowed by URLs and a configured MCP server has a name which an
            allowlist can not match.
        """
        match config.connectors:
            case ClaudeCodeNoConnectors():
                return

            case ClaudeCodeAccountConnectors(allowed=allowed):
                match allowed:
                    case ClaudeCodeAllConnectors():
                        return

                    case ClaudeCodeConnectorsAt():
                        for name in config.mcp_servers:
                            if _ALLOWED_SERVER_NAME.fullmatch(name) is None:
                                raise ClaudeCodeUnavailable(
                                    f"MCP server '{name}' can not be allowed next to the allowed"
                                    " connectors, its name has to be made of letters, digits,"
                                    " '_' and '-'"
                                )


def _plugin_arguments(
    config: ClaudeCodeConfig,
    /,
) -> Sequence[str]:
    if not config.plugin_directories:
        return ("--disable-slash-commands",)  # plugins bring their own

    return tuple(
        argument for plugin in config.plugin_directories for argument in ("--plugin-dir", plugin)
    )


def _permission_arguments(
    config: ClaudeCodeConfig,
    tools_server: Mapping[str, BasicValue] | None,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Sequence[str]:
    allowed: Sequence[str] = (
        scoped_tools(config) if config.allowed_tools is Missing else config.allowed_tools
    )
    if tools_server is not None:
        allowed = (*allowed, TOOLS_SERVER_RULE)

    arguments: list[str] = []
    if allowed:
        arguments.extend(("--allowedTools", ",".join(allowed)))

    # the file tools do not run within the sandbox, they are refused what it hides as well
    denied: Sequence[str] = (
        *config.disallowed_tools,
        *_file_tool_denials(config, workspace),
        *(
            f"Edit({file_pattern(spelling)})"
            for spelling in all_spellings(project_settings(config, workspace))
        ),
    )
    if denied:
        arguments.extend(("--disallowedTools", ",".join(denied)))

    return tuple(arguments)


def _file_names(
    config: ClaudeCodeConfig,
    instructions: str,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> Sequence[str]:
    # the only place deciding which files a launch carries, its arguments and environment
    # reference these
    return tuple(
        name
        for name, carried in (
            (_SETTINGS_FILE, True),
            (_MCP_FILE, bool(_servers(config, tools_server))),
            (_INSTRUCTIONS_FILE, bool(instructions)),
            (_AGENTS_FILE, bool(config.subagents)),
            (_SHELL_ENVIRONMENT_FILE, config.sandboxes_bash),
        )
        if carried
    )


def _shell_environment(
    workspace: ClaudeCodeWorkspace,
    /,
) -> str:
    # Claude Code inlines the file into every command, also into the excluded ones, which run
    # outside of the sandbox and must keep the home of the process - the writable one of
    # sandboxed commands would let them plant files (`.gitconfig`) read by excluded commands.
    # Only the sandboxed commands have SANDBOX_RUNTIME set
    home: str = shlex.quote(workspace.shell_home)
    return f'if [ "${{SANDBOX_RUNTIME-}}" = 1 ]; then export HOME={home}; fi\n'


def _file_tool_denials(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Sequence[str]:
    denied: Sequence[str]
    allowed: Sequence[str]
    match config.sandbox:
        case ClaudeCodeSandbox() as sandbox:
            denied, allowed = read_scopes(config, sandbox, workspace)

        case ClaudeCodeNoSandbox():  # only what is never for the run
            denied = all_spellings(workspace.protected)
            allowed = ()

    return tuple(
        f"{tool}({pattern})"
        for root in denied
        for pattern in hidden_patterns(normpath(root), tuple(normpath(path) for path in allowed))
        for tool in _FILE_TOOL_RULES
    )


def _servers(
    config: ClaudeCodeConfig,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> Mapping[str, Mapping[str, BasicValue]]:
    if tools_server is None:
        return config.mcp_servers

    if TOOLS_SERVER_KEY in config.mcp_servers:
        raise ValueError(
            f"The MCP server name '{TOOLS_SERVER_KEY}' is reserved for the draive tools"
        )

    return {**config.mcp_servers, TOOLS_SERVER_KEY: tools_server}


def _extension_arguments(
    config: ClaudeCodeConfig,
    names: Sequence[str],
    files_directory: str,
    /,
) -> Sequence[str]:
    arguments: list[str] = []
    if _MCP_FILE in names:
        arguments.extend(("--mcp-config", join(files_directory, _MCP_FILE)))

    if _AGENTS_FILE in names:
        arguments.extend(("--agents", join(files_directory, _AGENTS_FILE)))

    for additional in config.additional_directories:
        arguments.extend(("--add-dir", additional))

    return tuple(arguments)


def _session_arguments(
    session: ClaudeCodeSession,
    /,
) -> Sequence[str]:
    match session:
        case ClaudeCodeNoSession():
            return ("--no-session-persistence",)

        case ClaudeCodeNewSession(identifier=identifier):
            return ("--session-id", identifier)

        case ClaudeCodeResumedSession(identifier=identifier):
            # a resumed session keeps the system prompt of its first request, which makes it
            # ignore instructions which changed since
            return ("--resume", identifier, "--system-prompt-snapshot", "off")


def _credential_environment(
    credential: ClaudeCodeResolvedCredential | Missing,
    /,
) -> Mapping[str, str]:
    if credential is Missing:
        return {}

    match credential:
        case ClaudeCodeAccessToken(scopes=scopes):
            # a token handed over this way is assumed to have the inference scopes only, scopes
            # are not secret
            return {"CLAUDE_CODE_OAUTH_SCOPES": " ".join(scopes)}

        case ClaudeCodeApiKey() | ClaudeCodeOAuthToken():
            return {}


def _telemetry_environment(
    telemetry: ClaudeCodeTelemetry,
    trace_context: Mapping[str, str] | None,
    resource_attributes: Mapping[str, str] | None,
    /,
) -> Mapping[str, str]:
    interval: str = str(telemetry.export_interval_ms)
    environment: dict[str, str] = {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        "OTEL_METRICS_EXPORTER": "otlp" if "metrics" in telemetry.signals else "none",
        "OTEL_LOGS_EXPORTER": "otlp" if "logs" in telemetry.signals else "none",
        "OTEL_EXPORTER_OTLP_PROTOCOL": telemetry.protocol,
        "OTEL_METRIC_EXPORT_INTERVAL": interval,
        "OTEL_LOGS_EXPORT_INTERVAL": interval,
        "OTEL_TRACES_EXPORT_INTERVAL": interval,
    }
    if "traces" in telemetry.signals:
        environment["OTEL_TRACES_EXPORTER"] = "otlp"
        environment["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] = "1"

    if telemetry.endpoint is not Missing:
        environment["OTEL_EXPORTER_OTLP_ENDPOINT"] = telemetry.endpoint

    if telemetry.headers is not Missing:
        environment["OTEL_EXPORTER_OTLP_HEADERS"] = telemetry.headers

    attributes: Mapping[str, str] = {
        "service.name": "claude-code",
        **telemetry.resource_attributes,
        **(resource_attributes or {}),
    }
    environment["OTEL_RESOURCE_ATTRIBUTES"] = ",".join(
        f"{quote(key, safe='')}={quote(value, safe='')}" for key, value in attributes.items()
    )

    if telemetry.log_prompts:
        environment["OTEL_LOG_USER_PROMPTS"] = "1"

    if telemetry.log_tool_details:
        environment["OTEL_LOG_TOOL_DETAILS"] = "1"

    if telemetry.log_tool_content:
        environment["OTEL_LOG_TOOL_CONTENT"] = "1"

    if telemetry.propagate_trace and trace_context:
        if traceparent := trace_context.get("traceparent"):
            environment["TRACEPARENT"] = traceparent

        if tracestate := trace_context.get("tracestate"):
            environment["TRACESTATE"] = tracestate

    return environment
