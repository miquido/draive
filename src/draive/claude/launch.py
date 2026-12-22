import json
import os
import re
import shlex
import shutil
from collections.abc import Mapping, Sequence
from os.path import join
from typing import Annotated, Any, Final, Literal, Self, final
from urllib.parse import quote

from haiway import BasicValue, Missing, Sensitive, State

from draive.claude._settings import (
    BUILTIN_PLUGIN_PREFIX,
    additional_directories,
    builtin_key,
    credential_variables,
    derived_claude_md,
    derived_connectors,
    enabled_plugins,
    file_tool_denials,
    is_linux,
    json_value,
    settings_value,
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
    ClaudeCodeProjectClaudeMd,
    ClaudeCodeSkipAdditionalClaudeMd,
    ClaudeCodeTelemetry,
)
from draive.claude.credentials import (
    ClaudeCodeApiKey,
    ClaudeCodeCredential,
    ClaudeCodeLocalLogin,
    ClaudeCodeOAuthToken,
)
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.claude.login import login_environment
from draive.claude.permissions import ClaudeCodePermissionHandling
from draive.claude.sessions import (
    ClaudeCodeNewSession,
    ClaudeCodeNoSession,
    ClaudeCodeResumedSession,
    ClaudeCodeSession,
)
from draive.claude.tools import TOOLS_SERVER_KEY
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.utils._environment import INHERITED_VARIABLES

__all__ = ("ClaudeCodeLaunch",)

_CONNECTORS_SCOPE: Final[str] = "user:mcp_servers"
# what an allowlist of Claude Code accepts as the name of a server
_ALLOWED_SERVER_NAME: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_-]+$")
# not escaped within `claudeMdExcludes`, as escaping is not verified
_GLOB_CHARACTERS: Final[str] = "*?[]{}"

_NO_SESSION: Final[ClaudeCodeNoSession] = ClaudeCodeNoSession()


# what the sandbox of Claude Code runs on within Linux - the executable and its package
_SANDBOX_TOOLS: Final[Sequence[tuple[str, str]]] = (("bwrap", "bubblewrap"), ("socat", "socat"))

# Claude Code reads the first line of its input, the initialize request, up to this many
# characters and fails the run on a longer one
_MAX_INITIALIZE_REQUEST: Final[int] = 268_435_456

# the only file of ``files``, written by the run to its private directory - read by the CLI into
# every ``Bash`` command to hide inherited credentials and give sandboxed commands a home of
# their own while the process keeps its one
_SHELL_ENVIRONMENT_FILE: Final[str] = "shell-environment.sh"

# the process gets nothing of the parent environment but these, anything else of it, i.e. the
# markers of Claude Code running the parent, would change the behavior of the run
_INHERITED_ENV: Final[Sequence[str]] = (*INHERITED_VARIABLES, "TZ", "NODE_EXTRA_CA_CERTS")

# the addresses of the draive tools, never reached through a proxy
_LOOPBACK: Final[Sequence[str]] = ("127.0.0.1", "localhost")
# MCP servers of draive serve the current protocol only, which Claude Code negotiates with them on
# its v2 runtime, the earlier handshake is refused
_NEGOTIATION: Final[Mapping[str, str]] = {
    "MCP_SDK_GENERATION": "v2",
    "MCP_PROTOCOL_NEGOTIATION": "auto",
}

# variables of the environment which carry credentials, redacted from whatever is reported
_SENSITIVE_ENV: Final[Sequence[str]] = ("OTEL_EXPORTER_OTLP_HEADERS",)


@final
class ClaudeCodeLaunch(State):
    """Everything needed to run a Claude Code process.

    Attributes
    ----------
    binary
        Absolute path of the executable.
    arguments
        Arguments of the executable, no credentials among them - the settings, the MCP servers
        and the instructions can carry some, they are sent within the initialize request.
    files
        Contents of the files within the launch directory of ``workspace`` the process reads, by
        their names - the shell environment file only, when ``Bash`` is among the tools. The run
        writes them readable by the user only before starting the process, they are removed with
        the launch directory of the workspace and never a part of the representation.
    workspace
        Directories of the run - the working directory of the process and the launch directory
        of its files, which is private to the run and never readable by its sandbox.
    environment
        Environment of the process without the credential descriptor of a key or a token, which
        the run adds.
        Values such as telemetry headers can be sensitive, it is never a part of the
        representation.
    prompt
        The ``user`` message sent to the process within a single ``stream-json`` line.
    settings
        Settings of the process, the isolating ones with the configured ones merged over them.
        They are sent within the initialize request and the run fails unless the process
        confirms it applied them, never as an argument nor a part of the representation.
    mcp_servers
        MCP servers of the process by name, the draive tools among them. They are sent within the
        initialize request and the run fails unless the process confirms it applied them, when
        there are any.
    subagents
        Subagents of the process by name. They are sent within the initialize request and the run
        fails unless the process reports every one of them, when there are any.
    instructions
        Instructions of the agent, sent within the initialize request, none when empty.
    system_prompt
        Whether the instructions ``append`` to the system prompt of Claude Code or ``replace`` it.
    denied_tools
        Rules refusing the file tools what the sandbox hides from commands, derived from the
        configuration. They are sent to the process as the first message of its input, before the
        prompt, and the run fails unless the process confirms it applied them - they never are
        arguments, a part of the settings nor of the representation.
    additional_directories
        Directories the process works within besides the working one, sent within the same
        message - the process has to confirm it applied them as well.
    plugin_directories
        Directories of the plugins to load, sent within the same message - the process has to
        confirm it loaded them.
    output_schema
        JSON Schema of the structured output, sent within the same message.
    credential
        The only credential of the run. A key or a token is handed over through a file
        descriptor, a local login is reached by the process in its own store - see
        ``ClaudeCodeLocalLogin`` - in the store the workspace was prepared with.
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
        Limit of the standard output of the process in bytes, as a whole and for each of its lines.
    handling
        Handler of the permission requests of the process, every request is denied without it.
    """

    binary: str
    arguments: Sequence[str]
    files: Annotated[Mapping[str, str], Sensitive()]
    environment: Annotated[Mapping[str, str], Sensitive()]
    workspace: ClaudeCodeWorkspace
    prompt: str
    settings: Annotated[Mapping[str, BasicValue], Sensitive()]
    mcp_servers: Annotated[Mapping[str, Mapping[str, BasicValue]], Sensitive()]
    subagents: Annotated[Mapping[str, Mapping[str, BasicValue]], Sensitive()]
    instructions: Annotated[str, Sensitive()]
    system_prompt: Literal["append", "replace"]
    denied_tools: Annotated[Sequence[str], Sensitive()]
    additional_directories: Sequence[str]
    plugin_directories: Sequence[str]
    output_schema: Mapping[str, BasicValue] | Missing
    credential: ClaudeCodeCredential | Missing
    timeout: float
    budget: float
    grace: float
    max_output_bytes: int
    handling: ClaudeCodePermissionHandling | Missing = Missing

    def initialize_request(self) -> Mapping[str, BasicValue]:
        """Prepare the ``initialize`` control request, the first line of the process input.

        It carries what grows with the configuration or can hold credentials and is never an
        argument of the process: ``settings``, ``mcp_servers``, ``subagents``, ``instructions``
        (``systemPrompt`` when it replaces the system prompt, ``appendSystemPrompt`` otherwise),
        ``denied_tools``, ``additional_directories``, ``plugin_directories`` and
        ``output_schema``. The servers, subagents and instructions are left out when there are
        none. The process confirms the settings, the rules, the directories, the plugins and the
        servers in its response and reports the subagents it knows, the instructions and the output
        schema are not reported back.

        Returns
        -------
        Mapping[str, BasicValue]
            The ``request`` of the control request.
        """
        request: dict[str, BasicValue] = {
            "subtype": "initialize",
            "settings": self.settings,
            "disallowedTools": list(self.denied_tools),
            "additionalDirectories": list(self.additional_directories),
            "forwardSubagentText": True,
        }
        if self.mcp_servers:
            request["mcpServers"] = self.mcp_servers

        if self.subagents:
            request["agents"] = self.subagents

        if self.instructions:
            request["systemPrompt" if self.system_prompt == "replace" else "appendSystemPrompt"] = (
                self.instructions
            )

        if self.plugin_directories:
            request["plugins"] = [
                {"type": "local", "path": directory} for directory in self.plugin_directories
            ]

        if self.output_schema is not Missing:
            request["jsonSchema"] = self.output_schema

        return request

    @property
    def redactions(self) -> Sequence[str]:
        """Values redacted from anything reported out of the process output."""
        values: list[str] = (
            [self.credential.value]
            if isinstance(self.credential, ClaudeCodeApiKey | ClaudeCodeOAuthToken)
            else []  # nothing of a login is known
        )
        values.extend(
            self.environment[name]
            for name in _SENSITIVE_ENV
            if self.environment.get(name)  # empty is not worth redacting
        )
        # the token of the draive tools, Claude Code echoes the headers of the servers it reports
        match self.mcp_servers.get(TOOLS_SERVER_KEY):
            case {"headers": {"Authorization": str() as authorization}} if (
                token := authorization.partition(" ")[2]
            ):
                values.append(token)

            case _:
                pass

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
        credential: ClaudeCodeCredential | Missing = Missing,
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
            The only credential of the run, a local login is reached in the store of the login
            the workspace was prepared with.
        base_url
            Custom API endpoint.
        trace_context
            Trace context of the executing agent.
        resource_attributes
            Resource attributes of the exported telemetry.
        tools_server
            MCP server entry of the draive tools and skills, added under the reserved ``draive``
            name and allowed. The environment of a run with it gets ``MCP_SDK_GENERATION=v2`` and
            ``MCP_PROTOCOL_NEGOTIATION=auto``, and ``127.0.0.1`` and ``localhost`` within
            ``NO_PROXY`` and ``no_proxy``, over whatever the inherited and configured ones say;
            either of the two which is unset or empty starts from the value of the other. The
            ``env`` of the settings, which Claude Code applies over its environment, gets the
            same whenever it sets any of these variables. A run without it whose configuration
            has MCP servers gets the two ``MCP_*`` variables only where the inherited and
            configured environment leave them unset.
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
            When account connectors are enabled and the credential is not a local login, the
            credential is a local login and the workspace was not prepared with one, or the
            workspace was prepared with a local login and the credential is not one, the
            configuration of connectors or ``CLAUDE.md`` can not work, or the
            sandbox can not start for its tools missing, or the initialize request exceeds the
            limit of Claude Code, or with ``ClaudeCodeSandbox`` a path the configuration allows
            the run lies within the private directory of the runs - see ``prepare_settings``.
        ValueError
            When ``tools_server`` is given and the configured MCP servers use the ``draive`` name.
        """
        cls.verify_connectors(config, credential)
        # policy: the store of the login is the one of the workspace, resolved once when it was
        # prepared - a local login needs one, a run with other credentials gets nothing of it
        if isinstance(credential, ClaudeCodeLocalLogin) != (workspace.login is not None):
            raise ClaudeCodeUnavailable(
                "a run with a local login needs a workspace prepared with a local login, a run"
                " with other credentials one prepared without"
            )

        cls.verify_allowed_servers(config)
        cls.verify_claude_md(config)
        environment: Mapping[str, str] = cls.prepare_environment(
            config,
            workspace=workspace,
            base_url=base_url,
            trace_context=trace_context,
            resource_attributes=resource_attributes,
        )
        settings: Mapping[str, BasicValue] = cls.prepare_settings(
            config,
            workspace=workspace,
            tools_server=tools_server,
        )
        if tools_server is not None:
            settings = _bridge_settings(settings, environment)
            environment = {**environment, **_bridge_environment(environment)}

        elif config.mcp_servers:
            # a default only, the inherited and configured environment of the run may undo it
            environment = {**_NEGOTIATION, **environment}

        cls.verify_sandbox(config, environment)
        launch: Self = cls(
            binary=binary,
            arguments=cls.prepare_arguments(config, session=session),
            files=cls.prepare_files(config, workspace=workspace),
            environment=environment,
            workspace=workspace,
            prompt=json.dumps(
                {"type": "user", "message": {"role": "user", "content": list(prompt)}},
                separators=(",", ":"),
            ),
            settings=settings,
            mcp_servers=_servers(config, tools_server),
            subagents=config.subagents,
            instructions=instructions,
            system_prompt=config.system_prompt,
            denied_tools=file_tool_denials(config, workspace),
            additional_directories=additional_directories(config, workspace),
            plugin_directories=tuple(config.plugin_directories),
            output_schema=config.output_schema,
            credential=credential,
            timeout=config.timeout,
            budget=config.timeout if budget is None else budget,
            grace=config.stop_grace,
            max_output_bytes=config.max_output_bytes,
        )
        encoded: str = json.dumps(launch.initialize_request(), default=json_value)
        if len(encoded) > _MAX_INITIALIZE_REQUEST:
            raise ClaudeCodeUnavailable(
                "the initialize request of Claude Code exceeds its limit of"
                f" {_MAX_INITIALIZE_REQUEST} characters, the settings, MCP servers, subagents"
                " and instructions are too large"
            )

        return launch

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
    ) -> Mapping[str, BasicValue]:
        """Prepare the isolating settings, configured settings are merged over it.

        The lists ``claudeMdExcludes``, ``allowedMcpServers`` and ``deniedMcpServers`` derived
        from ``claude_md`` and ``connectors`` are not replaced by the configured settings, the
        entries of the configured ones are added to them instead. ``claudeMdExcludes`` always
        starts with the ``CLAUDE.md`` of the user. ``permissions.allow`` and ``permissions.deny``
        start with the ``allowed_tools`` (the default ones when not set, and the draive tools)
        and ``disallowed_tools`` of the configuration, followed by the configured ones, the
        other ``permissions`` keys are kept as configured, ``defaultMode`` is the
        ``permission_mode`` of the configuration and the settings can not give another. The
        rules refusing the file tools what the sandbox hides are not among them, Claude Code
        would apply them to the commands of the sandbox as well - see ``denied_tools`` of the
        launch. The ``sandbox`` derived from ``sandbox`` of the configuration, when ``Bash`` is
        among the tools, is merged with the configured one key by key, the configured keys win -
        except lists within its ``filesystem`` and ``network``, which the configured entries are
        added to. Reads of the home of the user, of the protected directories and of the
        directories of the other runs are denied by it, except for the directories of this run -
        the working and the additional ones, the private ones of ``workspace`` and the
        ``allowed_reads`` of the configuration. Writes to the protected directories are denied
        as well.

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
        Mapping[str, BasicValue]
            The settings, ``verbose`` is always set.

        Raises
        ------
        ClaudeCodeUnavailable
            When the commands of ``Bash`` are sandboxed and the configured working directory or
            a path the configuration allows - the additional, plugin, ``allowed_reads`` and
            ``allowed_writes`` ones and those of ``permissions`` and ``sandbox.filesystem`` of the
            settings - is the private directory of the runs or lies within it in any spelling.
            It holds the launch directories and the roots of the other runs.
        """
        return settings_value(config, workspace, tools_server)

    @staticmethod
    def prepare_files(
        config: ClaudeCodeConfig,
        /,
        *,
        workspace: ClaudeCodeWorkspace,
    ) -> Mapping[str, str]:
        """Prepare the contents of the files the process reads.

        Only the shell environment file is among them, when ``Bash`` is among the tools - the
        settings, MCP servers, subagents and instructions are sent within the initialize request.

        Parameters
        ----------
        config
            Configuration of the run.
        workspace
            Directories of the run, see ``prepare_settings``.

        Returns
        -------
        Mapping[str, str]
            Contents of the files by their names.
        """
        if "Bash" not in config.tools:
            return {}

        return {_SHELL_ENVIRONMENT_FILE: _shell_environment(config, workspace)}

    @staticmethod
    def prepare_arguments(
        config: ClaudeCodeConfig,
        /,
        *,
        session: ClaudeCodeSession = _NO_SESSION,
    ) -> Sequence[str]:
        """Prepare the arguments running Claude Code headless within the given configuration.

        Parameters
        ----------
        config
            Configuration of the run.
        session
            Persistence of the run within Claude Code sessions.

        Returns
        -------
        Sequence[str]
            Arguments of the executable. The prompt is not among them, it is sent to the input.
        """
        arguments: list[str] = [
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--setting-sources",
            ",".join(config.setting_sources),
            # the first line carries initialization settings which the process must confirm
            "--await-initialize",
            "--initialize-fields=settings,disallowedTools,additionalDirectories",
            *derived_connectors(config, None).arguments,
            "--no-chrome",
            # the host answers what the rules do not decide, see ``ClaudeCodePermissionHandling``
            "--permission-prompt-tool",
            "stdio",
            # an argument wins over ``ANTHROPIC_MODEL`` of the environment and of the loaded
            # settings, a setting does not
            "--model",
            config.model,
            "--tools",
            ",".join(config.tools),
            *_plugin_arguments(config),
            *_session_arguments(session),
            # also without the deltas, the API requests of the main agent report their usage
            # only within the stream
            "--include-partial-messages",
        ]
        # Only what has no setting nor a field of the initialize request is an argument, none of
        # them grows with the configuration - the session and turn limits, the model, which wins
        # over ``ANTHROPIC_MODEL`` only as an argument, ``--tools``, a short list of names, and
        # the flags selecting the sources and the initialization. The settings (``verbose`` among
        # them), MCP servers, subagents, instructions, rules, directories, plugins and the output
        # schema are sent within the initialize request, see ``run_process``
        if config.max_turns is not Missing:
            arguments.extend(("--max-turns", str(config.max_turns)))

        if config.max_budget_usd is not Missing:
            arguments.extend(("--max-budget-usd", str(config.max_budget_usd)))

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

        Returns
        -------
        Mapping[str, str]
            Environment of the process, without the credential descriptor. A workspace prepared
            with a local login points the process at its store with
            ``CLAUDE_SECURESTORAGE_CONFIG_DIR``.
        """
        inherited: Mapping[str, str] = os.environ if parent is None else parent
        environment: dict[str, str] = dict(
            ClaudeCodeLaunch.inherited_environment(inherited, extra=config.inherit_env),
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
        # ``CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`` is never set - Claude Code forces the permission mode
        # to ``default`` with it. The shell environment file hides the process variables from
        # every Bash command, see ``credential_variables``.
        if base_url:
            environment["ANTHROPIC_BASE_URL"] = base_url

        if workspace.login is not None:
            environment.update(login_environment(workspace.login, inherited))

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

        if "Bash" in config.tools:
            # the process reads the file into every command, including excluded ones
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
        credential: ClaudeCodeCredential | Missing,
        /,
    ) -> None:
        """Refuse account connectors with a credential which can not use them.

        Only a local login can - whether its account allows them is reported by Claude Code
        after the run started, as connectors it could not use.

        Parameters
        ----------
        config
            Configuration of the run.
        credential
            The credential of the run.

        Raises
        ------
        ClaudeCodeUnavailable
            When connectors are enabled and the credential is not a ``ClaudeCodeLocalLogin``.
        """
        match config.connectors:
            case ClaudeCodeNoConnectors():
                return

            case ClaudeCodeAccountConnectors():
                pass

        if credential is Missing:
            raise ClaudeCodeUnavailable("account connectors need a ClaudeCodeLocalLogin credential")

        match credential:
            case ClaudeCodeLocalLogin():
                return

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
    # runs with skills get it as every run does: Claude Code 2.1.348 reaches no skills of the
    # bridge with or without it (TDS-002 FR-60, D-58)
    if not config.plugin_directories:
        return ("--disable-slash-commands",)  # plugins bring their own

    return ()  # loaded through the initialize request


def _shell_environment(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> str:
    # Claude Code inlines the file into every command, also into the excluded ones, which run
    # outside of the sandbox and must keep the home of the process - the writable one of
    # sandboxed commands would let them plant files (`.gitconfig`) read by excluded commands.
    # Only the sandboxed commands have SANDBOX_RUNTIME set
    names: str = " ".join(shlex.quote(name) for name in credential_variables(config))
    home: str = shlex.quote(workspace.shell_home)
    return f'unset -- {names}\nif [ "${{SANDBOX_RUNTIME-}}" = 1 ]; then export HOME={home}; fi\n'


def _bridge_environment(
    environment: Mapping[str, str],
    /,
) -> Mapping[str, str]:
    # a proxy would see the loopback requests of the draive tools and their token, each variable
    # keeps the entries of whoever set it - a variable unset or empty starts from the other,
    # whose entries a client reading only this one would miss otherwise
    bypassed: dict[str, str] = {}
    for name, other in (("NO_PROXY", "no_proxy"), ("no_proxy", "NO_PROXY")):
        previous: str = environment.get(name) or environment.get(other, "")
        present: set[str] = {entry.strip().lower() for entry in previous.split(",")}
        missing: Sequence[str] = tuple(host for host in _LOOPBACK if host not in present)
        bypassed[name] = ",".join((previous, *missing)) if previous else ",".join(_LOOPBACK)

    return {**_NEGOTIATION, **bypassed}


def _bridge_settings(
    settings: Mapping[str, BasicValue],
    environment: Mapping[str, str],
    /,
) -> Mapping[str, BasicValue]:
    # Claude Code applies the environment of the settings over the one of its process, where it
    # would undo the pins and the loopback bypass - they are applied to it as to the process,
    # over the environment it replaces
    match settings.get("env"):
        case Mapping() as configured:
            pass

        case _:
            return settings

    # strings only, as the configuration verified
    variables: Mapping[str, str] = {
        name: value for name, value in configured.items() if isinstance(value, str)
    }
    pinned: Mapping[str, str] = _bridge_environment({**environment, **variables})
    if not pinned.keys() & configured.keys():
        return settings

    return {**settings, "env": {**configured, **pinned}}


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
