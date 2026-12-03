from collections.abc import Mapping, Sequence
from math import isfinite
from os.path import isabs
from typing import Annotated, Final, Literal, final

from haiway import BasicValue, Configuration, Default, State, Verifier

__all__ = (
    "CodexConfig",
    "CodexExternalSandbox",
    "CodexIsolatedProject",
    "CodexNoSandbox",
    "CodexProjectContext",
    "CodexProjectInstructions",
    "CodexReadOnlySandbox",
    "CodexSandboxing",
    "CodexTrustedProject",
    "CodexWorkspaceSandbox",
)

_SHELL_PATH: Final[str] = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _absolute_roots(value: Sequence[str]) -> Sequence[str]:
    for root in value:
        if not isabs(root):
            raise ValueError(f"Writable root '{root}' has to be absolute")
    return value


def _absolute_directory(value: str) -> str:
    if not isabs(value):
        raise ValueError(f"Working directory '{value}' has to be absolute")
    return value


def _nonempty(value: str) -> str:
    if not value:
        raise ValueError("Value must not be empty")
    return value


def _positive_number(value: float) -> float:
    if not isfinite(value) or value <= 0:
        raise ValueError("Value has to be finite and positive")
    return value


def _positive_integer(value: int) -> int:
    if value <= 0:
        raise ValueError("Value has to be positive")
    return value


def _environment(value: Mapping[str, str]) -> Mapping[str, str]:
    for name in value:
        # credentials, endpoints and runtime directories are managed by Draive
        if name in ("HOME", "TMPDIR") or name.startswith(("CODEX_", "OPENAI_")):
            raise ValueError(f"Environment variable '{name}' is reserved")
    return value


def _thread_options(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key in value for key in ("threadId", "path", "history", "ephemeral", "cwd")):
        raise ValueError("Thread identity, persistence and working directory are managed by Draive")
    if "config" in value:
        raise ValueError("Codex configuration belongs in CodexConfig.settings")
    return value


def _turn_options(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key in value for key in ("threadId", "cwd")):
        raise ValueError("Turn thread identity and working directory are managed by Draive")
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
        temporary: str | None = None,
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

        if temporary is not None and not self.exclude_tmpdir:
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
    ``project_root_markers`` (``.git`` by default). A workspace managed by Draive,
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
        Draive are denied unless ``Codex(handling=...)`` supplies a handler.
    timeout
        Invocation deadline in seconds, including template instruction resolution,
        waiting for a session lock, configuration staging, execution and client
        callbacks; defaults to 600.
    stop_grace
        Seconds granted to each teardown step, and to cancelled application callbacks
        to finish cleanup; defaults to 2. Teardown interrupts an active turn and waits
        for it to end, closes the app-server input and waits for it to exit, sends
        SIGTERM and waits again, then kills the process group and every command
        found as a descendant of the app-server or, on Linux, carrying the run marker.
        A command which detaches after the last descendant snapshot, or which was
        orphaned by an app-server crash Draive never signalled, can survive on macOS,
        where platform binaries hide their environment. Cleanup can extend beyond the
        invocation deadline.
    max_output_bytes
        Maximum cumulative app-server stdout bytes, including protocol messages;
        defaults to 16 MiB. Stderr is drained without being included in exceptions.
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
    settings
        Raw Codex settings applied last. Nested tables replace the corresponding
        default table; dotted keys override individual nested values. Stored in a
        private configuration file rather than process arguments. The run marker and
        ``TMPDIR`` and ``HOME`` in ``shell_environment_policy.set`` are managed by Draive,
        setting them raises ``ValueError`` when the run starts.
    environment
        Explicit app-server environment variables. HOME, CODEX_HOME, TMPDIR and
        authentication names are reserved. Native shell inheritance is controlled
        separately by ``settings["shell_environment_policy"]``.
    thread_options
        Raw thread start/resume overrides. Top-level thread identity, persistence
        and ``cwd`` fields are managed by Draive. ``developerInstructions`` is
        rejected with ``ValueError`` on resume, as instructions are fixed per
        native thread. Native environment options can affect command locations.
    turn_options
        Raw turn start overrides; top-level ``threadId`` and ``cwd`` are reserved.
    experimental_api
        Opt into experimental app-server parameters, including named permissions
        profiles. Dynamic tools and ChatGPT tokens enable this capability automatically.

    Raises
    ------
    ValidationError
        When limits are not finite and positive, effort is empty, environment names
        are reserved, or protocol options replace fields managed by Draive.
    """

    model: str | None = None
    directory: Annotated[str, Verifier(_absolute_directory)] | None = None
    effort: Annotated[str, Verifier(_nonempty)] | None = None
    sandbox: CodexSandboxing = CodexReadOnlySandbox()
    approval_policy: Literal["never", "untrusted", "on-request"] = "never"
    timeout: Annotated[float, Verifier(_positive_number)] = 600.0
    stop_grace: Annotated[float, Verifier(_positive_number)] = 2.0
    max_output_bytes: Annotated[int, Verifier(_positive_integer)] = 16777216
    project: CodexProjectContext = CodexIsolatedProject()
    shell: bool = False
    web_search: Literal["disabled", "cached", "indexed", "live"] = "disabled"
    settings: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])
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
                "skill_search",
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
        _overlay(options, self.settings)
        return options
