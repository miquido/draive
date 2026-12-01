from collections.abc import Mapping, Sequence
from math import isfinite
from os.path import isabs
from typing import Annotated, Literal, final

from haiway import BasicValue, Configuration, Default, State, Verifier

__all__ = (
    "CodexConfig",
    "CodexExternalSandbox",
    "CodexNoSandbox",
    "CodexReadOnlySandbox",
    "CodexSandbox",
    "CodexWorkspaceSandbox",
)


def _absolute_roots(value: Sequence[str]) -> Sequence[str]:
    for root in value:
        if not isabs(root):
            raise ValueError(f"Writable root '{root}' has to be absolute")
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
        if name in (
            "HOME",
            "CODEX_HOME",
            "TMPDIR",
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "OPENAI_ACCESS_TOKEN",
        ):
            raise ValueError(f"Environment variable '{name}' is reserved")
    return value


def _thread_options(value: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    if any(key in value for key in ("threadId", "path", "history", "ephemeral", "cwd")):
        raise ValueError("Thread identity, persistence and working directory are managed by Draive")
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

    Codex's native protected subtree rules still apply within writable roots.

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
        Exclude the private directory named by ``TMPDIR`` from automatic writable
        roots; ``True`` by default.

    Raises
    ------
    ValidationError
        When a writable root is not absolute.
    """

    writable_roots: Annotated[Sequence[str], Verifier(_absolute_roots)] = ()
    network_access: bool = False
    exclude_slash_tmp: bool = True
    exclude_tmpdir: bool = True

    @property
    def mode(self) -> Literal["workspace-write"]:
        """Return the native thread sandbox mode.

        Returns
        -------
        str
            ``workspace-write``.
        """
        return "workspace-write"

    def policy(self) -> Mapping[str, BasicValue]:
        """Build the native turn sandbox policy.

        Returns
        -------
        Mapping[str, BasicValue]
            Workspace policy with additional roots, network access and temporary
            directory exclusions. The working directory is included among writable
            roots, subject to Codex's native protected subtree rules.
        """
        return {
            "type": "workspaceWrite",
            "writableRoots": list(self.writable_roots),
            "networkAccess": self.network_access,
            "excludeSlashTmp": self.exclude_slash_tmp,
            "excludeTmpdirEnvVar": self.exclude_tmpdir,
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


type CodexSandbox = (
    CodexReadOnlySandbox | CodexWorkspaceSandbox | CodexExternalSandbox | CodexNoSandbox
)
"""Native command isolation policies accepted by ``CodexConfig.sandbox``."""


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
        Existing working directory. When unset, use a temporary workspace for an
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
        Seconds to wait after SIGTERM before killing the remaining process group,
        and for cancelled application callbacks to finish cleanup; defaults to 2.
        Cleanup can extend beyond the invocation deadline.
    max_output_bytes
        Maximum cumulative app-server stdout bytes, including protocol messages;
        defaults to 16 MiB. Stderr is drained without being included in exceptions.
    load_project_instructions
        Load project instruction files, disabled by default. With project settings
        off, read only regular instruction files and store their guidance once in
        the initial user message of a native thread.
    load_project_settings
        Trust and load project Codex settings, disabled by default. This opt-in
        enables the native configuration loader independently of instruction loading.
        Trust applies to the working directory and its project root, resolved with
        ``project_root_markers`` (``.git`` by default).
    shell
        Enable shell and unified execution tools, disabled by default. Raw
        ``settings`` can override these derived flags.
    web_search
        ``disabled`` (default), ``cached``, ``indexed`` or ``live`` search mode.
    settings
        Raw Codex settings applied last. Nested tables replace the corresponding
        default table; dotted keys override individual nested values. Stored in a
        private configuration file rather than process arguments.
    environment
        Explicit app-server environment variables. HOME, CODEX_HOME, TMPDIR and
        authentication names are reserved. Native shell inheritance is controlled
        separately by ``settings["shell_environment_policy"]``.
    thread_options
        Raw thread start/resume overrides. Top-level thread identity, persistence
        and ``cwd`` fields are managed by Draive. ``developerInstructions`` is
        rejected with ``ValueError`` on resume, as instructions are fixed per
        native thread. Its
        ``config`` table overlays ``settings``. Native environment options can
        affect command locations.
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
    directory: str | None = None
    effort: Annotated[str, Verifier(_nonempty)] | None = None
    sandbox: CodexSandbox = CodexReadOnlySandbox()
    approval_policy: Literal["never", "untrusted", "on-request"] = "never"
    timeout: Annotated[float, Verifier(_positive_number)] = 600.0
    stop_grace: Annotated[float, Verifier(_positive_number)] = 2.0
    max_output_bytes: Annotated[int, Verifier(_positive_integer)] = 16777216
    load_project_instructions: bool = False
    load_project_settings: bool = False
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
            "shell_environment_policy": {"inherit": "none"},
            "allow_login_shell": False,
            "skills": {"include_instructions": False, "bundled": {"enabled": False}},
            "memories": {"generate_memories": False, "use_memories": False},
        }
        if not self.load_project_instructions:
            options["project_doc_max_bytes"] = 0
        _overlay(options, self.settings)
        return options
