import json
import os
import pwd
import sys
from collections.abc import Iterable, Mapping, Sequence
from os.path import join, normpath, realpath
from typing import Any, Final, NamedTuple, cast

from haiway import BasicValue, Missing

from draive.claude._storage import parent_path
from draive.claude.config import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeAllConnectors,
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
)
from draive.claude.tools import TOOLS_SERVER_KEY
from draive.claude.workspace import ClaudeCodeWorkspace

__all__ = (
    "BUILTIN_PLUGIN_PREFIX",
    "Derived",
    "all_spellings",
    "builtin_key",
    "derived_claude_md",
    "derived_connectors",
    "enabled_plugins",
    "is_linux",
    "json_value",
    "project_settings",
    "read_scopes",
    "settings_json",
    "spellings",
)


type DerivedSetting = Sequence[str | Mapping[str, str]]


class Derived(NamedTuple):
    # what a feature of the configuration adds to the launch
    arguments: Sequence[str]
    environment: Mapping[str, str]
    settings: Mapping[str, DerivedSetting]


# Claude Code registers these plugins on its own - each is disabled, a later version might add
# more which are reported by the started run
BUILTIN_PLUGIN_PREFIX: Final[str] = "cc-plugin-"
_BUILTIN_PLUGINS: Final[Sequence[str]] = (
    "cc-plugin-agents-md",
    "cc-plugin-claude-platform",
    "cc-plugin-claude-test",
    "cc-plugin-diff",
    "cc-plugin-easel",
    "cc-plugin-mermaid",
    "cc-plugin-mods-guide",
    "cc-plugin-plugin-authoring",
    "cc-plugin-privacy",
    "cc-plugin-responsive-mode",
    "cc-plugin-sec-default",
    "cc-plugin-telemetry",
    "cc-plugin-tips",
    "cc-plugin-verbs",
    "cc-plugin-you-should-know",
)


def builtin_key(
    name: str,
    /,
) -> str:
    # plugins are reported without the marketplace their settings keys carry
    return f"{name}@builtin"


def enabled_plugins(
    config: ClaudeCodeConfig,
    /,
) -> Mapping[str, bool]:
    # built-in plugins are disabled, configured ones are added - a plugin can be enabled explicitly
    return {
        **{builtin_key(name): False for name in _BUILTIN_PLUGINS},
        **cast(Mapping[str, bool], config.settings.get("enabledPlugins", {})),
    }


def _user_memory_patterns() -> list[str]:
    home: str = os.path.realpath(os.path.expanduser("~"))
    # exclusions are matched as written - escaping a character keeps it from matching at all, and
    # a glob of a path with `(` or `{` matches nothing, an exact path matches still
    return [
        f"{home}/CLAUDE.md",
        f"{home}/CLAUDE.local.md",
        f"{home}/.claude/CLAUDE.md",
        f"{home}/.claude/**",  # its rules as well
    ]


def derived_connectors(
    config: ClaudeCodeConfig,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> Derived:
    arguments: Sequence[str]
    environment: Mapping[str, str]
    settings: dict[str, DerivedSetting] = {}
    match config.connectors:
        case ClaudeCodeNoConnectors():
            arguments = ("--strict-mcp-config",)  # also keeps the connectors of the account out
            environment = {}

        case ClaudeCodeAccountConnectors(
            wait=wait,
            excluded=excluded_names,
            excluded_urls=excluded_urls,
            allowed=allowed,
        ):
            arguments = ()
            # connectors are not connected yet when the model starts otherwise
            environment = {"MCP_CONNECTION_NONBLOCKING": "0"} if wait else {}
            denied: Sequence[Mapping[str, str]] = (
                *({"serverName": f"claude.ai {name}"} for name in excluded_names),
                *({"serverUrl": url} for url in excluded_urls),
            )
            if denied:
                settings["deniedMcpServers"] = denied

            match allowed:
                case ClaudeCodeAllConnectors():
                    pass

                case ClaudeCodeConnectorsAt(urls=urls):
                    # an allowlist drops every server it does not match, the configured ones and
                    # the draive tools too
                    names: Sequence[str] = (
                        (*config.mcp_servers, TOOLS_SERVER_KEY)
                        if tools_server is not None
                        else tuple(config.mcp_servers)
                    )
                    settings["allowedMcpServers"] = (
                        *({"serverUrl": url} for url in urls),
                        *({"serverName": name} for name in names),
                    )

    # a configured allowlist would drop the draive tools as well, they are added to it
    if (
        tools_server is not None
        and "allowedMcpServers" in config.settings
        and "allowedMcpServers" not in settings
    ):
        settings["allowedMcpServers"] = ({"serverName": TOOLS_SERVER_KEY},)

    return Derived(arguments, environment, settings)


def derived_claude_md(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Derived:
    match config.claude_md:
        case ClaudeCodeNoClaudeMd():
            return Derived((), {}, {})

        case ClaudeCodeProjectClaudeMd(additional_directories=additional):
            # passed on its own, the permissions derived from the additional ones stay as they are
            arguments: Sequence[str] = (
                ()
                if normpath(workspace.directory) in map(normpath, config.additional_directories)
                else ("--add-dir", workspace.directory)
            )
            environment: Mapping[str, str] = {"CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD": "1"}
            match additional:
                case ClaudeCodeLoadAdditionalClaudeMd():
                    return Derived(arguments, environment, {})

                case ClaudeCodeSkipAdditionalClaudeMd():
                    excluded: Sequence[str] = tuple(
                        path
                        for other in _other_directories(config, workspace.directory)
                        for path in (join(other, "CLAUDE.md"), join(other, ".claude", "CLAUDE.md"))
                    )
                    return Derived(
                        arguments,
                        environment,
                        {"claudeMdExcludes": excluded} if excluded else {},
                    )


def all_spellings(
    paths: Iterable[str],
    /,
) -> tuple[str, ...]:
    return tuple(spelling for path in paths for spelling in spellings(path))


def spellings(
    path: str,
    /,
) -> tuple[str, ...]:
    # a path can be a link, /tmp is one on macOS - the sandbox sees either of the spellings
    return tuple(dict.fromkeys((path, realpath(path))))


def _unique(
    paths: Sequence[str],
    /,
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(paths))


def _home_directories() -> tuple[str, ...]:
    homes: list[str] = [os.path.expanduser("~")]
    try:
        homes.append(pwd.getpwuid(os.getuid()).pw_dir)

    except KeyError:
        pass  # the user has no entry, the environment is what there is

    # the root is not a home to hide, nothing could be read within the run then
    return tuple(
        spelling
        for home in dict.fromkeys(homes)
        if os.path.isabs(home) and realpath(home) != os.sep
        for spelling in spellings(home)
    )


def _shared_reads(
    short_temporary: str,
    /,
) -> tuple[str, ...]:
    # the directory of sandboxed `Bash` which Claude Code shares with all of its runs, it is
    # used when the path of a private one is too long - denied while a short one is used, and so
    # are the short ones of the other runs, within the same parent
    uid = os.getuid()
    return (
        f"/tmp/claude-{uid}",  # nosec: B108
        f"/private/tmp/claude-{uid}",
        *spellings(os.path.dirname(short_temporary)),
    )


def _shared_writes() -> tuple[str, ...]:
    # the sandbox of Claude Code makes this directory writable by default, it is shared by all
    # of its runs of the user - a command could leave files for the others. Denied writes win
    # over the allowed ones. The per-uid directory is not writable unless it is the configured
    # temporary one, which is a short private one here, and so is not listed
    if is_linux():
        # a denied path which does not exist is created within the host by every process as a stub,
        # and removed again - runs would race for it
        return ()

    return (
        "/tmp/claude",  # nosec: B108
        "/private/tmp/claude",
    )


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def read_scopes(
    config: ClaudeCodeConfig,
    sandbox: ClaudeCodeSandbox,
    workspace: ClaudeCodeWorkspace,
    /,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # nothing of the user is readable but what the run is given - the home with its keys, a login
    # and the directories of the other runs. The own directories take precedence as allowed reads
    # do within the denied ones. The only owner of what is hidden, the sandbox of ``Bash`` and the
    # rules of the file tools are derived from it
    # the launch directory of the root is not among them, what it holds is not for the commands
    own: list[str] = [
        *config.additional_directories,
        *config.plugin_directories,  # read only, nothing makes them writable
        workspace.directory,
        workspace.home,
        workspace.shell_home,
        workspace.config_directory,
        workspace.temporary_directory,
    ]
    runs: Sequence[str] = all_spellings((workspace.runs, str(parent_path())))
    protected: Sequence[str] = all_spellings(workspace.protected)
    short_temporary: str | None = None
    if workspace.sandbox_temporary is not Missing:
        short_temporary = workspace.sandbox_temporary
        own.append(short_temporary)

    return (
        _unique(
            (
                *sandbox.denied_reads,
                *runs,
                *_home_directories(),
                *protected,
                *(_shared_reads(short_temporary) if short_temporary else ()),
            )
        ),
        _unique(
            (
                *sandbox.allowed_reads,
                *all_spellings(own),
            )
        ),
    )


def _sandbox_settings(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Mapping[str, Any]:
    if not config.sandboxes_bash:
        return {}

    match config.sandbox:
        case ClaudeCodeSandbox() as sandbox:
            denied_reads, allowed_reads = read_scopes(config, sandbox, workspace)
            # the only home commands can write is their own, the one of the process is read by
            # what runs outside of the sandbox - its startup files, caches and configuration
            home_allowed: tuple[str, ...] = spellings(workspace.shell_home)
            # strict - nothing runs outside of the sandbox, nor without it
            settings: dict[str, Any] = {
                "enabled": True,
                "allowUnsandboxedCommands": False,
                "failIfUnavailable": True,
            }
            filesystem: dict[str, Any] = {
                key: tuple(paths)
                for key, paths in (
                    ("allowWrite", _unique((*sandbox.allowed_writes, *home_allowed))),
                    (
                        "denyWrite",
                        (
                            *sandbox.denied_writes,
                            *_shared_writes(),
                            *all_spellings(project_settings(config, workspace)),
                        ),
                    ),
                    ("denyRead", denied_reads),
                    ("allowRead", allowed_reads),
                )
                if paths
            }
            if filesystem:
                settings["filesystem"] = filesystem

            if sandbox.excluded_commands:
                settings["excludedCommands"] = tuple(sandbox.excluded_commands)

            network: dict[str, Any] = {
                key: tuple(domains)
                for key, domains in (
                    ("allowedDomains", sandbox.allowed_domains),
                    ("deniedDomains", sandbox.denied_domains),
                )
                if domains
            }
            if network:
                settings["network"] = network

            return settings

        case ClaudeCodeNoSandbox():
            return {}


def _merged_sandbox(
    derived: Mapping[str, Any],
    configured: object,
    /,
) -> Mapping[str, Any]:
    if configured is Missing:
        return derived

    # the configuration verifies it is a mapping
    configured_settings: Mapping[str, Any] = cast(Mapping[str, Any], configured)
    merged: dict[str, Any] = {**derived, **configured_settings}
    for key in ("filesystem", "network"):
        derived_section: object = derived.get(key, Missing)
        configured_section: object = configured_settings.get(key, Missing)
        if not isinstance(derived_section, Mapping) or not isinstance(configured_section, Mapping):
            continue  # nothing to merge, the configured one wins when present

        derived_keys: Mapping[str, Any] = cast(Mapping[str, Any], derived_section)
        configured_keys: Mapping[str, Any] = cast(Mapping[str, Any], configured_section)
        section: dict[str, Any] = {**derived_keys, **configured_keys}
        for name, value in derived_keys.items():
            added: object = configured_keys.get(name)
            # a configured list is added to the derived one, anything else replaces it
            if isinstance(added, Sequence) and not isinstance(added, str | bytes):
                section[name] = _merged_list(cast(Sequence[Any], value), configured_keys[name])

        merged[key] = section

    return merged


def _merged_list(
    derived: DerivedSetting,
    configured: object,
    /,
) -> Sequence[Any]:
    if configured is Missing:
        return derived

    # the configuration verifies it is a list
    return (*derived, *(item for item in cast(Sequence[Any], configured) if item not in derived))


def _other_directories(
    config: ClaudeCodeConfig,
    working: str,
    /,
) -> Sequence[str]:
    return tuple(
        dict.fromkeys(
            normpath(other)
            for other in config.additional_directories
            if normpath(other) != normpath(working)
        )
    )


def project_settings(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Sequence[str]:
    # settings files of the working directory are loaded by project and local sources, a run
    # writing them would configure the later runs of its session with keys - hooks, helpers -
    # which the verified settings refuse
    if not {"project", "local"} & set(config.setting_sources):
        return ()

    root: str = join(workspace.directory, ".claude")
    return (join(root, "settings.json"), join(root, "settings.local.json"))


def settings_json(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> str:
    settings: dict[str, Any] = {
        "autoMemoryEnabled": False,
    }
    if isinstance(config.compaction, ClaudeCodeNoCompaction):
        settings["autoCompactEnabled"] = False

    settings.update(config.settings)
    settings["enabledPlugins"] = enabled_plugins(config)
    derived: dict[str, DerivedSetting] = {
        **derived_claude_md(config, workspace).settings,
        **derived_connectors(config, tools_server).settings,
    }
    # project sources load the `CLAUDE.md` of every parent of the working directory, which
    # reaches the private one of the user within its home whenever the directory is under it,
    # configured exclusions extend the isolating ones instead of lifting them
    derived["claudeMdExcludes"] = (
        *_user_memory_patterns(),
        *derived.get("claudeMdExcludes", ()),
    )
    for key, value in derived.items():
        settings[key] = _merged_list(value, config.settings.get(key, Missing))

    sandbox: Mapping[str, Any] = _sandbox_settings(config, workspace)
    if sandbox:
        settings["sandbox"] = _merged_sandbox(
            sandbox,
            config.settings.get("sandbox", Missing),
        )

    return json.dumps(settings, separators=(",", ":"), default=json_value)


def json_value(
    value: object,
    /,
) -> object:
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, Any], value))

    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return list(cast(Sequence[Any], value))

    raise TypeError(f"Unsupported setting value: {type(value).__name__}")
