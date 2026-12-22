import json
import os
import pwd
import sys
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from fnmatch import fnmatchcase
from functools import cache
from os.path import join, normpath, realpath
from typing import Any, Final, NamedTuple, cast

from haiway import BasicValue, Missing

from draive.claude._rules import file_pattern, hidden_patterns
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
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.claude.login import LOGIN_VARIABLE, login_linked
from draive.claude.tools import TOOLS_SERVER_KEY, TOOLS_SERVER_RULE
from draive.claude.workspace import CREDENTIALS_FILE, LAUNCH_PREFIX, ClaudeCodeWorkspace

__all__ = (
    "BUILTIN_PLUGIN_PREFIX",
    "Derived",
    "additional_directories",
    "all_spellings",
    "builtin_key",
    "command_reads",
    "credential_variables",
    "derived_claude_md",
    "derived_connectors",
    "enabled_plugins",
    "file_tool_denials",
    "is_linux",
    "json_value",
    "project_settings",
    "read_scopes",
    "runtime_reads",
    "settings_value",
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
    "cc-plugin-flag",
    "cc-plugin-flag-gate",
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


# the rules of the file tools hiding what the sandbox hides from commands, the ones of ``Edit``
# apply to every tool which changes files
_FILE_TOOL_RULES: Final[tuple[str, ...]] = ("Read", "Edit")
# the root of the firmlinks of macOS, case folded
_DATA_VOLUME: Final[str] = "/system/volumes/data"
# characters of glob syntax besides `*` and `?`, of any glob engine of the sandbox
_OTHER_GLOB_SYNTAX: Final[str] = "[]\\(){}"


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


def additional_directories(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Sequence[str]:
    if isinstance(config.claude_md, ClaudeCodeProjectClaudeMd) and normpath(
        workspace.directory
    ) not in map(normpath, config.additional_directories):
        return (*config.additional_directories, workspace.directory)

    return tuple(config.additional_directories)


def derived_claude_md(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Derived:
    match config.claude_md:
        case ClaudeCodeNoClaudeMd():
            return Derived((), {}, {})

        case ClaudeCodeProjectClaudeMd(additional_directories=additional):
            environment: Mapping[str, str] = {"CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD": "1"}
            match additional:
                case ClaudeCodeLoadAdditionalClaudeMd():
                    return Derived((), environment, {})

                case ClaudeCodeSkipAdditionalClaudeMd():
                    excluded: Sequence[str] = tuple(
                        path
                        for other in _other_directories(config, workspace.directory)
                        for path in (join(other, "CLAUDE.md"), join(other, ".claude", "CLAUDE.md"))
                    )
                    return Derived(
                        (),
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
    # a path can be a link, /tmp is one on macOS - the sandbox sees either of the spellings. A real
    # path within the target of a link of the root is spelled through that link as well, Claude
    # Code checks the paths of commands, i.e. their redirections, as `/tmp/...` and not as
    # `/private/tmp/...`
    try:
        real: str = realpath(path)

    except ValueError as exc:  # a NUL byte or a character the file system can not encode
        raise ClaudeCodeUnavailable(f"path {path!r} is not a valid path") from exc

    aliases: list[str] = []
    for link, target in _root_links():
        for spelling in (path, real):
            if spelling == target or spelling.startswith(target + os.sep):
                aliases.append(link + spelling[len(target) :])

    return tuple(dict.fromkeys((path, real, *aliases)))


@cache
def _root_links() -> tuple[tuple[str, str], ...]:
    # the links of the root and their targets, ``/tmp``, ``/var`` and ``/etc`` on macOS
    try:
        with os.scandir(os.sep) as entries:
            links: tuple[str, ...] = tuple(entry.path for entry in entries if entry.is_symlink())

    except OSError:
        return ()

    return tuple(
        (link, target)
        for link in sorted(links)
        if (target := realpath(link)) != link and os.path.isdir(target)
    )


def _canonical(
    path: str,
    /,
) -> str:
    # the one spelling of a path the protections compare and deny. Names of Linux are exact. The
    # file systems of macOS ignore the unicode form of a name - decomposed here, the form canonical
    # caseless matching of unicode compares - and its sandbox resolves the firmlinks of the data
    # volume, ignoring a denial spelled through them: `/System/Volumes/Data/Users` is `/Users`
    normalized: str = normpath(path)
    if is_linux():
        return normalized

    decomposed: str = unicodedata.normalize("NFD", normalized)
    prefix: str = decomposed[: len(_DATA_VOLUME)]
    rest: str = decomposed[len(_DATA_VOLUME) :]
    if prefix.casefold() == _DATA_VOLUME and (not rest or rest.startswith(os.sep)):
        return rest or os.sep

    return decomposed


def _folded(
    name: str,
    /,
) -> str:
    # macOS ignores the case of names too - the canonical caseless form of unicode
    return name if is_linux() else unicodedata.normalize("NFD", name.casefold())


def _canonical_spellings(
    paths: Iterable[str],
    /,
) -> tuple[str, ...]:
    # the spellings of the paths as given and in the canonical form of each
    return _unique(
        tuple(
            spelling
            for path in paths
            for spelling in (*spellings(path), *map(_canonical, spellings(_canonical(path))))
        )
    )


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


def runtime_reads() -> tuple[str, ...]:
    # Executables, shared libraries, devices and public OS configuration needed by shells.
    # User toolchains outside these roots must be given explicitly as allowed_reads.
    # Within the root read denial these are the only paths commands read besides the directories
    # of the run.
    paths: tuple[str, ...] = (
        "/bin",
        "/sbin",
        "/usr",
        "/lib",
        "/lib64",
        "/dev",
        "/etc/hosts",
        "/etc/resolv.conf",
        "/etc/nsswitch.conf",
        "/etc/passwd",
        "/etc/group",
        "/etc/localtime",
        "/etc/ssl",
        "/etc/ld.so.cache",
        "/etc/alternatives",  # Debian links default tools through it, `cc` among them
        "/etc/zshenv",
        "/etc/zprofile",
        "/etc/zshrc",
        "/etc/bashrc",
        "/etc/bash.bashrc",
    )
    if not is_linux():
        paths = (*paths, "/System", "/Library/Apple")

    return _unique(all_spellings(paths))


def command_reads() -> tuple[str, ...]:
    # what commands read besides ``runtime_reads``, never the file tools - the rules of the file
    # tools spelled under ``/var`` would hide ``/private/var`` too. On macOS the time zone and the
    # developer tools: ``/usr/bin/git``, ``python3``, ``make`` and the like are shims of ``xcrun``,
    # which reads the selected developer directory through ``/var/select`` and the license record,
    # then runs the tool from that directory. Within the paths the links they go through, see
    # ``link_spellings``
    if is_linux():
        return ()

    selected: str = realpath("/var/db/xcode_select_link")
    bundle: str = selected.split(".app/", 1)[0] + ".app" if ".app/" in selected else selected
    paths: tuple[str, ...] = _unique(
        all_spellings(
            (
                "/var/db/timezone",
                "/var/select",
                "/var/db/xcode_select_link",
                "/Library/Preferences/com.apple.dt.Xcode.plist",
                "/Library/Developer/CommandLineTools",
                "/Applications/Xcode.app",  # the default one when nothing is selected
                bundle,
            )
        )
    )
    return _unique((*paths, *link_spellings((*paths, *runtime_reads()))))


def link_spellings(
    paths: Sequence[str],
    /,
) -> tuple[str, ...]:
    # the macOS sandbox checks every symbolic link a path goes through - ``/etc``, ``/var`` and
    # ``/tmp`` are links to ``/private`` - so reading ``/etc/hosts`` needs the link ``/etc`` too.
    # A rule of the spelling of a link covers the link only, the paths it leads to are checked
    # under their real spelling, ``/var`` does not make ``/private/var`` readable
    if is_linux():
        return ()  # the sandbox of Linux binds the real paths

    links: list[str] = []
    for path in paths:
        ancestor: str = os.path.dirname(normpath(path))
        # up to the root, which is its own parent - `//` as well, POSIX keeps two leading slashes
        while (parent := os.path.dirname(ancestor)) != ancestor:
            if os.path.islink(ancestor):
                links.append(ancestor)

            ancestor = parent

    return _unique(links)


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
    # the launch directory is not among them, what it holds is not for the commands
    # These shapes and absolute paths are checked at the configuration boundary.
    permissions = cast(Mapping[str, BasicValue], config.settings.get("permissions", {}))
    configured_sandbox = cast(Mapping[str, BasicValue], config.settings.get("sandbox", {}))
    filesystem = cast(Mapping[str, BasicValue], configured_sandbox.get("filesystem", {}))
    configured: tuple[str, ...] = (
        *config.additional_directories,
        *cast(Sequence[str], permissions.get("additionalDirectories", ())),
        *cast(Sequence[str], filesystem.get("allowRead", ())),
        *cast(Sequence[str], filesystem.get("allowWrite", ())),
        *sandbox.allowed_writes,
        *config.plugin_directories,  # read only, nothing makes them writable
    )
    # the private directory of the user holds the launch directories and the roots of the other
    # runs, an allowed path at or within it would open them to the run - it is never
    # given by the configuration, in any spelling, case or unicode form the file systems ignore.
    # Only the own directories of the run lie within it. Nor is the store of a login - an allowed
    # read at or within a denied path opens it to commands
    private: tuple[str, ...] = tuple(
        map(_canonical, _canonical_spellings((str(parent_path()), *workspace.protected)))
    )
    if not is_linux():
        # a glob may match the data volume without spelling it, `/System/*/Data/Users`
        private = (*private, *(_DATA_VOLUME + root for root in private))

    for path in (
        *configured,
        *sandbox.allowed_reads,
        *(() if config.directory is Missing else (config.directory,)),
    ):
        for spelling in _canonical_spellings((path,)):
            canonical: str = _canonical(spelling)
            if any(_reaches(canonical, root) for root in private):
                raise ClaudeCodeUnavailable(
                    f"allowed path '{path}' is or may match a path within the private directory"
                    " of the runs or the store of the login, which are never readable by a run"
                )

    own: list[str] = [
        *configured,
        workspace.directory,
        workspace.home,
        workspace.shell_home,
        workspace.config_directory,
        workspace.temporary_directory,
    ]
    runs: Sequence[str] = all_spellings((workspace.runs, str(parent_path())))
    protected: Sequence[str] = _canonical_spellings(workspace.protected)
    short_temporary: str | None = None
    if workspace.sandbox_temporary is not Missing:
        short_temporary = workspace.sandbox_temporary
        own.append(short_temporary)

    return (
        _unique(
            (
                *sandbox.denied_reads,
                os.sep,
                *runs,
                *_home_directories(),
                *protected,
                *(_shared_reads(short_temporary) if short_temporary else ()),
            )
        ),
        _unique(
            (
                *all_spellings(sandbox.allowed_reads),
                *all_spellings(own),
                *runtime_reads(),
            )
        ),
    )


def _reaches(
    pattern: str,
    root: str,
    /,
) -> bool:
    # whether a path the pattern matches can be the root or lie within it - the sandbox expands
    # glob patterns of allowed paths, and a match is allowed within a denied root. Only `*` and
    # `?` are matched here, any other syntax - `**`, classes, escapes, braces, extended globs -
    # may match anything, a class even a separator. A `?` stands for one character of a name which
    # is not plain ASCII in one unicode form, or in a sandbox counting bytes, and more in another -
    # decided before case folding, which turns `ß` into `ss`. Both are canonical, names are
    # compared folded
    segments: list[str] = pattern.split(os.sep)
    for index, name in enumerate(root.split(os.sep)):
        if index == len(segments):
            return False  # an ancestor of the root

        segment: str = segments[index]
        if (
            "**" in segment
            or any(char in segment for char in _OTHER_GLOB_SYNTAX)
            or ("?" in segment and not name.isascii())
        ):
            return True

        if not fnmatchcase(_folded(name), _folded(segment)):
            return False

    return True


def credential_variables(
    config: ClaudeCodeConfig,
    /,
) -> tuple[str, ...]:
    # the variables of the process which sandboxed commands do not see: the inherited ones - unless
    # the configuration gives the variable to the commands as well - and the ones Claude Code sets
    # for itself. Only the owner of this list, ``env`` of the configuration reaches the commands
    return tuple(
        dict.fromkeys(
            (
                *(name for name in config.inherit_env if name not in config.env),
                "CLAUDE_CODE_MESSAGING_TOKEN",
                "CLAUDE_CONFIG_DIR",
                LOGIN_VARIABLE,
                # set by the launch for the process: headers of telemetry carry its credentials
                # and an endpoint of a gateway may carry them too
                "OTEL_EXPORTER_OTLP_HEADERS",
                "ANTHROPIC_BASE_URL",
            )
        )
    )


def write_scopes(
    workspace: ClaudeCodeWorkspace,
    /,
) -> tuple[str, ...]:
    # what commands never write, however a rule allows the file tools to: the protected
    # directories, plain roots which hold nothing of the run. The roots of the runs are not here,
    # the own one is within them and denied writes win over the allowed ones
    return _canonical_spellings(workspace.protected)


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
                    (
                        "allowWrite",
                        _unique((*all_spellings(sandbox.allowed_writes), *home_allowed)),
                    ),
                    (
                        "denyWrite",
                        (
                            *sandbox.denied_writes,
                            *_shared_writes(),
                            *write_scopes(workspace),
                            *all_spellings(project_settings(config, workspace)),
                        ),
                    ),
                    ("denyRead", denied_reads),
                    (
                        "allowRead",
                        _unique((*allowed_reads, *command_reads(), *link_spellings(allowed_reads))),
                    ),
                )
                if paths
            }
            if filesystem:
                settings["filesystem"] = filesystem

            # unset before each sandboxed command
            settings["credentials"] = {
                "envVars": tuple(
                    {"name": name, "mode": "deny"} for name in credential_variables(config)
                )
            }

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
    for key in ("filesystem", "network", "credentials"):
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


def file_tool_denials(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    /,
) -> Sequence[str]:
    # the only owner of the rules refusing the file tools what the sandbox hides from commands, they
    # are sent to the process as a request - never within the settings, whose deny rules Claude
    # Code turns into the denied paths of the sandbox of ``Bash`` too, nor as arguments
    denied: Sequence[str]
    allowed: Sequence[str]
    launches: Sequence[str]  # patterns of launch directories which are not within ``denied``
    match config.sandbox:
        case ClaudeCodeSandbox() as sandbox:
            denied, allowed = read_scopes(config, sandbox, workspace)
            launches = ()  # within the private directory of the user, which is denied

        case ClaudeCodeNoSandbox():  # only what is never for the run
            denied = _canonical_spellings(workspace.protected)
            allowed = ()
            # the launch directories of every run, which hold their private files - the private
            # directory of the user holds the readable roots of the runs too
            launches = tuple(
                f"{file_pattern(spelling)}/{LAUNCH_PREFIX}*"
                for spelling in all_spellings((str(parent_path()),))
            )

    return (
        *(
            f"{tool}({pattern})"
            for root in denied
            for pattern in hidden_patterns(
                normpath(root), tuple(normpath(path) for path in allowed)
            )
            for tool in _FILE_TOOL_RULES
        ),
        *(
            f"{tool}({pattern}{suffix})"
            for pattern in launches
            for suffix in ("", "/**")
            for tool in _FILE_TOOL_RULES
        ),
        *(
            f"Edit({file_pattern(spelling)})"
            for spelling in all_spellings(project_settings(config, workspace))
        ),
        # the links of a login within the readable home, Claude Code checks the real paths too
        *(
            f"{tool}({pattern})"
            for link in (() if workspace.login is None else login_linked(workspace.home))
            for spelling in spellings(link)
            for pattern in hidden_patterns(normpath(spelling), ())
            for tool in _FILE_TOOL_RULES
        ),
        # the store Claude Code falls back to within its own configuration directory, which is
        # readable - never one of a login, which is reached in its own store
        *(
            f"{tool}({file_pattern(join(spelling, CREDENTIALS_FILE))})"
            # of the directory, the link itself is never followed
            for spelling in spellings(workspace.config_directory)
            for tool in _FILE_TOOL_RULES
        ),
    )


def _permissions(
    config: ClaudeCodeConfig,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> Mapping[str, Any]:
    # the rules of the caller reach Claude Code within the settings file - their number is not
    # bounded and a single argument of a process is on Linux. Configured rules of the settings
    # extend the derived ones instead of replacing them. Claude Code applies the rules of its
    # settings to the sandbox of ``Bash`` as well, see ``file_tool_denials``
    allowed: Sequence[str] = (
        config.default_allowed_tools if config.allowed_tools is Missing else config.allowed_tools
    )
    if tools_server is not None:
        allowed = (*allowed, TOOLS_SERVER_RULE)

    derived: Mapping[str, Sequence[str]] = {
        "allow": tuple(dict.fromkeys(allowed)),
        "deny": tuple(dict.fromkeys(config.disallowed_tools)),
    }
    # the configuration verifies it is a mapping
    permissions: dict[str, Any] = dict(
        cast(Mapping[str, Any], config.settings.get("permissions", {}))
    )
    for key, rules in derived.items():
        merged: Sequence[Any] = _merged_list(rules, permissions.get(key, Missing))
        if merged:
            permissions[key] = merged

    # the configuration refuses a mode of the settings, the one of the configuration is this
    permissions["defaultMode"] = config.permission_mode

    return permissions


def settings_value(
    config: ClaudeCodeConfig,
    workspace: ClaudeCodeWorkspace,
    tools_server: Mapping[str, BasicValue] | None,
    /,
) -> Mapping[str, BasicValue]:
    settings: dict[str, Any] = {
        "autoMemoryEnabled": False,
    }
    if isinstance(config.compaction, ClaudeCodeNoCompaction):
        settings["autoCompactEnabled"] = False

    settings.update(config.settings)
    if config.effort is not Missing:
        settings["effortLevel"] = config.effort

    if config.fallback_model is not Missing:
        settings["fallbackModel"] = [
            name.strip() for name in config.fallback_model.split(",") if name.strip()
        ]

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

    settings["permissions"] = _permissions(config, tools_server)

    sandbox: Mapping[str, Any] = _sandbox_settings(config, workspace)
    if sandbox:
        settings["sandbox"] = _merged_sandbox(
            sandbox,
            config.settings.get("sandbox", Missing),
        )

    # the process needs it to stream its output, the configuration can not turn it off
    settings["verbose"] = True

    # plain mappings and lists, the value of a request
    return json.loads(json.dumps(settings, separators=(",", ":"), default=json_value))


def json_value(
    value: object,
    /,
) -> object:
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, Any], value))

    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return list(cast(Sequence[Any], value))

    raise TypeError(f"Unsupported setting value: {type(value).__name__}")
