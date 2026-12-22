import asyncio
import errno
import os
import stat
import sys
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final, final
from uuid import uuid4

from haiway import State, ctx

from draive.claude._storage import unavailable_on_os_error
from draive.claude.credentials import ClaudeCodeLocalLogin
from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.utils._files import private_directory, remove_tree
from draive.utils._tasks import completed

__all__ = (
    "LOGIN_VARIABLE",
    "ClaudeCodeLoginStore",
    "login_environment",
    "login_linked",
    "login_links",
    "login_protected",
    "login_store",
)

# Claude Code keeps its login where this points, the run keeps its own configuration directory.
# A path is the store, on macOS the keychain item hashed from the path as spelled; empty is the
# default item with its refresh lock in ``$HOME/.claude``, which works on macOS only (2.1.353)
LOGIN_VARIABLE: Final[str] = "CLAUDE_SECURESTORAGE_CONFIG_DIR"
_CLAUDE: Final[str] = ".claude"
_KEYCHAINS: Final[str] = "Library/Keychains"


@final
class _DefaultStore(State):
    directory: str  # ``~/.claude`` of the user


@final
class _DirectoryStore(State):
    directory: str  # exactly as the Claude Code of the user gets it, never normalized


type ClaudeCodeLoginStore = _DefaultStore | _DirectoryStore


def _keychain_platform() -> bool:
    return sys.platform == "darwin"


def login_store(login: ClaudeCodeLocalLogin, /) -> ClaudeCodeLoginStore:
    store: ClaudeCodeLoginStore
    if login.config_directory is not None:  # never empty, verified
        store = _DirectoryStore(directory=os.path.expanduser(login.config_directory))

    elif configured := os.environ.get("CLAUDE_CONFIG_DIR"):  # empty is unset for Claude Code
        store = _DirectoryStore(directory=configured)

    else:
        store = _DefaultStore(directory=os.path.expanduser(f"~/{_CLAUDE}"))

    # policy: the protection of the login has to cover the store the run uses - Claude Code
    # would resolve a relative one against the working directory of the run, not of draive
    if not os.path.isabs(store.directory):
        raise ClaudeCodeUnavailable(
            f"the configuration directory of a local login has to be absolute, {store.directory!r}"
            " is not"
        )

    return store


def login_environment(
    store: ClaudeCodeLoginStore,
    inherited: Mapping[str, str],
    /,
) -> Mapping[str, str]:
    if not _keychain_platform():
        return {LOGIN_VARIABLE: store.directory}

    # the keychain item is looked up for the account in ``USER``, as the Claude Code of the user
    # does - a run without it finds no login (2.1.353). Taken from the environment the run
    # inherits from
    account: Mapping[str, str] = {"USER": inherited["USER"]} if "USER" in inherited else {}
    match store:
        case _DefaultStore():
            return {LOGIN_VARIABLE: "", **account}

        case _DirectoryStore():
            return {LOGIN_VARIABLE: store.directory, **account}


def login_protected(store: ClaudeCodeLoginStore, /) -> Sequence[str]:
    # never readable by the run - normalized, unlike the store, the keychains hold every login
    directory: str = os.path.normpath(store.directory)  # absolute, see ``login_store``
    if _keychain_platform():
        return (directory, os.path.expanduser(f"~/{_KEYCHAINS}"))

    return (directory,)


def login_linked(home: str, /) -> Sequence[str]:
    return (os.path.join(home, _CLAUDE), os.path.join(home, _KEYCHAINS))  # whichever store


@asynccontextmanager
async def login_links(store: ClaudeCodeLoginStore | None, home: str, /) -> AsyncGenerator[None]:
    # macOS finds the keychains and the lock of the default item within the home of the run. A
    # home of a session outlives its run - what a killed run left is replaced or removed. The
    # links are removed on exit while they point where they were put, targets are never touched
    links: dict[str, str] = {}
    if store is not None and _keychain_platform():
        links[os.path.join(home, _KEYCHAINS)] = os.path.expanduser(f"~/{_KEYCHAINS}")
        if isinstance(store, _DefaultStore):
            links[os.path.join(home, _CLAUDE)] = store.directory

    try:
        with unavailable_on_os_error("Claude Code could not link the login of the user"):
            # waited for also when cancelled, nothing changes the home once it is released
            await completed(asyncio.create_task(asyncio.to_thread(_linked, home, links)))

        yield

    finally:
        try:
            await completed(asyncio.create_task(asyncio.to_thread(_unlinked, links)))

        except OSError as exc:
            reason: str = exc.strerror or type(exc).__name__
            ctx.log_warning(f"Claude Code login links were left in the home: {reason}")


def _linked(home: str, links: Mapping[str, str], /) -> None:
    _unlinked({place: None for place in login_linked(home) if place not in links})
    # the sandbox of an earlier run of the session, with another credential, leaves a directory
    # of its own where the link of the default store belongs - only that one, and only as a
    # directory within the run home, never a link, is removed in its place
    own: str = os.path.join(home, _CLAUDE)
    if own in links and stat.S_ISDIR(_mode(own)) and not remove_tree(Path(own)):
        raise OSError(errno.ENOTEMPTY, "the .claude directory of the run home could not be removed")

    for place, target in links.items():
        private_directory(Path(place).parent)
        temporary: str = os.path.join(os.path.dirname(place), f".login-{uuid4().hex}")
        os.symlink(target, temporary)
        try:
            os.replace(temporary, place)  # a link left there is replaced, a directory is not

        except BaseException:
            os.unlink(temporary)
            raise


def _mode(path: str, /) -> int:
    try:
        return os.lstat(path).st_mode  # of the path itself, a link is never followed

    except FileNotFoundError:
        return 0


def _unlinked(links: Mapping[str, str | None], /) -> None:
    # links only, each only while it points at its target when it has one
    for place, target in links.items():
        try:
            current: str = os.readlink(place)

        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.EINVAL):  # missing, or not a link
                continue

            raise

        if target is None or current == target:
            os.unlink(place)
