import asyncio
import errno
import getpass
import hashlib
import json
import os
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast, final
from uuid import uuid4

from haiway import (
    Subprocess,
    SubprocessException,
    ValidationError,
    ctx,
)

from draive.claude.credentials import ClaudeCodeAccessToken, ClaudeCodeLocalLogin
from draive.claude.exceptions import ClaudeCodeLoginUnusable, ClaudeCodeUnavailable
from draive.claude.workspace import CREDENTIALS_FILE, ClaudeCodeWorkspace
from draive.utils._files import write_atomic
from draive.utils._pipes import discarding
from draive.utils._tasks import completed, unwound

__all__ = ("ClaudeCodeLoginFile",)

_DEFAULT_DIRECTORY: Final[str] = "~/.claude"
# a credentials file is a few hundred bytes, anything far larger is not one
_MAX_CREDENTIALS_BYTES: Final[int] = 64 * 1024
# how often a run reads the stored login again on its own, an API rejecting the token wakes it
_POLL_INTERVAL: Final[float] = 15.0
_SECURITY: Final[str] = "/usr/bin/security"
# the item of the default configuration directory, others get a suffix derived from theirs
_KEYCHAIN_SERVICE: Final[str] = "Claude Code-credentials"
_KEYCHAIN_ITEM_MISSING: Final[int] = 44  # exit status of `security` for an item not found
# reading takes milliseconds, a keychain which waits for an approval of the user hangs
_KEYCHAIN_TIMEOUT: Final[float] = 5.0
_KEYCHAIN_GRACE: Final[float] = 0.5  # each step of stopping `security`
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND: Final[timedelta] = timedelta(milliseconds=1)
_EXPIRED: Final[str] = (
    "the access token of the login has expired, log in again with `claude /login` or open"
    " Claude Code so it renews the login, as the user of the login"
)


@final
class ClaudeCodeLoginFile:
    """Credentials file of a single run with a ``ClaudeCodeLocalLogin``.

    Entered with ``held`` only, it owns the file in the launch directory of the run, the link to
    it within the configuration directory of the run and the task which rewrites the file when
    the stored login changes.
    """

    __slots__ = ("_token", "_wake")

    def __init__(
        self,
        token: ClaudeCodeAccessToken,
        wake: asyncio.Event,
        /,
    ) -> None:
        self._token: ClaudeCodeAccessToken = token
        self._wake: asyncio.Event = wake

    @property
    def token(self) -> ClaudeCodeAccessToken:
        """The access token as read when the run started - the file may hold a newer one."""
        return self._token

    def wake(self) -> None:
        """Read the stored login again at once, i.e. when the API rejected the token."""
        self._wake.set()

    @staticmethod
    def directory(
        login: ClaudeCodeLocalLogin,
        /,
    ) -> str:
        """Configuration directory of a login, as the Claude Code of the user resolves it.

        Parameters
        ----------
        login
            The login.

        Returns
        -------
        str
            ``config_directory`` of the login with ``~`` expanded, ``CLAUDE_CONFIG_DIR`` of the
            environment or ``~/.claude`` when it has none.
        """
        return _configured(login) or os.path.expanduser(_DEFAULT_DIRECTORY)

    @staticmethod
    async def verify(
        login: ClaudeCodeLocalLogin,
        /,
    ) -> None:
        """Verify the stored login is readable and its access token has not expired.

        Parameters
        ----------
        login
            The login to verify, nothing of it is kept.

        Raises
        ------
        ClaudeCodeLoginUnusable
            When the login is missing, unreadable, malformed or expired.
        """
        await _usable(login)

    @staticmethod
    @asynccontextmanager
    async def held(
        login: ClaudeCodeLocalLogin,
        workspace: ClaudeCodeWorkspace,
        /,
    ) -> AsyncGenerator[ClaudeCodeLoginFile]:
        """Hand the login to a run through a credentials file, rewritten while the run lasts.

        The access token, its expiry and its scopes - never the refresh token - are written to
        the launch directory of the workspace (mode ``0600``, replaced atomically) and linked as
        ``.credentials.json`` of its configuration directory, replacing whatever is there. The
        stored login is read again every 15 seconds and when woken, the file is rewritten when
        the token, its expiry or its scopes changed - failures meanwhile are logged and keep the
        file as it is. Exiting stops the watching and removes the link while it still leads to
        the file, which goes with the launch directory.

        Parameters
        ----------
        login
            The login of the run.
        workspace
            Directories of the run, exited after this context.

        Yields
        ------
        ClaudeCodeLoginFile
            The file of the run.

        Raises
        ------
        ClaudeCodeLoginUnusable
            When the login is missing, unreadable, malformed or expired.
        ClaudeCodeUnavailable
            When the file or the link can not be written.
        """
        token: ClaudeCodeAccessToken = await _usable(login)
        file: Path = workspace.launch.path / CREDENTIALS_FILE
        link: Path = Path(workspace.config_directory) / CREDENTIALS_FILE
        try:
            if (failure := await _written(file, token)) is not None:
                raise ClaudeCodeUnavailable(
                    f"the credentials file of the run could not be written: {failure}"
                )

            if (failure := await _in_thread(lambda: _linked(link, file))) is not None:
                raise ClaudeCodeUnavailable(
                    f"the credentials file of the run could not be linked: {failure}"
                )

            wake: asyncio.Event = asyncio.Event()
            watcher: asyncio.Task[None] = asyncio.create_task(_watching(login, file, token, wake))
            try:
                yield ClaudeCodeLoginFile(token, wake)

            finally:
                watcher.cancel()
                await unwound(watcher)
                if not watcher.cancelled():
                    watcher.result()  # a failure of the watching is not hidden

        finally:
            # a session root outlives the run, it keeps no link to a file which is gone
            if (failure := await _in_thread(lambda: _unlinked(link, file))) is not None:
                ctx.log_warning(
                    f"The credentials file link of the Claude Code run could not be removed:"
                    f" {failure}"
                )


async def _usable(
    login: ClaudeCodeLocalLogin,
    /,
) -> ClaudeCodeAccessToken:
    outcome: ClaudeCodeAccessToken | str = await _stored(login)
    # raised outside of everything which held the stored content - neither an exception it was
    # read with nor the frames parsing it are a part of this one
    if isinstance(outcome, str):
        raise ClaudeCodeLoginUnusable(outcome)

    if outcome.expires_at <= datetime.now(UTC):
        raise ClaudeCodeLoginUnusable(_EXPIRED)

    return outcome


async def _watching(
    login: ClaudeCodeLocalLogin,
    file: Path,
    token: ClaudeCodeAccessToken,
    wake: asyncio.Event,
    /,
) -> None:
    written: ClaudeCodeAccessToken = token
    reported: str | None = None  # logged once until it changes, the file is read every interval
    while True:
        try:
            await asyncio.wait_for(wake.wait(), timeout=_POLL_INTERVAL)

        except TimeoutError:
            pass

        wake.clear()  # before reading, a wake meanwhile reads again
        outcome: ClaudeCodeAccessToken | str = await _stored(login)
        problem: str | None = None
        if isinstance(outcome, str):
            problem = (
                f"The Claude Code login could not be read, the run keeps its credentials: {outcome}"
            )

        elif outcome != written:  # the token, its expiry or its scopes - all the file holds
            if (failure := await _written(file, outcome)) is None:
                written = outcome
                ctx.log_info("The credentials file of the Claude Code run got the renewed login")

            else:
                problem = (
                    "The credentials file of the Claude Code run could not be rewritten, it keeps"
                    f" the previous login: {failure}"
                )

        if problem != reported:
            if problem is None:
                ctx.log_info("The Claude Code login reaches the run again")

            else:
                ctx.log_warning(problem)

            reported = problem


async def _written(
    file: Path,
    token: ClaudeCodeAccessToken,
    /,
) -> str | None:
    # never the refresh token, Claude Code without one never refreshes nor writes the file
    content: str = json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": token.value,
                "expiresAt": (token.expires_at - _EPOCH) // _MILLISECOND,
                "scopes": list(token.scopes),
            }
        }
    )
    # a new file of the user only, renamed over the one read - a reader gets either the old file
    # or the new one
    return await _in_thread(
        lambda: write_atomic(file, content, prefix=".credentials-", durable=False)
    )


async def _in_thread(
    call: Callable[[], object],
    /,
) -> str | None:
    # waited for also when cancelled - nothing is left changing the directories of the run once
    # its scope removes them
    try:
        await completed(asyncio.create_task(asyncio.to_thread(call)))

    except OSError as exc:
        return exc.strerror or type(exc).__name__

    return None


def _linked(
    link: Path,
    target: Path,
    /,
) -> None:
    temporary: Path = link.with_name(f".credentials-{uuid4().hex}.json")
    os.symlink(target, temporary)
    try:
        os.replace(temporary, link)  # the link itself, whatever was there - never followed

    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _unlinked(
    link: Path,
    target: Path,
    /,
) -> None:
    try:
        if os.readlink(link) != str(target):
            return  # not the link of this run

    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.EINVAL):  # missing, or not a link
            return

        raise

    link.unlink()


async def _stored(
    login: ClaudeCodeLocalLogin,
    /,
) -> ClaudeCodeAccessToken | str:
    if _keychain_platform():
        try:
            # the account of the item is the user of Claude Code, the login name when USER is unset
            account: str = os.environ.get("USER") or getpass.getuser()

        except OSError:
            return "the user of the login is unknown, set USER to the account of its keychain item"

        return await _keychain(_service(login), account)

    return await asyncio.to_thread(
        _load, os.path.join(ClaudeCodeLoginFile.directory(login), CREDENTIALS_FILE)
    )


def _configured(
    login: ClaudeCodeLocalLogin,
    /,
) -> str | None:
    if login.config_directory is not None:  # never empty, verified
        return os.path.expanduser(login.config_directory)

    # Claude Code treats an empty variable as unset, as verified with 2.1.346
    return os.environ.get("CLAUDE_CONFIG_DIR") or None


def _keychain_platform() -> bool:
    return sys.platform == "darwin"


def _service(
    login: ClaudeCodeLocalLogin,
    /,
) -> str:
    # Claude Code names the item after the string of its configuration directory exactly as it
    # gets it, the default one has no suffix
    directory: str | None = _configured(login)
    if directory is None:
        return _KEYCHAIN_SERVICE

    return f"{_KEYCHAIN_SERVICE}-{hashlib.sha256(directory.encode()).hexdigest()[:8]}"


async def _keychain(
    service: str,
    account: str,
    /,
) -> ClaudeCodeAccessToken | str:
    # the item holds the refresh token too - its content is parsed right away and never reaches
    # an exception or a log, only what the parsing returns does
    outcome: ClaudeCodeAccessToken | str
    status: int
    with discarding(failure="Draining the keychain output failed") as discard:
        try:
            async with AsyncExitStack() as stack:
                try:
                    process: Subprocess = await stack.enter_async_context(
                        Subprocess.running(
                            _SECURITY,
                            "find-generic-password",
                            "-s",
                            service,
                            "-a",
                            account,
                            "-w",
                            environment=os.environ,  # as the user runs it, its keychains
                            directory="/",
                            grace=_KEYCHAIN_GRACE,
                        )
                    )

                except SubprocessException as exc:  # carries neither arguments nor environment
                    return f"the keychain can not be read: {exc}"

                # stopped with its process group by the scope, also when it hangs
                process.stdin.close()
                discard(process.stderr)
                try:
                    async with asyncio.timeout(_KEYCHAIN_TIMEOUT):
                        outcome = _parsed(
                            await _bounded(process.stdout, discard),
                            source=f"the keychain item of the login ('{service}')",
                        )
                        status = await process.wait()

                except TimeoutError:
                    discard(process.stdout)  # the rest is read while it is stopped
                    return (
                        f"reading the keychain took longer than {_KEYCHAIN_TIMEOUT:.0f} seconds,"
                        " it may be waiting for an approval"
                    )

        except SubprocessException as exc:
            return f"reading the keychain could not be stopped: {exc}"

    if status == _KEYCHAIN_ITEM_MISSING:
        return (
            f"the login is not in the keychain (item '{service}' of '{account}'), log in with"
            " `claude /login` as the user of the login - its config_directory has to be the"
            " CLAUDE_CONFIG_DIR its Claude Code gets"
        )

    if status != 0:
        return f"the keychain could not be read, `security` exited with {status}"

    return outcome


async def _bounded(
    stream: asyncio.StreamReader,
    discard: Callable[[asyncio.StreamReader], None],
    /,
) -> bytes | None:
    chunks: list[bytes] = []
    size: int = 0
    while chunk := await stream.read(_MAX_CREDENTIALS_BYTES):
        size += len(chunk)
        if size > _MAX_CREDENTIALS_BYTES:
            discard(stream)  # the rest is read while it is stopped
            return None

        chunks.append(chunk)

    return b"".join(chunks)


def _load(
    path: str,
    /,
) -> ClaudeCodeAccessToken | str:
    try:
        with open(path, "rb") as file:
            data: bytes = file.read(_MAX_CREDENTIALS_BYTES + 1)

    except FileNotFoundError:
        return (
            f"the login has no credentials file ({path}), log in with `claude /login` as the"
            " user of the login"
        )

    except OSError as exc:
        return f"the credentials file of the login ({path}) can not be read: {exc.strerror}"

    return _parsed(
        data if len(data) <= _MAX_CREDENTIALS_BYTES else None,
        source=f"the credentials file of the login ({path})",
    )


def _parsed(
    data: bytes | None,
    /,
    *,
    source: str,
) -> ClaudeCodeAccessToken | str:
    if data is None:  # larger than any credentials
        return _malformed(source)

    try:
        content: Any = json.loads(data.decode("utf-8"))

    # malformed JSON or encoding, or nesting deeper than the parser goes - the exceptions and the
    # frames of the parser carry the content
    except ValueError, RecursionError:
        return _malformed(source)

    return _access_token(content, source=source)


def _malformed(
    source: str,
    /,
) -> str:
    return f"{source} is malformed"


def _access_token(
    content: Any,
    /,
    *,
    source: str,
) -> ClaudeCodeAccessToken | str:
    if not isinstance(content, Mapping):
        return _malformed(source)

    login: Any = cast(Mapping[str, Any], content).get("claudeAiOauth")
    if not isinstance(login, Mapping):
        return _malformed(source)

    fields: Mapping[str, Any] = cast(Mapping[str, Any], login)
    value: Any = fields.get("accessToken")
    scopes: Any = fields.get("scopes")
    expires: Any = fields.get("expiresAt")
    if (
        not isinstance(value, str)
        or not isinstance(scopes, list)
        or not all(isinstance(scope, str) for scope in cast(list[Any], scopes))
        or isinstance(expires, bool)
        or not isinstance(expires, int | float)
    ):
        return _malformed(source)

    try:
        return ClaudeCodeAccessToken(
            value=value,
            scopes=tuple(cast(list[str], scopes)),
            # whole milliseconds, exact - written back as they were read
            expires_at=_EPOCH + int(expires) * _MILLISECOND,
        )

    except ValidationError, ValueError, OverflowError:
        return _malformed(source)
