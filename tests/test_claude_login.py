import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from haiway import ValidationError, ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeAccessToken,
    ClaudeCodeAccountConnectors,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeEvent,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodeLoginUnusable,
    ClaudeCodeResolving,
    ClaudeCodeRunner,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude.login import ClaudeCodeLogins
from tests._claude_cli import alive, write_fake_claude

TOKEN = "sk-ant-oat01-login-access-token"
REFRESHED = "sk-ant-oat01-login-refreshed-token"
REFRESH_TOKEN = "sk-ant-ort01-never-in-a-run"
HOUR_MS = 3_600_000

# fake `claude auth status` - records its invocations and rewrites the credentials file the way a
# refresh does, the `mode` file of the login directory selects the outcome (the environment of
# the refresh is not inherited)
_FAKE_BINARY = """\
#!{python}
import json, os, sys, time

directory = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.environ["HOME"], ".claude")
with open(os.path.join(directory, "invocations"), "a") as file:
    file.write(
        " ".join(sys.argv[1:])
        + "|" + os.environ["HOME"]
        + "|" + os.environ.get("CLAUDE_CONFIG_DIR", "-")
        + "\\n"
    )
mode_file = os.path.join(directory, "mode")
mode = open(mode_file).read() if os.path.exists(mode_file) else "refresh"
if mode in ("hang", "hang-child"):
    # written atomically, a file which exists is complete
    with open(os.path.join(directory, "pid.tmp"), "w") as file:
        file.write(str(os.getpid()))
    os.replace(os.path.join(directory, "pid.tmp"), os.path.join(directory, "pid"))
    if mode == "hang-child":
        import subprocess

        with open(os.path.join(directory, "child.tmp"), "w") as file:
            file.write(str(subprocess.Popen(["sleep", "30"]).pid))
        os.replace(os.path.join(directory, "child.tmp"), os.path.join(directory, "child"))
    time.sleep(30)
if mode == "noisy":  # more than a pipe holds, on both outputs
    sys.stdout.write("o" * 1000000)
    sys.stdout.flush()
    sys.stderr.write("e" * 1000000)
    sys.stderr.flush()
time.sleep(1.0 if mode == "slow" else 0.3)
if mode in ("refresh", "slow", "noisy"):
    with open(os.path.join(directory, ".credentials.json"), "w") as file:
        json.dump(
            {{
                "claudeAiOauth": {{
                    "accessToken": "{refreshed}",
                    "refreshToken": "{refresh}",
                    "expiresAt": int(time.time() * 1000) + 3 * {hour},
                    "scopes": ["user:inference", "user:mcp_servers"],
                }}
            }},
            file,
        )
"""

# holds the lock of a login refresh for `seconds`, optionally replacing the credentials like a
# refresh of another process does
_HOLDER = """\
import fcntl, json, os, sys, time

directory, seconds, refreshed = sys.argv[1], float(sys.argv[2]), sys.argv[3]
descriptor = os.open(os.path.join(directory, ".login-refresh.lock"), os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(descriptor, fcntl.LOCK_EX)
print("held", flush=True)
time.sleep(seconds)
if refreshed:
    with open(os.path.join(directory, ".credentials.json"), "w") as file:
        json.dump(
            {{
                "claudeAiOauth": {{
                    "accessToken": refreshed,
                    "refreshToken": "{refresh}",
                    "expiresAt": int(time.time() * 1000) + 3 * {hour},
                    "scopes": ["user:inference", "user:mcp_servers"],
                }}
            }},
            file,
        )
"""

_PROBE = """\
import fcntl, os, sys

descriptor = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
try:
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(1)
"""


async def _never_running(launch: ClaudeCodeLaunch, /) -> AsyncGenerator[ClaudeCodeEvent]:
    raise AssertionError("not expected to run")
    yield  # pragma: no cover


def _login_directory(
    root: Path,
    *,
    name: str = "login",
    expires_in_ms: int = 3 * HOUR_MS,
    scopes: Any = ("user:inference", "user:mcp_servers"),
) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": TOKEN,
                    "refreshToken": REFRESH_TOKEN,
                    "expiresAt": int(time.time() * 1000) + expires_in_ms,
                    "scopes": list(scopes),
                }
            }
        )
    )
    return directory


def _fake_binary(root: Path) -> str:
    path = root / "claude-refresh"
    path.write_text(
        _FAKE_BINARY.format(
            python=sys.executable,
            refreshed=REFRESHED,
            refresh=REFRESH_TOKEN,
            hour=HOUR_MS,
        )
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _invocations(directory: Path) -> list[str]:
    file = directory / "invocations"
    return file.read_text().splitlines() if file.exists() else []


def _hold_lock(
    directory: Path,
    seconds: float,
    refreshed: str = "",
) -> subprocess.Popen[str]:
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _HOLDER.format(refresh=REFRESH_TOKEN, hour=HOUR_MS),
            str(directory),
            str(seconds),
            refreshed,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "held"
    return holder


def _lock_is_free(directory: Path) -> bool:
    return (
        subprocess.run(
            [sys.executable, "-c", _PROBE, str(directory / ".login-refresh.lock")],
            check=False,
        ).returncode
        == 0
    )


async def _until(condition: Any, seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_a_fresh_token_is_read_as_it_is(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)

    token = await ClaudeCodeLogins().resolve(
        ClaudeCodeLocalLogin(config_directory=str(directory)),
        binary=_fake_binary(tmp_path),
    )

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == TOKEN
    assert tuple(token.scopes) == ("user:inference", "user:mcp_servers")
    assert TOKEN not in repr(token)
    assert _invocations(directory) == []


@pytest.mark.asyncio
async def test_a_token_about_to_expire_is_refreshed_through_claude_code(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins().resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory)),
            binary=_fake_binary(tmp_path),
        )

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    assert REFRESH_TOKEN not in repr(token)
    arguments, home, config = _invocations(directory)[0].split("|")
    assert arguments == "auth status"
    assert home == str(Path.home())
    assert config == str(directory)  # not the default directory, so it is passed


@pytest.mark.asyncio
async def test_the_default_directory_is_not_passed_to_the_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    directory = _login_directory(home, name=".claude", expires_in_ms=60_000)
    monkeypatch.setenv("HOME", str(home))

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins().resolve(
            ClaudeCodeLocalLogin(), binary=_fake_binary(tmp_path)
        )

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    _, seen_home, config = _invocations(directory)[0].split("|")
    assert seen_home == str(home)
    assert config == "-"


@pytest.mark.asyncio
async def test_a_refresh_which_does_not_help_fails_when_expired(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    (directory / "mode").write_text("nothing")

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeUnavailable, match="expired"):
            await ClaudeCodeLogins().resolve(
                ClaudeCodeLocalLogin(config_directory=str(directory)),
                binary=_fake_binary(tmp_path),
            )

    assert len(_invocations(directory)) == 1


@pytest.mark.asyncio
async def test_a_valid_token_shorter_than_the_margin_is_used_without_another_attempt(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    logins = ClaudeCodeLogins()
    binary = _fake_binary(tmp_path)

    async with ctx.scope("test"):
        tokens = [await logins.resolve(login, binary=binary) for _ in range(3)]

    assert [token.value for token in tokens if isinstance(token, ClaudeCodeAccessToken)] == [
        TOKEN
    ] * 3
    assert len(_invocations(directory)) == 1  # the cooldown


@pytest.mark.asyncio
async def test_a_refresh_is_attempted_again_after_the_cooldown(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    logins = ClaudeCodeLogins(cooldown=0)
    binary = _fake_binary(tmp_path)

    async with ctx.scope("test"):
        for _ in range(2):
            await logins.resolve(login, binary=binary)

    assert len(_invocations(directory)) == 2


@pytest.mark.asyncio
async def test_a_refresh_which_hangs_is_not_waited_for_and_killed_at_its_limit(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("hang")
    logins = ClaudeCodeLogins(refresh_timeout=0.2, refresh_limit=1.5)

    async with ctx.scope("test"):
        token = await logins.resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200),
            binary=_fake_binary(tmp_path),
        )
        await _until((directory / "pid").exists)
        pid = int((directory / "pid").read_text())
        assert alive(pid)  # the run went on, the refresh was left running

        await logins.drain()

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == TOKEN  # still valid
    assert not alive(pid)
    assert _lock_is_free(directory)


@pytest.mark.asyncio
async def test_a_refresh_which_hangs_is_killed_with_its_children(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("hang-child")
    logins = ClaudeCodeLogins(refresh_timeout=0.2, refresh_limit=1.5)

    async with ctx.scope("test"):
        await logins.resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200),
            binary=_fake_binary(tmp_path),
        )
        await _until((directory / "child").exists)
        child = int((directory / "child").read_text())
        assert alive(child)

        await logins.drain()

    assert not alive(int((directory / "pid").read_text()))
    await _until(lambda: not alive(child))


@pytest.mark.asyncio
async def test_the_output_of_a_refresh_does_not_block_it(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    (directory / "mode").write_text("noisy")

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins(refresh_limit=5.0).resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory)),
            binary=_fake_binary(tmp_path),
        )

    assert token.value == REFRESHED


@pytest.mark.asyncio
async def test_a_refresh_which_hangs_is_asked_to_terminate_before_it_is_killed(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    binary = tmp_path / "claude-terminating"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, signal, sys, time\n"
        f"marker = pathlib.Path({str(directory / 'terminated')!r})\n"
        # more than a pipe holds, while running and while stopping - it is read meanwhile
        "def stop(*_):\n"
        "    print('x' * 1_000_000, flush=True)\n"
        "    sys.stderr.write('e' * 1_000_000)\n"
        "    sys.stderr.flush()\n"
        "    marker.write_text('x')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('x' * 1_000_000, flush=True)\n"
        "time.sleep(30)\n"
    )
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    logins = ClaudeCodeLogins(refresh_timeout=0.2, refresh_limit=1.0)

    async with ctx.scope("test"):
        token = await logins.resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200),
            binary=str(binary),
        )
        await logins.drain()

    assert token.value == TOKEN  # still valid
    assert (directory / "terminated").exists()
    assert _lock_is_free(directory)


@pytest.mark.asyncio
async def test_a_refresh_which_can_not_be_started_keeps_the_valid_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    warnings = _captured_warnings(monkeypatch)
    logins = ClaudeCodeLogins(refresh_timeout=5.0)

    async with ctx.scope("test"):
        token = await logins.resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200),
            binary=str(tmp_path / "missing" / "claude"),
        )
        await logins.drain()

    assert token.value == TOKEN
    assert any(
        warning.startswith("Claude Code can not be started to refresh the login: ")
        and "No such file or directory" in warning
        for warning in warnings
    )


@pytest.mark.asyncio
async def test_a_refresh_not_waited_for_still_completes_before_the_drain_returns(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    logins = ClaudeCodeLogins(refresh_timeout=0.01)
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)

    async with ctx.scope("test"):
        token = await logins.resolve(login, binary=_fake_binary(tmp_path))
        await logins.drain()

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == TOKEN  # did not wait for the refresh
    assert REFRESHED in (directory / ".credentials.json").read_text()
    assert len(_invocations(directory)) == 1


@pytest.mark.asyncio
async def test_a_refresh_which_can_not_start_is_survived_while_the_token_is_valid(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins().resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200),
            binary=str(tmp_path / "missing"),
        )

    assert isinstance(token, ClaudeCodeAccessToken)


@pytest.mark.asyncio
async def test_concurrent_resolutions_refresh_once(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    binary = _fake_binary(tmp_path)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    logins = ClaudeCodeLogins()

    async with ctx.scope("test"):
        tokens = await asyncio.gather(*(logins.resolve(login, binary=binary) for _ in range(5)))

    assert {token.value for token in tokens if isinstance(token, ClaudeCodeAccessToken)} == {
        REFRESHED
    }
    assert len(_invocations(directory)) == 1


def test_concurrent_resolutions_within_different_event_loops_refresh_once(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    binary = _fake_binary(tmp_path)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    start = threading.Barrier(3)

    async def resolving() -> str:
        async with ctx.scope("test"):
            token = await ClaudeCodeLogins().resolve(login, binary=binary)

        assert isinstance(token, ClaudeCodeAccessToken)
        return token.value

    def in_own_loop() -> str:
        start.wait()  # both loops see the token about to expire, only the file lock serializes
        return asyncio.run(resolving())

    with ThreadPoolExecutor(max_workers=3) as executor:
        values = [future.result() for future in [executor.submit(in_own_loop) for _ in range(3)]]

    assert values == [REFRESHED] * 3
    assert len(_invocations(directory)) == 1


@pytest.mark.asyncio
async def test_a_lock_of_another_process_is_waited_for_and_its_refresh_used(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    holder = _hold_lock(directory, 0.5, refreshed=REFRESHED)

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins().resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory)),
            binary=_fake_binary(tmp_path),
        )

    holder.wait()
    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    assert _invocations(directory) == []  # read again under the lock, nothing left to refresh


@pytest.mark.asyncio
@pytest.mark.parametrize(("expires_in_ms", "valid"), [(60_000, True), (-60_000, False)])
async def test_a_lock_held_for_too_long_fails_only_an_expired_token(
    tmp_path: Path,
    expires_in_ms: int,
    valid: bool,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=expires_in_ms)
    holder = _hold_lock(directory, 3)
    logins = ClaudeCodeLogins(lock_timeout=0.3)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))

    try:
        async with ctx.scope("test"):
            if valid:
                token = await logins.resolve(login, binary=_fake_binary(tmp_path))
                assert isinstance(token, ClaudeCodeAccessToken)
                assert token.value == TOKEN

            else:
                with pytest.raises(ClaudeCodeUnavailable, match="for too long"):
                    await logins.resolve(login, binary=_fake_binary(tmp_path))

            await logins.drain()

    finally:
        holder.kill()
        holder.wait()

    assert _invocations(directory) == []


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to read-only directories")
async def test_an_unusable_lock_fails_only_an_expired_token(tmp_path: Path) -> None:
    valid = _login_directory(tmp_path, name="valid", expires_in_ms=60_000)
    expired = _login_directory(tmp_path, name="expired", expires_in_ms=-60_000)
    logins = ClaudeCodeLogins()
    for directory in (valid, expired):
        directory.chmod(0o500)  # the lock file can not be created

    try:
        async with ctx.scope("test"):
            token = await logins.resolve(
                ClaudeCodeLocalLogin(config_directory=str(valid)),
                binary=_fake_binary(tmp_path),
            )
            assert isinstance(token, ClaudeCodeAccessToken)
            assert token.value == TOKEN

            with pytest.raises(ClaudeCodeUnavailable, match="lock of the login refresh"):
                await logins.resolve(
                    ClaudeCodeLocalLogin(config_directory=str(expired)),
                    binary=_fake_binary(tmp_path),
                )

    finally:
        for directory in (valid, expired):
            directory.chmod(0o700)


@pytest.mark.asyncio
async def test_a_cancelled_refresh_is_completed_and_releases_everything(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    binary = _fake_binary(tmp_path)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    logins = ClaudeCodeLogins()
    descriptors = len(os.listdir("/dev/fd"))

    async with ctx.scope("test"):
        task = asyncio.ensure_future(logins.resolve(login, binary=binary))
        await _until(lambda: bool(_invocations(directory)))  # the refresh is running
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # not left half done - the new token is written
        await _until(lambda: REFRESHED in (directory / ".credentials.json").read_text())
        await _until(lambda: _lock_is_free(directory))
        token = await logins.resolve(login, binary=binary)

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    assert len(_invocations(directory)) == 1
    assert len(os.listdir("/dev/fd")) <= descriptors


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [0.001, 0.05, 0.2])
async def test_a_cancelled_wait_for_the_lock_never_leaks_it(tmp_path: Path, delay: float) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    binary = _fake_binary(tmp_path)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    logins = ClaudeCodeLogins()
    holder = _hold_lock(directory, 0.4)
    descriptors = len(os.listdir("/dev/fd"))

    async with ctx.scope("test"):
        task = asyncio.ensure_future(logins.resolve(login, binary=binary))
        await asyncio.sleep(delay)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        holder.wait()
        # whatever the cancelled resolution left running finishes and lets go of the lock
        await _until(lambda: _lock_is_free(directory))
        token = await ClaudeCodeLogins(lock_timeout=1).resolve(login, binary=binary)
        await logins.drain()  # the refresh of the cancelled resolution, it may still run

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    assert len(os.listdir("/dev/fd")) <= descriptors


@pytest.mark.asyncio
async def test_a_missing_credentials_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    login = ClaudeCodeLocalLogin(config_directory=str(tmp_path / "empty"))

    with pytest.raises(ClaudeCodeUnavailable, match=r"claude /login"):
        await ClaudeCodeLogins().resolve(login, binary="/bin/claude")


def _chain(exception: BaseException | None) -> list[BaseException]:
    chain: list[BaseException] = []
    while exception is not None and exception not in chain:
        chain.append(exception)
        chain.extend(_chain(exception.__cause__))
        exception = exception.__context__

    return chain


def _holds(exception: BaseException, codeword: str) -> bool:
    for current in _chain(exception):
        if codeword in str(current) or codeword in repr(current) or codeword in repr(vars(current)):
            return True

        for frame, _ in traceback.walk_tb(current.__traceback__):
            # the frames of this test hold the codeword they search for
            if frame.f_code.co_filename != __file__ and codeword in repr(frame.f_locals):
                return True

    return False


_MALFORMED = {
    "not json": ("not json " + REFRESH_TOKEN).encode(),
    "not utf-8": b"\xff\xfe" + REFRESH_TOKEN.encode(),
    "array": json.dumps([REFRESH_TOKEN]).encode(),
    "string": json.dumps({"claudeAiOauth": REFRESH_TOKEN}).encode(),
    "no token": json.dumps({"claudeAiOauth": {"refreshToken": REFRESH_TOKEN}}).encode(),
    "bad expiry": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": "soon",
                "scopes": [],
            }
        }
    ).encode(),
    "empty token": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": "",
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [],
            }
        }
    ).encode(),
    "bad scopes": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [1],
            }
        }
    ).encode(),
    "too large": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [],
                "padding": "x" * 70_000,
            }
        }
    ).encode(),
    "nested deep": b'{"claudeAiOauth": {"refreshToken": "'
    + REFRESH_TOKEN.encode()
    + b'", "deep": '
    + b"[" * 30_000
    + b"]" * 30_000
    + b"}}",
    "no scopes": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
            }
        }
    ).encode(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", list(_MALFORMED))
async def test_a_malformed_credentials_file_does_not_leak(tmp_path: Path, variant: str) -> None:
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / ".credentials.json").write_bytes(_MALFORMED[variant])
    login = ClaudeCodeLocalLogin(config_directory=str(directory))

    with pytest.raises(ClaudeCodeUnavailable, match="malformed") as exc_info:
        await ClaudeCodeLogins().resolve(login, binary="/bin/claude")

    exception = exc_info.value
    assert exception.__cause__ is None
    assert exception.__context__ is None
    for codeword in (REFRESH_TOKEN, TOKEN):
        assert not _holds(exception, codeword)


def test_an_access_token_needs_a_timezone() -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeAccessToken(value=TOKEN, scopes=(), expires_at=datetime.now())

    assert ClaudeCodeAccessToken(value=TOKEN, scopes=(), expires_at=datetime.now(UTC))


@pytest.mark.asyncio
async def test_a_runner_made_without_resolving_resolves_keys_and_refuses_a_login() -> None:
    runner = ClaudeCodeRunner(binary="/bin/claude", running=_never_running)
    key = ClaudeCodeApiKey(value="key")

    assert isinstance(runner.resolving, ClaudeCodeResolving)
    assert runner.updating(binary="/bin/other").resolving is runner.resolving
    assert await runner.resolving(key, binary="/bin/claude") is key
    # refreshes of a login are waited for by `ClaudeCode` only, nothing here would drain them
    with pytest.raises(ClaudeCodeUnavailable, match="resolved by ClaudeCode"):
        await runner.resolving(ClaudeCodeLocalLogin(), binary="/bin/claude")


@pytest.mark.asyncio
async def test_the_lock_of_the_refresh_is_never_a_link(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("untouched")
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    (directory / ".login-refresh.lock").symlink_to(target)

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="lock of the login refresh"):
            await ClaudeCodeLogins().resolve(
                ClaudeCodeLocalLogin(config_directory=str(directory)),
                binary=_fake_binary(tmp_path),
            )

    assert target.read_text() == "untouched"


def _combined_binary(root: Path) -> str:
    # `claude auth status` refreshes, anything else is a run
    refresh = _fake_binary(root)
    run = write_fake_claude(root)
    path = root / "claude-combined"
    path.write_text(
        f'#!/bin/sh\nif [ "$1" = auth ]; then exec {refresh} "$@"; fi\nexec {run} "$@"\n'
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.asyncio
async def test_the_scope_waits_for_a_refresh_its_cancelled_run_left(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=60_000)
    binary = _combined_binary(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(timeout=30, stop_grace=2),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):

        async def running() -> None:
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

        run = asyncio.ensure_future(running())
        await _until(lambda: bool(_invocations(directory)))  # the refresh is running
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

        assert REFRESHED not in (directory / ".credentials.json").read_text()

    # the refresh takes a while, it is written only because the exit waited for it
    assert REFRESHED in (directory / ".credentials.json").read_text()
    assert _lock_is_free(directory)


@pytest.mark.asyncio
async def test_each_entry_gets_its_own_logins_and_every_exit_drains_the_live_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _login_directory(tmp_path)
    drained: list[ClaudeCodeLogins] = []
    original = ClaudeCodeLogins.drain

    async def recording(self: ClaudeCodeLogins) -> None:
        drained.append(self)
        await original(self)

    monkeypatch.setattr(ClaudeCodeLogins, "drain", recording)
    client = ClaudeCode(
        binary=write_fake_claude(tmp_path),
        credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
    )

    async with ctx.scope("outer", disposables=(client,)):
        outer = ctx.state(ClaudeCodeRunner).resolving
        async with ctx.scope("inner", disposables=(client,)):
            inner = ctx.state(ClaudeCodeRunner).resolving
            assert inner != outer

        # exits can not be told apart, the inner one waits for the outer refreshes too
        assert {logins.resolve for logins in drained} == {outer, inner}


@pytest.mark.asyncio
async def test_refreshes_report_to_their_entry_after_an_earlier_entry_exited(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    binary = _fake_binary(tmp_path)
    client = ClaudeCode(binary=binary, credential=login)
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    first_exited = asyncio.Event()

    async def first() -> None:
        async with ctx.scope("first", disposables=(client,)):
            first_entered.set()
            await second_entered.wait()

        first_exited.set()

    async def second() -> None:
        await first_entered.wait()
        async with ctx.scope("second", disposables=(client,)):
            second_entered.set()
            await first_exited.wait()
            token = await ctx.state(ClaudeCodeRunner).resolving(login, binary=binary)
            assert isinstance(token, ClaudeCodeAccessToken)
            assert token.value == TOKEN

    async with ctx.scope("test"):
        await asyncio.gather(first(), second())

    assert len(_invocations(directory)) == 1
    assert "Refreshing the Claude Code login did not extend its token" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_entry_leaves_nothing_to_later_entries(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    binary = tmp_path / "claude-refresh"  # missing until the second entry
    client = ClaudeCode(binary=str(binary), credential=login)

    with pytest.raises(ClaudeCodeUnavailable, match="executable was not found"):
        async with ctx.scope("failed", disposables=(client,)):
            pass

    assert _fake_binary(tmp_path) == str(binary)
    async with ctx.scope("entered", disposables=(client,)):
        await ctx.state(ClaudeCodeRunner).resolving(login, binary=str(binary))

    assert len(_invocations(directory)) == 1
    assert "Refreshing the Claude Code login did not extend its token" in caplog.text


@pytest.mark.asyncio
async def test_an_expired_token_is_refreshed_again_during_the_cooldown(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    logins = ClaudeCodeLogins()
    binary = _fake_binary(tmp_path)

    async with ctx.scope("test"):
        for _ in range(2):
            with pytest.raises(ClaudeCodeUnavailable, match="has expired"):
                await logins.resolve(login, binary=binary)

        (directory / "mode").write_text("refresh")
        token = await logins.resolve(login, binary=binary)

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED
    assert len(_invocations(directory)) == 3


@pytest.mark.asyncio
async def test_a_token_expiring_while_waiting_gets_the_refresh(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=500)
    (directory / "mode").write_text("slow")  # longer than the token lives

    async with ctx.scope("test"):
        token = await ClaudeCodeLogins(refresh_timeout=0.7).resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory)),
            binary=_fake_binary(tmp_path),
        )

    assert isinstance(token, ClaudeCodeAccessToken)
    assert token.value == REFRESHED


@pytest.mark.asyncio
async def test_concurrent_runs_share_one_refresh_attempt(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    logins = ClaudeCodeLogins(lock_timeout=0.2, refresh_timeout=1, cooldown=0)
    holder = _hold_lock(directory, 2)

    try:
        async with ctx.scope("test"):
            tokens = await asyncio.gather(
                *(logins.resolve(login, binary=_fake_binary(tmp_path)) for _ in range(5))
            )
            await logins.drain()

    finally:
        holder.kill()
        holder.wait()

    assert {token.value for token in tokens if isinstance(token, ClaudeCodeAccessToken)} == {TOKEN}
    # one attempt waited for the lock and failed, every run shared it
    assert caplog.text.count("Refreshing the Claude Code login failed: ") == 1
    assert caplog.text.count("its current token is used") == 5


@pytest.mark.asyncio
async def test_a_failed_refresh_is_not_attempted_again_during_the_cooldown(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)
    logins = ClaudeCodeLogins(lock_timeout=0.2)
    binary = _fake_binary(tmp_path)
    holder = _hold_lock(directory, 3)

    try:
        async with ctx.scope("test"):
            first = await logins.resolve(login, binary=binary)
            started = time.monotonic()
            second = await logins.resolve(login, binary=binary)
            elapsed = time.monotonic() - started

    finally:
        holder.kill()
        holder.wait()

    assert isinstance(first, ClaudeCodeAccessToken)
    assert isinstance(second, ClaudeCodeAccessToken)
    assert second.value == TOKEN
    assert elapsed < 0.15  # no second wait for the lock
    assert _invocations(directory) == []


@pytest.mark.asyncio
async def test_a_refresh_reports_to_its_scope_after_the_run_ended(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    (directory / "mode").write_text("nothing")
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)

    async with ctx.scope("owner"):
        logins = ClaudeCodeLogins(refresh_timeout=0.05)
        async with ctx.scope("run"):
            await logins.resolve(login, binary=_fake_binary(tmp_path))

        caplog.clear()
        await logins.drain()  # the refresh ends after the run

    assert "did not extend its token" in caplog.text


@pytest.mark.asyncio
async def test_a_parser_running_out_of_stack_does_not_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _login_directory(tmp_path)

    def exhausted(content: str) -> Any:
        held = content  # like the frames of the parser, holding the whole file
        raise RecursionError(f"maximum recursion depth exceeded {len(held)}")

    monkeypatch.setattr("draive.claude.login.json.loads", exhausted)

    with pytest.raises(ClaudeCodeUnavailable, match="malformed") as exc_info:
        await ClaudeCodeLogins().resolve(
            ClaudeCodeLocalLogin(config_directory=str(directory)), binary="/bin/claude"
        )

    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    for codeword in (REFRESH_TOKEN, TOKEN):
        assert not _holds(exc_info.value, codeword)


@pytest.mark.asyncio
async def test_a_cancelled_drain_does_not_cancel_the_refresh(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=HOUR_MS)
    logins = ClaudeCodeLogins(refresh_timeout=0.01)
    login = ClaudeCodeLocalLogin(config_directory=str(directory), refresh_margin=7200)

    async with ctx.scope("test"):
        await logins.resolve(login, binary=_fake_binary(tmp_path))
        drain = asyncio.ensure_future(logins.drain())
        await asyncio.sleep(0.05)
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain

        await logins.drain()

    assert REFRESHED in (directory / ".credentials.json").read_text()


@pytest.mark.asyncio
async def test_static_credentials_are_resolved_to_themselves() -> None:
    key = ClaudeCodeApiKey(value="sk-ant-api03-key")

    assert await ClaudeCodeLogins().resolve(key, binary="/bin/claude") is key


@pytest.mark.asyncio
@pytest.mark.parametrize("keychain", [True, False])
async def test_an_expired_file_is_refused_at_startup_only_where_logins_are_in_the_keychain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keychain: bool,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-HOUR_MS)
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: keychain)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))

    if keychain:
        with pytest.raises(ClaudeCodeUnavailable, match="keychain") as exc_info:
            await ClaudeCodeLogins.verify(login)

        assert "has expired" in str(exc_info.value)
        assert not _holds(exc_info.value, TOKEN)
        assert not _holds(exc_info.value, REFRESH_TOKEN)

    else:
        await ClaudeCodeLogins.verify(login)  # refreshed when a run needs it


@pytest.mark.asyncio
@pytest.mark.parametrize("keychain", [True, False])
async def test_an_expired_login_mentions_the_keychain_only_where_it_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keychain: bool,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    (directory / "mode").write_text("nothing")
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: keychain)

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeUnavailable, match="expired") as exc_info:
            await ClaudeCodeLogins().resolve(
                ClaudeCodeLocalLogin(config_directory=str(directory)),
                binary=_fake_binary(tmp_path),
            )

    assert ("keychain" in str(exc_info.value)) == keychain


@pytest.mark.asyncio
async def test_entering_the_scope_verifies_the_login_file(tmp_path: Path) -> None:
    binary = write_fake_claude(tmp_path)
    (tmp_path / "empty").mkdir()

    with pytest.raises(ClaudeCodeUnavailable, match="credentials file"):
        async with ctx.scope(
            "test",
            disposables=(
                ClaudeCode(
                    binary=binary,
                    credential=ClaudeCodeLocalLogin(config_directory=str(tmp_path / "empty")),
                ),
            ),
        ):
            pass

    directory = _login_directory(tmp_path)
    async with ctx.scope(
        "test",
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        pass


@pytest.mark.asyncio
async def test_a_run_gets_the_access_token_and_its_scopes_only(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    binary = write_fake_claude(tmp_path)
    record = tmp_path / "record.json"
    config = ClaudeCodeConfig(
        timeout=30,
        stop_grace=2,
        connectors=ClaudeCodeAccountConnectors(),
        env={"FAKE_CLAUDE_RECORD": str(record)},
    )

    async with ctx.scope(
        "test",
        config,
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    assert recorded["key"] == TOKEN
    assert recorded["variable"] == "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"
    assert recorded["environment"]["CLAUDE_CODE_OAUTH_SCOPES"] == "user:inference user:mcp_servers"
    assert recorded["environment"]["MCP_CONNECTION_NONBLOCKING"] == "0"
    assert recorded["environment"]["CLAUDE_CONFIG_DIR"] != str(directory)
    assert "--strict-mcp-config" not in recorded["arguments"]
    assert TOKEN not in json.dumps(recorded["arguments"])
    assert REFRESH_TOKEN not in json.dumps(recorded)


@pytest.mark.asyncio
async def test_connectors_without_the_scope_stop_the_run(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, scopes=("user:inference",))
    binary = write_fake_claude(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        with pytest.raises(ClaudeCodeUnavailable, match="mcp_servers"):
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "accepted"), [("none", True), ("ANTHROPIC_API_KEY", False)])
async def test_access_tokens_are_verified_by_the_none_source(
    tmp_path: Path,
    source: str,
    accepted: bool,
) -> None:
    directory = _login_directory(tmp_path)
    binary = write_fake_claude(tmp_path)
    config = ClaudeCodeConfig(timeout=30, stop_grace=2, env={"FAKE_CLAUDE_SOURCE": source})

    async with ctx.scope(
        "test",
        config,
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        if accepted:
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

        else:
            with pytest.raises(ClaudeCodeUnavailable, match="access token of a login"):
                _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


_CONNECTORS = json.dumps(
    [
        {"name": "claude.ai Fine", "status": "connected", "source": "claudeai"},
        {"name": "claude.ai Broken", "status": "failed", "source": "claudeai"},
        {"name": "claude.ai Login", "status": "needs-auth", "source": "claudeai"},
        {"name": "claude.ai Slow", "status": "pending", "source": "claudeai"},
        {"name": "local", "status": "failed", "source": "project"},
    ]
)


def _captured_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []

    def log_warning(message: str, *_: Any, **__: Any) -> None:
        warnings.append(message)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    return warnings


def _captured_records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def record_info(**kwargs: Any) -> None:
        records.append(kwargs)

    monkeypatch.setattr(ctx, "record_info", record_info)
    return records


async def _run_with_login(tmp_path: Path, **config: Any) -> None:
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)
    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            env={"FAKE_CLAUDE_MCP": _CONNECTORS},
            **config,
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
async def test_only_connectors_which_failed_are_warned_about(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)

    await _run_with_login(tmp_path, connectors=ClaudeCodeAccountConnectors())

    (reported,) = [warning for warning in warnings if "connectors" in warning]
    assert "claude.ai Broken" in reported
    assert "claude.ai Login" not in reported  # needs an authorization, only recorded
    assert "claude.ai Fine" not in reported
    assert "claude.ai Slow" not in reported
    assert TOKEN not in reported
    # the failed server which is not a connector has its own warning
    assert any("local" in warning and "Broken" not in warning for warning in warnings)


@pytest.mark.asyncio
async def test_unavailable_connectors_are_recorded_as_an_attribute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _captured_records(monkeypatch)

    await _run_with_login(tmp_path, connectors=ClaudeCodeAccountConnectors())

    started = next(
        record
        for record in records
        if "claude_code.connectors_unavailable" in record.get("attributes", {})
    )
    assert started["attributes"]["claude_code.connectors_unavailable"] == [
        "claude.ai Broken",
        "claude.ai Login",
    ]


@pytest.mark.asyncio
async def test_recorded_unavailable_connectors_are_bounded_and_empty_without_connectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _captured_records(monkeypatch)

    await _run_with_login(tmp_path)

    started = next(
        record
        for record in records
        if "claude_code.connectors_unavailable" in record.get("attributes", {})
    )
    assert started["attributes"]["claude_code.connectors_unavailable"] == []


@pytest.mark.asyncio
async def test_reported_connectors_are_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)
    many = json.dumps(
        [
            {"name": f"claude.ai C{index}", "status": "failed", "source": "claudeai"}
            for index in range(25)
        ]
    )
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            connectors=ClaudeCodeAccountConnectors(),
            env={"FAKE_CLAUDE_MCP": many},
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    (reported,) = [warning for warning in warnings if "connectors" in warning]
    assert "claude.ai C9" in reported
    assert "claude.ai C10" not in reported
    assert reported.endswith("and 15 more")


@pytest.mark.asyncio
async def test_connectors_are_not_reported_unless_they_are_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)

    await _run_with_login(tmp_path)

    assert not any("connectors" in warning for warning in warnings)


@pytest.mark.asyncio
async def test_the_filters_of_connectors_reach_the_run_with_the_configured_servers(
    tmp_path: Path,
) -> None:
    record = tmp_path / "record.json"
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            connectors=ClaudeCodeAccountConnectors(
                allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",))
            ),
            mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}},
            env={"FAKE_CLAUDE_RECORD": str(record)},
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    settings = recorded["settings"]
    assert settings["allowedMcpServers"] == [
        {"serverUrl": "https://mcp.slack.com/*"},
        {"serverName": "docs"},
    ]
    assert "docs" in recorded["mcp_servers"]


@pytest.mark.asyncio
async def test_a_missing_credentials_file_makes_the_login_unusable(tmp_path: Path) -> None:
    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="has no credentials file"):
            await ClaudeCodeLogins.verify(ClaudeCodeLocalLogin(config_directory=str(tmp_path)))


@pytest.mark.asyncio
async def test_a_malformed_credentials_file_makes_the_login_unusable(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    (directory / ".credentials.json").write_text("{")

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="malformed"):
            await ClaudeCodeLogins().resolve(
                ClaudeCodeLocalLogin(config_directory=str(directory)),
                binary=_fake_binary(tmp_path),
            )


@pytest.mark.asyncio
async def test_an_expired_token_whose_refresh_fails_makes_the_login_unusable(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    holder = _hold_lock(directory, 3)

    try:
        async with ctx.scope("test"):
            with pytest.raises(ClaudeCodeLoginUnusable) as failure:
                await ClaudeCodeLogins(lock_timeout=0.2).resolve(
                    ClaudeCodeLocalLogin(config_directory=str(directory)),
                    binary=_fake_binary(tmp_path),
                )

    finally:
        holder.kill()
        holder.wait()

    assert "has expired and could not be refreshed" in failure.value.reason
    assert "another process is refreshing the login for too long" in failure.value.reason
    assert not _invocations(directory)


@pytest.mark.asyncio
async def test_an_expired_token_the_refresh_did_not_extend_makes_the_login_unusable(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)
    (directory / "mode").write_text("nothing")

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="has expired and could not be refreshed"):
            await ClaudeCodeLogins().resolve(
                ClaudeCodeLocalLogin(config_directory=str(directory)),
                binary=_fake_binary(tmp_path),
            )


@pytest.mark.asyncio
async def test_a_missing_binary_is_not_an_unusable_login(tmp_path: Path) -> None:
    client = ClaudeCode(
        binary=str(tmp_path / "missing"),
        credential=ClaudeCodeLocalLogin(config_directory=str(_login_directory(tmp_path))),
    )

    with pytest.raises(ClaudeCodeUnavailable) as failure:
        async with ctx.scope("test", disposables=(client,)):
            pass

    assert not isinstance(failure.value, ClaudeCodeLoginUnusable)


@pytest.mark.parametrize("timeout", [0, -1.0, float("inf"), float("nan")])
def test_lock_timeout_has_to_be_a_finite_positive_number(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        ClaudeCodeLogins(lock_timeout=timeout)
