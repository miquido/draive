"""Runs the real ``claude`` executable through draive with a fake local login against a stub.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the ``PATH``. Nothing leaves the
machine and no login of the user is used - the logins are fake tokens, on macOS within a throwaway
keychain under a fake home, and the stub of the Messages API records what the executable sends.
"""

import os
import shutil
import sys
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio

from draive.claude import ClaudeCodeLoginUnusable
from tests._claude_live_stub import (
    Run,
    Stub,
    call,
    fake_default_login,
    fake_empty_login,
    fake_login,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
    reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
)

_BEARER: str = "Bearer access-token-of-the-login"


@pytest.fixture(autouse=True)
def _direct_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    # the stub is on the loopback, whatever proxy the machine has is not to see it
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


@pytest.mark.asyncio
async def test_directory_login_is_used_as_the_bearer(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub.add(Run("directory-login", []))
    with fake_login(tmp_path / "login", tmp_path / "user", monkeypatch) as login:
        await call(stub, "directory-login", login=login)

    assert stub.authorizations
    assert _BEARER in stub.authorizations


@pytest.mark.asyncio
async def test_default_login_is_used_as_the_bearer(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub.add(Run("default-login", []))
    home = tmp_path / "user"
    with fake_default_login(home, monkeypatch) as login:
        await call(stub, "default-login", login=login)

    assert stub.authorizations
    assert _BEARER in stub.authorizations
    if sys.platform == "darwin":
        # the links of the run are gone, the targets of the user survive
        for target in (home / ".claude", home / "Library" / "Keychains"):
            assert target.is_dir()
            assert not target.is_symlink()


@pytest.mark.asyncio
async def test_empty_login_is_unusable(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub.add(Run("empty-login", []))
    with (
        fake_empty_login(tmp_path / "login", tmp_path / "user", monkeypatch) as login,
        pytest.raises(ClaudeCodeLoginUnusable, match="Not logged in"),
    ):
        await call(stub, "empty-login", login=login)
