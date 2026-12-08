"""Real CLI isolation checks against a local Messages API stub."""

import os
import shlex
import shutil
import sys
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio

from draive.claude import ClaudeCodeNoSandbox, ClaudeCodeSandbox, ClaudeCodeTelemetry
from tests._claude_live_stub import Run, Stub, call

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
        reason="requires DRAIVE_CLAUDE_SMOKE=1 and claude",
    ),
]


@pytest_asyncio.fixture
async def stub(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[Stub]:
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
    async with Stub() as running:
        yield running


async def test_bash_reads_only_workspace_runtime_and_explicit_directories(
    stub: Stub,
    tmp_path: Path,
) -> None:
    work, outside, shared, writable = (
        tmp_path.resolve() / name for name in ("work", "outside", "shared", "writable")
    )
    for directory in (work, outside, shared, writable):
        directory.mkdir()
    (work / "inside.txt").write_text("inside-token")
    (outside / "secret.txt").write_text("outside-secret-token")
    (shared / "note.txt").write_text("shared-token")
    run = stub.add(
        Run(
            "RUN-STRICT-READS",
            (
                lambda _: f"cat {shlex.quote(str(outside / 'secret.txt'))} 2>&1; echo status=$?",
                lambda _: "cat inside.txt; echo made > made.txt; cat made.txt",
                lambda _: f"cat {shlex.quote(str(shared / 'note.txt'))}",
                lambda _: (
                    f"echo explicit-write > {shlex.quote(str(writable / 'made.txt'))}; "
                    f"cat {shlex.quote(str(writable / 'made.txt'))}"
                ),
                lambda _: "echo private-home > ~/note.txt; cat ~/note.txt",
                lambda _: (
                    f"cat {shlex.quote(str(Path('/etc/hosts').resolve()))} && echo runtime-ok"
                ),
            ),
        )
    )

    await call(
        stub,
        "RUN-STRICT-READS",
        directory=str(work),
        sandbox=ClaudeCodeSandbox(
            allowed_reads=(str(shared),),
            allowed_writes=(str(writable),),
        ),
    )

    assert "outside-secret-token" not in run.results[0]
    assert "status=0" not in run.results[0]
    for result, token in zip(
        run.results[1:],
        ("inside-token", "shared-token", "explicit-write", "private-home", "runtime-ok"),
        strict=True,
    ):
        assert token in result, result
        assert "operation not permitted" not in result.lower(), result
    assert (work / "made.txt").read_text().strip() == "made"


@pytest.mark.parametrize("outside_name", ["outside", "\x01outside", "\x7foutside", "\noutside"])
async def test_file_tools_deny_unrelated_paths_even_with_bypass_permissions(
    stub: Stub,
    tmp_path: Path,
    outside_name: str,
) -> None:
    work, outside, shared = (tmp_path.resolve() / name for name in ("work", outside_name, "shared"))
    for directory in (work, outside, shared):
        directory.mkdir()
    (work / "note.txt").write_text("inside-token")
    (outside / "note.txt").write_text("outside-secret-token")
    (shared / "note.txt").write_text("shared-token")
    run = stub.add(
        Run(
            "RUN-STRICT-FILES",
            tuple(
                (lambda _, path=path: ("Read", {"file_path": str(path / "note.txt")}))
                for path in (outside, work, shared)
            ),
        )
    )

    await call(
        stub,
        "RUN-STRICT-FILES",
        directory=str(work),
        native=("Read",),
        permission_mode="bypassPermissions",
        allowed_tools=("Read",),
        sandbox=ClaudeCodeSandbox(allowed_reads=(str(shared),)),
    )

    assert "outside-secret-token" not in run.results[0]
    assert "denied" in run.results[0].lower(), run.results[0]
    assert "inside-token" in run.results[1]
    assert "shared-token" in run.results[2]


@pytest.mark.parametrize("sandbox", [ClaudeCodeSandbox(), ClaudeCodeNoSandbox()])
async def test_inherited_credentials_are_removed_from_shells(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sandbox: ClaudeCodeSandbox | ClaudeCodeNoSandbox,
) -> None:
    monkeypatch.setenv("DRAIVE_TEST_INHERITED_SECRET", "inherited-secret-token")
    run = stub.add(
        Run(
            "RUN-SHELL-ENV",
            (
                lambda _: (
                    'printf "%s\\n" "${DRAIVE_TEST_INHERITED_SECRET-unset}" '
                    '"${CLAUDE_CONFIG_DIR-unset}" "${EXPLICIT_VALUE-unset}"'
                ),
            ),
        )
    )

    await call(
        stub,
        "RUN-SHELL-ENV",
        directory=str(tmp_path.resolve()),
        sandbox=sandbox,
        inherit_env=("DRAIVE_TEST_INHERITED_SECRET",),
        env={"EXPLICIT_VALUE": "explicit-token"},
    )

    assert run.results[0].strip() == "unset\nunset\nexplicit-token", run.results


@pytest.mark.skipif(sys.platform != "darwin", reason="the developer tools of macOS")
async def test_system_developer_tools_run_while_the_rest_stays_hidden(
    stub: Stub,
    tmp_path: Path,
) -> None:
    # `/usr/bin/git` and `python3` are shims of `xcrun`, they reach the selected developer
    # directory through the links `/var/select` - `/var` is a link to `/private/var` as well
    run = stub.add(
        Run(
            "RUN-DEVELOPER-TOOLS",
            (
                lambda _: '/usr/bin/python3 -c "print(6 * 7)"; echo status=$?',
                lambda _: "/usr/bin/git --version; echo status=$?",
                lambda _: "head -c 1 /etc/hosts >/dev/null; echo status=$?",
                lambda _: "ls /private/var; echo status=$?",
                lambda _: "ls /var/folders; echo status=$?",
            ),
        )
    )

    await call(stub, "RUN-DEVELOPER-TOOLS", directory=str(tmp_path.resolve()))

    python, git, hosts, private, folders = run.results
    assert "42" in python and "status=0" in python, python
    assert "git version" in git and "status=0" in git, git
    assert "status=0" in hosts, hosts
    assert "status=0" not in private, private
    assert "status=0" not in folders, folders


async def test_telemetry_headers_are_removed_from_shells(
    stub: Stub,
    tmp_path: Path,
) -> None:
    run = stub.add(
        Run(
            "RUN-TELEMETRY-ENV",
            (lambda _: 'printf "%s\\n" "${OTEL_EXPORTER_OTLP_HEADERS-unset}"',),
        )
    )

    await call(
        stub,
        "RUN-TELEMETRY-ENV",
        directory=str(tmp_path.resolve()),
        telemetry=ClaudeCodeTelemetry(
            endpoint="http://127.0.0.1:9",
            headers="authorization=Bearer telemetry-secret-token",
        ),
    )

    assert run.results[0].strip() == "unset", run.results
