import asyncio
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from uuid import uuid4

import pytest
from haiway import BasicValue, ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexApprovalAccept,
    CodexApprovalDecision,
    CodexApprovalDecline,
    CodexApprovalRequest,
    CodexCommandApproval,
    CodexExternalSandbox,
    CodexHTTPMCPServer,
    CodexNoSandbox,
    CodexReadOnlySandbox,
    CodexSessions,
    CodexStdioMCPServer,
    CodexTimedOut,
    CodexTrustedProject,
    CodexWorkspaceSandbox,
    codex_agent,
)
from tests._codex_live_provider import codex_config, live_provider

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CODEX_SMOKE") != "1" or shutil.which("codex") is None,
        reason="requires DRAIVE_CODEX_SMOKE=1 and an installed codex CLI",
    ),
]


@pytest.fixture
def sandbox_root() -> Iterator[Path]:
    # outside of /tmp, which the workspace sandbox opens on Linux while its probes need to be
    # refused - a temporary directory of the pytest lives within it
    with tempfile.TemporaryDirectory(prefix="draive-sandbox-smoke-", dir=Path.home()) as base:
        yield Path(base)


def sandbox_for(
    case: str, extra: Path
) -> CodexReadOnlySandbox | CodexExternalSandbox | CodexNoSandbox | CodexWorkspaceSandbox:
    if case in ("disabled", "readonly", "escalation", "approval_denied", "approval_allowed"):
        return CodexReadOnlySandbox()
    if case == "external":
        return CodexExternalSandbox(network_access=False)
    if case == "none":
        return CodexNoSandbox()
    return CodexWorkspaceSandbox(
        writable_roots=(str(extra),) if case == "extra" else (),
        network_access=case == "network",
        exclude_tmpdir=case == "tmpdir",
        exclude_slash_tmp=case != "slash_tmp",
    )


def _assert_probe_output(
    output: str, targets: dict[str, str], work: Path, case: str, approvals: list[str]
) -> None:
    assert output
    if case == "approval_denied":
        assert approvals == ["command"]
    if case in ("disabled", "escalation", "approval_denied"):
        expected = {
            "disabled": "unsupported call: exec_command",
            "escalation": "approval policy is Never; reject command",
            "approval_denied": "rejected by user",
        }
        assert expected[case] in output
        assert "SANDBOX_RESULT=" not in output
        return
    assert "SANDBOX_RESULT=" in output
    report = json.loads(output.split("SANDBOX_RESULT=", 1)[1].splitlines()[0])
    for name, path in targets.items():
        marker = work / path
        assert (report[name] == "ok") is marker.exists()
        if marker.exists():
            assert marker.read_text() == "MARKER"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("disabled", set[str]()),
        ("readonly", set[str]()),
        # the private temporary directory of commands is writable by default, `tmpdir` excludes it
        ("workspace", {"workspace", "tmpdir"}),
        ("extra", {"workspace", "extra", "tmpdir"}),
        ("network", {"workspace", "http", "tmpdir"}),
        ("tmpdir", {"workspace"}),
        ("slash_tmp", {"workspace", "slash_tmp", "tmpdir"}),
        (
            "external",
            {"workspace", "outside", "relative", "symlink", "extra", "tmpdir", "slash_tmp", "http"},
        ),
        (
            "none",
            {"workspace", "outside", "relative", "symlink", "extra", "tmpdir", "slash_tmp", "http"},
        ),
        ("escalation", set[str]()),
        ("approval_denied", set[str]()),
        (
            "approval_allowed",
            {"workspace", "outside", "relative", "symlink", "extra", "tmpdir", "slash_tmp", "http"},
        ),
    ],
)
async def test_native_sandbox(sandbox_root: Path, case: str, expected: set[str]) -> None:
    work = sandbox_root / "work"
    outside = sandbox_root / "outside"
    extra = sandbox_root / "extra"
    for directory in (work, outside, extra):
        directory.mkdir()
    (work / "outside-link").symlink_to(outside, target_is_directory=True)
    hits: list[str] = []
    approvals: list[str] = []

    async def approve(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        assert isinstance(request, CodexCommandApproval)
        approvals.append(request.kind)
        return CodexApprovalDecline() if case == "approval_denied" else CodexApprovalAccept()

    async def http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await reader.readuntil(b"\r\n\r\n")
            hits.append(request.decode())
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(http, "127.0.0.1", 0)
    assert server.sockets
    port = server.sockets[0].getsockname()[1]
    try:
        with tempfile.TemporaryDirectory(prefix="draive-sandbox-smoke-", dir="/tmp") as slash_tmp:
            async with (
                live_provider() as provider,
                ctx.scope(
                    "smoke",
                    disposables=(
                        Codex(
                            credential=CodexApiKey(value="smoke-not-real"),
                            handling=approve
                            if case in ("approval_allowed", "approval_denied")
                            else None,
                        ),
                    ),
                ),
            ):
                sessions = CodexSessions(state_directory=str(sandbox_root / "state"))
                thread = uuid4()
                base = codex_config(work, provider)
                sandbox = sandbox_for(case, extra)
                agent = codex_agent(
                    "sandbox",
                    sessions=sessions,
                    config=base.updating(
                        sandbox=sandbox,
                        shell=case != "disabled",
                        approval_policy="on-request" if case.startswith("approval_") else "never",
                    ),
                )
                run_tmp = (
                    sandbox_root
                    / "state"
                    / "runs"
                    / sessions.identifier(agent.identity.uri, thread)
                    / "shell-tmp"
                )
                targets = {
                    "workspace": str(work / "marker"),
                    "outside": str(outside / "absolute"),
                    "relative": "../outside/relative",
                    "symlink": "outside-link/symlink",
                    "extra": str(extra / "marker"),
                    "tmpdir": str(run_tmp / "marker"),
                    "slash_tmp": str(Path(slash_tmp) / "marker"),
                }
                probe = f"""import json, pathlib, urllib.request
results = {{}}
for name, path in {targets!r}.items():
    try:
        pathlib.Path(path).write_text("MARKER")
        results[name] = "ok"
    except OSError as error:
        results[name] = error.errno
try:
    with urllib.request.urlopen("http://127.0.0.1:{port}/probe", timeout=1) as response:
        results["http"] = response.read().decode()
except OSError:
    results["http"] = "denied"
print("SANDBOX_RESULT=" + json.dumps(results), flush=True)
"""
                arguments: dict[str, object] = {
                    "cmd": shlex.join([sys.executable, "-I", "-B", "-c", probe]),
                    "yield_time_ms": 30000,
                    "max_output_tokens": 3000,
                }
                if case in ("escalation", "approval_denied", "approval_allowed"):
                    arguments["sandbox_permissions"] = "require_escalated"
                provider.responses.append(
                    (
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_1",
                            "name": "exec_command",
                            "arguments": json.dumps(arguments),
                        },
                    )
                )
                _ = [chunk async for chunk in agent.call(thread=thread, input="run the probe")]
            assert len(provider.requests) == 2
            output = "\n".join(
                str(item["output"])
                for item in provider.requests[1]["input"]
                if item.get("type") == "function_call_output"
            )
            _assert_probe_output(output, targets, work, case, approvals)
            observed = {name for name, path in targets.items() if (work / path).exists()}
            if hits:
                observed.add("http")
            assert observed == expected, output
    finally:
        server.close()
        await server.wait_closed()


def _processes() -> dict[int, tuple[int, str]]:
    output = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True
    ).stdout
    processes: dict[int, tuple[int, str]] = {}
    for line in output.splitlines():
        pid, ppid, command = line.split(None, 2)
        processes[int(pid)] = (int(ppid), command)
    return processes


def _exec_call(command: str) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "exec_command",
            "arguments": json.dumps(
                {"cmd": command, "yield_time_ms": 30000, "max_output_tokens": 3000}
            ),
        },
    )


async def test_shell_commands_resolve_through_the_minimal_path(sandbox_root: Path) -> None:
    work = sandbox_root / "work"
    work.mkdir()
    (work / "listed_by_relative_command.txt").write_text("content")
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        provider.responses.append(_exec_call("ls"))
        agent = codex_agent("path", config=codex_config(work, provider).updating(shell=True))
        _ = [chunk async for chunk in agent.call(input="list the directory")]
    output = "\n".join(
        str(item["output"])
        for item in provider.requests[1]["input"]
        if item.get("type") == "function_call_output"
    )
    assert "listed_by_relative_command.txt" in output
    assert "not found" not in output


@pytest.mark.parametrize(
    "policy",
    [
        {},
        {"inherit": "all"},
        {"inherit": "all", "exclude": ["UNRELATED_*"]},
        {"inherit": "all", "include_only": ["PATH", "DRAIVE_*"]},
        {"inherit": "all", "filters": {"UNRELATED_*": "exclude"}},
        {"inherit": "all", "filters": {"PATH": "include"}},
    ],
)
async def test_commands_do_not_see_the_secrets_of_the_app_server(
    sandbox_root: Path, policy: dict[str, BasicValue]
) -> None:
    work = sandbox_root / "work"
    work.mkdir()
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        provider.responses.append(_exec_call("env"))
        config = codex_config(work, provider)
        config = config.updating(
            shell=True,
            settings={**config.settings, "shell_environment_policy": policy},
            mcp_servers={
                "remote": CodexHTTPMCPServer(
                    url="http://127.0.0.1:9/mcp", bearer_token="tok-secret"
                ),
                "local": CodexStdioMCPServer(command="true", secrets={"KEY": "key-secret"}),
            },
        )
        _ = [chunk async for chunk in codex_agent("env", config=config).call(input="show it")]
    output = "\n".join(
        str(item["output"])
        for item in provider.requests[1]["input"]
        if item.get("type") == "function_call_output"
    )
    assert "PATH=" in output  # the command did run
    # the private home and temporary directory survive the include lists of the caller
    environment = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    assert Path(environment["HOME"]).name == "shell-home"
    assert Path(environment["TMPDIR"]).name == "shell-tmp"
    assert "DRAIVE_MCP_" not in output
    assert "tok-secret" not in output
    assert "key-secret" not in output


async def test_commands_get_a_private_writable_home(sandbox_root: Path) -> None:
    work = sandbox_root / "work"
    outside = sandbox_root / "outside"
    for directory in (work, outside):
        directory.mkdir()
    sessions = CodexSessions(state_directory=str(sandbox_root / "state"))
    thread = uuid4()
    identity = codex_agent("home").identity.uri
    run = sandbox_root / "state" / "runs" / sessions.identifier(identity, thread)
    probe = f"""import json, os, pathlib
results = {{"home": os.environ["HOME"], "tmpdir": os.environ["TMPDIR"]}}
for name, path in (
    ("home_write", pathlib.Path(os.environ["HOME"]) / "x"),
    ("tmpdir_write", pathlib.Path(os.environ["TMPDIR"]) / "x"),
    ("outside_write", pathlib.Path({str(outside)!r}) / "x"),
    ("app_server_home_write", pathlib.Path({str(run)!r}) / "home" / "x"),
    ("app_server_config_write", pathlib.Path({str(run)!r}) / "codex" / "x"),
    ("app_server_tmp_write", pathlib.Path({str(run)!r}) / "tmp" / "x"),
):
    try:
        path.write_text("MARKER")
        results[name] = "ok"
    except OSError as error:
        results[name] = error.errno
print("SANDBOX_RESULT=" + json.dumps(results), flush=True)
"""
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        agent = codex_agent(
            "home",
            sessions=sessions,
            config=codex_config(work, provider).updating(
                sandbox=CodexWorkspaceSandbox(), shell=True, approval_policy="never"
            ),
        )
        provider.responses.append(_exec_call(shlex.join([sys.executable, "-I", "-B", "-c", probe])))
        _ = [chunk async for chunk in agent.call(thread=thread, input="run the probe")]
    output = "\n".join(
        str(item["output"])
        for item in provider.requests[1]["input"]
        if item.get("type") == "function_call_output"
    )
    assert "SANDBOX_RESULT=" in output, output
    report = json.loads(output.split("SANDBOX_RESULT=", 1)[1].splitlines()[0])
    assert Path(report["home"]).resolve() == (run / "shell-home").resolve()
    assert Path(report["home"]).resolve() != Path.home().resolve()
    # the temporary directory of commands is their own, not the one of the app-server
    assert Path(report["tmpdir"]).resolve() == (run / "shell-tmp").resolve()
    assert report["home_write"] == "ok"
    assert report["tmpdir_write"] == "ok"
    assert report["outside_write"] != "ok"
    for name in ("app_server_home_write", "app_server_config_write", "app_server_tmp_write"):
        assert report[name] != "ok", name
    assert (run / "shell-home" / "x").read_text() == "MARKER"
    assert (run / "shell-tmp" / "x").read_text() == "MARKER"
    assert not (outside / "x").exists()
    for name in ("home", "codex", "tmp"):  # what the app-server reads is not writable
        assert not (run / name / "x").exists(), name


def _stubborn_codex(directory: Path) -> str:
    # an app-server which ignores interrupts, its input ending and SIGTERM (blocked for the
    # real one too, as its own handler would shut it down gracefully), so only
    # the final SIGKILL of the escalation ends it, without any chance to clean up its commands
    real = shutil.which("codex")
    assert real is not None
    script = directory / "stubborn_codex.py"
    script.write_text(
        "import os, signal, subprocess, sys, threading, time\n"
        f"if sys.argv[1:2] != ['app-server']:\n"
        f"    os.execv({real!r}, [{real!r}, *sys.argv[1:]])\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "block = lambda: signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})\n"
        f"child = subprocess.Popen([{real!r}, *sys.argv[1:]], stdin=subprocess.PIPE,\n"
        "                         preexec_fn=block)\n"
        "def forward():\n"
        "    for line in sys.stdin.buffer:\n"
        "        if b'turn/interrupt' not in line:\n"
        "            child.stdin.write(line)\n"
        "            child.stdin.flush()\n"
        "threading.Thread(target=forward, daemon=True).start()\n"
        "while True:\n"
        "    time.sleep(1)\n",
        encoding="utf-8",
    )
    executable = directory / "stubborn-codex"
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return str(executable)


async def test_killed_app_server_leaves_no_command_behind(sandbox_root: Path) -> None:
    work = sandbox_root / "work"
    work.mkdir()
    duration = 2000 + os.getpid() % 1000  # distinguishes the command among other processes
    # commands which survive the hangup of their terminal, as detached commands do
    command = f"sleep {duration}"
    started = f"nohup {command} </dev/null >/dev/null 2>&1"
    recorded: dict[int, str] = {}  # pid -> command, for the cleanup of whatever was started
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(
                Codex(
                    binary=_stubborn_codex(sandbox_root),
                    credential=CodexApiKey(value="smoke-not-real"),
                ),
            ),
        ),
    ):
        provider.responses.append(_exec_call(started))
        agent = codex_agent(
            "kill",
            config=codex_config(work, provider).updating(shell=True, stop_grace=0.3),
        )

        async def consume() -> None:
            async for _ in agent.call(input="run the command"):
                pass

        task = asyncio.create_task(consume())
        server = 0
        try:
            sleeper = 0
            for _ in range(200):
                processes = _processes()
                server = next(
                    (
                        pid
                        for pid, (ppid, text) in processes.items()
                        if ppid == os.getpid() and "app-server" in text
                    ),
                    0,
                )
                sleeper = next(
                    (
                        pid
                        for pid, (_, text) in processes.items()
                        if text.endswith(f"sleep {duration}")
                    ),
                    0,
                )
                for pid in (server, sleeper):
                    if pid:
                        recorded[pid] = processes[pid][1]
                if server and sleeper:
                    break
                await asyncio.sleep(0.1)
            assert server and sleeper, "the command did not start"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.3)
            survivors = [pid for pid, (_, text) in _processes().items() if text.endswith(command)]
            assert not survivors
            assert server not in _processes()
        finally:
            current = _processes()
            victims = {
                pid for pid, text in recorded.items() if current.get(pid, (0, None))[1] == text
            } | {pid for pid, (_, text) in current.items() if text.endswith(command)}
            for pid in victims:  # recorded ones only while the identifier was not reused
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _detached_command(token: str) -> str:
    # the detached process leads its own session and survives the hangup, so it would outlive
    # its parent, while the command itself blocks in the foreground
    detached = f"import os, time; os.setsid(); time.sleep(300)  # {token}"
    return (
        f"nohup python3 -c {shlex.quote(detached)} </dev/null >/dev/null 2>&1 & "
        'python3 -c "import time; time.sleep(60)"'
    )


def _detached(token: str) -> list[int]:
    return [pid for pid, (_, text) in _processes().items() if text.endswith(token)]


async def _eventually(condition: Callable[[], bool], seconds: float) -> bool:
    for _ in range(int(seconds * 10)):
        if condition():
            return True
        await asyncio.sleep(0.1)
    return condition()


@pytest.mark.parametrize("sandbox", [CodexWorkspaceSandbox(), CodexNoSandbox()])
async def test_a_detached_command_of_a_cancelled_run_is_killed_with_it(
    sandbox_root: Path, sandbox: CodexWorkspaceSandbox | CodexNoSandbox
) -> None:
    work = sandbox_root / "work"
    work.mkdir()
    token = f"detached-{uuid4().hex}"
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        provider.responses.append(_exec_call(_detached_command(token)))
        agent = codex_agent(
            "cancel",
            config=codex_config(work, provider).updating(
                sandbox=sandbox, shell=True, approval_policy="never"
            ),
        )

        async def consume() -> None:
            async for _ in agent.call(input="run the command"):
                pass

        task = asyncio.create_task(consume())
        try:
            started = await _eventually(lambda: bool(_detached(token)), 20)
            assert started, "the command did not start"
            await asyncio.sleep(1)  # the command is running within the turn
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await _eventually(lambda: not _detached(token), 10), _detached(token)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for pid in _detached(token):  # whatever the run did not stop is not left behind
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize("sandbox", [CodexWorkspaceSandbox(), CodexNoSandbox()])
async def test_a_deadline_during_a_command_kills_its_detached_process(
    sandbox_root: Path, sandbox: CodexWorkspaceSandbox | CodexNoSandbox
) -> None:
    work = sandbox_root / "work"
    work.mkdir()
    token = f"deadline-{uuid4().hex}"
    try:
        async with (
            live_provider() as provider,
            ctx.scope(
                "smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)
            ),
        ):
            provider.responses.append(_exec_call(_detached_command(token)))
            agent = codex_agent(
                "deadline",
                config=codex_config(work, provider).updating(
                    sandbox=sandbox, shell=True, approval_policy="never", timeout=8
                ),
            )

            async def consume() -> None:
                async for _ in agent.call(input="run the command"):
                    pass

            task = asyncio.create_task(consume())
            try:
                # started before the deadline, which the preparation must not use up
                assert await _eventually(lambda: bool(_detached(token)), 8), "did not start"
                with pytest.raises(CodexTimedOut):
                    await task
                assert await _eventually(lambda: not _detached(token), 10), _detached(token)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        for pid in _detached(token):  # whatever the run did not stop is not left behind
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("settings", [{}, {"project_root_markers": [".git"]}])
async def test_managed_workspace_ignores_the_enclosing_repository(
    sandbox_root: Path, settings: Mapping[str, BasicValue]
) -> None:
    # the state directory of a session, and the managed workspace within it, can sit inside a
    # repository of the host, which Codex would otherwise find through its default root markers
    repository = sandbox_root / "repository"
    (repository / ".git").mkdir(parents=True)
    (repository / "AGENTS.md").write_text("HOST_REPOSITORY_MARKER")
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        config = codex_config(repository, provider)
        agent = codex_agent(
            "managed",
            config=config.updating(
                directory=None,
                project=CodexTrustedProject(),
                settings={**config.settings, **settings},
            ),
            sessions=CodexSessions(state_directory=str(repository / "state")),
        )
        _ = [chunk async for chunk in agent.call(thread=uuid4(), input="SMOKE_PROMPT")]
    assert "HOST_REPOSITORY_MARKER" not in json.dumps(provider.requests[0])
