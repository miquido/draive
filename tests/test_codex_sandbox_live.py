import asyncio
import json
import os
import shlex
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import pytest
from haiway import BasicValue, ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexExternalSandbox,
    CodexNoSandbox,
    CodexReadOnlySandbox,
    CodexSessions,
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
        exclude_tmpdir=case != "tmpdir",
        exclude_slash_tmp=case != "slash_tmp",
    )


def _assert_probe_output(
    output: str, targets: dict[str, str], work: Path, case: str, approvals: list[str]
) -> None:
    assert output
    if case == "approval_denied":
        assert approvals == ["item/commandExecution/requestApproval"]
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
        ("workspace", {"workspace"}),
        ("extra", {"workspace", "extra"}),
        ("network", {"workspace", "http"}),
        ("tmpdir", {"workspace", "tmpdir"}),
        ("slash_tmp", {"workspace", "slash_tmp"}),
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
async def test_native_sandbox(tmp_path: Path, case: str, expected: set[str]) -> None:
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    extra = tmp_path / "extra"
    for directory in (work, outside, extra):
        directory.mkdir()
    (work / "outside-link").symlink_to(outside, target_is_directory=True)
    hits: list[str] = []
    approvals: list[str] = []

    async def approve(
        method: str, parameters: Mapping[str, BasicValue], /
    ) -> Mapping[str, BasicValue]:
        assert method == "item/commandExecution/requestApproval"
        approvals.append(method)
        return {"decision": "decline" if case == "approval_denied" else "accept"}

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
                sessions = CodexSessions(state_directory=str(tmp_path / "state"))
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
                    tmp_path
                    / "state"
                    / "runs"
                    / sessions.identifier(agent.identity.uri, thread)
                    / "tmp"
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
