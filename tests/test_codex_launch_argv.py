"""The command line of Codex is fixed, its settings reach it through the private configuration."""

import json
import shlex
import stat
import tomllib
from pathlib import Path
from typing import Any

import pytest
from haiway import ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexConfig,
    CodexHTTPMCPServer,
    codex_agent,
)
from tests._codex_agent_cli import write_fake_agent_codex

_SENTINEL = "sentinel-codex-4f1c"


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


@pytest.mark.asyncio
async def test_settings_never_reach_the_command_line_of_codex(tmp_path: Path) -> None:
    # every start of the executable records its command line
    binary = tmp_path / "recording-codex"
    binary.write_text(
        f'#!/bin/sh\necho "$*" >> {shlex.quote(str(tmp_path / "spawned"))}\n'
        f'exec {shlex.quote(write_fake_agent_codex(tmp_path))} "$@"\n'
    )
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    config = CodexConfig(
        environment={"SCENARIO": "text", "EVENT_LOG": str(tmp_path / "events")},
        settings={"custom": {"nested": [f"{_SENTINEL}-settings"] * 500}},
        mcp_servers={
            "docs": CodexHTTPMCPServer(
                url=f"https://{_SENTINEL}.example/mcp", headers={"X-Sentinel": _SENTINEL * 500}
            )
        },
        thread_options={"model": f"{_SENTINEL}-thread"},
        turn_options={"effort": f"{_SENTINEL}-turn"},
    )

    async with ctx.scope(
        "test",
        disposables=(Codex(binary=str(binary), credential=CodexApiKey(value="dummy")),),
    ):
        _ = [chunk async for chunk in codex_agent("fixed", config=config).call(input="hello")]

    # the model catalog and the server, nothing else, with nothing of the configuration
    spawned = (tmp_path / "spawned").read_text().splitlines()
    assert sorted(spawned) == sorted(["debug models --bundled", "app-server --listen stdio://"])
    assert _events(tmp_path)[0]["argv"] == ["app-server", "--listen", "stdio://"]
    # the settings are in the staged configuration the process read when it started
    staged = tomllib.loads(_events(tmp_path)[0]["config"])
    assert staged["custom"]["nested"] == [f"{_SENTINEL}-settings"] * 500
    assert staged["mcp_servers"]["docs"]["url"] == f"https://{_SENTINEL}.example/mcp"
