"""Everyday developer tools within the workspace sandbox of Codex, each with its minimal setup.

Skipped unless ``DRAIVE_CODEX_SMOKE=1`` and ``DRAIVE_TOOLCHAINS_SMOKE=1`` - the commands reach the
real network (registries, github), the tools are the ones installed on the machine. The model is a
local provider which scripts the ``exec_command`` call, each test is the recipe of its tool.
"""

import json
import os
import re
import shutil
import socket
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest
from haiway import BasicValue, ctx

from draive.codex import Codex, CodexApiKey, CodexWorkspaceSandbox, codex_agent
from tests import _toolchains as toolchains
from tests._codex_live_provider import codex_config, live_provider

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not toolchains.TOOLCHAINS_ENABLED,
        reason="toolchain runs reach the network and need DRAIVE_TOOLCHAINS_SMOKE=1",
    ),
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CODEX_SMOKE") != "1" or shutil.which("codex") is None,
        reason="requires DRAIVE_CODEX_SMOKE=1 and an installed codex CLI",
    ),
]

# commands get a fixed minimal search path, the directories of the tools on the host are added to it
_SYSTEM = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _path(*directories: str) -> Mapping[str, BasicValue]:
    return {"shell_environment_policy.set.PATH": ":".join((*directories, _SYSTEM))}


@pytest.fixture
def sandbox_root() -> Iterator[Path]:
    # outside of /tmp, as the sandbox tests of the workspace are
    with tempfile.TemporaryDirectory(prefix="draive-toolchains-smoke-", dir=Path.home()) as base:
        yield Path(base)


async def _run(
    root: Path,
    command: str,
    /,
    *,
    sandbox: CodexWorkspaceSandbox,
    settings: Mapping[str, BasicValue] | None = None,
    secrets: Sequence[str] = (),
) -> tuple[str, str]:
    # the output of the command within the working directory, and its status - none of the
    # credentials reaches the model, neither in the output nor in the requests
    work = root / "work"
    work.mkdir(exist_ok=True)
    async with (
        live_provider() as provider,
        ctx.scope(
            "toolchains", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)
        ),
    ):
        provider.responses.append(
            (
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "exec_command",
                    "arguments": json.dumps(
                        {
                            "cmd": f"(\n{command}\n) 2>&1; echo status=$?",
                            "yield_time_ms": 600_000,
                            "max_output_tokens": 3000,
                        }
                    ),
                },
            )
        )
        base = codex_config(work, provider)
        agent = codex_agent(
            "toolchains",
            config=base.updating(
                sandbox=sandbox,
                shell=True,
                approval_policy="never",
                timeout=900,
                settings={**base.settings, **(settings or {})},
            ),
        )
        _ = [chunk async for chunk in agent.call(input="run the command")]

    result = "\n".join(
        str(item["output"])
        for item in provider.requests[1]["input"]
        if item.get("type") == "function_call_output"
    )
    toolchains.assert_no_leak(secrets, result, json.dumps(provider.requests))
    assert len(provider.requests) == 2, "the provider was not called twice"
    result = toolchains.redact(result, *secrets)
    found = re.search(r"^(.*)status=(\d+)\s*$", result, re.DOTALL)
    assert found is not None, result
    return found.group(1).split("Output:\n", 1)[-1], found.group(2)


def _succeeded(output: str, status: str, expected: str) -> None:
    assert status == "0", output
    assert expected in output, output


@pytest.mark.parametrize(
    ("network", "reachable"),
    [(False, False), (True, True)],
    ids=["blocked", "allowed"],
)
async def test_curl_needs_the_network_to_be_enabled(
    sandbox_root: Path, network: bool, reachable: bool
) -> None:
    toolchains.require("curl")
    output, status = await _run(
        sandbox_root, toolchains.CURL, sandbox=CodexWorkspaceSandbox(network_access=network)
    )
    if reachable:
        _succeeded(output, status, "")
        assert output.strip()

    else:
        assert status != "0", output
        assert "Could not resolve host" in output, output  # the network, not anything else


async def test_gh_authenticates_with_the_token_of_the_host(sandbox_root: Path) -> None:
    token = toolchains.gh_token()
    output, status = await _run(
        sandbox_root,
        toolchains.GH,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings={
            **_path(toolchains.host_directory("gh")),
            "shell_environment_policy.set.GH_TOKEN": token,
        },
        secrets=(token,),
    )
    _succeeded(output, status, toolchains.EXPECTED["gh"])
    assert toolchains.EXPECTED["gh_repo"] in output, output


async def test_gh_is_not_authenticated_without_a_token(sandbox_root: Path) -> None:
    token = toolchains.gh_token()  # logged in on the host, which has to stay out of reach
    output, status = await _run(
        sandbox_root,
        toolchains.GH_USER,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings=_path(toolchains.host_directory("gh")),
        secrets=(token,),
    )
    assert status != "0", output
    assert "gh auth login" in output, output  # refused for the credentials, not the network


async def test_glab_authenticates_with_the_token_of_the_host(sandbox_root: Path) -> None:
    host = toolchains.gitlab_host()
    token = toolchains.glab_token(host)
    output, status = await _run(
        sandbox_root,
        toolchains.GLAB,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings={
            **_path(toolchains.host_directory("glab")),
            "shell_environment_policy.set.GITLAB_HOST": host,
            "shell_environment_policy.set.GITLAB_TOKEN": token,
        },
        secrets=(token,),
    )
    _succeeded(output, status, toolchains.EXPECTED["glab"])


async def test_git_clones_over_https(sandbox_root: Path) -> None:
    toolchains.require("git")
    output, status = await _run(
        sandbox_root,
        toolchains.GIT.replace("CLONE_FLAGS ", ""),
        sandbox=CodexWorkspaceSandbox(network_access=True),
    )
    _succeeded(output, status, toolchains.EXPECTED["git"])


async def test_npm_installs_a_package(sandbox_root: Path) -> None:
    toolchains.require("npm", "node")
    output, status = await _run(
        sandbox_root,
        toolchains.NPM,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings=_path(toolchains.host_directory("node"), toolchains.host_directory("npm")),
    )
    _succeeded(output, status, toolchains.EXPECTED["npm"])


async def test_uv_installs_a_package(sandbox_root: Path) -> None:
    uv = toolchains.HOME / ".local" / "bin"
    toolchains.require(str(uv / "uv"))
    output, status = await _run(
        sandbox_root,
        toolchains.UV,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings=_path(str(uv)),
    )
    _succeeded(output, status, toolchains.EXPECTED["uv"])


async def test_pip_installs_a_package(sandbox_root: Path) -> None:
    toolchains.require("python3")
    output, status = await _run(
        sandbox_root, toolchains.PIP, sandbox=CodexWorkspaceSandbox(network_access=True)
    )
    _succeeded(output, status, toolchains.EXPECTED["pip"])


async def test_cargo_builds_a_project_with_a_dependency(sandbox_root: Path) -> None:
    cargo = toolchains.HOME / ".cargo"
    toolchains.require(str(cargo / "bin" / "cargo"))
    output, status = await _run(
        sandbox_root,
        toolchains.CARGO.replace("NEW_FLAGS", "--vcs none"),
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings={
            **_path(str(cargo / "bin")),
            # the shims of rustup find their toolchains there, the home of the commands is private
            "shell_environment_policy.set.RUSTUP_HOME": str(toolchains.HOME / ".rustup"),
        },
    )
    _succeeded(output, status, toolchains.EXPECTED["cargo"])


async def test_go_builds_a_module_with_a_dependency(sandbox_root: Path) -> None:
    toolchains.require("go")
    output, status = await _run(
        sandbox_root,
        toolchains.GO,
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings=_path(toolchains.host_directory("go")),
    )
    _succeeded(output, status, toolchains.EXPECTED["go"])


async def test_clang_compiles_a_program(sandbox_root: Path) -> None:
    toolchains.require("clang")
    output, status = await _run(sandbox_root, toolchains.CLANG, sandbox=CodexWorkspaceSandbox())
    _succeeded(output, status, toolchains.EXPECTED["clang"])


async def test_swift_builds_a_package(sandbox_root: Path) -> None:
    toolchains.require("swift")
    output, status = await _run(
        sandbox_root,
        toolchains.SWIFT.replace("SWIFT_FLAGS", "--disable-sandbox --build-system native"),
        sandbox=CodexWorkspaceSandbox(),
    )
    _succeeded(output, status, toolchains.EXPECTED["swift"])


async def test_a_local_server_is_reachable_from_the_same_command(sandbox_root: Path) -> None:
    toolchains.require("python3", "curl")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    (sandbox_root / "work").mkdir()
    (sandbox_root / "work" / "hello.txt").write_text("served")
    # the working directory exists for the server to serve, `_run` creates it otherwise
    output, status = await _run(
        sandbox_root,
        toolchains.SERVER.replace("PORT", str(port)),
        sandbox=CodexWorkspaceSandbox(network_access=True),  # binding is a network operation
    )
    _succeeded(output, status, toolchains.EXPECTED["server"])


@pytest.mark.parametrize("mode", ["single", "normal"])
async def test_playwright_chromium_takes_screenshots(sandbox_root: Path, mode: str) -> None:
    toolchains.require("python3", "curl")
    modules, browsers = toolchains.playwright()
    output, status = await _run(
        sandbox_root,
        toolchains.playwright_command(mode, toolchains.free_port()),
        # binding the server and reaching example.com need the network
        sandbox=CodexWorkspaceSandbox(network_access=True),
        settings={
            **_path(toolchains.host_directory("node")),
            "shell_environment_policy.set.NODE_PATH": modules,
            "shell_environment_policy.set.PLAYWRIGHT_BROWSERS_PATH": browsers,
        },
    )
    if mode == "single":
        toolchains.assert_screenshots(output, status)

    elif toolchains.CHROMIUM_NORMAL_WORKS:
        toolchains.assert_screenshots(output, status, remote=False)

    else:
        # chromium can not check in with its mach port rendezvous server, a change is to be noticed
        assert status != "0", output
        assert toolchains.CHROMIUM_REFUSED in output, output


async def test_zsh_heredocs_work_in_the_sandbox(sandbox_root: Path) -> None:
    output, status = await _run(
        sandbox_root,
        "echo \"shell=${ZSH_VERSION-other}\"; cat <<'EOF' > f.txt\nheredoc body\nEOF\ncat f.txt",
        sandbox=CodexWorkspaceSandbox(),
    )
    if "shell=other" in output:
        pytest.skip("the shell of Codex is not zsh")
    _succeeded(output, status, "heredoc body")
