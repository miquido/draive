"""Everyday developer tools within the sandbox of Claude Code, each with its minimal configuration.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``DRAIVE_TOOLCHAINS_SMOKE=1`` - the commands reach the
real network (registries, github), the tools are the ones installed on the machine. The model is a
local stub which scripts the ``Bash`` call, each test is the recipe of its tool.
"""

import json
import os
import shutil
import socket
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from draive.claude import ClaudeCodeSandbox
from tests import _toolchains as toolchains
from tests._claude_live_stub import Run, Stub, call, outputs

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not toolchains.TOOLCHAINS_ENABLED,
        reason="toolchain runs reach the network and need DRAIVE_TOOLCHAINS_SMOKE=1",
    ),
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
        reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
    ),
]

# the clients of go and its tools verify certificates through the system service, which the
# sandbox blocks unless its weaker network isolation is enabled
_GO_CLIENTS: dict[str, Any] = {"sandbox": {"enableWeakerNetworkIsolation": True}}


@pytest.fixture(autouse=True)
def _loopback_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    # the stub is on the loopback, the proxy the sandbox hands to commands is not involved
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


async def _run(
    stub: Stub,
    tmp_path: Path,
    command: str,
    /,
    secrets: Sequence[str] = (),
    **config: Any,
) -> tuple[str, str]:
    # the output of the command within the working directory, and its status - none of the
    # credentials reaches the model, neither in the results nor in the requests
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    run = stub.add(
        Run(
            "RUN-TOOLCHAIN",
            (
                lambda _: (
                    "Bash",
                    {
                        "command": f"(\n{command}\n) 2>&1; echo status=$?",
                        "description": "scripted",
                        "timeout": 600_000,
                    },
                ),
            ),
        )
    )
    await call(stub, "RUN-TOOLCHAIN", directory=str(work), timeout=900, **config)
    toolchains.assert_no_leak(
        secrets, json.dumps(run.results, default=str), json.dumps(stub.requests)
    )
    assert len(run.results) == 1, "the command did not run exactly once"
    ((output, status),) = outputs(run.results[0])
    return toolchains.redact(output, *secrets), status


def _succeeded(output: str, status: str, expected: str) -> None:
    assert status == "0", output
    assert expected in output, output


@pytest.mark.parametrize(
    ("domains", "reachable"),
    [((), False), (("api.github.com",), True)],
    ids=["blocked", "allowed"],
)
async def test_curl_needs_the_domain_to_be_allowed(
    stub: Stub, tmp_path: Path, domains: tuple[str, ...], reachable: bool
) -> None:
    toolchains.require("curl")
    output, status = await _run(
        stub, tmp_path, toolchains.CURL, sandbox=ClaudeCodeSandbox(allowed_domains=domains)
    )
    if reachable:
        _succeeded(output, status, "")
        assert output.strip()

    else:
        assert status != "0", output
        # refused by the proxy of the sandbox, not by anything else
        assert any(refusal in output for refusal in ("403", "CONNECT tunnel failed")), output


async def test_gh_authenticates_with_the_token_of_the_host(stub: Stub, tmp_path: Path) -> None:
    token = toolchains.gh_token()
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.GH,
        sandbox=ClaudeCodeSandbox(
            allowed_reads=toolchains.install_directories("gh"),
            allowed_domains=("api.github.com",),
        ),
        settings=_GO_CLIENTS,
        secrets=(token,),
        env={"GH_TOKEN": token},
    )
    _succeeded(output, status, toolchains.EXPECTED["gh"])
    assert toolchains.EXPECTED["gh_repo"] in output, output


async def test_glab_authenticates_with_the_token_of_the_host(stub: Stub, tmp_path: Path) -> None:
    host = toolchains.gitlab_host()
    token = toolchains.glab_token(host)
    output, status = await _run(
        stub,
        tmp_path,
        f"GITLAB_HOST={host} {toolchains.GLAB}",
        sandbox=ClaudeCodeSandbox(allowed_domains=(host,)),
        settings=_GO_CLIENTS,
        secrets=(token,),
        env={"GITLAB_TOKEN": token},
    )
    _succeeded(output, status, toolchains.EXPECTED["glab"])


async def test_env_reaches_commands_intact_and_inherited_variables_do_not(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRAIVE_LIVE_INHERITED_TOKEN", "inherited-value")
    output, status = await _run(
        stub,
        tmp_path,
        'echo "gitlab=${GITLAB_TOKEN-unset}"; echo "github=${GH_TOKEN-unset}"; '
        'echo "cache=${XDG_CACHE_HOME-unset}"; '
        'echo "inherited=${DRAIVE_LIVE_INHERITED_TOKEN-unset}"',
        sandbox=ClaudeCodeSandbox(),
        inherit_env=("DRAIVE_LIVE_INHERITED_TOKEN",),
        env={
            "GITLAB_TOKEN": "gitlab-value",
            "GH_TOKEN": "github-value",
            "XDG_CACHE_HOME": "/cache-value",
        },
    )
    assert status == "0", output
    assert "gitlab=gitlab-value" in output, output
    assert "github=github-value" in output, output
    assert "cache=/cache-value" in output, output
    assert "inherited=unset" in output, output


async def test_git_clones_over_https(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("git")
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.GIT.replace("CLONE_FLAGS", "--separate-git-dir=$PWD/hello.git"),
        sandbox=ClaudeCodeSandbox(allowed_domains=("github.com",)),
    )
    _succeeded(output, status, toolchains.EXPECTED["git"])


async def test_npm_installs_a_package(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("npm", "node")
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.NPM,
        # node links libraries of other packages installed under the same prefix
        sandbox=ClaudeCodeSandbox(
            allowed_reads=(str(Path(toolchains.host_directory("node")).parent),),
            allowed_domains=("registry.npmjs.org",),
        ),
    )
    _succeeded(output, status, toolchains.EXPECTED["npm"])


async def test_uv_installs_a_package(stub: Stub, tmp_path: Path) -> None:
    binaries = toolchains.HOME / ".local" / "bin"
    toolchains.require(str(binaries / "uv"))
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.UV,
        # the home is hidden from commands, the directory of the installed tools is not
        sandbox=ClaudeCodeSandbox(
            allowed_reads=(str(binaries),),
            allowed_domains=("pypi.org", "files.pythonhosted.org"),
        ),
        # the system trust service is blocked by the sandbox
        env={"UV_TLS_CA_STORE": "bundled"},
    )
    _succeeded(output, status, toolchains.EXPECTED["uv"])


async def test_pip_installs_a_package(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("python3")
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.PIP,
        sandbox=ClaudeCodeSandbox(allowed_domains=("pypi.org", "files.pythonhosted.org")),
    )
    _succeeded(output, status, toolchains.EXPECTED["pip"])


async def test_cargo_builds_a_project_with_a_dependency(stub: Stub, tmp_path: Path) -> None:
    cargo = toolchains.HOME / ".cargo"
    toolchains.require("cargo")
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.CARGO.replace("NEW_FLAGS", "--vcs none"),
        sandbox=ClaudeCodeSandbox(
            allowed_reads=(str(cargo), str(toolchains.HOME / ".rustup")),
            allowed_domains=("index.crates.io", "static.crates.io"),
        ),
        env={"RUSTUP_HOME": str(toolchains.HOME / ".rustup")},
    )
    _succeeded(output, status, toolchains.EXPECTED["cargo"])


async def test_go_builds_a_module_with_a_dependency(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("go")
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.GO,
        sandbox=ClaudeCodeSandbox(allowed_domains=("proxy.golang.org", "sum.golang.org")),
        settings=_GO_CLIENTS,
    )
    _succeeded(output, status, toolchains.EXPECTED["go"])


async def test_clang_compiles_a_program(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("clang")
    output, status = await _run(stub, tmp_path, toolchains.CLANG, sandbox=ClaudeCodeSandbox())
    _succeeded(output, status, toolchains.EXPECTED["clang"])


async def test_swift_builds_a_package(stub: Stub, tmp_path: Path) -> None:
    toolchains.require("swift")
    output, status = await _run(
        stub,
        tmp_path,
        # the default module cache is in the per-user cache directory, which is not readable
        'export CLANG_MODULE_CACHE_PATH="$PWD/.modules"\n'
        + toolchains.SWIFT.replace("SWIFT_FLAGS", "--disable-sandbox"),
        sandbox=ClaudeCodeSandbox(allowed_writes=(toolchains.darwin_temp_dir(),)),
    )
    _succeeded(output, status, toolchains.EXPECTED["swift"])


async def test_a_local_server_is_reachable_from_the_same_command(
    stub: Stub, tmp_path: Path
) -> None:
    toolchains.require("python3", "curl")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "hello.txt").write_text("served")
    # the working directory exists for the server to serve, `_run` creates it otherwise
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.SERVER.replace("PORT", str(port)),
        sandbox=ClaudeCodeSandbox(),
        settings={"sandbox": {"network": {"allowLocalBinding": True}}},
    )
    _succeeded(output, status, toolchains.EXPECTED["server"])


@pytest.mark.parametrize("mode", ["single", "normal"])
async def test_playwright_chromium_takes_screenshots(stub: Stub, tmp_path: Path, mode: str) -> None:
    toolchains.require("python3", "curl")
    modules, browsers = toolchains.playwright()
    output, status = await _run(
        stub,
        tmp_path,
        toolchains.playwright_command(mode, toolchains.free_port()),
        sandbox=ClaudeCodeSandbox(
            allowed_reads=(browsers, str(Path(toolchains.host_directory("node")).parent)),
            allowed_domains=("example.com",),
        ),
        settings={"sandbox": {"network": {"allowLocalBinding": True}}},
        env={"NODE_PATH": modules, "PLAYWRIGHT_BROWSERS_PATH": browsers},
    )
    if mode == "single":
        toolchains.assert_screenshots(output, status)

    elif toolchains.CHROMIUM_NORMAL_WORKS:
        toolchains.assert_screenshots(output, status, remote=False)

    else:
        # chromium can not check in with its mach port rendezvous server, a change is to be noticed
        assert status != "0", output
        assert toolchains.CHROMIUM_REFUSED in output, output
