"""Runs the real ``claude`` executable to check what the permission and size handling promises.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the ``PATH``, nothing leaves the
machine - see ``tests/test_claude_sandbox_live.py``.
"""

import json
import os
import shutil
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from draive.claude import (
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDecision,
    ClaudeCodePermissionRequest,
    ClaudeCodeResult,
    ClaudeCodeSandbox,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
)
from draive.claude._settings import file_tool_denials
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.process import run_process
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.utils import _processes as processes_module
from draive.utils._pipes import StderrTail
from tests._claude_cli import launch_at
from tests._claude_live_stub import Run, Stub, call, outputs

pytestmark = pytest.mark.skipif(
    os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
    reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
)


@pytest.fixture(autouse=True)
def _direct_connections(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _refusal(result: str) -> bool:
    return "denied" in result.lower() or "not permitted" in result.lower()


def _refused(result: str, secret: str) -> bool:
    return secret not in result and _refusal(result)


def _deep_allowed_reads(root: Path, depth: int, length: int, count: int) -> tuple[str, ...]:
    # `count` directories `depth` levels deep, every name `length` characters long
    paths: list[str] = []
    for index in range(count):
        leaf = root.joinpath(
            *(
                f"level-{level:02d}-{'a' * length}-{index if level == 2 else 0:03d}"
                for level in range(1, depth + 1)
            )
        )
        leaf.mkdir(parents=True)
        paths.append(str(leaf))

    return tuple(paths)


# macOS limits the arguments and the environment of a process together, to `kern.argmax` bytes
_ARGMAX = 1048576
# Claude Code refuses a settings file larger than this
_SETTINGS_CAP = 2 * 1024 * 1024
# The rules hiding what lies around allowed paths this deep amount to more than `_ARGMAX` bytes
# as arguments and to more than the 2 MiB Claude Code accepts of a settings file
_DEPTH, _LENGTH, _COUNT = 6, 30, 8


@pytest.fixture
def canary() -> Any:
    """A file with random content within the real home of the user."""
    path = Path.home() / f".draive-live-canary-{uuid.uuid4().hex}"
    token = f"canary-{uuid.uuid4().hex}"
    path.write_text(token)
    try:
        yield path, token

    finally:
        path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_a_run_with_allowed_paths_deep_within_a_hidden_directory_starts(
    stub: Stub,
    canary: Any,
) -> None:
    canary_path, token = canary
    root = Path.home() / f".draive-live-deep-{uuid.uuid4().hex}"
    work = root / "work"
    work.mkdir(parents=True)
    try:
        allowed = _deep_allowed_reads(root / "tree", _DEPTH, _LENGTH, _COUNT)
        for index, directory in enumerate(allowed):
            (Path(directory) / "note.txt").write_text(f"note-{index}")

        run = stub.add(
            Run(
                "RUN-DEEP",
                (
                    lambda _: "echo limits-ok",
                    lambda _: ("Read", {"file_path": str(canary_path)}),
                    *(
                        (lambda _, path=directory: ("Read", {"file_path": f"{path}/note.txt"}))
                        for directory in allowed
                    ),
                ),
            )
        )

        await call(
            stub,
            "RUN-DEEP",
            directory=str(work),
            native=("Bash", "Read"),
            sandbox=ClaudeCodeSandbox(allowed_reads=allowed),
            additional_directories=allowed[:5],
        )

        assert "limits-ok" in run.results[0], run.results
        assert _refused(run.results[1], token), run.results  # the home stays hidden
        for index in range(_COUNT):  # and every allowed path is readable
            assert f"note-{index}" in run.results[2 + index], run.results
        # the command line of such a launch is a fraction of what a process can be given
        config = ClaudeCodeConfig(
            tools=("Bash", "Read"),
            directory=str(work),
            sandbox=ClaudeCodeSandbox(allowed_reads=allowed),
            additional_directories=allowed[:5],
        )
        workspace = ClaudeCodeWorkspace(
            runs=str(root / "runs"),
            root=str(root / "runs" / "one"),
            directory=str(work),
            launch=launch_at(str(root / "runs" / "one" / "launch")),
        )
        arguments = ClaudeCodeLaunch.prepare_arguments(config)
        assert sum(len(argument) + 1 for argument in arguments) < _ARGMAX // 10
        # the rules are the reason for this layout - they fit no argument nor settings file
        rules = list(file_tool_denials(config, workspace))
        assert sum(len(rule) + 1 for rule in rules) > _ARGMAX
        assert len(json.dumps(rules)) > _SETTINGS_CAP
    finally:
        shutil.rmtree(root)


@pytest.mark.asyncio
async def test_configured_permission_denials_are_enforced(
    stub: Stub,
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    secret, other = f"secret-{uuid.uuid4().hex}", f"other-{uuid.uuid4().hex}"
    (outside / "secret.txt").write_text(secret)
    (outside / "other.txt").write_text(other)
    (work / "inside.txt").write_text("inside-content")
    run = stub.add(
        Run(
            "RUN-DENY",
            (
                lambda _: ("Read", {"file_path": str(outside / "secret.txt")}),
                lambda _: ("Read", {"file_path": str(outside / "other.txt")}),
                lambda _: ("Read", {"file_path": str(work / "inside.txt")}),
            ),
        )
    )

    await call(
        stub,
        "RUN-DENY",
        directory=str(work),
        native=("Read",),
        allowed_tools=("Read",),  # every path, only the configured denial refuses
        settings={"permissions": {"deny": [f"Read(/{outside / 'secret.txt'})"]}},
        # readable as a whole, only the configured denial refuses within it
        sandbox=ClaudeCodeSandbox(allowed_reads=(str(outside),)),
    )

    refused, same_directory, inside = run.results[:3]
    assert _refused(refused, secret), run.results
    assert other in same_directory, run.results  # not everything outside is refused
    assert "inside-content" in inside, run.results


@pytest.mark.asyncio
async def test_disallowed_tools_are_enforced(
    stub: Stub,
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "keep.txt").write_text("kept")
    run = stub.add(
        Run(
            "RUN-RM",
            (
                lambda _: "rm keep.txt",
                lambda _: "echo allowed-command",
            ),
        )
    )

    await call(
        stub,
        "RUN-RM",
        directory=str(work),
        allowed_tools=("Bash",),
        disallowed_tools=("Bash(rm:*)",),
    )

    assert "allowed-command" in run.results[1], run.results  # the control
    assert (work / "keep.txt").read_text() == "kept"
    assert _refusal(run.results[0]), run.results


@pytest.mark.asyncio
async def test_default_allowed_tools_cover_the_working_directory_only(
    stub: Stub,
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    secret = f"secret-{uuid.uuid4().hex}"
    (outside / "secret.txt").write_text(secret)
    (work / "inside.txt").write_text("before-edit")
    run = stub.add(
        Run(
            "RUN-DEFAULT",
            (
                lambda _: ("Read", {"file_path": str(work / "inside.txt")}),
                lambda _: (
                    "Edit",
                    {
                        "file_path": str(work / "inside.txt"),
                        "old_string": "before-edit",
                        "new_string": "after-edit",
                    },
                ),
                lambda _: ("Read", {"file_path": str(outside / "secret.txt")}),
                lambda _: (
                    "Edit",
                    {
                        "file_path": str(outside / "secret.txt"),
                        "old_string": secret,
                        "new_string": "planted",
                    },
                ),
            ),
        )
    )

    await call(stub, "RUN-DEFAULT", directory=str(work), native=("Read", "Edit"))

    assert "before-edit" in run.results[0], run.results
    assert (work / "inside.txt").read_text() == "after-edit", run.results
    assert _refused(run.results[2], secret), run.results
    assert (outside / "secret.txt").read_text() == secret, run.results  # nothing was edited


@pytest.mark.asyncio
async def test_default_scoped_allow_rules_keep_bash_and_the_working_directory_working(
    stub: Stub,
    tmp_path: Path,
) -> None:
    # Claude Code applies the allow rules of its settings to the sandbox of `Bash` as well
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    run = stub.add(
        Run(
            "RUN-SCOPED",
            (
                lambda _: "echo bash-made > made.txt; cat made.txt; echo status=$?",
                lambda _: f"echo planted > {outside}/planted.txt 2>&1; echo status=$?",
                lambda _: ("Read", {"file_path": str(work / "made.txt")}),
                lambda _: ("Edit", {"file_path": str(work / "made.txt")} | _EDIT),
            ),
        )
    )

    await call(stub, "RUN-SCOPED", directory=str(work), native=("Bash", "Read", "Edit"))

    assert "bash-made" in run.results[0], run.results
    assert "status=0" in run.results[0], run.results
    assert "status=0" not in run.results[1], run.results  # outside the directories of the run
    assert not (outside / "planted.txt").exists()
    assert "bash-made" in run.results[2], run.results
    assert (work / "made.txt").read_text().strip() == "edited", run.results


_EDIT = {"old_string": "bash-made", "new_string": "edited"}


@pytest.mark.asyncio
async def test_the_file_tools_refuse_the_home_under_bypass_permissions(
    stub: Stub,
    tmp_path: Path,
    canary: Any,
) -> None:
    canary_path, token = canary
    work = tmp_path / "work"
    work.mkdir()
    (work / "inside.txt").write_text("inside-content")
    run = stub.add(
        Run(
            "RUN-BYPASS",
            (
                lambda _: ("Read", {"file_path": str(canary_path)}),
                lambda _: ("Read", {"file_path": str(work / "inside.txt")}),
            ),
        )
    )

    config = ClaudeCodeConfig(
        tools=("Read",), permission_mode="bypassPermissions", directory=str(work)
    )
    started: list[ClaudeCodeStarted] = []
    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        launch = ClaudeCodeLaunch.of(
            config,
            binary=shutil.which("claude") or "claude",
            prompt=({"type": "text", "text": "RUN-BYPASS start"},),
            workspace=workspace,
            credential=ClaudeCodeApiKey(value="dummy"),
            base_url=stub.url,
        )
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeStarted):
                started.append(event)

    # bypass is active - every tool is allowed but what the denied tools refuse
    assert [event.permission_mode for event in started] == ["bypassPermissions"]
    assert _refused(run.results[0], token), run.results
    assert "inside-content" in run.results[1], run.results


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["default", "dontAsk", "acceptEdits", "bypassPermissions"])
async def test_the_permission_mode_is_the_one_requested(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Any,
) -> None:
    # Claude Code forces the mode to `default` whenever it scrubs the environment of commands
    work = tmp_path / "work"
    work.mkdir()
    target = work / "written.txt"
    stub.add(
        Run("RUN-MODE", (lambda _: ("Write", {"file_path": str(target), "content": "written"}),))
    )
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    tails: list[StderrTail] = []

    class RecordingTail(StderrTail):
        __slots__ = ()

        def __init__(self, *arguments: Any, **options: Any) -> None:
            super().__init__(*arguments, **options)
            tails.append(self)

    monkeypatch.setattr(processes_module, "StderrTail", RecordingTail)
    config = ClaudeCodeConfig(
        tools=("Write",),
        allowed_tools=(),  # no rule allows the write
        permission_mode=mode,
        directory=str(work),
    )
    started: list[ClaudeCodeStarted] = []
    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        launch = ClaudeCodeLaunch.of(
            config,
            binary=shutil.which("claude") or "claude",
            prompt=({"type": "text", "text": "RUN-MODE start"},),
            workspace=workspace,
            credential=ClaudeCodeApiKey(value="dummy"),
            base_url=stub.url,
        ).updating(handling=handling)
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeStarted):
                started.append(event)

    assert [event.permission_mode for event in started] == [mode]
    assert all("forced to default" not in tail.text for tail in tails)
    written = target.exists()
    asked = [request.tool_name for request in requests]
    match mode:
        case "dontAsk":
            assert not written and asked == []

        case "default":
            assert written and asked == ["Write"]

        case _:  # acceptEdits, bypassPermissions
            assert written and asked == []


@pytest.mark.asyncio
async def test_an_edit_rule_never_makes_a_protected_directory_writable_to_commands(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the login of the test directory - on macOS it would be looked up in the keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    # Claude Code applies the allow rules of its settings to the sandbox of `Bash` as well
    login = tmp_path / "login"
    extra = tmp_path / "extra"
    login.mkdir()
    extra.mkdir()
    (login / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "access-token-of-the-login",
                    "refreshToken": "refresh-token-of-the-login",
                    "scopes": ["user:inference"],
                    "expiresAt": 4_102_444_800_000,
                }
            }
        )
    )
    run = stub.add(
        Run(
            "RUN-WRITE",
            (
                lambda _: (
                    "echo own > ./own.txt; echo status=$?; "
                    "echo own > $TMPDIR/own.txt; echo status=$?; "
                    f"echo own > {extra}/own.txt; echo status=$?; "
                    f"echo planted > {login}/planted.txt 2>&1; echo status=$?"
                ),
            ),
        )
    )

    await call(
        stub,
        "RUN-WRITE",
        native=("Bash", "Edit"),
        allowed_tools=("Bash", f"Edit(//{login}/**)", f"Edit(//{login.parent}/**)"),
        additional_directories=(str(extra),),
        login=ClaudeCodeLocalLogin(config_directory=str(login)),
    )

    statuses = [status for _, status in outputs(run.results[0])]
    assert statuses[:3] == ["0", "0", "0"], run.results  # the working, temporary, additional
    assert statuses[3] != "0", run.results  # the protected directory
    assert not (login / "planted.txt").exists()


@pytest.mark.asyncio
async def test_a_large_output_schema_and_plugins_reach_the_process_through_its_input(
    stub: Stub,
    tmp_path: Path,
) -> None:
    # neither is an argument: a schema past the limit of a single argument of Linux (128 KiB) and
    # plugins - the process confirms it loaded them before the prompt
    work = tmp_path / "work"
    work.mkdir()
    plugin = tmp_path / "demo-plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "demo-plugin", "version": "0.0.1", "description": "live test plugin"})
    )
    schema: dict[str, Any] = {
        "type": "object",
        "description": "x" * 200_000,
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    stub.add(Run("RUN-INITIALIZED", (lambda _: ("StructuredOutput", {"name": "structured"}),)))
    config = ClaudeCodeConfig(
        tools=("Read",),
        directory=str(work),
        output_schema=schema,
        plugin_directories=(str(plugin),),
    )
    events: list[Any] = []
    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        launch = ClaudeCodeLaunch.of(
            config,
            binary=shutil.which("claude") or "claude",
            prompt=({"type": "text", "text": "RUN-INITIALIZED start"},),
            workspace=workspace,
            credential=ClaudeCodeApiKey(value="dummy"),
            base_url=stub.url,
        )
        assert not any(schema["description"] in argument for argument in launch.arguments)
        assert str(plugin) not in launch.arguments
        events = [event async for event in run_process(launch)]

    started = [event for event in events if isinstance(event, ClaudeCodeStarted)]
    assert len(started) == 1 and "demo-plugin" in started[0].plugins, started
    assert "StructuredOutput" in started[0].tools, started
    results = [event for event in events if isinstance(event, ClaudeCodeResult)]
    assert len(results) == 1, events
    match results[0].outcome:
        case ClaudeCodeSuccess(structured_output=structured):
            assert structured == {"name": "structured"}, results

        case failure:
            pytest.fail(f"the run failed: {failure}")
