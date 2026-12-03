import json
import shutil
import stat
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from haiway import BasicValue, ctx

from draive.codex._catalog import CATALOG_FILE, minimal_catalog
from draive.codex._cleanup import remove_tree
from draive.codex.agent import codex_agent
from draive.codex.client import Codex
from draive.codex.config import (
    CodexConfig,
    CodexIsolatedProject,
    CodexProjectContext,
    CodexProjectInstructions,
    CodexTrustedProject,
)
from draive.codex.credentials import CodexApiKey
from draive.codex.sessions import CodexSessions
from draive.codex.types import CodexProtocolError, CodexUnavailable
from draive.tools import tool
from draive.utils import ProcessingEvent
from tests._codex_agent_cli import write_fake_agent_codex


def _config(path: Path, scenario: str = "text", **environment: str) -> CodexConfig:
    return CodexConfig(
        environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events"), **environment}
    )


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


def _params(events: list[dict[str, Any]], method: str) -> dict[str, Any]:
    for event in events:
        if event.get("method") == method:
            return cast(dict[str, Any], event["params"])
    raise AssertionError(f"Missing {method}")


async def _run(
    path: Path,
    config: CodexConfig,
    *,
    handling: Any = None,
    sessions: CodexSessions | None = None,
    thread: Any = None,
) -> list[Any]:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(
                binary=write_fake_agent_codex(path),
                credential=CodexApiKey(value="key"),
                handling=handling,
            ),
        ),
    ):
        agent = codex_agent("defaults", sessions=sessions, config=config)
        if thread is None:
            return [chunk async for chunk in agent.call(input="hi")]
        return [chunk async for chunk in agent.call(thread=thread, input="hi")]


@pytest.mark.asyncio
async def test_default_thread_and_turn_parameters(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    events = _events(tmp_path)
    thread = _params(events, "thread/start")
    turn = _params(events, "turn/start")
    assert thread["approvalPolicy"] == "never"
    assert thread["sandbox"] == "read-only"
    assert thread["ephemeral"] is True
    assert "dynamicTools" not in thread
    assert turn["approvalPolicy"] == "never"
    assert turn["sandboxPolicy"] == {"type": "readOnly", "networkAccess": False}


def test_default_native_settings() -> None:
    options = CodexConfig().options()
    features = cast(Mapping[str, BasicValue], options["features"])
    expected = {
        "api_key_model_discovery",
        "shell_tool",
        "unified_exec",
        "code_mode",
        "incremental_tools",
        "multi_agent_v2",
        "apps",
        "plugins",
        "hooks",
        "memories",
        "browser_use",
        "computer_use",
    }
    assert expected <= set(features)
    assert all(value is False for value in features.values())
    assert options["allow_login_shell"] is False
    assert options["shell_environment_policy"] == {
        "inherit": "none",
        "set": {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"},
    }
    assert options["web_search"] == "disabled"
    assert options["cli_auth_credentials_store"] == "ephemeral"
    assert options["project_doc_max_bytes"] == 0
    assert options["tools"] == {
        "update_plan": {"enabled": False},
        "experimental_request_user_input": {"enabled": False},
    }
    assert options["memories"] == {"generate_memories": False, "use_memories": False}
    assert options["agents"] == {"enabled": False}
    assert options["approvals_reviewer"] == "user"
    assert "model_catalog_json" not in options


@pytest.mark.parametrize(("patching", "patch_tool"), [(False, None), (True, "freeform")])
def test_minimal_catalog_removes_model_tools(patching: bool, patch_tool: str | None) -> None:
    catalog = {
        "version": 1,
        "models": [
            {
                "slug": "code-mode",
                "tool_mode": "code_mode_only",
                "apply_patch_tool_type": "freeform",
                "experimental_supported_tools": ["clock", "send_message_to_user_async"],
                "context_window": 1000,
            }
        ],
    }
    minimal = minimal_catalog(catalog, patching=patching)
    assert minimal["version"] == 1
    assert minimal["models"] == [
        {
            "slug": "code-mode",
            "tool_mode": "direct",
            "apply_patch_tool_type": patch_tool,
            "experimental_supported_tools": [],
            "context_window": 1000,
        }
    ]
    assert catalog["models"][0]["tool_mode"] == "code_mode_only"


@pytest.mark.parametrize("catalog", [{}, {"models": {}}, {"models": ["entry"]}])
def test_minimal_catalog_rejects_invalid_shape(catalog: Mapping[str, Any]) -> None:
    with pytest.raises(CodexProtocolError):
        minimal_catalog(catalog, patching=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(("shell", "patch_tool"), [(False, None), (True, "freeform")])
async def test_run_uses_minimal_catalog(
    tmp_path: Path, shell: bool, patch_tool: str | None
) -> None:
    await _run(tmp_path, _config(tmp_path).updating(shell=shell))
    startup = _events(tmp_path)[0]
    settings = tomllib.loads(startup["config"])
    assert Path(settings["model_catalog_json"]) == Path(startup["codex_home"], CATALOG_FILE)
    model = json.loads(startup["catalog"])["models"][0]
    assert model["tool_mode"] == "direct"
    assert model["experimental_supported_tools"] == []
    assert model["apply_patch_tool_type"] == patch_tool
    assert not Path(startup["codex_home"], CATALOG_FILE).exists()


@pytest.mark.asyncio
async def test_explicit_catalog_setting_is_respected(tmp_path: Path) -> None:
    custom = tmp_path / "custom-models.json"
    config = _config(tmp_path, CATALOG="fail").updating(
        settings={"model_catalog_json": str(custom)}
    )
    await _run(tmp_path, config)
    startup = _events(tmp_path)[0]
    assert tomllib.loads(startup["config"])["model_catalog_json"] == str(custom)
    assert startup["catalog"] is None


@pytest.mark.asyncio
async def test_unreadable_catalog_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(CodexUnavailable, match="model catalog"):
        await _run(tmp_path, _config(tmp_path, CATALOG="fail"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project", "level", "limited"),
    [
        (CodexIsolatedProject(), "untrusted", True),
        (CodexProjectInstructions(), "untrusted", False),
        (CodexTrustedProject(), "trusted", False),
        (CodexTrustedProject(instructions=False), "trusted", True),
    ],
)
async def test_workspace_trust_level_in_written_config(
    tmp_path: Path, project: CodexProjectContext, level: str, limited: bool
) -> None:
    config = _config(tmp_path).updating(project=project)
    await _run(tmp_path, config)
    start = _events(tmp_path)[0]
    written = tomllib.loads(start["config"])
    assert ("project_doc_max_bytes" in written) is limited
    assert not limited or written["project_doc_max_bytes"] == 0
    projects = written["projects"]
    assert {str(Path(key).resolve()): value for key, value in projects.items()} == {
        str(Path(start["directory"]).resolve()): {"trust_level": level}
    }
    assert Path(next(iter(projects))).name == "workspace"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("item/permissions/requestApproval", {"permissions": {}, "scope": "turn"}),
        ("item/tool/requestUserInput", {"answers": {}}),
        ("mcpServer/elicitation/request", {"action": "cancel"}),
        ("item/fileChange/requestApproval", {"decision": "decline"}),
        ("item/commandExecution/requestApproval", {"decision": "decline"}),
    ],
)
@pytest.mark.parametrize("handler", ["absent", "none"])
async def test_default_server_request_replies(
    tmp_path: Path, method: str, expected: Mapping[str, Any], handler: str
) -> None:
    async def ignore(method: str, parameters: Mapping[str, BasicValue], /) -> None:
        return None

    await _run(
        tmp_path,
        _config(tmp_path, "requests", REQUEST_METHODS=method),
        handling=ignore if handler == "none" else None,
    )
    replies = [event["reply"] for event in _events(tmp_path) if "reply" in event]
    assert [reply["result"] for reply in replies] == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", ["absent", "none"])
async def test_unknown_server_request_is_unsupported(tmp_path: Path, handler: str) -> None:
    async def ignore(method: str, parameters: Mapping[str, BasicValue], /) -> None:
        return None

    await _run(
        tmp_path,
        _config(tmp_path, "requests", REQUEST_METHODS="unknown/method"),
        handling=ignore if handler == "none" else None,
    )
    replies = [event["reply"] for event in _events(tmp_path) if "reply" in event]
    assert len(replies) == 1
    assert replies[0]["error"]["code"] == -32601
    assert "result" not in replies[0]


@pytest.mark.asyncio
async def test_handler_result_is_used_only_for_handled_method(tmp_path: Path) -> None:
    async def partial(
        method: str, parameters: Mapping[str, BasicValue], /
    ) -> Mapping[str, BasicValue] | None:
        if method == "item/tool/requestUserInput":
            return {"answers": {"q": {"answers": ["custom"]}}}
        return None

    methods = "item/tool/requestUserInput,mcpServer/elicitation/request"
    await _run(tmp_path, _config(tmp_path, "requests", REQUEST_METHODS=methods), handling=partial)
    replies = [event["reply"]["result"] for event in _events(tmp_path) if "reply" in event]
    assert replies == [{"answers": {"q": {"answers": ["custom"]}}}, {"action": "cancel"}]


@pytest.mark.asyncio
async def test_environment_is_allowlisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DRAIVE_TEST_SECRET", "CODEX_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "secret-parent")
    for name in ("HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "CODEX_CA_CERTIFICATE"):
        monkeypatch.delenv(name, raising=False)
    await _run(tmp_path, _config(tmp_path))
    start = _events(tmp_path)[0]
    names = set(start["environment_names"])
    assert not names & {"DRAIVE_TEST_SECRET", "CODEX_API_KEY", "OPENAI_API_KEY"}
    assert not names & {"HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "CODEX_CA_CERTIFICATE"}
    assert {"HOME", "CODEX_HOME", "TMPDIR"} <= names
    home, codex_home, tmpdir = Path(start["home"]), Path(start["codex_home"]), Path(start["tmpdir"])
    assert (home.name, codex_home.name, tmpdir.name) == ("home", "codex", "tmp")
    assert home.parent == codex_home.parent == tmpdir.parent


@pytest.mark.parametrize("readonly_directory", [True, False])
def test_remove_tree_handles_read_only_entries(tmp_path: Path, readonly_directory: bool) -> None:
    root = tmp_path / "root"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "file").write_text("x")
    (root / "locked.txt").write_text("x")
    (root / "locked.txt").chmod(0o400)
    if readonly_directory:
        nested.chmod(0o500)
    assert remove_tree(root) is True
    assert not root.exists()


@pytest.mark.parametrize("mode", [0o000, 0o100, 0o500])
def test_remove_tree_handles_unreadable_directories(tmp_path: Path, mode: int) -> None:
    root = tmp_path / "root"
    hidden = root / "hidden" / "deep"
    hidden.mkdir(parents=True)
    (hidden / "file").write_text("x")
    (root / "hidden").chmod(mode)
    assert remove_tree(root) is True
    assert not root.exists()


def test_remove_tree_failure_returns_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("failure")

    monkeypatch.setattr(shutil, "rmtree", fail)
    assert remove_tree(tmp_path) is False
    assert tmp_path.exists()


@pytest.mark.asyncio
async def test_session_storage_permissions(tmp_path: Path) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    config = _config(tmp_path)
    await _run(tmp_path, config, sessions=sessions, thread=thread)
    agent = codex_agent("defaults", sessions=sessions, config=config)
    identifier = sessions.identifier(agent.identity.uri, thread)
    state = tmp_path / "state"
    for path in (state / "runs", state / "runs" / identifier, state / "threads"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700, path


@pytest.mark.asyncio
async def test_existing_session_directories_are_made_private(tmp_path: Path) -> None:
    state = tmp_path / "state"
    (state / "runs").mkdir(parents=True, mode=0o755)
    (state / "threads").mkdir(mode=0o755)
    (state / "runs").chmod(0o755)
    (state / "threads").chmod(0o755)
    await _run(
        tmp_path,
        _config(tmp_path),
        sessions=CodexSessions(state_directory=str(state)),
        thread=uuid4(),
    )
    for path in (state / "runs", state / "threads"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700, path


@pytest.mark.asyncio
async def test_symlinked_lock_file_is_refused(tmp_path: Path) -> None:
    state = tmp_path / "state"
    sessions = CodexSessions(state_directory=str(state))
    thread = uuid4()
    identifier = sessions.identifier(codex_agent("defaults").identity.uri, thread)
    (state / "threads").mkdir(parents=True)
    target = tmp_path / "elsewhere.lock"
    (state / "threads" / f"{identifier}.lock").symlink_to(target)
    with pytest.raises(CodexUnavailable):
        await _run(tmp_path, _config(tmp_path), sessions=sessions, thread=thread)
    assert not target.exists()


@pytest.mark.asyncio
async def test_native_item_events(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "items"))
    events = [
        (chunk.event, chunk.meta.get("tool"))
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent)
    ]
    native = [(name, tool) for name, tool in events if name != "codex.started"]
    assert (("codex.tool_use", "commandExecution")) in native
    assert (("codex.tool_result", "commandExecution")) in native
    for kind in ("plan", "contextCompaction"):
        assert ("codex.item_started", kind) in native
        assert ("codex.item_completed", kind) in native


@pytest.mark.asyncio
async def test_proxy_and_certificate_variables_are_inherited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inherited = ("HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "CODEX_CA_CERTIFICATE")
    for name in inherited:
        monkeypatch.setenv(name, "inherited")
    monkeypatch.setenv("DRAIVE_TEST_SECRET", "secret-parent")
    await _run(tmp_path, _config(tmp_path))
    names = set(_events(tmp_path)[0]["environment_names"])
    assert set(inherited) <= names
    assert "DRAIVE_TEST_SECRET" not in names


@pytest.mark.asyncio
async def test_native_item_event_status_and_failure(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "items"))
    metas = {
        (chunk.event, chunk.meta.get("identifier")): chunk.meta
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent)
    }
    assert metas["codex.tool_use", "commandExecution-1"].get("failed") is False
    assert metas["codex.tool_use", "commandExecution-1"].get("status") == "inProgress"
    assert metas["codex.tool_result", "commandExecution-1"].get("failed") is False
    assert metas["codex.tool_result", "commandExecution-1"].get("status") == "completed"
    for status in ("failed", "declined"):
        result = metas["codex.tool_result", f"{status}-1"]
        assert result.get("tool") == "fileChange"
        assert result.get("status") == status
        assert result.get("failed") is True


def _call_config(path: Path, *calls: tuple[str, Mapping[str, Any]]) -> CodexConfig:
    return _config(path, "call", CALLS=json.dumps(calls))


@pytest.mark.asyncio
async def test_draive_tool_events_carry_status_and_failure(tmp_path: Path) -> None:
    @tool(name="ok_tool")
    async def succeeding() -> str:
        return "ok"

    @tool(name="broken_tool")
    async def failing() -> str:
        raise RuntimeError("secret-xyz")

    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="key")),
        ),
    ):
        chunks = [
            chunk
            async for chunk in codex_agent(
                "events",
                tools=(succeeding, failing),
                config=_call_config(tmp_path, ("ok_tool", {}), ("broken_tool", {})),
            ).call(input="hi")
        ]
    events = [
        (chunk.event, chunk.meta)
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent) and chunk.event.startswith("codex.tool_")
    ]
    summary = [
        (name, meta.get("tool"), meta.get("status"), meta.get("failed")) for name, meta in events
    ]
    assert summary == [
        ("codex.tool_use", "ok_tool", "inProgress", False),
        ("codex.tool_result", "ok_tool", "completed", False),
        ("codex.tool_use", "broken_tool", "inProgress", False),
        ("codex.tool_result", "broken_tool", "failed", True),
    ]
    assert [meta.get("identifier") for _, meta in events] == ["0", "0", "1", "1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"count": "not-a-number"}])
async def test_tool_argument_errors_are_reported_to_the_model(
    tmp_path: Path, arguments: Mapping[str, Any]
) -> None:
    @tool(name="counting")
    async def counting(count: int) -> str:
        return str(count)

    @tool(name="broken_tool")
    async def failing() -> str:
        raise RuntimeError("secret-xyz")

    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="key")),
        ),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "arguments",
                tools=(counting, failing),
                config=_call_config(tmp_path, ("counting", arguments), ("broken_tool", {})),
            ).call(input="hi")
        ]
    replies = [event["reply"]["result"] for event in _events(tmp_path) if "reply" in event]
    assert len(replies) == 2
    invalid, broken = replies
    assert invalid["success"] is False
    text = invalid["contentItems"][0]["text"]
    assert "count" in text
    assert text != "Draive tool execution failed"
    assert broken == {
        "success": False,
        "contentItems": [{"type": "inputText", "text": "Draive tool execution failed"}],
    }
    assert "secret-xyz" not in json.dumps(replies)


@pytest.mark.asyncio
async def test_token_usage_is_recorded_as_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[dict[str, Any]] = []

    def record(**kwargs: Any) -> None:
        recorded.append(kwargs)

    monkeypatch.setattr("draive.codex.runtime.record_usage_metrics", record)
    chunks = await _run(tmp_path, _config(tmp_path, "usage"))
    assert recorded == [
        {
            "provider": "codex",
            "model": "fake",
            "input_tokens": 10,
            "cached_input_tokens": 4,
            "output_tokens": 5,
            "reasoning_output_tokens": 2,
        }
    ]
    usage = [c for c in chunks if isinstance(c, ProcessingEvent) and c.event == "codex.usage"]
    assert len(usage) == 1
