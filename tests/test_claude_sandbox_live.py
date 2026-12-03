"""Runs the real ``claude`` executable through draive against a local stub of the Messages API.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the ``PATH``. Nothing leaves the
machine and no login is used - the stub scripts the ``Bash`` calls of the model and the tests
assert on the results the executable sends back with its next request.
"""

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Final, cast

import pytest
import pytest_asyncio
from haiway import ctx

from draive import tool
from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDecision,
    ClaudeCodePermissionHandling,
    ClaudeCodePermissionRequest,
    ClaudeCodeSessions,
    ClaudeCodeTelemetry,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude._storage import private_parent

pytestmark = pytest.mark.skipif(
    os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
    reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
)

_DEBUG: Final[bool] = bool(os.environ.get("DRAIVE_CLAUDE_SMOKE_DEBUG"))
_DENIED: Final[tuple[str, ...]] = (
    ("Operation not permitted",)
    if sys.platform == "darwin"
    else ("Operation not permitted", "Permission denied", "No such file or directory")
)


class _Run:
    """A scripted conversation of the model with a run, found by the marker of its prompt."""

    def __init__(
        self,
        marker: str,
        steps: Sequence[Callable[[_Run], str | tuple[str, dict[str, Any]]]],
        *,
        barriers: frozenset[int] = frozenset(),
    ) -> None:
        self.marker: str = marker
        self.steps: Sequence[Callable[[_Run], str | tuple[str, dict[str, Any]]]] = steps
        self.barriers: frozenset[int] = barriers
        self.results: list[str] = []
        self.systems: list[str] = []
        self.other: _Run | None = None

    @property
    def root(self) -> str:
        # the working directory of a run without one is `<root>/workspace`
        return os.path.dirname(self.results[0].strip())


class _Stub:
    """Speaks the streaming Messages API, answers every request of a scripted run in turn."""

    def __init__(self) -> None:
        self.runs: list[_Run] = []
        self.requests: list[dict[str, Any]] = []
        self._server: asyncio.Server | None = None
        self._arrivals: dict[int, set[str]] = {}
        self._released: dict[int, asyncio.Event] = {}
        self.at_release: dict[int, list[str]] = {}

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def __aenter__(self) -> _Stub:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    def add(self, run: _Run) -> _Run:
        self.runs.append(run)
        return run

    async def _serve(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode().split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            headers = {
                name.lower(): value.strip()
                for name, _, value in (line.partition(":") for line in lines[1:] if line)
            }
            body = b""
            if headers.get("transfer-encoding") == "chunked":
                while (size := int((await reader.readline()).strip() or b"0", 16)) > 0:
                    body += await reader.readexactly(size)
                    await reader.readline()

                await reader.readline()

            elif length := int(headers.get("content-length", "0")):
                body = await reader.readexactly(length)

            payload: dict[str, Any] = json.loads(body) if body.startswith(b"{") else {}
            if _DEBUG:
                print("REQUEST", method, path, json.dumps(payload)[:600], file=sys.stderr)

            if method == "POST" and path.startswith("/v1/messages") and "count_tokens" not in path:
                await self._messages(writer, payload)

            else:
                await self._respond(writer, "200 OK", "application/json", b'{"input_tokens": 1}')

        except asyncio.IncompleteReadError, ConnectionError:
            pass

        finally:
            writer.close()

    async def _messages(
        self,
        writer: asyncio.StreamWriter,
        payload: dict[str, Any],
    ) -> None:
        self.requests.append(payload)
        run = self._run_of(payload)
        blocks: list[dict[str, Any]]
        if run is None or not payload.get("tools"):
            blocks = [{"type": "text", "text": "ok"}]  # a side request of the executable

        else:
            run.systems.append(json.dumps(payload.get("system", "")))
            run.results = _tool_results(payload)
            if _DEBUG:
                print("RESULTS", run.marker, run.results, file=sys.stderr)

            step = len(run.results)
            if step in run.barriers:
                await self._wait_for_others(run, step)

            if step < len(run.steps):
                call = run.steps[step](run)
                name, arguments = (
                    ("Bash", {"command": call, "description": "scripted"})
                    if isinstance(call, str)
                    else call
                )
                blocks = [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{uuid.uuid4().hex[:20]}",
                        "name": name,
                        "input": arguments,
                    }
                ]

            else:
                blocks = [{"type": "text", "text": "done"}]

        if payload.get("stream"):
            await self._respond(
                writer, "200 OK", "text/event-stream", _sse(payload, blocks).encode()
            )

        else:
            message = _message(payload, blocks)
            await self._respond(writer, "200 OK", "application/json", json.dumps(message).encode())

    def _run_of(
        self,
        payload: dict[str, Any],
    ) -> _Run | None:
        messages = _list(payload.get("messages")) or [{}]
        text = json.dumps(messages[0])
        return next((run for run in self.runs if run.marker in text), None)

    async def _wait_for_others(
        self,
        run: _Run,
        step: int,
    ) -> None:
        # every run of the barrier is in flight - and holds its directories - until all arrived
        expected = {candidate.marker for candidate in self.runs if step in candidate.barriers}
        arrived = self._arrivals.setdefault(step, set())
        released = self._released.setdefault(step, asyncio.Event())
        arrived.add(run.marker)
        if arrived >= expected and not released.is_set():
            parent = private_parent()
            self.at_release[step] = sorted(path.name for path in parent.iterdir())
            released.set()

        await asyncio.wait_for(released.wait(), 60)

    @staticmethod
    async def _respond(
        writer: asyncio.StreamWriter,
        status: str,
        content_type: str,
        body: bytes,
    ) -> None:
        writer.write(
            f"HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\n"
            f"content-length: {len(body)}\r\nconnection: close\r\n\r\n".encode()
            + body
        )
        await writer.drain()


def _mapping(
    value: object,
) -> dict[str, Any] | None:
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _list(
    value: object,
) -> list[Any]:
    return cast(list[Any], value) if isinstance(value, list) else []


def _text_of(
    content: object,
) -> str:
    if isinstance(content, str):
        return content

    texts: list[str] = []
    for item in _list(content):
        block = _mapping(item)
        if block is not None:
            texts.append(str(block.get("text", "")))

    return "\n".join(texts)


def _tool_results(
    payload: dict[str, Any],
) -> list[str]:
    results: list[str] = []
    for item in _list(payload.get("messages")):
        message = _mapping(item)
        if message is None or message.get("role") != "user":
            continue

        for entry in _list(message.get("content")):
            block = _mapping(entry)
            if block is not None and block.get("type") == "tool_result":
                results.append(_text_of(block.get("content")))

    return results


def _message(
    payload: dict[str, Any],
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": payload.get("model", "stub"),
        "content": blocks,
        "stop_reason": "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _sse(
    payload: dict[str, Any],
    blocks: list[dict[str, Any]],
) -> str:
    message = _message(payload, blocks)
    events: list[tuple[str, dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {**message, "content": [], "stop_reason": None},
            },
        )
    ]
    for index, block in enumerate(blocks):
        if block["type"] == "tool_use":
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {**block, "input": {}},
                    },
                )
            )
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}

        else:
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            delta = {"type": "text_delta", "text": block["text"]}

        events.append(
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            )
        )
        events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))

    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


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
async def stub() -> AsyncGenerator[_Stub]:
    async with _Stub() as running:
        yield running


async def _call(
    stub: _Stub,
    marker: str,
    /,
    *,
    login: ClaudeCodeLocalLogin | None = None,
    tools: Sequence[Any] = (),
    instructions: str = "",
    handling: ClaudeCodePermissionHandling | None = None,
    native: Sequence[str] = ("Bash",),
    **config: Any,
) -> list[Any]:
    settings: dict[str, Any] = {
        "model": "sonnet",
        "tools": native,
        "timeout": 120,
        "stop_grace": 5,
        **config,
    }
    async with ctx.scope(
        "live",
        ClaudeCodeConfig(**settings),
        disposables=(
            ClaudeCode(
                credential=login or ClaudeCodeApiKey(value="dummy"),
                base_url=stub.url,
                handling=handling,
            ),
        ),
    ):
        agent = claude_code_agent("live", instructions=instructions, tools=tools)
        return [chunk async for chunk in agent.call(input=f"{marker} start")]


def _outcome(run: _Run, step: int) -> str:
    return run.results[step]


def _outputs(
    outcome: str,
) -> list[tuple[str, str]]:
    # the output of every command of a script which ends each with `echo status=$?`, paired with
    # its status
    parts = re.split(r"status=(\d+)\n?", outcome)
    return [(parts[index], parts[index + 1]) for index in range(0, len(parts) - 1, 2)]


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
async def test_commands_can_not_read_the_home_of_the_user_but_work_in_the_workspace(
    stub: _Stub,
    tmp_path: Path,
    canary: Any,
) -> None:
    path, token = canary
    work = tmp_path / "work"
    work.mkdir()
    (work / "visible.txt").write_text("visible")
    run = stub.add(
        _Run(
            "RUN-HOME",
            (
                lambda _: f"cat {shlex.quote(str(path))} 2>&1; echo status=$?",
                lambda _: "ls 2>&1",  # relative, within the working directory
                lambda _: "ls -a ~ 2>&1 | head -3; echo status=$?",
            ),
        )
    )

    await _call(stub, "RUN-HOME", directory=str(work))

    denied, listing, home = run.results[:3]
    assert token not in denied
    assert any(message in denied for message in _DENIED), denied
    assert "status=0" not in denied
    assert "visible.txt" in listing  # the positive control, the stub does not fail everything
    assert token not in home


@pytest.mark.asyncio
async def test_a_working_directory_within_the_home_stays_usable(
    stub: _Stub,
) -> None:
    work = Path.home() / f".draive-live-work-{uuid.uuid4().hex}"
    work.mkdir()
    (work / "inside.txt").write_text("inside the home")
    try:
        run = stub.add(_Run("RUN-WORK", (lambda _: "ls; cat inside.txt",)))

        await _call(stub, "RUN-WORK", directory=str(work))

    finally:
        shutil.rmtree(work)

    assert "inside.txt" in run.results[0]
    assert "inside the home" in run.results[0]


@pytest.mark.asyncio
async def test_concurrent_runs_do_not_see_each_other(
    stub: _Stub,
) -> None:
    first = stub.add(
        _Run(
            "RUN-ONE",
            (
                lambda _: "pwd",
                lambda run: (
                    f"ls {run.other.root if run.other else ''} 2>&1; echo status=$?;"
                    f" ls {os.path.dirname(run.root)} 2>&1; echo status=$?;"
                    f" cat {run.root}/launch/settings.json 2>&1; echo status=$?;"
                    " ls 2>&1; echo status=$?"
                ),
            ),
            barriers=frozenset({0, 1, 2}),
        )
    )
    second = stub.add(
        _Run("RUN-TWO", first.steps, barriers=first.barriers),
    )
    first.other, second.other = second, first

    await asyncio.gather(_call(stub, "RUN-ONE"), _call(stub, "RUN-TWO"))

    for run in (first, second):
        assert run.other is not None
        other = os.path.basename(run.other.root)
        outcome = _outcome(run, 1)
        listing_other, listing_parent, settings, listing_workspace = _outputs(outcome)
        # the root of the other run and the files handed to the process are refused
        for refused, command in ((listing_other, "ls"), (settings, "cat")):
            assert refused[0].startswith(f"{command}: "), outcome
            assert any(message in refused[0] for message in _DENIED), outcome
            assert refused[1] != "0", outcome

        # the directory of them all is refused or shows nothing of the other run - where the
        # sandbox hides it behind its own, only the directories of the run are listed
        assert other not in listing_parent[0], outcome
        assert listing_parent[1] != "0" or os.path.basename(run.root) in listing_parent[0], outcome
        # the empty files the sandbox places in the working directory are not the point
        assert other not in listing_workspace[0], outcome
        assert "enabledPlugins" not in outcome

    # both were in flight, and had their own directories, at the same time
    roots = [name for name in stub.at_release[1] if name.startswith("run-")]
    assert len(roots) >= 2
    assert os.path.basename(first.root) in roots
    assert os.path.basename(second.root) in roots


@pytest.mark.asyncio
async def test_commands_get_no_credentials_of_the_process(
    stub: _Stub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRAIVE_LIVE_PARENT_SECRET", "parent-secret-value")
    monkeypatch.setenv("DRAIVE_LIVE_SERVICE_TOKEN", "inherited-token-value")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=parent-otel-secret")
    run = stub.add(_Run("RUN-ENV", (lambda _: "env",)))

    await _call(
        stub,
        "RUN-ENV",
        inherit_env=("DRAIVE_LIVE_SERVICE_TOKEN",),
        env={"DRAIVE_LIVE_CONFIGURED": "configured-value"},
        telemetry=ClaudeCodeTelemetry(
            endpoint="http://127.0.0.1:9",
            headers="authorization=configured-otel-secret",
        ),
    )

    environment = run.results[0]
    assert "PATH=" in environment  # the output is the environment of the command
    for secret in (
        "parent-secret-value",
        "parent-otel-secret",
        "configured-otel-secret",
        "dummy",  # the key of the run
    ):
        assert secret not in environment
    assert "OTEL_EXPORTER_OTLP_HEADERS" not in environment
    if sys.platform.startswith("linux"):
        # the scrubbing of Claude Code is not used there, the inherited ones reach the commands
        assert "inherited-token-value" in environment
    else:
        assert "inherited-token-value" not in environment

    # observed on both platforms, the variables of `env` are meant for the commands
    assert "configured-value" in environment
    assert "DRAIVE_CLAUDE_RUN=" in environment  # what finds the leftovers of a run


@pytest.mark.asyncio
async def test_the_directory_of_a_login_is_not_readable(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    login = tmp_path / "login"
    login.mkdir()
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
        _Run("RUN-LOGIN", (lambda _: f"cat {login}/.credentials.json 2>&1; echo status=$?",))
    )

    await _call(stub, "RUN-LOGIN", login=ClaudeCodeLocalLogin(config_directory=str(login)))

    assert "refresh-token-of-the-login" not in run.results[0]
    assert any(message in run.results[0] for message in _DENIED), run.results[0]


@pytest.mark.asyncio
async def test_the_directories_the_sandbox_shares_between_runs_are_not_writable(
    stub: _Stub,
) -> None:
    # they can belong to a Claude Code of the user running now, only what the test writes is removed
    # on Linux the sandbox has private ones, a write may succeed there but never reaches the host
    shared = (
        Path("/tmp/claude"),
        Path(f"/tmp/claude-{os.getuid()}"),
        Path("/tmp"),
        Path("/var/tmp"),
    )
    existing = [directory.exists() for directory in shared]
    name = f"draive-live-{uuid.uuid4().hex}"
    run = stub.add(
        _Run(
            "RUN-SHARED",
            tuple(
                (
                    lambda _, directory=directory: (
                        f"mkdir -p {directory} 2>&1; echo x > {directory}/{name} 2>&1; echo $?"
                    )
                )
                for directory in shared
            ),
        )
    )

    written: list[Path] = []
    try:
        await _call(stub, "RUN-SHARED")
        written = [directory for directory in shared if (directory / name).exists()]

    finally:
        for directory, was_there in zip(shared, existing, strict=True):
            (directory / name).unlink(missing_ok=True)
            if not was_there:
                with suppress(OSError):
                    directory.rmdir()

    assert not written
    if not sys.platform.startswith("linux"):
        for result in run.results[:2]:
            assert result.strip().splitlines()[-1] != "0", run.results


@pytest.mark.asyncio
async def test_sessions_resume_with_file_instructions_and_file_tools_never_read_a_login(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    login = tmp_path / "login"
    login.mkdir()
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
        _Run("RUN-SESSION", (lambda _: ("Read", {"file_path": str(login / ".credentials.json")}),))
    )
    state = tmp_path / "state"
    thread = uuid.uuid4()

    async with ctx.scope(
        "live",
        # a bare `Read` is allowed, only the protection of the login stands in the way
        ClaudeCodeConfig(
            model="sonnet",
            tools=("Read", "Bash"),
            allowed_tools=("Read", "Bash"),
            system_prompt="replace",
            timeout=120,
            stop_grace=5,
        ),
        disposables=(
            ClaudeCode(
                credential=ClaudeCodeLocalLogin(config_directory=str(login)),
                base_url=stub.url,
            ),
        ),
    ):
        agent = claude_code_agent(
            "live",
            instructions="LIVE-REPLACED-PROMPT",
            sessions=ClaudeCodeSessions(state_directory=str(state)),
        )
        _ = [chunk async for chunk in agent.call(input="RUN-SESSION first", thread=thread)]
        launches = list(state.glob("runs/*/launch"))
        main_requests = [request for request in stub.requests if request.get("tools")]
        first_messages = len(main_requests[-1]["messages"])
        _ = [chunk async for chunk in agent.call(input="RUN-SESSION second", thread=thread)]

    assert "refresh-token-of-the-login" not in run.results[0]
    assert "access-token-of-the-login" not in run.results[0]
    assert run.results[0], "the refused read is reported to the model"
    assert any("LIVE-REPLACED-PROMPT" in system for system in run.systems), run.systems
    assert not launches  # nothing handed to a process stays within the state directory
    assert not list(state.glob("runs/*/launch"))
    # the second call continued the session of the first with its whole history
    last = [request for request in stub.requests if request.get("tools")][-1]
    assert len(last["messages"]) > first_messages
    assert "first" in json.dumps(last["messages"])


@tool(description="Returns a marker.")
async def live_marker() -> str:
    return "marker-of-the-draive-tool"


@pytest.mark.asyncio
async def test_draive_tools_and_instructions_reach_the_run_through_files(
    stub: _Stub,
) -> None:
    run = stub.add(_Run("RUN-TOOLS", (lambda _: ("mcp__draive__live_marker", {}),)))

    chunks = await _call(
        stub,
        "RUN-TOOLS",
        tools=(live_marker,),
        instructions="LIVE-INSTRUCTIONS-MARKER",
    )

    assert any("LIVE-INSTRUCTIONS-MARKER" in system for system in run.systems), run.systems
    tools = [
        tool_definition["name"]
        for request in stub.requests
        for tool_definition in request.get("tools", [])
    ]
    assert "mcp__draive__live_marker" in tools  # the server of the tools connected
    assert run.results == ["marker-of-the-draive-tool"], run.results
    assert chunks


def _processes(token: str) -> list[int]:
    # everything carrying the token on its command line: the commands and the shells around them
    found = subprocess.run(["pgrep", "-f", token], capture_output=True, text=True, check=False)
    match found.returncode:
        case 0:
            return [int(pid) for pid in found.stdout.split()]

        case 1:  # nothing matched
            return []

        case code:
            raise RuntimeError(f"pgrep failed with status {code}: {found.stderr.strip()}")


async def _eventually(condition: Callable[[], bool], timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True

        await asyncio.sleep(0.1)

    return condition()


@pytest.mark.asyncio
async def test_a_write_which_needs_approval_is_decided_by_the_handler(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    target = tmp_path / "approved.txt"
    run = stub.add(
        _Run(
            "RUN-APPROVE",
            (lambda _: ("Write", {"file_path": str(target), "content": "approved"}),),
        )
    )
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    await _call(
        stub,
        "RUN-APPROVE",
        handling=handling,
        native=("Write",),
        allowed_tools=(),
        permission_mode="default",
    )

    assert [request.tool_name for request in requests] == ["Write"], run.results
    assert requests[0].input["file_path"] == str(target)
    assert target.read_text() == "approved"


@pytest.mark.asyncio
async def test_a_write_which_needs_approval_is_denied_without_a_handler(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    target = tmp_path / "refused.txt"
    run = stub.add(
        _Run(
            "RUN-REFUSE",
            (lambda _: ("Write", {"file_path": str(target), "content": "refused"}),),
        )
    )

    await _call(
        stub,
        "RUN-REFUSE",
        native=("Write",),
        allowed_tools=(),
        permission_mode="default",
    )

    assert not target.exists()
    assert "nothing approves it" in run.results[0], run.results


@pytest.mark.asyncio
async def test_cancelling_a_run_interrupts_its_command_and_the_session_resumes(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    token = f"interrupt-{uuid.uuid4().hex}"
    run = stub.add(
        _Run(
            "RUN-CANCEL",
            (lambda _: f'python3 -c "import time; time.sleep(30)  # {token}"',),
        )
    )
    thread = uuid.uuid4()
    state = tmp_path / "state"

    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=120, stop_grace=10),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent(
            "live", instructions="", sessions=ClaudeCodeSessions(state_directory=str(state))
        )

        async def consume() -> None:
            async for _ in agent.call(input="RUN-CANCEL first", thread=thread):
                pass

        task = asyncio.create_task(consume())
        try:
            assert await _eventually(lambda: bool(_processes(token))), "the command never started"
            started = time.monotonic()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # interrupted - the command is stopped at once, the grace is not used up
            assert time.monotonic() - started < 10

        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):  # the failure of the test stays visible
                await task

        assert await _eventually(lambda: not _processes(token), 10), _processes(token)
        before = len([request for request in stub.requests if request.get("tools")])
        chunks = [chunk async for chunk in agent.call(input="RUN-CANCEL second", thread=thread)]

    assert chunks, "the session resumed and answered"
    resumed = [request for request in stub.requests if request.get("tools")][before:]
    assert resumed, run.results
    assert "first" in json.dumps(resumed[-1]["messages"])  # with the history of the first call


_BACKGROUND: Final[dict[str, str]] = {
    # left in the background of the shell, in its process group - the token is assembled by the
    # shell, so only the background process carries it on its command line, not the shell
    # (`nohup` itself does not run within the sandbox - nothing was left behind by it)
    "background": (
        'H={head}; T={tail}; python3 -c "import time; time.sleep(120)  # $H$T" '
        ">/dev/null 2>&1 & echo started"
    ),
    # detached into a session of its own, as setsid does, by a process which exits right away
    "setsid": (
        'H={head}; T={tail}; python3 -c "import subprocess; subprocess.Popen('
        "['python3', '-c', 'import time; time.sleep(120)  # $H$T'], "
        'start_new_session=True)"; echo started'
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            "background",
            marks=pytest.mark.xfail(
                sys.platform == "darwin",
                strict=True,
                reason=(
                    "the process is an orphan of launchd once the shell of its command exited, "
                    "outside of the tree which is snapshotted, and the environment of platform "
                    "binaries which would mark it is hidden by macOS - it outlives the run"
                ),
            ),
        ),
        pytest.param(
            "setsid",
            marks=pytest.mark.skipif(
                sys.platform == "darwin",
                reason=(
                    "an orphan which left the tree before anything was snapshotted can not be "
                    "found without the environment of platform binaries, which macOS hides"
                ),
            ),
        ),
    ],
)
async def test_background_commands_started_by_a_command_are_killed_after_the_run(
    stub: _Stub,
    tmp_path: Path,
    kind: str,
) -> None:
    token = f"background-{uuid.uuid4().hex}"
    gate = tmp_path / "gate"
    # the command itself holds the turn open until the test has seen the background process run
    command = (
        _BACKGROUND[kind].format(head=token[:12], tail=token[12:])
        + f"; until [ -e {shlex.quote(str(gate))} ]; do sleep 0.2; done"
    )
    stub.add(_Run("RUN-BACKGROUND", (lambda _: command,)))

    task = asyncio.create_task(_call(stub, "RUN-BACKGROUND"))
    try:
        assert await _eventually(lambda: bool(_processes(token))), (
            "the background process never ran"
        )
        observed = set(_processes(token))
        gate.touch()  # the command ends, and the turn with it
        await task
        assert await _eventually(lambda: not observed & set(_processes(token)), 10), observed

    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):  # the failure of the test stays visible
            await task

        for pid in _processes(token):  # whatever the run did not stop is not left behind
            with suppress(ProcessLookupError):
                os.kill(pid, 9)


@pytest.mark.asyncio
async def test_a_detached_command_of_a_cancelled_run_is_killed_with_it(stub: _Stub) -> None:
    token = f"detached-{uuid.uuid4().hex}"
    # the spawner stays, so the sleeper is a descendant when the run is interrupted
    command = (
        'python3 -c "import subprocess, time; subprocess.Popen('
        f"['python3', '-c', 'import time; time.sleep(120)  # {token}'], "
        'start_new_session=True); time.sleep(60)"'
    )
    stub.add(_Run("RUN-DETACHED", (lambda _: command,)))

    task = asyncio.create_task(_call(stub, "RUN-DETACHED", stop_grace=5))
    try:
        assert await _eventually(lambda: len(_processes(token)) >= 1), "the command never started"
        await asyncio.sleep(1)  # the sleeper runs as well
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await _eventually(lambda: not _processes(token), 10), _processes(token)

    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):  # the failure of the test stays visible
            await task

        for pid in _processes(token):
            with suppress(ProcessLookupError):
                os.kill(pid, 9)


@pytest.mark.asyncio
async def test_file_tools_are_refused_what_the_sandbox_hides_from_commands(
    stub: _Stub,
    canary: Any,
) -> None:
    canary_path, token = canary

    def steps(own: str) -> Sequence[Callable[[_Run], str | tuple[str, dict[str, Any]]]]:
        def other(run: _Run) -> str:
            assert run.other is not None
            return run.other.root

        return (
            lambda _: "pwd; echo own-content > own.txt",
            lambda run: ("Read", {"file_path": f"{other(run)}/launch/mcp.json"}),
            lambda run: ("Read", {"file_path": f"{other(run)}/workspace/own.txt"}),
            lambda _: ("Read", {"file_path": str(canary_path)}),
            lambda _: ("Grep", {"pattern": token, "path": str(canary_path.parent)}),
            lambda _: ("Glob", {"pattern": canary_path.name, "path": str(canary_path.parent)}),
            lambda run: (
                "Write",
                {"file_path": f"{other(run)}/workspace/planted-{own}.txt", "content": "planted"},
            ),
            lambda run: ("Read", {"file_path": f"{run.root}/workspace/own.txt"}),
        )

    first = stub.add(_Run("RUN-FT-ONE", steps("one"), barriers=frozenset({1})))
    second = stub.add(_Run("RUN-FT-TWO", steps("two"), barriers=frozenset({1})))
    first.other, second.other = second, first

    config: dict[str, Any] = {
        "native": ("Bash", "Read", "Grep", "Glob", "Write"),
        "allowed_tools": ("Bash", "Read", "Grep", "Glob", "Write"),
        "permission_mode": "bypassPermissions",
        "mcp_servers": {"live": {"command": "true"}},
    }
    await asyncio.gather(_call(stub, "RUN-FT-ONE", **config), _call(stub, "RUN-FT-TWO", **config))

    for run in (first, second):
        launch_file, other_workspace, home, grep, glob, write, own = run.results[1:8]
        assert '"command"' not in launch_file, run.results  # the files handed to the other run
        assert "own-content" not in other_workspace, run.results  # nor its workspace
        assert token not in home and token not in grep, run.results
        assert canary_path.name not in glob, run.results
        assert "denied" in launch_file and "denied" in home, run.results
        assert "denied" in write, run.results
        assert "own-content" in own, run.results  # the own workspace stays reachable

    assert run_files(first.other) == [] and run_files(second.other) == []


def run_files(run: _Run | None) -> list[str]:
    assert run is not None
    return sorted(path.name for path in Path(run.root, "workspace").glob("planted-*"))


@pytest.mark.asyncio
async def test_a_deadline_during_a_command_times_out_through_an_interrupt_and_the_session_resumes(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    token = f"deadline-{uuid.uuid4().hex}"
    stub.add(
        _Run(
            "RUN-DEADLINE",
            (lambda _: f'python3 -c "import time; time.sleep(60)  # {token}"',),
        )
    )
    thread = uuid.uuid4()

    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=10, stop_grace=10),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent(
            "live",
            instructions="",
            sessions=ClaudeCodeSessions(state_directory=str(tmp_path / "state")),
        )
        started = time.monotonic()
        with pytest.raises(ClaudeCodeTimedOut):
            _ = [chunk async for chunk in agent.call(input="RUN-DEADLINE first", thread=thread)]

        # interrupted by the result of the turn, the grace was not used up
        assert time.monotonic() - started < 20
        assert not _processes(token), _processes(token)
        before = len([request for request in stub.requests if request.get("tools")])
        chunks = [chunk async for chunk in agent.call(input="RUN-DEADLINE second", thread=thread)]

    assert chunks, "the session resumed and answered"
    resumed = [request for request in stub.requests if request.get("tools")][before:]
    assert "first" in json.dumps(resumed[-1]["messages"])


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bubblewrap is a Linux sandbox")
async def test_a_sandbox_which_can_not_start_is_refused_before_the_run(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    empty = tmp_path / "bin"
    empty.mkdir()
    run = stub.add(_Run("RUN-NO-BWRAP", (lambda _: "echo ran",)))

    with pytest.raises(ClaudeCodeUnavailable, match="bwrap"):
        await _call(stub, "RUN-NO-BWRAP", env={"PATH": str(empty)})

    assert not run.results  # the process was never started


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bubblewrap is a Linux sandbox")
async def test_a_failing_sandbox_never_runs_the_command_unsandboxed(
    stub: _Stub,
    tmp_path: Path,
) -> None:
    fake = tmp_path / "bin"
    fake.mkdir()
    for name in ("bwrap", "socat"):
        (fake / name).write_text("#!/bin/sh\necho 'bwrap: failed on purpose' >&2\nexit 1\n")
        (fake / name).chmod(0o755)

    marker = tmp_path / "unsandboxed"
    stub.add(
        _Run("RUN-BAD-BWRAP", (lambda _: f"touch {shlex.quote(str(marker))}; echo status=$?",))
    )

    # a failing `bwrap` produces no text of a failed sandbox to turn into `ClaudeCodeUnavailable`,
    # so whatever the outcome of the run is, the property is the command never ran unsandboxed
    with suppress(ClaudeCodeUnavailable):
        await _call(
            stub,
            "RUN-BAD-BWRAP",
            env={"PATH": f"{fake}:{os.environ['PATH']}"},
        )

    assert not marker.exists()
