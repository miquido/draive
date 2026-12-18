import json
import logging
import os
import signal
import socket
import sys
from collections.abc import AsyncGenerator, Iterator, Sequence
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import uvicorn
from haiway import Observability, ObservabilityLevel, State, ctx

from draive import Tool, tool
from draive.claude import (
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeRunner,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude.events import ClaudeCodeEvent
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.process import run_process
from draive.resources import ResourceContent
from draive.skills import Skill
from tests._claude_cli import write_fake_claude, write_fake_sandbox_tools

SECRET = "sk-ant-api03-secret-credential"


@pytest.fixture(autouse=True)
def _environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # Linux refuses a sandboxed `Bash` without them, whatever the host has installed
    tools: str = write_fake_sandbox_tools(tmp_path_factory.mktemp("sandbox"))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)


class _Marker(State):
    value: str


_during: dict[str, Any] = {}


@tool(description="Reads the marker of the agent.")
async def read_note() -> str:
    _during["sigint"] = signal.getsignal(signal.SIGINT)
    ctx.log_info("read_note was called")
    return ctx.state(_Marker).value


class _Run:
    """A run of an agent with the draive tools within the fake Claude Code."""

    def __init__(
        self,
        root: Path,
        scenario: str,
        /,
    ) -> None:
        self.binary: str = write_fake_claude(root)
        self.record: Path = root / "record.json"
        self.events: list[ClaudeCodeEvent] = []
        self.config: ClaudeCodeConfig = ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            env={
                "FAKE_CLAUDE_SCENARIO": scenario,
                "FAKE_CLAUDE_RECORD": str(self.record),
                "FAKE_CLAUDE_CHILD": str(root / "child.pid"),
            },
        )

    async def _running(self, launch: ClaudeCodeLaunch) -> AsyncGenerator[ClaudeCodeEvent]:
        async for event in run_process(launch):
            self.events.append(event)
            yield event

    async def chunks(
        self,
        *,
        tools: Sequence[Tool] = (read_note,),
        observability: Observability | None = None,
    ) -> list[Any]:
        agent = claude_code_agent("coder", tools=tools)
        chunks: list[Any] = []
        async with ctx.scope(
            "test",
            self.config,
            _Marker(value="from the agent"),
            ClaudeCodeRunner(
                binary=self.binary,
                running=self._running,
                credential=ClaudeCodeApiKey(value=SECRET),
            ),
            observability=observability,
        ):
            async for chunk in agent.call(input="hello"):
                chunks.append(chunk)

        return chunks

    def recorded(self) -> Any:
        return json.loads(self.record.read_text())

    def token(self) -> str:
        server = self.recorded()["initialize"]["request"]["mcpServers"]["draive"]
        return server["headers"]["Authorization"].removeprefix("Bearer ")


def _texts(chunks: list[Any]) -> str:
    return "".join(getattr(chunk, "text", "") for chunk in chunks)


@pytest.fixture
def _records(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> list[logging.LogRecord]:
    # every record any logger handles, also of those which do not propagate
    caplog.set_level(logging.DEBUG)
    records: list[logging.LogRecord] = []
    handle = logging.Logger.handle

    def recording(self: logging.Logger, record: logging.LogRecord) -> Any:
        records.append(record)
        return handle(self, record)

    monkeypatch.setattr(logging.Logger, "handle", recording)
    return records


def _logged(record: logging.LogRecord) -> str:
    formatted: str = record.getMessage()
    if record.exc_info is not None:
        formatted += logging.Formatter().formatException(record.exc_info)

    return formatted


@pytest.mark.asyncio
async def test_claude_code_calls_the_tools_through_the_bridge_within_the_agent_context(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path, "bridge")

    chunks = await run.chunks()

    assert _texts(chunks) == "from the agent"
    environment = run.recorded()["environment"]
    assert environment["MCP_SDK_GENERATION"] == "v2"
    assert environment["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert environment["NO_PROXY"] == "127.0.0.1,localhost"
    assert environment["no_proxy"] == "127.0.0.1,localhost"


@pytest.mark.asyncio
async def test_a_run_with_skills_and_no_tools_gets_the_draive_server_and_the_pins(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path, "echo")
    run.config = run.config.updating(
        skills=[Skill.of("notes", description="Notes.", instructions="Use.")]
    )

    chunks = await run.chunks(tools=())

    assert _texts(chunks) == "echo: hello"
    recorded = run.recorded()
    assert recorded["initialize"]["request"]["mcpServers"]["draive"]["type"] == "http"
    assert recorded["environment"]["MCP_SDK_GENERATION"] == "v2"
    assert recorded["environment"]["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert recorded["environment"]["CLAUDE_CODE_DISABLE_BUNDLED_SKILLS"] == "1"


@pytest.mark.asyncio
async def test_a_run_with_neither_tools_nor_skills_starts_no_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refusing(self: socket.socket, address: Any) -> None:
        pytest.fail("a bridge started")

    monkeypatch.setattr(socket.socket, "bind", refusing)
    run = _Run(tmp_path, "echo")

    await run.chunks(tools=())

    recorded = run.recorded()
    assert "draive" not in recorded["initialize"]["request"].get("mcpServers", {})
    assert "MCP_SDK_GENERATION" not in recorded["environment"]


@pytest.mark.asyncio
async def test_a_skill_failing_to_prepare_fails_the_run_before_claude_code_is_launched(
    tmp_path: Path,
) -> None:
    root = tmp_path / "broken"
    root.mkdir()
    # a frontmatter value without a JSON value fails the preparation of the entries
    (root / "SKILL.md").write_bytes(
        b"---\nname: broken\ndescription: Broken.\nx: !!binary aGk=\n---\nBody.\n"
    )
    run = _Run(tmp_path, "echo")
    async with ctx.scope("loading"):
        skill = await Skill.from_directory(root)

    run.config = run.config.updating(skills=[skill])

    with pytest.raises(ClaudeCodeUnavailable) as failed:
        await run.chunks(tools=())

    assert isinstance(failed.value.__cause__, ValueError)
    assert not run.record.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skills", "message"),
    [
        (
            [
                Skill.of("notes", description="Notes.", instructions="Use notes."),
                Skill.of("notes", description="Notes too.", instructions="Use notes."),
            ],
            "Two skills are named notes",
        ),
        (
            [Skill.of("notes", description="Notes\x1b[2J.", instructions="Use notes.")],
            "control character",
        ),
        (
            [
                Skill.of(
                    "notes",
                    description="Notes.",
                    instructions="Use notes.",
                    files={"my file.md": ResourceContent.of(b"x", mime_type="text/markdown")},
                )
            ],
            "file path",
        ),
    ],
)
async def test_a_misconfigured_skill_fails_the_run_with_a_value_error_before_launching(
    tmp_path: Path,
    skills: Sequence[Skill],
    message: str,
) -> None:
    run = _Run(tmp_path, "echo")
    run.config = run.config.updating(skills=skills)

    with pytest.raises(ValueError, match=message):
        await run.chunks(tools=())

    assert not run.record.exists()


class _Recorded:
    def __init__(self) -> None:
        self.logs: list[str] = []

    def observability(self) -> Observability:
        def log_recording(
            scope: Any,
            level: ObservabilityLevel,
            message: str,
            *args: Any,
            exception: BaseException | None,
        ) -> None:
            self.logs.append(message % args if args else message)

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=ignored,
            event_recording=ignored,
            attributes_recording=ignored,
            scope_entering=lambda scope, /, *, links: scope.path[0].hex,
            scope_exiting=ignored,
        )


@pytest.mark.asyncio
async def test_the_tools_record_through_the_observability_of_the_agent(
    tmp_path: Path,
    _records: list[logging.LogRecord],
) -> None:
    recorded = _Recorded()
    run = _Run(tmp_path, "bridge")

    await run.chunks(observability=recorded.observability())

    assert "read_note was called" in recorded.logs
    assert not any("read_note was called" in _logged(record) for record in _records)


def _logging_state() -> dict[str, Any]:
    loggers: dict[str, logging.Logger] = {
        name: logger
        for name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    loggers[""] = logging.getLogger()
    return {
        name: (logger.level, tuple(logger.handlers), logger.propagate)
        for name, logger in loggers.items()
    }


@pytest.fixture
def _sigint() -> Iterator[Any]:
    def handler(signum: int, frame: FrameType | None) -> None:
        pass

    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield handler

    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.fixture
def _access_logger() -> Iterator[logging.Handler]:
    # configured by the application, as uvicorn's own logging configuration would
    logger = logging.getLogger("uvicorn.access")
    previous = (logger.level, list(logger.handlers), logger.propagate)
    handler = logging.NullHandler()
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = True
    try:
        yield handler

    finally:
        logger.setLevel(previous[0])
        logger.handlers = previous[1]
        logger.propagate = previous[2]


@pytest.mark.asyncio
async def test_the_bridge_leaves_the_process_state_and_logs_nothing_of_its_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _sigint: Any,
    _access_logger: logging.Handler,
    _records: list[logging.LogRecord],
) -> None:
    _during.clear()
    logging.getLogger("draive.test.existing").setLevel(logging.WARNING)
    loggers = _logging_state()
    levels = logging.getLevelNamesMapping()
    named: list[tuple[int, str]] = []
    naming = logging.addLevelName

    def recording(level: int, name: str) -> None:
        named.append((level, name))
        naming(level, name)

    monkeypatch.setattr(logging, "addLevelName", recording)
    run = _Run(tmp_path, "bridge")

    chunks = await run.chunks()

    assert _texts(chunks) == "from the agent"
    assert _during["sigint"] is _sigint  # during the run
    assert signal.getsignal(signal.SIGINT) is _sigint  # and after it
    after = _logging_state()
    assert {name: state for name, state in after.items() if name in loggers} == loggers
    assert after["uvicorn.access"] == (logging.INFO, (_access_logger,), True)
    assert named == []  # no level name, TRACE neither
    assert logging.getLevelNamesMapping() == levels
    token = run.token()
    assert not [record for record in _records if record.name == "uvicorn.access"]
    assert not [record for record in _records if token in _logged(record)]
    assert token not in json.dumps(run.recorded()["arguments"])


@pytest.mark.asyncio
async def test_a_claude_code_refused_by_the_bridge_fails_the_run_naming_the_minimum_version(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path, "bridge_initialize")

    with pytest.raises(ClaudeCodeUnavailable, match="draive tools server") as failed:
        await run.chunks()

    assert "2.1.292" in str(failed.value)
    assert "MCP_SDK_GENERATION=v2" in str(failed.value)
    assert "MCP_PROTOCOL_NEGOTIATION=auto" in str(failed.value)


def _exceptions(failure: BaseException) -> Iterator[BaseException]:
    seen: BaseException | None = failure
    while seen is not None:
        yield seen
        seen = seen.__cause__


@pytest.mark.asyncio
async def test_the_token_echoed_by_claude_code_is_redacted_everywhere(
    tmp_path: Path,
    _records: list[logging.LogRecord],
) -> None:
    run = _Run(tmp_path, "leak")
    chunks: list[Any] = []

    async def consumed() -> None:
        chunks.extend(await run.chunks())

    with pytest.raises(Exception) as failed:
        await consumed()

    token = run.token()
    assert run.events  # the start event and the text were yielded
    for event in run.events:
        assert token not in event.to_json()

    assert any("***" in event.to_json() for event in run.events)
    for exception in _exceptions(failed.value):
        assert token not in str(exception)
        assert token not in str(getattr(exception, "stderr", ""))

    assert "***" in str(getattr(failed.value, "stderr", ""))
    assert not [record for record in _records if token in _logged(record)]


@pytest.fixture
def _bound_ports(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    ports: list[int] = []
    binding = socket.socket.bind

    def recording(self: socket.socket, address: Any) -> None:
        binding(self, address)
        ports.append(self.getsockname()[1])

    monkeypatch.setattr(socket.socket, "bind", recording)
    return ports


@pytest.mark.asyncio
async def test_uvicorn_exiting_at_its_start_fails_the_run_before_claude_code_is_launched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _bound_ports: list[int],
) -> None:
    async def exiting(self: uvicorn.Server, sockets: Any = None) -> None:
        sys.exit(3)

    monkeypatch.setattr(uvicorn.Server, "startup", exiting)
    run = _Run(tmp_path, "bridge")

    with pytest.raises(ClaudeCodeUnavailable):
        await run.chunks()

    assert not run.record.exists()  # never launched
    (port,) = _bound_ports
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=5).close()


@pytest.mark.asyncio
async def test_a_socket_failing_to_bind_fails_the_run_before_claude_code_is_launched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refusing(self: socket.socket, address: Any) -> None:
        raise OSError(48, "Address already in use")

    monkeypatch.setattr(socket.socket, "bind", refusing)
    run = _Run(tmp_path, "bridge")

    with pytest.raises(ClaudeCodeUnavailable) as failed:
        await run.chunks()

    assert isinstance(failed.value.__cause__, OSError)
    assert not run.record.exists()
