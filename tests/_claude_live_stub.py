import asyncio
import getpass
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, cast

import pytest
from haiway import ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeEvent,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodePermissionHandling,
    ClaudeCodeRunner,
    claude_code_agent,
)
from draive.claude._storage import private_parent

_DEBUG: Final[bool] = bool(os.environ.get("DRAIVE_CLAUDE_SMOKE_DEBUG"))


class Run:
    """A scripted conversation of the model with a run, found by the marker of its prompt."""

    def __init__(
        self,
        marker: str,
        steps: Sequence[Callable[[Run], str | tuple[str, dict[str, Any]]]],
        *,
        barriers: frozenset[int] = frozenset(),
    ) -> None:
        self.marker: str = marker
        self.steps: Sequence[Callable[[Run], str | tuple[str, dict[str, Any]]]] = steps
        self.barriers: frozenset[int] = barriers
        self.results: list[str] = []
        self.systems: list[str] = []
        self.other: Run | None = None
        self.launched: str | None = None  # the launch directory, once the run started

    @property
    def launch(self) -> str:
        # beside the root, within the directory of the user which the sandbox hides
        assert self.launched is not None, f"{self.marker} was not launched"
        return self.launched

    @property
    def root(self) -> str:
        # the working directory of a run without one is `<root>/workspace`
        return os.path.dirname(self.results[0].strip())


class Stub:
    """Speaks the streaming Messages API, answers every request of a scripted run in turn."""

    def __init__(self) -> None:
        self.runs: list[Run] = []
        self.requests: list[dict[str, Any]] = []
        self.authorizations: list[str] = []  # of the requests of the model, as sent
        self._server: asyncio.Server | None = None
        self._arrivals: dict[int, set[str]] = {}
        self._released: dict[int, asyncio.Event] = {}
        self.at_release: dict[int, list[str]] = {}

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def __aenter__(self) -> Stub:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    def add(self, run: Run) -> Run:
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
                self.authorizations.append(headers.get("authorization", ""))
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
    ) -> Run | None:
        messages = _list(payload.get("messages")) or [{}]
        text = json.dumps(messages[0])
        return next((run for run in self.runs if run.marker in text), None)

    async def _wait_for_others(
        self,
        run: Run,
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


async def call(
    stub: Stub,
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
        runner = ctx.state(ClaudeCodeRunner)
        run = next((run for run in stub.runs if run.marker == marker), None)

        def running(launch: ClaudeCodeLaunch) -> AsyncGenerator[ClaudeCodeEvent]:
            if run is not None:
                run.launched = launch.workspace.launch_directory

            return runner.running(launch)

        async with ctx.scope("recording", runner.updating(running=running)):
            agent = claude_code_agent("live", instructions=instructions, tools=tools)
            return [chunk async for chunk in agent.call(input=f"{marker} start")]


def outputs(
    outcome: str,
) -> list[tuple[str, str]]:
    # the output of every command of a script which ends each with `echo status=$?`, paired with
    # its status
    parts = re.split(r"status=(\d+)\n?", outcome)
    return [(parts[index], parts[index + 1]) for index in range(0, len(parts) - 1, 2)]


_CREDENTIALS: Final[str] = json.dumps(
    {
        "claudeAiOauth": {
            "accessToken": "access-token-of-the-login",
            "refreshToken": "refresh-token-of-the-login",
            "scopes": ["user:inference"],
            "expiresAt": 4_102_444_800_000,
        }
    }
)


@contextmanager
def _throwaway_keychain(
    home: Path,
    service: str | None,  # the item seeded with the fake login, None for none
    monkeypatch: pytest.MonkeyPatch,
    /,
) -> Generator[None]:
    # a login keychain within ``home``, which becomes the home of the test, deleted on exit
    keychains: Path = home / "Library" / "Keychains"
    keychains.mkdir(parents=True)
    keychain: Path = keychains / "login.keychain-db"
    environment: dict[str, str] = {**os.environ, "HOME": str(home)}

    def security(*arguments: str) -> str:
        return subprocess.run(
            ["/usr/bin/security", *arguments],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    security("create-keychain", "-p", "draive-live", str(keychain))
    try:
        security("set-keychain-settings", str(keychain))
        # nothing but the throwaway keychain and the system one is reachable under this home
        listed = {line.strip().strip('"') for line in security("list-keychains").splitlines()}
        expected = {os.path.realpath(keychain), "/Library/Keychains/System.keychain"}
        if {os.path.realpath(path) for path in listed if path} != expected:
            pytest.fail(f"the keychains of the fake home are not isolated: {listed}")

        if service is not None:
            account: str = os.environ.get("USER") or getpass.getuser()
            security(
                "add-generic-password",
                "-U",
                "-a",
                account,
                "-s",
                service,
                "-w",
                _CREDENTIALS,
                str(keychain),
            )

        monkeypatch.setenv("HOME", str(home))
        yield

    finally:
        security("delete-keychain", str(keychain))


def _directory_service(
    directory: Path,
    /,
) -> str:
    return f"Claude Code-credentials-{hashlib.sha256(str(directory).encode()).hexdigest()[:8]}"


def _no_egress(
    monkeypatch: pytest.MonkeyPatch,
    /,
) -> None:
    # with a login Claude Code also calls api.anthropic.com itself, whatever the base URL - and
    # renews a login it rejects there. Through a proxy which refuses every connection the fake
    # tokens never leave the machine, the stub on the loopback is reached directly
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


@contextmanager
def fake_login(
    directory: Path,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    /,
) -> Generator[ClaudeCodeLocalLogin]:
    """A login of fake tokens in ``directory``, never the login of the user.

    Its ``.credentials.json`` is the store on Linux and a canary on macOS, where the login is an
    item of a throwaway login keychain within ``home`` - which becomes the home of the test, so
    the links of the runs lead to it. The keychain is deleted on exit.
    """
    _no_egress(monkeypatch)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".credentials.json").write_text(_CREDENTIALS)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    if sys.platform != "darwin":
        yield login
        return

    with _throwaway_keychain(home, _directory_service(directory), monkeypatch):
        yield login


@contextmanager
def fake_empty_login(
    directory: Path,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    /,
) -> Generator[ClaudeCodeLocalLogin]:
    """A login store of ``directory`` holding no login: no file and, on macOS, no keychain item."""
    _no_egress(monkeypatch)
    directory.mkdir(parents=True, exist_ok=True)
    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    if sys.platform != "darwin":
        yield login
        return

    with _throwaway_keychain(home, None, monkeypatch):
        yield login


@contextmanager
def fake_default_login(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    /,
) -> Generator[ClaudeCodeLocalLogin]:
    """A login of fake tokens in the default store of ``home``, which becomes the home of the test.

    That is ``home/.claude/.credentials.json`` on Linux and the unsuffixed item of a throwaway
    login keychain within ``home`` on macOS, deleted on exit.
    """
    _no_egress(monkeypatch)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    login = ClaudeCodeLocalLogin()
    claude: Path = home / ".claude"
    claude.mkdir(parents=True, exist_ok=True)
    if sys.platform != "darwin":
        (claude / ".credentials.json").write_text(_CREDENTIALS)
        monkeypatch.setenv("HOME", str(home))
        yield login
        return

    with _throwaway_keychain(home, "Claude Code-credentials", monkeypatch):
        yield login
