import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from draive.codex import CodexConfig


def codex_config(path: Path, provider: LiveProvider) -> CodexConfig:
    return CodexConfig(
        directory=str(path),
        timeout=20,
        settings={
            "features.enable_request_compression": False,
            "model_provider": "smoke",
            "model_providers": {
                "smoke": {
                    "name": "smoke",
                    "base_url": provider.base_url,
                    "wire_api": "responses",
                    "request_max_retries": 0,
                    "stream_max_retries": 0,
                }
            },
        },
    )


def advertised_tools(request: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    tools: list[Mapping[str, Any]] = list(request.get("tools") or ())
    for item in request["input"]:
        if item.get("type") == "additional_tools":
            tools.extend(item["tools"])
    return tools


def bundled_model_slugs() -> list[str]:
    if os.environ.get("DRAIVE_CODEX_SMOKE") != "1" or (binary := shutil.which("codex")) is None:
        return []
    output = subprocess.run(
        [binary, "debug", "models", "--bundled"],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    ).stdout
    return [model["slug"] for model in json.loads(output)["models"]]


def advertised_names(request: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for tool in advertised_tools(request):
        if tool["type"] == "namespace":
            names.update(f"{tool['name']}.{nested['name']}" for nested in tool["tools"])
        else:
            names.add(tool.get("name", tool["type"]))
    return names


class LiveProvider:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: list[Sequence[Mapping[str, Any]]] = []
        self.failures: list[tuple[int, Mapping[str, Any]]] = []
        self.tasks: set[asyncio.Task[None]] = set()
        self.writers: set[asyncio.StreamWriter] = set()
        self.base_url = ""
        self.closing = False

    def accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self.serve(reader, writer))
        self.tasks.add(task)

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.add(writer)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in head.split(b"\r\n")[1:] if b":" in line)
            count = int(
                next(value for key, value in headers.items() if key.lower() == b"content-length")
            )
            self.requests.append(json.loads(await reader.readexactly(count)))
            if self.failures:
                status, error = self.failures.pop(0)
                body = json.dumps({"error": error}).encode()
                writer.write(
                    f"HTTP/1.1 {status} Failure\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return
            items: Sequence[Mapping[str, Any]] = (
                self.responses.pop(0)
                if self.responses
                else (
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "SMOKE_OK", "annotations": []}],
                    },
                )
            )
            events: list[Mapping[str, Any]] = [
                {"type": "response.created", "response": {"id": "resp_1"}}
            ]
            for index, item in enumerate(items):
                events.append(
                    {"type": "response.output_item.added", "output_index": index, "item": item}
                )
                if item["type"] == "message":
                    events.append(
                        {
                            "type": "response.output_text.delta",
                            "item_id": item["id"],
                            "output_index": index,
                            "content_index": 0,
                            "delta": item["content"][0]["text"],
                        }
                    )
                events.append(
                    {"type": "response.output_item.done", "output_index": index, "item": item}
                )
            events.append(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "output": items,
                        "usage": {
                            "input_tokens": 1,
                            "output_tokens": 1,
                            "total_tokens": 2,
                            "input_tokens_details": {"cached_tokens": 0},
                        },
                    },
                }
            )
            data = "".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
                + str(len(data)).encode()
                + b"\r\nConnection: close\r\n\r\n"
                + data
            )
            await writer.drain()
        except asyncio.IncompleteReadError, ConnectionResetError:
            if not self.closing:
                raise
        finally:
            self.writers.discard(writer)
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionResetError:
                if not self.closing:
                    raise


@asynccontextmanager
async def live_provider() -> AsyncGenerator[LiveProvider]:
    provider = LiveProvider()
    server = await asyncio.start_server(provider.accept, "127.0.0.1", 0)
    assert server.sockets
    provider.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
    try:
        yield provider
    finally:
        provider.closing = True
        server.close()
        server.close_clients()
        await server.wait_closed()
        if provider.tasks:
            await asyncio.gather(*provider.tasks)
