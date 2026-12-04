"""Inputs of a run reach the API as they were given - the model is a local stub.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the PATH, nothing leaves the machine.
"""

import json
import os
import shutil
from base64 import b64decode, b64encode
from collections.abc import AsyncGenerator
from typing import Any

import pytest
import pytest_asyncio
from haiway import ctx

from draive import MultimodalContent
from draive.claude import ClaudeCode, ClaudeCodeApiKey, ClaudeCodeConfig, claude_code_agent
from draive.resources import ResourceContent, ResourceReference
from tests._claude_live_stub import Stub

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
        reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
    ),
]

PDF = b"%PDF-1.4 fake"
# the executable reads the dimensions of an image it forwards
PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            ResourceContent.of(PNG, mime_type="image/png"),
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64encode(PNG).decode(),
                },
            },
        ),
        (
            ResourceContent.of(PDF, mime_type="application/pdf"),
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": b64encode(PDF).decode(),
                },
            },
        ),
        (
            ResourceContent.of(b"plain", mime_type="text/plain"),
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "plain"},
            },
        ),
        (
            ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        ),
        (
            ResourceReference.of("https://example.com/a.pdf", mime_type="application/pdf"),
            {"type": "document", "source": {"type": "url", "url": "https://example.com/a.pdf"}},
        ),
    ],
)
async def test_blocks_reach_the_api_unchanged(
    stub: Stub,
    part: Any,
    expected: dict[str, Any],
) -> None:
    marker = "RUN-INPUT"
    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=(), timeout=120, stop_grace=5),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent("live")
        _ = [chunk async for chunk in agent.call(input=MultimodalContent.of(f"{marker} go", part))]

    request = next(item for item in stub.requests if marker in json.dumps(item.get("messages")))
    blocks = request["messages"][0]["content"]
    assert expected in blocks
