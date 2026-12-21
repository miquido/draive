from types import SimpleNamespace
from typing import Any

import pytest
from haiway import ctx

from draive.bedrock import BedrockChatConfig
from draive.bedrock.converse import BedrockConverse
from draive.models import ModelTools
from draive.ollama import OllamaChatConfig
from draive.ollama.chat import OllamaChat


@pytest.mark.asyncio
async def test_ollama_reads_config_when_the_stream_is_consumed() -> None:
    requested: list[str] = []

    async def _chat(**kwargs: Any) -> Any:
        requested.append(kwargs["model"])

        async def _iterator() -> Any:
            return
            yield

        return _iterator()

    model = object.__new__(OllamaChat)
    model._client = SimpleNamespace(chat=_chat)

    async with ctx.scope("creation"):
        stream = model.completion(
            instructions="system",
            tools=ModelTools.none,
            context=(),
            output="text",
        )

    async with ctx.scope("consumption", OllamaChatConfig(model="consumed")):
        _ = [chunk async for chunk in stream]

    assert requested == ["consumed"]


@pytest.mark.asyncio
async def test_bedrock_reads_config_when_the_stream_is_consumed() -> None:
    requested: list[str] = []

    class _EventStream:
        def __iter__(self) -> Any:
            return iter(())

        def close(self) -> None:
            pass

    def _converse_stream(**kwargs: Any) -> Any:
        requested.append(kwargs["modelId"])
        return {"stream": _EventStream()}

    model = object.__new__(BedrockConverse)
    model._client = SimpleNamespace(converse_stream=_converse_stream)

    async with ctx.scope("creation"):
        stream = model.completion(
            instructions="system",
            tools=ModelTools.none,
            context=(),
            output="text",
        )

    async with ctx.scope("consumption", BedrockChatConfig(model="consumed")):
        _ = [chunk async for chunk in stream]

    assert requested == ["consumed"]
