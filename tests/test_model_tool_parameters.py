from collections.abc import Callable, Mapping
from typing import Any

import pytest
from haiway import ctx

from draive.anthropic.messages import _tools_as_tool_params as _anthropic_tools  # pyright: ignore[reportPrivateUsage]
from draive.bedrock.converse import _tools_as_tool_config as _bedrock_tools  # pyright: ignore[reportPrivateUsage]
from draive.gemini.config import GeminiConfig
from draive.gemini.generating import _request_config  # pyright: ignore[reportPrivateUsage]
from draive.gemini.live import _live_connect_config  # pyright: ignore[reportPrivateUsage]
from draive.mistral.completions import _tool_specification_as_tool as _mistral_tool  # pyright: ignore[reportPrivateUsage]
from draive.models import ModelTools, ModelToolSpecification
from draive.ollama.chat import _tool_specification_as_tool as _ollama_tool  # pyright: ignore[reportPrivateUsage]
from draive.openai.config import OpenAIRealtimeConfig
from draive.openai.realtime import _prepare_session_config  # pyright: ignore[reportPrivateUsage]
from draive.openai.responses import _tools_as_tool_params as _openai_tools  # pyright: ignore[reportPrivateUsage]
from draive.vllm.messages import _tools_as_tool_config as _vllm_tools  # pyright: ignore[reportPrivateUsage]

_EMPTY_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
_SPECIFICATION = ModelToolSpecification.of(name="ping", description="Ping")


def test_tool_specification_defaults_to_the_empty_object_schema() -> None:
    assert _SPECIFICATION.parameters == _EMPTY_SCHEMA
    assert _SPECIFICATION == ModelToolSpecification(name="ping", description="Ping")
    assert _SPECIFICATION == ModelToolSpecification.of(
        name="ping",
        description="Ping",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    assert ModelToolSpecification.from_mapping(_SPECIFICATION.to_mapping()) == _SPECIFICATION


def _openai(specification: ModelToolSpecification) -> Any:
    return _openai_tools([specification], patterns=True)[0]["parameters"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


def _anthropic(specification: ModelToolSpecification) -> Any:
    _, tools = _anthropic_tools(specification=[specification], selection="auto")
    return next(iter(tools))["input_schema"]  # pyright: ignore[reportArgumentType, reportIndexIssue]


def _bedrock(specification: ModelToolSpecification) -> Any:
    config = _bedrock_tools([specification], tool_selection="auto")
    assert config is not None
    return config["tools"][0]["toolSpec"]["inputSchema"]["json"]


def _ollama(specification: ModelToolSpecification) -> Any:
    return _ollama_tool(specification).function.parameters  # pyright: ignore[reportOptionalMemberAccess]


def _mistral(specification: ModelToolSpecification) -> Any:
    return _mistral_tool(specification)["function"]["parameters"]  # pyright: ignore[reportTypedDictNotRequiredAccess]


def _vllm(specification: ModelToolSpecification) -> Any:
    _, tools = _vllm_tools([specification], tool_selection="auto")
    return next(iter(tools))["function"]["parameters"]  # pyright: ignore[reportArgumentType, reportIndexIssue, reportTypedDictNotRequiredAccess]


def _gemini(specification: ModelToolSpecification) -> Any:
    configuration = _request_config(
        instructions="",
        tools=ModelTools.of(specification),
        output="text",
        config=GeminiConfig(model="gemini-test"),
    )
    return configuration["tools"][0]["function_declarations"][0]["parameters_json_schema"]  # pyright: ignore[reportTypedDictNotRequiredAccess, reportIndexIssue, reportOptionalSubscript]


def _gemini_live(specification: ModelToolSpecification) -> Any:
    configuration = _live_connect_config(
        instructions="",
        tools=ModelTools.of(specification),
        output="text",
        config=GeminiConfig(model="gemini-test"),
    )
    return configuration["tools"][0]["function_declarations"][0]["parameters_json_schema"]  # pyright: ignore[reportTypedDictNotRequiredAccess, reportIndexIssue, reportOptionalSubscript]


def _openai_realtime(specification: ModelToolSpecification) -> Any:
    configuration = _prepare_session_config(
        instructions="",
        config=OpenAIRealtimeConfig(
            model="gpt-realtime-2.1",
            input_parameters={"format": {"type": "audio/pcm", "rate": 24000}},
            output_parameters={"format": {"type": "audio/pcm", "rate": 24000}, "voice": "alloy"},
        ),
        tools=ModelTools.of(specification),
        output="text",
    )
    return configuration["tools"][0]["parameters"]  # pyright: ignore[reportTypedDictNotRequiredAccess, reportIndexIssue]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_parameters",
    (
        _openai,
        _anthropic,
        _bedrock,
        _ollama,
        _mistral,
        _vllm,
        _gemini,
        _gemini_live,
        _openai_realtime,
    ),
)
async def test_default_tool_parameters_reach_the_request_as_the_empty_schema(
    request_parameters: Callable[[ModelToolSpecification], Any],
) -> None:
    async with ctx.scope("test"):
        assert request_parameters(_SPECIFICATION) == _EMPTY_SCHEMA
