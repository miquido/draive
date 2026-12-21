from types import SimpleNamespace
from typing import Any

import pytest
from haiway import ctx

from draive.anthropic import AnthropicConfig
from draive.anthropic.messages import AnthropicMessages
from draive.bedrock import BedrockChatConfig
from draive.bedrock.converse import BedrockConverse
from draive.gemini import GeminiConfig
from draive.gemini.generating import GeminiGenerating
from draive.mistral import MistralChatConfig
from draive.mistral.completions import MistralCompletions
from draive.models import ModelTools
from draive.ollama import OllamaChatConfig
from draive.ollama.chat import OllamaChat
from draive.openai import OpenAIResponsesConfig
from draive.openai.responses import OpenAIResponses
from draive.vllm import VLLMChatConfig
from draive.vllm.messages import VLLMMessages


def _model(model_type: type[Any], **attributes: Any) -> Any:
    model = object.__new__(model_type)
    for name, value in attributes.items():
        setattr(model, name, value)

    return model


# the client is never reachable - an unsupported output has to be reported before any call
_CLIENT = SimpleNamespace()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "config"),
    (
        (
            _model(OpenAIResponses, _client=_CLIENT, _base_url=None),
            OpenAIResponsesConfig(model="m"),
        ),
        (
            _model(AnthropicMessages, _client=_CLIENT, _provider="anthropic"),
            AnthropicConfig(model="m"),
        ),
        (_model(GeminiGenerating, _client=_CLIENT), GeminiConfig(model="m")),
        (_model(MistralCompletions, _client=_CLIENT), MistralChatConfig(model="m")),
        (
            _model(VLLMMessages, _client=_CLIENT, _base_url="http://localhost"),
            VLLMChatConfig(model="m"),
        ),
        (_model(OllamaChat, _client=_CLIENT), OllamaChatConfig(model="m")),
        (_model(BedrockConverse, _client=_CLIENT), BedrockChatConfig(model="m")),
    ),
    ids=("openai", "anthropic", "gemini", "mistral", "vllm", "ollama", "bedrock"),
)
async def test_unsupported_output_reaches_the_caller_as_not_implemented(
    model: Any,
    config: Any,
) -> None:
    async with ctx.scope("test"):
        with pytest.raises(NotImplementedError):
            _ = [
                chunk
                async for chunk in model.completion(
                    instructions="system",
                    tools=ModelTools.none,
                    context=(),
                    output="video",
                    config=config,
                )
            ]
