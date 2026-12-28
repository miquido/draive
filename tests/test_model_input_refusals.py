import json
from collections.abc import Callable, Mapping
from typing import Any
from zlib import crc32

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic
from anthropic.lib.bedrock import AsyncAnthropicBedrock
from google.genai import Client as GeminiClient
from google.genai.types import HttpOptions
from haiway import ctx
from mistralai.client import Mistral as MistralClient
from ollama import AsyncClient as OllamaClient
from openai import AsyncOpenAI

from draive.anthropic.config import AnthropicConfig
from draive.anthropic.messages import AnthropicMessages
from draive.gemini.config import GeminiConfig
from draive.gemini.generating import GeminiGenerating
from draive.mistral.completions import MistralCompletions
from draive.mistral.config import MistralChatConfig
from draive.models import (
    ModelException,
    ModelInput,
    ModelInputInvalid,
    ModelOutputFailed,
    ModelQuotaLimit,
    ModelRateLimit,
    ModelTools,
)
from draive.multimodal import MultimodalContent
from draive.ollama.chat import OllamaChat
from draive.ollama.config import OllamaChatConfig
from draive.openai.config import OpenAIResponsesConfig
from draive.openai.responses import OpenAIResponses
from draive.vllm.config import VLLMChatConfig
from draive.vllm.messages import VLLMMessages

# matters of the account and of the model which bedrock reports as invalid input
BEDROCK_SETUP_MESSAGES = (
    "Operation not allowed",
    "The provided model identifier is invalid.",
    "Invocation of model ID anthropic.model with on-demand throughput isn\u2019t supported.",
    "data retention mode 'default' is not available for this model",
)

# adapters are used with their actual sdk clients, only the http transport is replaced

type Response = tuple[int, str | bytes, Mapping[str, str]]


def _json(status: int, body: Any, **headers: str) -> Response:
    return status, json.dumps(body), {"content-type": "application/json", **headers}


def _events(*events: Any) -> Response:
    # only events of a declared type are named, gemini can't read the names
    return (
        200,
        "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
            if "type" in event
            else f"data: {json.dumps(event)}\n\n"
            for event in events
        ),
        {"content-type": "text/event-stream"},
    )


def _bedrock_exception(kind: str, message: str = "refused") -> Response:
    # a frame of the aws event stream: lengths, their checksum, headers, body, checksum
    headers = b"".join(
        bytes((len(name),)) + name.encode() + b"\x07" + len(value).to_bytes(2) + value.encode()
        for name, value in (
            (":message-type", "exception"),
            (":exception-type", kind),
            (":content-type", "application/json"),
        )
    )
    body = json.dumps({"message": message}).encode()
    prelude = (len(headers) + len(body) + 16).to_bytes(4) + len(headers).to_bytes(4)
    frame = prelude + crc32(prelude).to_bytes(4) + headers + body
    return (
        200,
        frame + crc32(frame).to_bytes(4),
        {"content-type": "application/vnd.amazon.eventstream"},
    )


def _client(response: Response) -> httpx2.AsyncClient:
    status, content, headers = response
    return httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(status, content=content, headers=headers)
        )
    )


def _openai(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(OpenAIResponses)
    adapter._base_url = None
    adapter._client = AsyncOpenAI(api_key="key", max_retries=0, http_client=_client(response))
    return adapter, OpenAIResponsesConfig(model="m")


def _vllm(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(VLLMMessages)
    adapter._base_url = "http://localhost/v1"
    adapter._client = AsyncOpenAI(
        api_key="key",
        base_url="http://localhost/v1",
        max_retries=0,
        http_client=_client(response),
    )
    return adapter, VLLMChatConfig(model="m")


def _anthropic(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(AnthropicMessages)
    adapter._provider = "anthropic"
    adapter._client = AsyncAnthropic(api_key="key", max_retries=0, http_client=_client(response))
    return adapter, AnthropicConfig(model="m", max_output_tokens=16)


def _anthropic_bedrock(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(AnthropicMessages)
    adapter._provider = "bedrock"
    adapter._client = AsyncAnthropicBedrock(
        aws_region="us-east-1",
        aws_access_key="key",
        aws_secret_key="secret",
        max_retries=0,
        http_client=_client(response),
    )
    return adapter, AnthropicConfig(model="m", max_output_tokens=16)


def _gemini(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(GeminiGenerating)
    adapter._client = GeminiClient(
        api_key="key",
        vertexai=False,
        http_options=HttpOptions(httpx_async_client=_client(response)),
    )
    return adapter, GeminiConfig(model="m")


def _mistral(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(MistralCompletions)
    adapter._client = MistralClient(api_key="key", async_client=_client(response))
    return adapter, MistralChatConfig(model="m")


def _ollama(response: Response) -> tuple[Any, Any]:
    adapter: Any = object.__new__(OllamaChat)
    status, content, headers = response
    adapter._client = OllamaClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(status, content=content, headers=headers)
        )
    )
    return adapter, OllamaChatConfig(model="m")


type Provider = Callable[[Response], tuple[Any, Any]]


async def _failure(provider: Provider, response: Response) -> ModelException:
    adapter, config = provider(response)
    with pytest.raises(ModelException) as raised:
        async with ctx.scope("test"):
            async for _ in adapter.completion(
                instructions="",
                tools=ModelTools.none,
                context=(ModelInput.of(MultimodalContent.of("hi")),),
                output="text",
                config=config,
            ):
                pass

    return raised.value


def _openai_error(
    status: int,
    *,
    code: str | int | None = None,
    param: Any = None,
) -> Response:
    return _json(
        status,
        {
            "error": {
                "message": "refused",
                "type": "invalid_request_error",
                "code": code,
                "param": param,
            }
        },
    )


def _anthropic_body(
    kind: str,
    *,
    message: Any = "refused",
    code: str | None = None,
) -> Mapping[str, Any]:
    details: Mapping[str, Any] = {} if code is None else {"details": {"error_code": code}}
    return {"type": "error", "error": {"type": kind, "message": message, **details}}


def _anthropic_error(status: int, **error: Any) -> Response:
    return _json(status, _anthropic_body(error.pop("kind", "invalid_request_error"), **error))


def _gemini_body(
    status: int,
    name: str,
    *,
    reason: str | None = None,
    domain: str = "googleapis.com",
) -> Mapping[str, Any]:
    details: Mapping[str, Any] = (
        {}
        if reason is None
        else {
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": reason,
                    "domain": domain,
                },
                {"@type": "type.googleapis.com/google.rpc.LocalizedMessage"},
            ]
        }
    )
    return {"error": {"code": status, "message": "refused", "status": name, **details}}


def _gemini_error(status: int, name: str, **details: Any) -> Response:
    return _json(status, _gemini_body(status, name, **details))


def _mistral_error(status: int, kind: str) -> Response:
    return _json(status, {"object": "error", "message": "refused", "type": kind, "code": "1"})


def _mistral_invalid_field(*loc: str | int) -> Response:
    return _json(422, {"detail": [{"loc": ["body", *loc], "msg": "refused", "type": "value"}]})


def _text(status: int, content: str) -> Response:
    return status, content, {"content-type": "text/plain"}


def _plain(status: int) -> Response:
    return _json(status, {"message": "refused"})


_CREATED: Mapping[str, Any] = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {"id": "r", "output": [], "status": "in_progress"},
}


def _openai_event(code: str | None) -> Response:
    return _events(
        _CREATED,
        {"type": "error", "sequence_number": 1, "code": code, "message": "refused", "param": None},
    )


def _openai_failed(code: str) -> Response:
    return _events(
        _CREATED,
        {
            "type": "response.failed",
            "sequence_number": 1,
            "response": {
                "id": "r",
                "output": [],
                "status": "failed",
                "error": {"code": code, "message": "refused"},
            },
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "response"),
    [
        (_openai, _openai_error(400)),
        (_openai, _openai_error(413, code="too_large")),
        (_openai, _openai_error(422)),
        (_openai, _openai_error(400, code=400)),  # compatible servers
        (_openai, _openai_error(400, code="invalid_image_url", param="url")),
        (_openai, _openai_error(400, code="content_filter", param="prompt")),
        (_openai, _openai_error(400, code="string_above_max_length", param="input[0].content")),
        (_openai, _openai_event("invalid_prompt")),
        (_openai, _openai_event("cyber_policy")),
        (_openai, _openai_failed("bio_policy")),
        (_openai, _openai_failed("invalid_base64_image")),
        # the sdk raises on its own for an error nested within an event
        (_openai, _events({"type": "error", "error": {"code": "context_length_exceeded"}})),
        (_vllm, _openai_error(400, code=400)),
        (_vllm, _openai_error(400, code=400, param="input_tokens")),
        (_vllm, _openai_error(413, code=413)),
        (_vllm, _openai_error(422, code=422, param="image_url")),
        (_vllm, _openai_error(422, code=422)),
        (_anthropic, _anthropic_error(400)),
        (_anthropic, _anthropic_error(400, code="media_processing_failed")),
        (_anthropic, _anthropic_error(413, kind="request_too_large")),
        (_anthropic, _text(413, "<html>")),  # refused ahead of the api
        (_anthropic, _anthropic_error(422)),
        (_anthropic, _anthropic_error(400, message={"text": "refused"})),
        (_anthropic, _events(_anthropic_body("invalid_request_error"))),
        (_anthropic, _events(_anthropic_body("request_too_large"))),
        (
            _anthropic_bedrock,
            _json(
                400,
                {"message": "refused"},
                **{"x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/"},
            ),
        ),
        (_anthropic_bedrock, _bedrock_exception("validationException")),
        (_gemini, _gemini_error(400, "INVALID_ARGUMENT")),
        (
            _gemini,
            _gemini_error(400, "INVALID_ARGUMENT", reason="OTHER", domain="other.googleapis.com"),
        ),
        (_gemini, _plain(413)),
        (_gemini, _plain(422)),
        (_gemini, _events(_gemini_body(400, "INVALID_ARGUMENT"))),
        (_gemini, _events({"promptFeedback": {"blockReason": "SAFETY"}})),
        (_mistral, _plain(400)),
        (_mistral, _text(400, "<html>")),
        (_mistral, _mistral_error(400, "invalid_request_file")),
        (_mistral, _mistral_error(400, "invalid_request_prompt_too_long")),
        (_mistral, _plain(413)),
        (_mistral, _plain(422)),
        (_mistral, _mistral_invalid_field("messages", 0, "content")),
        (_ollama, _json(400, {"error": "refused"})),
        (_ollama, _json(413, {"error": "refused"})),
        (_ollama, _json(422, {"error": "refused"})),
    ],
)
async def test_refused_content_is_an_invalid_input(
    provider: Provider,
    response: Response,
) -> None:
    failure = await _failure(provider, response)

    assert isinstance(failure, ModelInputInvalid)
    assert failure.model == "m"
    assert failure.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [_openai, _vllm, _anthropic, _gemini, _mistral, _ollama])
@pytest.mark.parametrize("status", [401, 402, 403, 404, 408, 409, 500])
async def test_other_statuses_are_an_output_failure(provider: Provider, status: int) -> None:
    assert isinstance(await _failure(provider, _plain(status)), ModelOutputFailed)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [_openai, _vllm, _anthropic, _gemini, _mistral, _ollama])
async def test_rate_limit_is_not_an_invalid_input(provider: Provider) -> None:
    assert isinstance(await _failure(provider, _plain(429)), ModelRateLimit | ModelQuotaLimit)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        (_openai, ModelOutputFailed),
        (_vllm, ModelOutputFailed),
        (_anthropic, ModelRateLimit),
        (_gemini, ModelRateLimit),
        (_mistral, ModelOutputFailed),
        (_ollama, ModelOutputFailed),
    ],
)
async def test_unavailable_service_is_not_an_invalid_input(
    provider: Provider,
    expected: type[ModelException],
) -> None:
    assert isinstance(await _failure(provider, _plain(503)), expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "response"),
    [
        (_openai, _openai_error(400, code="billing_hard_limit_reached")),
        (_openai, _openai_error(400, code="model_not_found", param="model")),
        (_openai, _openai_error(400, param="tools[0].parameters")),
        (_openai, _openai_error(400, param=["tools"])),
        (_openai, _openai_error(403, code="invalid_prompt")),
        (_openai, _openai_event("server_error")),
        (_openai, _openai_event(None)),
        (_openai, _openai_failed("data_residency_mismatch")),
        (_openai, _events({"type": "error", "error": {"code": "server_error"}})),
        (_vllm, _openai_error(400, code=400, param="temperature")),
        (_vllm, _openai_error(400, code=400, param=["temperature"])),
        # servers can report their own failures this way once the stream has started
        (_vllm, _events({"error": {"type": "BadRequestError", "code": 400}})),
        (_anthropic, _anthropic_error(400, message="Your credit balance is too low to access.")),
        (
            _anthropic,
            _anthropic_error(
                400,
                message="You have reached your specified API usage limits. Access resumes later.",
            ),
        ),
        (
            _anthropic,
            _anthropic_error(
                400,
                message="You have reached your specified workspace API usage limits.",
            ),
        ),
        (_anthropic, _anthropic_error(400, kind="billing_error")),
        (_anthropic, _anthropic_error(400, code="organization_on_hold")),
        (_anthropic, _anthropic_error(400, code="unknown_code")),
        (_anthropic, _anthropic_error(403)),
        (_anthropic, _events(_anthropic_body("api_error"))),
        (_anthropic, _events(_anthropic_body("overloaded_error"))),
        (_anthropic, _events({"type": "error"})),
        (
            _anthropic_bedrock,
            _json(
                400,
                {"message": "refused"},
                **{"x-amzn-errortype": "ServiceQuotaExceededException"},
            ),
        ),
        *(
            (
                _anthropic_bedrock,
                _json(400, {"message": message}, **{"x-amzn-errortype": "ValidationException"}),
            )
            for message in BEDROCK_SETUP_MESSAGES
        ),
        *(
            (_anthropic_bedrock, _bedrock_exception("validationException", message))
            for message in BEDROCK_SETUP_MESSAGES
        ),
        (_anthropic_bedrock, _plain(400)),
        (_anthropic_bedrock, _bedrock_exception("internalServerException")),
        (_gemini, _gemini_error(400, "INVALID_ARGUMENT", reason="API_KEY_INVALID")),
        (_gemini, _gemini_error(400, "FAILED_PRECONDITION")),
        (_gemini, _events(_gemini_body(500, "INTERNAL"))),
        (_gemini, _events({"promptFeedback": {}})),
        (_mistral, _mistral_error(400, "invalid_model")),
        (_mistral, _mistral_error(400, "invalid_request_greedy_sampling")),
        (_mistral, _mistral_invalid_field("temperature")),
        (_ollama, _text(200, '{"error": "refused"}\n')),
    ],
)
async def test_other_causes_are_an_output_failure(
    provider: Provider,
    response: Response,
) -> None:
    assert isinstance(await _failure(provider, response), ModelOutputFailed)


@pytest.mark.asyncio
async def test_exhausted_gemini_quota_reported_as_bad_request_is_a_rate_limit() -> None:
    failure = await _failure(_gemini, _gemini_error(400, "RESOURCE_EXHAUSTED"))

    assert isinstance(failure, ModelRateLimit)
