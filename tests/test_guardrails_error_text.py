import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable, Sequence
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from botocore.exceptions import ClientError
from haiway import LoggerObservability, State, ctx
from mistralai.client.errors import SDKError

from draive.bedrock.config import BedrockInputGuardrailsConfig, BedrockOutputGuardrailsConfig
from draive.bedrock.guardrails import BedrockGuardrails
from draive.evaluation import (
    Evaluator,
    EvaluatorResult,
    EvaluatorSuiteCase,
    PreparedEvaluator,
    PreparedEvaluatorScenario,
    evaluator,
    evaluator_scenario,
    evaluator_suite,
)
from draive.guardrails import (
    GuardrailsFailure,
    GuardrailsModeration,
    GuardrailsPrivacy,
    GuardrailsQualityVerification,
    GuardrailsSafety,
)
from draive.mistral.config import MistralModerationConfig
from draive.mistral.moderation import MistralContentModeration
from draive.models import ModelException, ModelOutputFailed, ModelRateLimit
from draive.multimodal import MultimodalContent
from draive.openai.config import OpenAIModerationConfig
from draive.openai.moderation import OpenAIContentModeration
from tests._agent_guardrails import SECRET, records_holding

type _Backend = Callable[..., Any]


def _checks(backend: _Backend) -> dict[str, tuple[str, Callable[[], Awaitable[Any]]]]:
    moderation = GuardrailsModeration(
        input_checking=backend,
        input_mode="recording",
        output_checking=backend,
        output_mode="recording",
    )
    return {
        "safety": (
            "Safety",
            lambda: GuardrailsSafety(mode="recording", sanitization=backend).sanitize("x"),
        ),
        "privacy": (
            "Privacy",
            lambda: GuardrailsPrivacy(mode="recording", detecting=backend).protect("x"),
        ),
        "moderation.input": ("Input moderation", lambda: moderation.check_input("x")),
        "moderation.output": ("Output moderation", lambda: moderation.check_output("x")),
        "quality": (
            "Quality",
            lambda: GuardrailsQualityVerification(verifying=backend, mode="recording").verify("x"),
        ),
    }


_KINDS = ("safety", "privacy", "moderation.input", "moderation.output", "quality")


def _chained_error() -> Exception:
    error = ValueError(SECRET)
    error.__cause__ = RuntimeError(f"nested {SECRET}")
    return error


async def _raised_through_scopes(
    call: Callable[[], Awaitable[Any]],
    caplog: pytest.LogCaptureFixture,
) -> Exception:
    # the error leaves the root scope, so that it is logged and summarized by each one
    caplog.set_level(logging.DEBUG)
    with pytest.raises((GuardrailsFailure, ModelException)) as raised:
        async with ctx.scope("test", observability=LoggerObservability(debug_context=True)):
            async with ctx.scope("nested"):
                await call()

    assert records_holding("Observability summary", caplog)
    assert records_holding("Scope error: ", caplog)
    return raised.value


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _KINDS)
async def test_backend_error_text_is_not_logged(
    kind: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = _chained_error()

    async def backend(content: MultimodalContent, /, **extra: Any) -> Any:
        raise error

    label, check = _checks(backend)[kind]
    raised = await _raised_through_scopes(check, caplog)

    assert isinstance(raised, GuardrailsFailure)
    assert str(raised) == f"{label} guardrails failed: ValueError"
    assert raised.cause is error
    assert raised.meta["error_type"] == "ValueError"
    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("kind", _KINDS)
async def test_errors_chained_to_a_backend_failure_are_not_logged(
    kind: str,
    explicit: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = _chained_error()

    async def backend(content: MultimodalContent, /, **extra: Any) -> Any:
        failure = GuardrailsFailure("audio is not supported", cause=error)
        if explicit:
            raise failure from error

        failure.__context__ = error  # as when raised while handling it
        raise failure

    _, check = _checks(backend)[kind]
    raised = await _raised_through_scopes(check, caplog)

    assert isinstance(raised, GuardrailsFailure)
    assert str(raised) == "audio is not supported"
    assert raised.cause is error
    assert records_holding("Scope error: audio is not supported", caplog)
    assert not records_holding(SECRET, caplog)


@evaluator(name="broken")
async def _broken_evaluator(value: MultimodalContent) -> float:
    raise _chained_error()


@evaluator_scenario(name="broken_scenario")
async def _broken_scenario(value: MultimodalContent) -> Sequence[EvaluatorResult]:
    raise _chained_error()


class _Case(State):
    value: str = "case"


@evaluator_suite(_Case, name="suite", storage=(EvaluatorSuiteCase(parameters=_Case()),))
async def _broken_suite(parameters: _Case) -> Sequence[EvaluatorResult]:
    raise _chained_error()


@evaluator_scenario(name="scenario_of_suite")
async def _scenario_of_broken_suite(value: MultimodalContent) -> Sequence[EvaluatorResult]:
    result = await _broken_suite()
    return tuple(
        item
        for case in result.results
        for item in case.results
        if isinstance(item, EvaluatorResult)
    )


@evaluator_scenario(name="scenario")
async def _scenario_of_broken_evaluator(value: MultimodalContent) -> Sequence[EvaluatorResult]:
    return (await _broken_evaluator(value),)


_EVALUATIONS = (
    (_broken_evaluator.prepared(), "Evaluator `broken`"),
    (_broken_scenario.prepared(), "Evaluator scenario `broken_scenario`"),
    (_scenario_of_broken_evaluator.prepared(), "Evaluator `broken`"),
    (_scenario_of_broken_suite.prepared(), "Evaluator suite `suite` case"),
    (
        Evaluator.average(_broken_evaluator.prepared(), threshold=1.0),
        "Evaluator `broken`",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("prepared", "subject"), _EVALUATIONS)
async def test_evaluator_error_text_is_not_logged_by_guardrails(
    prepared: PreparedEvaluator[MultimodalContent] | PreparedEvaluatorScenario[MultimodalContent],
    subject: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    verification = GuardrailsQualityVerification.of(prepared, mode="recording")
    raised = await _raised_through_scopes(lambda: verification.verify("x"), caplog)

    assert isinstance(raised, GuardrailsFailure)
    assert str(raised) == "Quality guardrails failed: ValueError"
    assert raised.meta["error_type"] == "ValueError"
    assert str(raised.cause) == SECRET
    assert records_holding(f"{subject} failed due to ValueError", caplog)
    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize(("prepared", "subject"), _EVALUATIONS)
async def test_evaluator_error_text_is_logged_outside_of_guardrails(
    prepared: PreparedEvaluator[MultimodalContent] | PreparedEvaluatorScenario[MultimodalContent],
    subject: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure):
            await GuardrailsQualityVerification.of(prepared, mode="recording").verify("x")

        assert not records_holding(SECRET, caplog)
        await prepared(MultimodalContent.of("x"))  # not affected by the check before

    [record] = records_holding(SECRET, caplog)
    assert f"{subject} failed due to an error\n" in record
    assert f"RuntimeError: nested {SECRET}" in record
    assert f"ValueError: {SECRET}" in record


def _response(status: int) -> httpx.Response:
    return httpx.Response(
        status,
        headers={"Retry-After": "12"},
        json={"message": SECRET},
        request=httpx.Request("POST", "https://example.com"),
    )


def _openai(status: int) -> tuple[_Backend, Exception]:
    error = openai.APIStatusError(SECRET, response=_response(status), body={"message": SECRET})

    async def create(**kwargs: Any) -> Any:
        raise error

    adapter: Any = object.__new__(OpenAIContentModeration)
    adapter._client = SimpleNamespace(moderations=SimpleNamespace(create=create))
    return adapter.content_moderation, error


def _mistral(status: int) -> tuple[_Backend, Exception]:
    error = SDKError(SECRET, _response(status))

    async def moderate_async(**kwargs: Any) -> Any:
        raise error

    adapter: Any = object.__new__(MistralContentModeration)
    adapter._client = SimpleNamespace(classifiers=SimpleNamespace(moderate_async=moderate_async))
    return adapter.content_verification, error


_PROVIDERS = {"openai": _openai, "mistral": _mistral}


@pytest.mark.asyncio
@pytest.mark.parametrize("guarded", [True, False])
@pytest.mark.parametrize(
    ("status", "expected"),
    [(400, ModelOutputFailed), (500, ModelOutputFailed), (429, ModelRateLimit)],
)
@pytest.mark.parametrize("provider", ["openai", "mistral"])
async def test_moderation_provider_error_text_is_not_logged(
    provider: str,
    status: int,
    expected: type[Exception],
    guarded: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter, error = _PROVIDERS[provider](status)
    _, check = _checks(adapter)["moderation.input"]

    async def call() -> None:
        with ctx.updating(OpenAIModerationConfig(), MistralModerationConfig()):
            await (check() if guarded else adapter("x"))

    raised = await _raised_through_scopes(call, caplog)
    if guarded:
        assert isinstance(raised, GuardrailsFailure)
        assert str(raised) == f"Input moderation guardrails failed: {expected.__name__}"
        raised = raised.cause

    assert type(raised) is expected
    assert raised.__context__ is error  # still there for the code
    if isinstance(raised, ModelOutputFailed):
        error_name = type(error).__name__
        assert raised.reason == f"moderation request failed - {error_name} (HTTP {status})"

    if isinstance(raised, ModelRateLimit):
        assert raised.retry_after == 12

    assert not records_holding(SECRET, caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("guarded", [True, False])
@pytest.mark.parametrize("kind", ["moderation.input", "moderation.output"])
async def test_bedrock_error_text_is_not_logged(
    kind: str,
    guarded: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": SECRET}},
        "ApplyGuardrail",
    )

    def apply_guardrail(**kwargs: Any) -> Any:
        raise error

    guardrails: Any = BedrockGuardrails()
    guardrails._client = SimpleNamespace(apply_guardrail=apply_guardrail)
    adapter: _Backend = (
        guardrails.content_input_verification
        if kind == "moderation.input"
        else guardrails.content_output_verification
    )
    _, check = _checks(adapter)[kind]

    async def call() -> None:
        with ctx.updating(
            BedrockInputGuardrailsConfig(guardrail_identifier="gid", guardrail_version="1"),
            BedrockOutputGuardrailsConfig(guardrail_identifier="gid", guardrail_version="1"),
        ):
            await (check() if guarded else adapter("x"))

    raised = await _raised_through_scopes(call, caplog)

    assert isinstance(raised, GuardrailsFailure)
    assert str(raised) == "Bedrock guardrails failed: ClientError"
    assert raised.cause is error
    assert raised.meta["error_type"] == "ClientError"
    assert not records_holding(SECRET, caplog)


# OpenTelemetry claims its providers once per process, so the check runs in a process of its own
_OPENTELEMETRY_SCRIPT = """
import asyncio
from haiway import ctx
from haiway.opentelemetry import OpenTelemetry
from opentelemetry import metrics, trace
from opentelemetry.logs import set_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from draive.evaluation import evaluator
from draive.guardrails import GuardrailsFailure, GuardrailsQualityVerification, GuardrailsSafety

spans, logs = InMemorySpanExporter(), InMemoryLogRecordExporter()
tracer_provider, logger_provider = TracerProvider(), LoggerProvider()
tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
trace.set_tracer_provider(tracer_provider)
set_logger_provider(logger_provider)
metrics.set_meter_provider(MeterProvider())
OpenTelemetry.configure(service="test", version="1", environment="test")

async def sanitization(content, /, **extra):
    raise ValueError("xyzzy-secret")

@evaluator(name="broken")
async def broken(value) -> float:
    raise ValueError("xyzzy-secret")

async def main():
    for check in (
        GuardrailsSafety(mode="recording", sanitization=sanitization).sanitize,
        GuardrailsQualityVerification.of(broken.prepared(), mode="recording").verify,
    ):
        try:
            async with ctx.scope("test", observability=OpenTelemetry.observability()):
                await check("x")
        except GuardrailsFailure:
            pass

    for span in spans.get_finished_spans():
        print(span.to_json())
    for record in logs.get_finished_logs():
        print(record.to_json())

asyncio.run(main())
"""


@pytest.mark.asyncio
async def test_backend_error_text_is_not_exported() -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _OPENTELEMETRY_SCRIPT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), 60)
    exported = stdout.decode()
    assert process.returncode == 0, stderr.decode()

    assert "Safety guardrails failed: ValueError" in exported
    assert "Quality guardrails failed: ValueError" in exported
    assert "Evaluator `broken` failed due to ValueError" in exported
    assert SECRET not in exported
    assert SECRET not in stderr.decode()
