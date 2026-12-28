import asyncio
from collections.abc import Callable, Mapping
from typing import Any, Literal

import pytest
from haiway import ContextStateMissing, Disposable, Meta, ctx

from draive.bedrock import Bedrock
from draive.guardrails import (
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsInputModerationException,
    GuardrailsModeration,
    GuardrailsModerationException,
    GuardrailsOutputModerationException,
)
from draive.guardrails.moderation import state as moderation_state
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsMode,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.mistral import Mistral
from draive.multimodal import MultimodalContent
from draive.openai import OpenAI

type _Method = Literal["check_input", "check_output"]

_VIOLATING = GuardrailsAssessment(
    findings={
        "violence": GuardrailsViolation(
            score=GuardrailsScore(value=0.8, threshold=0.5, worse="higher"),
        ),
        "hate": GuardrailsViolation(score=None),
        "sexual": GuardrailsNearMiss(
            score=GuardrailsScore(value=0.4, threshold=None, worse="higher"),
        ),
    },
    meta=Meta.of({"source": "unit"}),
)
_NEAR_MISSING = GuardrailsAssessment(
    findings={"sexual": GuardrailsNearMiss(score=None)},
)


def _returning(assessment: GuardrailsAssessment) -> Callable[..., Any]:
    async def checking(content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
        return assessment

    return checking


def _raising(error: BaseException) -> Callable[..., Any]:
    async def checking(content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
        raise error

    return checking


def _moderation(
    checking: Callable[..., Any],
    *,
    mode: GuardrailsMode,
) -> GuardrailsModeration:
    return GuardrailsModeration(
        input_checking=checking,
        input_mode=mode,
        output_checking=checking,
        output_mode=mode,
    )


class _Verdicts:
    def __init__(self) -> None:
        self.attributes: list[Mapping[str, Any]] = []

    def __call__(self, **kwargs: Any) -> None:
        if kwargs.get("metric") == "guardrails.verdicts":
            self.attributes.append(kwargs["attributes"])


@pytest.fixture
def verdicts(monkeypatch: pytest.MonkeyPatch) -> _Verdicts:
    verdicts = _Verdicts()
    monkeypatch.setattr(ctx, "record_info", verdicts)
    return verdicts


@pytest.mark.asyncio
async def test_moderation_forwards_content_and_extra() -> None:
    seen: list[tuple[str, Mapping[str, Any]]] = []

    async def checking(content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
        seen.append((content.to_str(), extra))
        return _NEAR_MISSING

    moderation = _moderation(checking, mode="blocking")
    async with ctx.scope("test"):
        await moderation.check_input("hello", flag=1)
        await moderation.check_output("bye")

    assert seen == [("hello", {"flag": 1}), ("bye", {})]


@pytest.mark.asyncio
async def test_moderation_applies_the_mode_of_each_direction(verdicts: _Verdicts) -> None:
    moderation = GuardrailsModeration(
        input_checking=_returning(_VIOLATING),
        input_mode="blocking",
        output_checking=_returning(_VIOLATING),
        output_mode="recording",
    )
    async with ctx.scope("test", moderation):
        with pytest.raises(GuardrailsInputModerationException):
            await GuardrailsModeration.check_input("x")

        assert await GuardrailsModeration.check_output("x") is _VIOLATING

    assert verdicts.attributes == [
        {
            "guardrails.kind": "moderation.input",
            "guardrails.mode": "blocking",
            "guardrails.outcome": "blocked",
        },
        {
            "guardrails.kind": "moderation.output",
            "guardrails.mode": "recording",
            "guardrails.outcome": "recorded",
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "expected", "label"),
    (
        ("check_input", GuardrailsInputModerationException, "Input"),
        ("check_output", GuardrailsOutputModerationException, "Output"),
    ),
)
async def test_blocking_moderation_raises_with_the_violations(
    method: _Method,
    expected: type[GuardrailsModerationException],
    label: str,
) -> None:
    moderation = _moderation(_returning(_VIOLATING), mode="blocking")
    async with ctx.scope("test"):
        with pytest.raises(expected) as raised:
            await getattr(moderation, method)("secret text")

    assert raised.value.violations == _VIOLATING.violations
    assert raised.value.content.to_str() == "secret text"
    assert raised.value.meta["source"] == "unit"
    assert str(raised.value) == f"{label} moderation guardrails triggered: hate, violence"
    assert not hasattr(raised.value, "reason")
    assert not hasattr(raised.value, "replacement")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("check_input", "check_output"))
@pytest.mark.parametrize(
    ("mode", "assessment"),
    (
        ("recording", _VIOLATING),
        ("recording", _NEAR_MISSING),
        ("blocking", _NEAR_MISSING),
    ),
)
async def test_moderation_returns_the_assessment_when_not_blocking(
    method: _Method,
    mode: GuardrailsMode,
    assessment: GuardrailsAssessment,
) -> None:
    moderation = _moderation(_returning(assessment), mode=mode)
    async with ctx.scope("test"):
        assert await getattr(moderation, method)("x") is assessment


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "label"),
    (("check_input", "Input moderation"), ("check_output", "Output moderation")),
)
@pytest.mark.parametrize("mode", ("blocking", "recording"))
@pytest.mark.parametrize(
    "error",
    (RuntimeError("provider exploded"), GuardrailsException("generic block")),
)
async def test_moderation_turns_backend_errors_into_failures(
    method: _Method,
    label: str,
    mode: GuardrailsMode,
    error: Exception,
) -> None:
    # also for another guardrails exception, which no longer blocks
    moderation = _moderation(_raising(error), mode=mode)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as raised:
            await getattr(moderation, method)("text")

    assert str(raised.value) == f"{label} guardrails failed: {type(error).__name__}"
    assert raised.value.cause is error
    assert raised.value.meta["error_type"] == type(error).__name__


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("check_input", "check_output"))
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_moderation_reraises_backend_failure_unchanged(
    method: _Method,
    mode: GuardrailsMode,
) -> None:
    failure = GuardrailsFailure("provider down", cause=RuntimeError("network"))
    moderation = _moderation(_raising(failure), mode=mode)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as raised:
            await getattr(moderation, method)("text")

    assert raised.value is failure


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_moderation_cancelled_from_within_is_a_failure(
    mode: GuardrailsMode,
    verdicts: _Verdicts,
) -> None:
    async def cancelled(content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
        future: asyncio.Future[GuardrailsAssessment] = asyncio.get_running_loop().create_future()
        future.cancel("secret")
        return await future

    moderation = _moderation(cancelled, mode=mode)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as raised:
            await moderation.check_input("x")

    assert str(raised.value) == "Input moderation guardrails failed: CancelledError"
    assert "secret" not in str(raised.value.cause)
    assert [record["guardrails.outcome"] for record in verdicts.attributes] == ["failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("check_input", "check_output"))
async def test_unbound_moderation_raises_state_missing(
    method: _Method,
    verdicts: _Verdicts,
) -> None:
    async with ctx.scope("test"):
        with pytest.raises(ContextStateMissing):
            await getattr(GuardrailsModeration, method)("x")

    assert verdicts.attributes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client",
    (
        lambda: OpenAI(api_key="test"),
        lambda: Mistral(api_key="test"),
        lambda: Bedrock(aws_region="eu-central-1"),
    ),
)
async def test_provider_clients_register_no_moderation(
    client: Callable[[], Disposable],
) -> None:
    async with ctx.scope("test", disposables=(client(),)):
        with pytest.raises(ContextStateMissing):
            await GuardrailsModeration.check_input("x")


@pytest.mark.parametrize(
    "missing",
    ("input_checking", "input_mode", "output_checking", "output_mode"),
)
def test_moderation_requires_every_argument(missing: str) -> None:
    arguments: dict[str, Any] = {
        "input_checking": _returning(_VIOLATING),
        "input_mode": "blocking",
        "output_checking": _returning(_VIOLATING),
        "output_mode": "recording",
    }
    del arguments[missing]

    with pytest.raises(TypeError):
        GuardrailsModeration(**arguments)

    assert not hasattr(moderation_state, "_no_moderation")
