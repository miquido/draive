from collections.abc import Callable, Sequence
from typing import Any

import pytest
from haiway import ContextStateMissing, ctx

from draive.evaluation import (
    EvaluatorResult,
    PreparedEvaluator,
    PreparedEvaluatorScenario,
    evaluator,
    evaluator_scenario,
)
from draive.guardrails import (
    GuardrailsFailure,
    GuardrailsQualityException,
    GuardrailsQualityVerification,
)
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsMode,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.multimodal import MultimodalContent


@evaluator(name="broken", threshold="perfect")
async def broken_evaluator(value: MultimodalContent) -> float:
    raise RuntimeError("judge unavailable")


@evaluator(name="strict", threshold="perfect")
async def strict_evaluator(value: MultimodalContent) -> float:
    return 0.1


@evaluator(name="relevance", threshold=0.5)
async def relevance_evaluator(value: MultimodalContent) -> float:
    return 0.4


def scenario(
    *results: tuple[str, float],
) -> PreparedEvaluatorScenario[MultimodalContent]:
    @evaluator_scenario(name="s")
    async def definition(value: MultimodalContent) -> Sequence[EvaluatorResult]:
        return [EvaluatorResult.of(name, score=score, threshold=0.5) for name, score in results]

    return definition.prepared()


def violation(score: float) -> GuardrailsViolation:
    return GuardrailsViolation(score=GuardrailsScore(value=score, threshold=0.5, worse="lower"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("results", "findings"),
    (
        ((("a", 0.4), ("b", 0.9)), {"a": violation(0.4)}),
        ((), {"s": GuardrailsViolation(score=None)}),
        ((("a", 0.3), ("a", 0.1), ("a", 0.2)), {"a": violation(0.1)}),
        ((("a", 0.51),), {}),
    ),
    ids=("failing_result", "empty_scenario", "repeated_evaluator", "no_near_miss"),
)
async def test_scenario_findings(
    results: Sequence[tuple[str, float]],
    findings: dict[str, GuardrailsViolation],
) -> None:
    verification = GuardrailsQualityVerification.of(scenario(*results), mode="recording")
    async with ctx.scope("test"):
        assessment = await verification.verify("text")

    assert assessment.findings == findings


@pytest.mark.asyncio
async def test_recording_returns_backend_assessment() -> None:
    expected = GuardrailsAssessment(findings={"rule": GuardrailsViolation(score=None)})

    async def verifying(
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment:
        return expected

    async with ctx.scope(
        "test",
        GuardrailsQualityVerification(verifying=verifying, mode="recording"),
    ):
        assert await GuardrailsQualityVerification.verify("text") is expected


@pytest.mark.asyncio
async def test_blocking_raises_with_violations_and_report() -> None:
    @evaluator(name="weak", threshold=0.5)
    async def weak_evaluator(value: MultimodalContent) -> float:
        return 0.4

    verification = GuardrailsQualityVerification.of(
        scenario(("b", 0.4), ("a", 0.4)),
        mode="blocking",
    )
    single = GuardrailsQualityVerification.of(weak_evaluator.prepared(), mode="blocking")
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsQualityException) as of_scenario:
            await verification.verify("secret")

        with pytest.raises(GuardrailsQualityException) as of_evaluator:
            await single.verify("secret")

    assert str(of_scenario.value) == "Quality guardrails triggered: a, b"
    assert of_scenario.value.violations == {"a": violation(0.4), "b": violation(0.4)}
    assert of_scenario.value.content == MultimodalContent.of("secret")
    assert not hasattr(of_scenario.value, "reason")
    assert of_evaluator.value.meta["performance"] == 80.0
    assert isinstance(of_evaluator.value.meta["report"], str)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
@pytest.mark.parametrize(
    "prepared",
    (
        broken_evaluator.prepared(),
        # passes by score, yet its result carries the error
        broken_evaluator.with_threshold(0.0).prepared(),
    ),
    ids=("failing", "passing"),
)
async def test_evaluator_error_is_a_failure(
    prepared: PreparedEvaluator[MultimodalContent],
    mode: GuardrailsMode,
) -> None:
    verification = GuardrailsQualityVerification.of(prepared, mode=mode)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as failure:
            await verification.verify("text")

    assert str(failure.value) == "Quality guardrails failed: RuntimeError"
    assert str(failure.value.cause) == "judge unavailable"


@pytest.mark.parametrize(
    ("construct", "arguments"),
    (
        (GuardrailsQualityVerification.of, (strict_evaluator.prepared(),)),
        (GuardrailsQualityVerification, ()),
    ),
    ids=("mode", "verifier"),
)
def test_mode_and_verifier_are_required(
    construct: Callable[..., object],
    arguments: Sequence[object],
) -> None:
    with pytest.raises(TypeError):
        construct(*arguments)


@pytest.mark.asyncio
async def test_unbound_verification_raises() -> None:
    async with ctx.scope("test"):
        with pytest.raises(ContextStateMissing):
            await GuardrailsQualityVerification.verify("text")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_telemetry_and_logs_hold_no_content(
    mode: GuardrailsMode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[str] = []

    def record(*args: Any, **kwargs: Any) -> None:
        recorded.append(repr((args, kwargs)))

    for name in (
        "record_debug",
        "record_info",
        "record_warning",
        "record_error",
        "log_debug",
        "log_info",
        "log_warning",
        "log_error",
    ):
        monkeypatch.setattr(ctx, name, record)

    verification = GuardrailsQualityVerification.of(relevance_evaluator.prepared(), mode=mode)
    async with ctx.scope("test"):
        try:
            await verification.verify("xyzzy-quality-1")

        except GuardrailsQualityException:
            assert mode == "blocking"

    assert any("guardrails.violation" in entry for entry in recorded)
    assert not any("xyzzy-quality-1" in entry or "<evaluator" in entry for entry in recorded)
