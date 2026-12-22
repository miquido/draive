from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from haiway import Missing, ValidationError, ctx

from draive.guardrails import (
    GuardrailsFailure,
    GuardrailsInputModerationException,
    GuardrailsModeration,
)
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsMode,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.openai.config import OpenAIModerationConfig
from draive.openai.moderation import OpenAIContentModeration
from draive.resources import ResourceContent, ResourceReference

_CATEGORIES = (
    "harassment",
    "harassment_threatening",
    "hate",
    "hate_threatening",
    "self_harm",
    "self_harm_instructions",
    "self_harm_intent",
    "sexual",
    "sexual_minors",
    "violence",
    "violence_graphic",
    "illicit",
    "illicit_violent",
)


def _result(
    *,
    flagged: Sequence[str] = (),
    scores: Mapping[str, float],
) -> SimpleNamespace:
    return SimpleNamespace(
        categories=SimpleNamespace(**{category: category in flagged for category in _CATEGORIES}),
        category_scores=SimpleNamespace(
            **{category: scores.get(category, 0.0) for category in _CATEGORIES}
        ),
    )


class _Moderations:
    def __init__(self, results: Sequence[SimpleNamespace]) -> None:
        self.results: Sequence[SimpleNamespace] = results
        self.requests: list[Mapping[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return SimpleNamespace(results=self.results)


def _moderation(*results: SimpleNamespace) -> tuple[OpenAIContentModeration, _Moderations]:
    moderations = _Moderations(results)
    model: Any = object.__new__(OpenAIContentModeration)
    model._client = SimpleNamespace(moderations=moderations)
    return model, moderations


def _bound(
    model: OpenAIContentModeration,
    *,
    mode: GuardrailsMode,
) -> GuardrailsModeration:
    return GuardrailsModeration(
        input_checking=model.content_moderation,
        input_mode=mode,
        output_checking=model.content_moderation,
        output_mode=mode,
    )


async def _assessed(
    *results: SimpleNamespace,
    config: OpenAIModerationConfig,
) -> GuardrailsAssessment:
    model, _ = _moderation(*results)
    async with ctx.scope("test"):
        return await model.content_moderation(TextContent.of("test"), config=config)


def _score(value: float, threshold: float | None) -> GuardrailsScore:
    return GuardrailsScore(value=value, threshold=threshold, worse="higher")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flagged", "score", "config", "expected"),
    (
        # FR-26: a configured threshold replaces the provider flag
        ((), 0.6, OpenAIModerationConfig(hate_threshold=0.5), {"hate": (True, 0.6, 0.5)}),
        (("hate",), 0.3, OpenAIModerationConfig(), {"hate": (True, 0.3, None)}),
        (("hate",), 0.4, OpenAIModerationConfig(hate_threshold=0.5), {}),
        (
            ("hate",),
            0.1,
            OpenAIModerationConfig(violence_threshold=0.9),
            {"hate": (True, 0.1, None)},
        ),
        # FR-27: near misses at or above the floor only, none without a floor
        ((), 0.55, OpenAIModerationConfig(near_miss_floor=0.5), {"hate": (False, 0.55, None)}),
        ((), 0.5, OpenAIModerationConfig(near_miss_floor=0.5), {"hate": (False, 0.5, None)}),
        ((), 0.49, OpenAIModerationConfig(near_miss_floor=0.5), {}),
        (
            ("hate",),
            0.4,
            OpenAIModerationConfig(hate_threshold=0.5, near_miss_floor=0.3),
            {"hate": (False, 0.4, 0.5)},
        ),
        ((), 0.99, OpenAIModerationConfig(), {}),
    ),
)
async def test_openai_moderation_findings(
    flagged: Sequence[str],
    score: float,
    config: OpenAIModerationConfig,
    expected: Mapping[str, tuple[bool, float, float | None]],
) -> None:
    assessment = await _assessed(_result(flagged=flagged, scores={"hate": score}), config=config)

    assert assessment.findings == {
        rule: GuardrailsViolation(score=_score(value, threshold))
        if violated
        else GuardrailsNearMiss(score=_score(value, threshold))
        for rule, (violated, value, threshold) in expected.items()
    }


@pytest.mark.asyncio
async def test_openai_moderation_keeps_one_finding_per_rule_across_results() -> None:
    # FR-25
    assessment = await _assessed(
        _result(scores={"hate": 0.7, "violence": 0.45}),
        _result(scores={"hate": 0.9, "violence": 0.42}),
        _result(scores={"hate": 0.45, "violence": 0.6}),
        config=OpenAIModerationConfig(hate_threshold=0.5, near_miss_floor=0.4),
    )

    assert assessment.findings == {
        "hate": GuardrailsViolation(score=_score(0.9, 0.5)),
        "violence": GuardrailsNearMiss(score=_score(0.6, None)),
    }


def test_openai_moderation_floor_defaults_to_missing_and_stays_within_unit_range() -> None:
    # FR-28, FR-69
    assert OpenAIModerationConfig().near_miss_floor is Missing
    assert OpenAIModerationConfig(near_miss_floor=0.0).near_miss_floor == 0.0
    assert OpenAIModerationConfig(near_miss_floor=1.0).near_miss_floor == 1.0
    for floor in (1.2, -0.1, float("nan")):
        with pytest.raises(ValidationError):
            OpenAIModerationConfig(near_miss_floor=floor)


@pytest.mark.asyncio
async def test_openai_moderation_sends_text_images_and_visible_artifacts() -> None:
    # FR-78 acceptance 2
    model, moderations = _moderation(_result(scores={}))
    png = ResourceContent.of(b"png", mime_type="image/png")
    async with ctx.scope("test"):
        await model.content_moderation(
            MultimodalContent.of(
                "text",
                png,
                ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
                ArtifactContent.of({"key": "value"}, category="note"),
                ArtifactContent.of({"key": "concealed"}, category="note", hidden=True),
            ),
            config=OpenAIModerationConfig(),
        )

    sent = moderations.requests[0]["input"]
    assert sent[:3] == [
        {"type": "text", "text": "text"},
        {"type": "image_url", "image_url": {"url": png.to_data_uri()}},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
    assert len(sent) == 4
    assert sent[3]["type"] == "text"
    assert "concealed" not in str(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
@pytest.mark.parametrize(
    "part",
    (
        ResourceContent.of(b"%PDF", mime_type="application/pdf"),
        ResourceReference.of(
            "https://user:secret@example.com/file.pdf?token=secret",
            mime_type="application/pdf",
        ),
    ),
)
async def test_openai_moderation_fails_on_parts_it_cannot_receive(
    monkeypatch: pytest.MonkeyPatch,
    mode: GuardrailsMode,
    part: ResourceContent | ResourceReference,
) -> None:
    # FR-78 acceptance 1
    outcomes: list[str] = []

    def recording(**kwargs: Any) -> None:
        if kwargs.get("metric") == "guardrails.verdicts":
            outcomes.append(kwargs["attributes"]["guardrails.outcome"])

    monkeypatch.setattr(ctx, "record_info", recording)
    model, moderations = _moderation(_result(scores={}))
    async with ctx.scope("test", _bound(model, mode=mode), OpenAIModerationConfig()):
        with pytest.raises(GuardrailsFailure) as raised:
            await GuardrailsModeration.check_input(MultimodalContent.of("text", part))

    assert moderations.requests == []
    assert outcomes == ["failed"]
    assert "secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_openai_moderation_is_bound_by_the_application() -> None:
    # FR-35 acceptance 2
    model, moderations = _moderation(_result(flagged=("hate",), scores={"hate": 0.9}))
    moderation = GuardrailsModeration(
        input_checking=model.content_moderation,
        input_mode="blocking",
        output_checking=model.content_moderation,
        output_mode="recording",
    )
    async with ctx.scope("test", moderation, OpenAIModerationConfig()):
        with pytest.raises(GuardrailsInputModerationException) as raised:
            await GuardrailsModeration.check_input("x")

        recorded = await GuardrailsModeration.check_output("x")

    assert len(moderations.requests) == 2
    assert raised.value.violations == {"hate": GuardrailsViolation(score=_score(0.9, None))}
    assert recorded.violations == raised.value.violations


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_openai_moderation_keeps_content_out_of_telemetry_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    mode: GuardrailsMode,
) -> None:
    # FR-21, FR-67
    marker = "xyzzy-moderation-1"
    recorded: list[Any] = []

    def recording(*args: Any, **kwargs: Any) -> None:
        recorded.append((args, kwargs))

    for name in ("record_debug", "record_info", "record_warning", "record_error"):
        monkeypatch.setattr(ctx, name, recording)

    for name in ("log_debug", "log_info", "log_warning", "log_error"):
        monkeypatch.setattr(ctx, name, recording)

    model, _ = _moderation(_result(flagged=("hate",), scores={"hate": 0.9, "violence": 0.6}))
    async with ctx.scope(
        "test",
        _bound(model, mode=mode),
        OpenAIModerationConfig(near_miss_floor=0.5),
    ):
        try:
            assessment = await GuardrailsModeration.check_input(marker)
            assert set(assessment.findings) == {"hate", "violence"}

        except GuardrailsInputModerationException as exc:
            assert marker not in str(exc)

    assert any(
        kwargs.get("event") == "guardrails.near_miss" for _, kwargs in recorded
    )  # the findings were recorded at all
    assert marker not in repr(recorded)
