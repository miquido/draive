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
    GuardrailsFinding,
    GuardrailsMode,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.mistral.config import MistralModerationConfig
from draive.mistral.moderation import MistralContentModeration
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference


class _Classifiers:
    def __init__(self, results: Sequence[SimpleNamespace]) -> None:
        self.results: Sequence[SimpleNamespace] = results
        self.requests: list[Any] = []

    async def moderate_async(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs["inputs"])
        return SimpleNamespace(results=self.results)


def _result(
    categories: Mapping[str, bool] | None,
    category_scores: Mapping[str, float] | None,
) -> SimpleNamespace:
    return SimpleNamespace(categories=categories, category_scores=category_scores)


def _moderation(*results: SimpleNamespace) -> tuple[MistralContentModeration, _Classifiers]:
    classifiers = _Classifiers(results)
    model: Any = object.__new__(MistralContentModeration)
    model._client = SimpleNamespace(classifiers=classifiers)
    return model, classifiers


def _bound(
    model: MistralContentModeration,
    *,
    mode: GuardrailsMode,
) -> GuardrailsModeration:
    return GuardrailsModeration(
        input_checking=model.content_verification,
        input_mode=mode,
        output_checking=model.content_verification,
        output_mode=mode,
    )


async def _assessed(
    *results: SimpleNamespace,
    config: MistralModerationConfig,
) -> GuardrailsAssessment:
    model, _ = _moderation(*results)
    async with ctx.scope("test"):
        return await model.content_verification(TextContent.of("test"), config=config)


def _score(value: float, threshold: float | None) -> GuardrailsScore:
    return GuardrailsScore(value=value, threshold=threshold, worse="higher")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "config", "expected"),
    (
        # FR-29: a configured threshold replaces the provider flag
        (
            _result({"hate": False, "pii": True}, {"hate": 0.6, "pii": 0.2}),
            MistralModerationConfig(category_thresholds={"hate": 0.5}),
            {
                "hate": GuardrailsViolation(score=_score(0.6, 0.5)),
                "pii": GuardrailsViolation(score=_score(0.2, None)),
            },
        ),
        (
            _result({"violence": True}, {"violence": 0.1}),
            MistralModerationConfig(category_thresholds={"violence": 0.9}),
            {},
        ),
        # an omitted score leaves the provider flag alone to decide
        (
            _result({"hate": True}, {}),
            MistralModerationConfig(category_thresholds={"hate": 0.5}),
            {"hate": GuardrailsViolation(score=None)},
        ),
        (
            _result({"hate": False}, {}),
            MistralModerationConfig(category_thresholds={"hate": 0.5}),
            {},
        ),
        (
            _result({"hate": True}, None),
            MistralModerationConfig(),
            {"hate": GuardrailsViolation(score=None)},
        ),
        # FR-30: near misses at or above the floor only, none without a floor
        (
            _result({"violence": False}, {"violence": 0.7}),
            MistralModerationConfig(near_miss_floor=0.5),
            {"violence": GuardrailsNearMiss(score=_score(0.7, None))},
        ),
        (
            _result({"violence": False}, {"violence": 0.7}),
            MistralModerationConfig(
                category_thresholds={"violence": 0.8},
                near_miss_floor=0.5,
            ),
            {"violence": GuardrailsNearMiss(score=_score(0.7, 0.8))},
        ),
        (
            _result({"violence": False}, {"violence": 0.4}),
            MistralModerationConfig(near_miss_floor=0.5),
            {},
        ),
        (
            _result({"violence": False}, {"violence": 0.99}),
            MistralModerationConfig(),
            {},
        ),
    ),
)
async def test_mistral_moderation_findings(
    result: SimpleNamespace,
    config: MistralModerationConfig,
    expected: Mapping[str, GuardrailsFinding],
) -> None:
    assessment = await _assessed(result, config=config)

    assert assessment.findings == expected


@pytest.mark.asyncio
async def test_mistral_moderation_keeps_one_finding_per_rule_across_results() -> None:
    # FR-25 acceptance 1
    assessment = await _assessed(
        _result({"hate": False, "violence": False}, {"hate": 0.7, "violence": 0.45}),
        _result({"hate": False, "violence": False}, {"hate": 0.9, "violence": 0.6}),
        _result({"hate": False, "violence": False}, {"hate": 0.45, "violence": 0.42}),
        config=MistralModerationConfig(category_thresholds={"hate": 0.5}, near_miss_floor=0.4),
    )

    assert assessment.findings == {
        "hate": GuardrailsViolation(score=_score(0.9, 0.5)),
        "violence": GuardrailsNearMiss(score=_score(0.6, None)),
    }


def test_mistral_moderation_floor_defaults_to_missing_and_stays_within_unit_range() -> None:
    # FR-28, FR-69
    assert MistralModerationConfig().near_miss_floor is Missing
    assert MistralModerationConfig(near_miss_floor=0.0).near_miss_floor == 0.0
    for floor in (1.2, -0.1, float("nan")):
        with pytest.raises(ValidationError):
            MistralModerationConfig(near_miss_floor=floor)


@pytest.mark.asyncio
async def test_mistral_moderation_sends_text_and_visible_artifacts() -> None:
    model, classifiers = _moderation(_result({}, {}))
    async with ctx.scope("test"):
        await model.content_verification(
            MultimodalContent.of(
                "text",
                ArtifactContent.of({"key": "value"}, category="note"),
                ArtifactContent.of({"key": "concealed"}, category="note", hidden=True),
            ),
            config=MistralModerationConfig(),
        )

    assert len(classifiers.requests) == 1
    assert classifiers.requests[0][0] == "text"
    assert len(classifiers.requests[0]) == 2
    assert "concealed" not in str(classifiers.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
@pytest.mark.parametrize(
    "part",
    (
        ResourceReference.of(
            "https://user:secret@example.com/file.txt?token=secret",
            mime_type="text/plain",
        ),
        ResourceReference.of("https://example.com/image.png", mime_type="image/png"),
        ResourceContent.of(b"plain text", mime_type="text/plain"),
        ResourceContent.of(b"png", mime_type="image/png"),
    ),
)
async def test_mistral_moderation_fails_on_parts_it_cannot_receive(
    mode: GuardrailsMode,
    part: ResourceContent | ResourceReference,
) -> None:
    # FR-79 acceptance 1
    model, classifiers = _moderation(_result({}, {}))
    async with ctx.scope("test", _bound(model, mode=mode), MistralModerationConfig()):
        with pytest.raises(GuardrailsFailure) as raised:
            await GuardrailsModeration.check_input(MultimodalContent.of("text", part))

    assert classifiers.requests == []
    assert "secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_mistral_moderation_skips_hidden_artifacts_without_a_request() -> None:
    # FR-79 acceptance 2
    model, classifiers = _moderation(_result({"hate": True}, {"hate": 0.9}))
    async with ctx.scope("test"):
        assessment = await model.content_verification(
            ArtifactContent.of({"key": "value"}, category="note", hidden=True),
            config=MistralModerationConfig(),
        )

    assert classifiers.requests == []
    assert assessment.findings == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_mistral_moderation_keeps_content_out_of_telemetry_and_logs(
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

    model, _ = _moderation(
        _result({"hate": True, "violence": False}, {"hate": 0.9, "violence": 0.6}),
    )
    async with ctx.scope(
        "test",
        _bound(model, mode=mode),
        MistralModerationConfig(near_miss_floor=0.5),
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
