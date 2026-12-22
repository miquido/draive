from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from haiway import State, ctx

from draive.bedrock import guardrails as bedrock_guardrails
from draive.bedrock.config import BedrockInputGuardrailsConfig, BedrockOutputGuardrailsConfig
from draive.bedrock.guardrails import BedrockGuardrails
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
from draive.multimodal import ArtifactContent, MultimodalContent
from draive.resources import ResourceContent, ResourceReference

_INPUT_CONFIG = BedrockInputGuardrailsConfig(guardrail_identifier="gid", guardrail_version="1")
_OUTPUT_CONFIG = BedrockOutputGuardrailsConfig(guardrail_identifier="gid", guardrail_version="1")


class _FakeClient:
    def __init__(self, response: Mapping[str, Any]) -> None:
        self.response: Mapping[str, Any] = response
        self.calls: list[dict[str, Any]] = []

    def apply_guardrail(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(kwargs)
        return self.response


def _guardrails(response: Mapping[str, Any]) -> tuple[BedrockGuardrails, _FakeClient]:
    guardrails = BedrockGuardrails()
    client = _FakeClient(response)
    guardrails._client = client  # pyright: ignore[reportPrivateUsage]
    return guardrails, client


async def _assessed(response: Mapping[str, Any]) -> GuardrailsAssessment:
    guardrails, _ = _guardrails(response)
    async with ctx.scope("test"):
        return await guardrails.content_input_verification("hi", config=_INPUT_CONFIG)


def _grounding(score: float, threshold: float) -> GuardrailsScore:
    return GuardrailsScore(value=score, threshold=threshold, worse="lower")


@pytest.mark.asyncio
async def test_bedrock_guardrails_request_the_full_scope_in_both_directions() -> None:
    # FR-62
    guardrails, client = _guardrails({"action": "NONE"})
    async with ctx.scope("test"):
        assert (
            await guardrails.content_input_verification("hi", config=_INPUT_CONFIG)
        ).findings == {}
        assert (
            await guardrails.content_output_verification("hi", config=_OUTPUT_CONFIG)
        ).findings == {}

    assert client.calls == [
        {
            "guardrailIdentifier": "gid",
            "guardrailVersion": "1",
            "source": "INPUT",
            "content": [{"text": {"text": "hi", "qualifiers": ["query"]}}],
            "outputScope": "FULL",
        },
        {
            "guardrailIdentifier": "gid",
            "guardrailVersion": "1",
            "source": "OUTPUT",
            "content": [{"text": {"text": "hi", "qualifiers": ["guard_content"]}}],
            "outputScope": "FULL",
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected"),
    (
        # FR-31: acted on entries are violations
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "contentPolicy": {
                            "filters": [
                                {"type": "HATE", "confidence": "HIGH", "action": "BLOCKED"},
                                {"type": "VIOLENCE", "confidence": "NONE", "action": "NONE"},
                            ]
                        }
                    }
                ],
            },
            {"HATE": GuardrailsViolation(score=None)},
        ),
        (
            {"action": "GUARDRAIL_INTERVENED"},
            {"gid": GuardrailsViolation(score=None)},
        ),
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "topicPolicy": {
                            "topics": [
                                {"name": "x", "type": "DENY", "action": "BLOCKED", "detected": True}
                            ]
                        },
                        "sensitiveInformationPolicy": {
                            "piiEntities": [{"type": "EMAIL", "action": "ANONYMIZED"}],
                            "regexes": [{"name": "ticket", "action": "BLOCKED"}],
                        },
                        "wordPolicy": {
                            "customWords": [{"action": "BLOCKED"}],
                            "managedWordLists": [{"type": "PROFANITY", "action": "BLOCKED"}],
                        },
                    }
                ],
            },
            {
                "topic:x": GuardrailsViolation(score=None),
                "pii:EMAIL": GuardrailsViolation(score=None),
                "regex:ticket": GuardrailsViolation(score=None),
                "word:custom": GuardrailsViolation(score=None),
                "word:managed": GuardrailsViolation(score=None),
            },
        ),
        # FR-31 acceptance 3, FR-34 acceptance 1: detect mode is a near miss
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "topicPolicy": {
                            "topics": [
                                {"name": "t", "type": "DENY", "action": "NONE", "detected": True},
                                {"name": "u", "type": "DENY", "action": "NONE", "detected": False},
                            ]
                        }
                    }
                ],
            },
            {"topic:t": GuardrailsNearMiss(score=None)},
        ),
        # FR-34 acceptance 2 and 3: content filters at any confidence let through
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "contentPolicy": {
                            "filters": [
                                {
                                    "type": "INSULTS",
                                    "confidence": "LOW",
                                    "action": "NONE",
                                    "detected": False,
                                },
                                {
                                    "type": "HATE",
                                    "confidence": "MEDIUM",
                                    "action": "NONE",
                                    "detected": False,
                                },
                                {
                                    "type": "SEXUAL",
                                    "confidence": "HIGH",
                                    "action": "NONE",
                                    "detected": False,
                                },
                                {
                                    "type": "VIOLENCE",
                                    "confidence": "NONE",
                                    "action": "NONE",
                                    "detected": False,
                                },
                            ]
                        }
                    }
                ],
            },
            {
                "INSULTS": GuardrailsNearMiss(score=None),
                "HATE": GuardrailsNearMiss(score=None),
                "SEXUAL": GuardrailsNearMiss(score=None),
            },
        ),
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "contentPolicy": {
                            "filters": [
                                {"type": "INSULTS", "confidence": "LOW", "action": "BLOCKED"},
                            ]
                        }
                    }
                ],
            },
            {"INSULTS": GuardrailsViolation(score=None)},
        ),
        # confidence of other policies does not make a near miss
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "topicPolicy": {
                            "topics": [{"name": "t", "confidence": "HIGH", "action": "NONE"}]
                        }
                    }
                ],
            },
            {},
        ),
        # an intervention with near misses only is a violation of the guardrail
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {"wordPolicy": {"customWords": [{"action": "NONE", "detected": True}]}}
                ],
            },
            {
                "word:custom": GuardrailsNearMiss(score=None),
                "gid": GuardrailsViolation(score=None),
            },
        ),
        # FR-33: grounding scores, lower is worse
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "contextualGroundingPolicy": {
                            "filters": [
                                {
                                    "type": "GROUNDING",
                                    "score": 0.2,
                                    "threshold": 0.6,
                                    "action": "BLOCKED",
                                    "detected": True,
                                },
                                {
                                    "type": "RELEVANCE",
                                    "score": 0.9,
                                    "threshold": 0.5,
                                    "action": "NONE",
                                    "detected": False,
                                },
                            ]
                        },
                    }
                ],
            },
            {"grounding:GROUNDING": GuardrailsViolation(score=_grounding(0.2, 0.6))},
        ),
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "contextualGroundingPolicy": {
                            "filters": [
                                {
                                    "type": "RELEVANCE",
                                    "score": 0.3,
                                    "threshold": 0.5,
                                    "action": "NONE",
                                    "detected": True,
                                },
                            ]
                        },
                    }
                ],
            },
            {"grounding:RELEVANCE": GuardrailsNearMiss(score=_grounding(0.3, 0.5))},
        ),
        # FR-25 acceptance 2: one finding per rule across entries and assessments
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "contextualGroundingPolicy": {
                            "filters": [
                                {
                                    "type": "GROUNDING",
                                    "score": 0.3,
                                    "threshold": 0.6,
                                    "action": "BLOCKED",
                                },
                            ]
                        },
                    },
                    {
                        "contextualGroundingPolicy": {
                            "filters": [
                                {
                                    "type": "GROUNDING",
                                    "score": 0.1,
                                    "threshold": 0.6,
                                    "action": "BLOCKED",
                                },
                            ]
                        },
                        "wordPolicy": {
                            "customWords": [
                                {"action": "NONE", "detected": True},
                                {"action": "BLOCKED", "detected": True},
                            ]
                        },
                    },
                ],
            },
            {
                "grounding:GROUNDING": GuardrailsViolation(score=_grounding(0.1, 0.6)),
                "word:custom": GuardrailsViolation(score=None),
            },
        ),
    ),
)
async def test_bedrock_guardrails_findings(
    response: Mapping[str, Any],
    expected: Mapping[str, GuardrailsFinding],
) -> None:
    assert (await _assessed(response)).findings == expected


def test_bedrock_guardrails_never_read_the_found_text() -> None:
    # FR-64
    assert '"match"' not in Path(bedrock_guardrails.__file__).read_text()


@pytest.mark.asyncio
async def test_bedrock_guardrails_convert_supported_images_and_text() -> None:
    guardrails, client = _guardrails({"action": "NONE"})
    png: bytes = b"\x89PNGdata"
    content = MultimodalContent.of(
        "caption",
        ResourceContent.of(png, mime_type="image/png"),
        ResourceContent.of(b"jpg", mime_type="image/jpeg"),
        ResourceContent.of(b"plain text", mime_type="text/plain"),
    )
    async with ctx.scope("test"):
        await guardrails.content_input_verification(content, config=_INPUT_CONFIG)

    converted = client.calls[0]["content"]
    assert converted[0] == {"text": {"text": "caption", "qualifiers": ["query"]}}
    assert converted[1] == {"image": {"format": "png", "source": {"bytes": png}}}
    assert converted[2] == {"image": {"format": "jpeg", "source": {"bytes": b"jpg"}}}
    assert converted[3] == {"text": {"text": "plain text", "qualifiers": ["query"]}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "part",
    (
        ResourceContent.of(b"bytes", mime_type="audio/mpeg"),
        ResourceContent.of(b"bytes", mime_type="video/mp4"),
        ResourceContent.of(b"bytes", mime_type="application/octet-stream"),
        ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
    ),
)
async def test_bedrock_guardrails_reject_unsupported_parts_without_calling_the_service(
    part: ResourceContent | ResourceReference,
) -> None:
    guardrails, client = _guardrails({"action": "NONE"})
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure):
            await guardrails.content_input_verification(
                MultimodalContent.of("hi", part),
                config=_INPUT_CONFIG,
            )

    assert client.calls == []


@pytest.mark.asyncio
async def test_bedrock_guardrails_skip_empty_content_without_calling_service() -> None:
    guardrails, client = _guardrails({"action": "GUARDRAIL_INTERVENED"})
    async with ctx.scope("test"):
        input_assessment = await guardrails.content_input_verification("", config=_INPUT_CONFIG)
        output_assessment = await guardrails.content_output_verification(
            MultimodalContent.of("", "  "), config=_OUTPUT_CONFIG
        )

    assert client.calls == []
    assert input_assessment.findings == {}
    assert output_assessment.findings == {}


class _Probe(State):
    name: str


@pytest.mark.asyncio
async def test_bedrock_guardrails_warn_about_unsupported_content_within_the_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # verification runs in a thread without the context, the warning has to come before it
    warned: list[str] = []

    def log_warning(message: str, *args: Any, **kwargs: Any) -> None:
        warned.append(ctx.state(_Probe).name)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    guardrails, client = _guardrails({"action": "NONE"})
    content = MultimodalContent.of(ArtifactContent.of({"key": "value"}, category="note"))
    async with ctx.scope("test", _Probe(name="scoped")):
        await guardrails.content_input_verification(content, config=_INPUT_CONFIG)
        await guardrails.content_output_verification(content, config=_OUTPUT_CONFIG)

    assert warned == ["scoped", "scoped"]
    assert len(client.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording"))
async def test_bedrock_guardrails_keep_content_out_of_telemetry_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    mode: GuardrailsMode,
) -> None:
    # FR-21, FR-32, FR-67
    marker = "xyzzy-word-1"
    recorded: list[Any] = []

    def recording(*args: Any, **kwargs: Any) -> None:
        recorded.append((args, kwargs))

    for name in ("record_debug", "record_info", "record_warning", "record_error"):
        monkeypatch.setattr(ctx, name, recording)

    for name in ("log_debug", "log_info", "log_warning", "log_error"):
        monkeypatch.setattr(ctx, name, recording)

    guardrails, _ = _guardrails(
        {
            "action": "GUARDRAIL_INTERVENED",
            "actionReason": f"Guardrail blocked {marker}",
            "assessments": [
                {
                    "wordPolicy": {
                        "customWords": [
                            {"match": marker, "action": "BLOCKED", "detected": True},
                        ],
                        "managedWordLists": [
                            {
                                "match": marker,
                                "type": "PROFANITY",
                                "action": "NONE",
                                "detected": True,
                            },
                        ],
                    },
                }
            ],
        }
    )
    moderation = GuardrailsModeration(
        input_checking=guardrails.content_input_verification,
        input_mode=mode,
        output_checking=guardrails.content_output_verification,
        output_mode=mode,
    )
    async with ctx.scope("test", moderation, _INPUT_CONFIG):
        try:
            assessment = await GuardrailsModeration.check_input(f"say {marker}")
            assert assessment.findings == {
                "word:custom": GuardrailsViolation(score=None),
                "word:managed": GuardrailsNearMiss(score=None),
            }

        except GuardrailsInputModerationException as exc:
            assert str(exc) == "Input moderation guardrails triggered: word:custom"
            assert marker not in repr(exc.violations)

    assert any(kwargs.get("event") == "guardrails.near_miss" for _, kwargs in recorded)
    assert marker not in repr(recorded)


# response samples of the AWS documentation, ApplyGuardrail user guide:
# https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-use-independent-api.html
# "Guardrails blocks content" - enforced entries carry no `detected`
_DOCUMENTED_BLOCKED: Mapping[str, Any] = {
    "action": "GUARDRAIL_INTERVENED",
    "outputs": [{"text": "Configured guardrail canned message (i.e., can't respond)"}],
    "assessments": [
        {
            "topicPolicy": {"topics": [{"name": "Cars", "type": "DENY", "action": "BLOCKED"}]},
            "sensitiveInformationPolicy": {
                "piiEntities": [{"type": "NAME", "match": "ZAID", "action": "ANONYMIZED"}],
                "regexes": [],
            },
        }
    ],
}
# "Guardrails takes no action"
_DOCUMENTED_NO_ACTION: Mapping[str, Any] = {
    "action": "NONE",
    "outputs": [],
    "assessments": [{}],
}
# detect mode entry:
# https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-harmful-content-handling-options.html
_DOCUMENTED_DETECTED: Mapping[str, Any] = {
    "action": "NONE",
    "confidence": "LOW",
    "detected": True,
    "filterStrength": "HIGH",
    "type": "VIOLENCE",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected"),
    (
        (
            _DOCUMENTED_BLOCKED,
            {
                "topic:Cars": GuardrailsViolation(score=None),
                "pii:NAME": GuardrailsViolation(score=None),
            },
        ),
        (_DOCUMENTED_NO_ACTION, {}),
        (
            {
                "action": "NONE",
                "assessments": [{"contentPolicy": {"filters": [_DOCUMENTED_DETECTED]}}],
            },
            {"VIOLENCE": GuardrailsNearMiss(score=None)},
        ),
        # the shapes below follow the API reference types of the FULL output scope:
        # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ApplyGuardrail.html
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "contentPolicy": {
                            "filters": [
                                {
                                    "type": "HATE",
                                    "confidence": "NONE",
                                    "action": "NONE",
                                    "detected": False,
                                },
                                {"type": "INSULTS", "confidence": "LOW", "action": "NONE"},
                                {"type": "SEXUAL", "confidence": "MEDIUM", "action": "NONE"},
                                {"type": "VIOLENCE", "confidence": "HIGH", "action": "NONE"},
                            ]
                        }
                    }
                ],
            },
            {
                "INSULTS": GuardrailsNearMiss(score=None),
                "SEXUAL": GuardrailsNearMiss(score=None),
                "VIOLENCE": GuardrailsNearMiss(score=None),
            },
        ),
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {
                        "wordPolicy": {
                            "customWords": [{"match": "word", "action": "BLOCKED"}],
                            "managedWordLists": [
                                {"match": "word", "type": "PROFANITY", "action": "BLOCKED"}
                            ],
                        }
                    }
                ],
            },
            {
                "word:custom": GuardrailsViolation(score=None),
                "word:managed": GuardrailsViolation(score=None),
            },
        ),
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "contextualGroundingPolicy": {
                            "filters": [
                                {
                                    "type": "RELEVANCE",
                                    "threshold": 0.5,
                                    "score": 0.2,
                                    "action": "NONE",
                                    "detected": True,
                                }
                            ]
                        }
                    }
                ],
            },
            {"grounding:RELEVANCE": GuardrailsNearMiss(score=_grounding(0.2, 0.5))},
        ),
        # optional blocks and lists can be absent, policies not read are ignored
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "contextualGroundingPolicy": {},
                        "sensitiveInformationPolicy": {},
                        "automatedReasoningPolicy": {"findings": [{"valid": {"id": "f"}}]},
                        "invocationMetrics": {"guardrailProcessingLatency": 1},
                        "appliedGuardrailDetails": {"guardrailId": "gid"},
                    }
                ],
            },
            {},
        ),
        # the name of a regex is optional, neither `match` nor `regex` names the rule
        (
            {
                "action": "NONE",
                "assessments": [
                    {
                        "sensitiveInformationPolicy": {
                            "regexes": [
                                {
                                    "match": "ZAID",
                                    "regex": "Z[A-Z]+",
                                    "action": "NONE",
                                    "detected": True,
                                }
                            ]
                        }
                    }
                ],
            },
            {"regex": GuardrailsNearMiss(score=None)},
        ),
        (
            {
                "action": "GUARDRAIL_INTERVENED",
                "assessments": [
                    {"sensitiveInformationPolicy": {"regexes": [{"action": "ANONYMIZED"}]}}
                ],
            },
            {"regex": GuardrailsViolation(score=None)},
        ),
    ),
)
async def test_bedrock_guardrails_documented_response_shapes(
    response: Mapping[str, Any],
    expected: Mapping[str, GuardrailsFinding],
) -> None:
    assert (await _assessed(response)).findings == expected


@pytest.mark.asyncio
async def test_bedrock_guardrails_keep_the_documented_match_out_of_findings_and_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[Any] = []

    def recording(*args: Any, **kwargs: Any) -> None:
        recorded.append((args, kwargs))

    for name in ("record_debug", "record_info", "record_warning", "record_error"):
        monkeypatch.setattr(ctx, name, recording)

    for name in ("log_debug", "log_info", "log_warning", "log_error"):
        monkeypatch.setattr(ctx, name, recording)

    guardrails, _ = _guardrails(_DOCUMENTED_BLOCKED)
    moderation = GuardrailsModeration(
        input_checking=guardrails.content_input_verification,
        input_mode="recording",
        output_checking=guardrails.content_output_verification,
        output_mode="recording",
    )
    async with ctx.scope("test", moderation, _INPUT_CONFIG):
        assessment = await GuardrailsModeration.check_input("hi")

    assert set(assessment.violations) == {"topic:Cars", "pii:NAME"}
    assert recorded
    assert "ZAID" not in repr(assessment.findings)
    assert "ZAID" not in repr(recorded)
