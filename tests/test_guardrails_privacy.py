import asyncio
import inspect
import random
import sys
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest
from haiway import ContextStateMissing, Meta, ctx

import draive
from draive.guardrails import (
    GuardrailsFailure,
    GuardrailsPrivacy,
    GuardrailsPrivacyException,
    guardrails_regex_pii_detector,
)
from draive.guardrails._normalization import NormalizedText
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsException,
    GuardrailsNearMiss,
    GuardrailsRedactingMode,
    GuardrailsRedaction,
    GuardrailsRestoring,
    GuardrailsViolation,
)
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference

_DETECTOR = guardrails_regex_pii_detector()


async def _detected(content: str | MultimodalContent, **extra: Any) -> GuardrailsRedaction:
    result = await _DETECTOR(MultimodalContent.of(content), **extra)
    assert isinstance(result, GuardrailsRedaction)
    return result


async def _findings(text: str) -> Mapping[str, type]:
    result = await _detected(text)
    return {rule: type(finding) for rule, finding in result.assessment.findings.items()}


async def _restore(content: MultimodalContent, /) -> MultimodalContent:
    return MultimodalContent.of("restored")


_VIOLATION = GuardrailsAssessment(
    findings={"pii:email": GuardrailsViolation(score=None)},
    meta=Meta.of({"source": "unit"}),
)


async def _fake_redacting(content: MultimodalContent, /, **extra: Any) -> GuardrailsRedaction:
    return GuardrailsRedaction(
        content=MultimodalContent.of("[EMAIL_1]"),
        assessment=_VIOLATION,
        restore=_restore,
    )


_DOWN = GuardrailsFailure("provider down", cause=RuntimeError("network"))


async def _failing(content: MultimodalContent, /, **extra: Any) -> GuardrailsRedaction:
    raise _DOWN


class _Telemetry:
    def __init__(self) -> None:
        self.records: list[tuple[str, Mapping[str, Any]]] = []
        self.logs: list[tuple[str, Sequence[Any], Mapping[str, Any]]] = []

    def recording(self, level: str) -> Callable[..., None]:
        def record(**kwargs: Any) -> None:
            self.records.append((level, kwargs))

        return record

    def logging(self, level: str) -> Callable[..., None]:
        def log(*args: Any, **kwargs: Any) -> None:
            self.logs.append((level, args, kwargs))

        return log

    def outcomes(self) -> list[str]:
        return [
            record["attributes"]["guardrails.outcome"]
            for _, record in self.records
            if record.get("metric") == "guardrails.verdicts"
        ]


@pytest.fixture
def telemetry(monkeypatch: pytest.MonkeyPatch) -> _Telemetry:
    telemetry = _Telemetry()
    for level in ("debug", "info", "warning", "error"):
        monkeypatch.setattr(ctx, f"record_{level}", telemetry.recording(level))
        monkeypatch.setattr(ctx, f"log_{level}", telemetry.logging(level))

    return telemetry


# State


def test_privacy_requires_mode_and_detector() -> None:
    parameters = inspect.signature(GuardrailsPrivacy.__init__).parameters

    assert list(parameters) == ["self", "mode", "detecting"]
    assert all(
        parameters[name].default is inspect.Parameter.empty for name in ("mode", "detecting")
    )
    assert GuardrailsPrivacy(mode="redacting", detecting=_DETECTOR).mode == "redacting"
    missing: dict[str, Any] = {"mode": "redacting"}
    with pytest.raises(TypeError):
        GuardrailsPrivacy(**missing)

    missing = {"detecting": _DETECTOR}
    with pytest.raises(TypeError):
        GuardrailsPrivacy(**missing)


def test_privacy_replaces_anonymization_exports() -> None:
    for removed in (
        "GuardrailsAnonymization",
        "GuardrailsAnonymizedContent",
        "GuardrailsContentAnonymizing",
        "GuardrailsContentDeanonymizing",
    ):
        assert not hasattr(draive, removed)

    assert draive.GuardrailsPrivacy is GuardrailsPrivacy
    assert draive.GuardrailsPrivacyException is GuardrailsPrivacyException
    assert draive.guardrails_regex_pii_detector is guardrails_regex_pii_detector
    assert issubclass(GuardrailsPrivacyException, GuardrailsException)
    assert "mode" not in inspect.signature(GuardrailsPrivacy.protect).parameters


@pytest.mark.asyncio
async def test_privacy_unbound_raises_context_state_missing(telemetry: _Telemetry) -> None:
    async with ctx.scope("test"):
        with pytest.raises(ContextStateMissing):
            await GuardrailsPrivacy.protect("a@b.example")

    assert telemetry.outcomes() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording", "redacting"))
async def test_privacy_detector_failure_stays_a_failure(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
) -> None:
    async with ctx.scope("test", GuardrailsPrivacy(mode=mode, detecting=_failing)):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await GuardrailsPrivacy.protect("hello")

    assert exc_info.value is _DOWN
    assert telemetry.outcomes() == ["failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "content", "restored"),
    (
        ("recording", "mail a@b.example", False),
        ("redacting", "[EMAIL_1]", True),
    ),
)
async def test_privacy_result_follows_mode(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
    content: str,
    restored: bool,
) -> None:
    async with ctx.scope("test", GuardrailsPrivacy(mode=mode, detecting=_fake_redacting)):
        result = await GuardrailsPrivacy.protect("mail a@b.example")

    assert result.content.to_str() == content
    assert result.assessment is _VIOLATION
    assert (result.restore is _restore) is restored
    assert (result.restore is None) is not restored


@pytest.mark.asyncio
async def test_privacy_blocking_exception_carries_violations_and_meta_only(
    telemetry: _Telemetry,
) -> None:
    async with ctx.scope("test", GuardrailsPrivacy(mode="blocking", detecting=_fake_redacting)):
        with pytest.raises(GuardrailsPrivacyException) as exc_info:
            await GuardrailsPrivacy.protect("mail a@b.example")

    exc = exc_info.value
    assert str(exc) == "Privacy guardrails triggered: pii:email"
    assert exc.violations == {"pii:email": GuardrailsViolation(score=None)}
    assert exc.meta == Meta.of({"source": "unit"})
    assert not hasattr(exc, "content")
    assert "a@b.example" not in repr(exc.args)
    assert telemetry.outcomes() == ["blocked"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "text", "outcome", "content"),
    (
        ("blocking", "no personal data", "passed", "no personal data"),
        ("recording", "mail me: a@b.example", "recorded", "mail me: a@b.example"),
        ("redacting", "mail me: a@b.example", "redacted", "mail me: [EMAIL_1]"),
        ("blocking", "4111111111111112", "passed", "4111111111111112"),
        ("redacting", "4111111111111112", "passed", "4111111111111112"),
    ),
)
async def test_privacy_with_regex_detector_applies_mode(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
    text: str,
    outcome: str,
    content: str,
) -> None:
    async with ctx.scope("test", GuardrailsPrivacy(mode=mode, detecting=_DETECTOR)):
        result = await GuardrailsPrivacy.protect(text)

    assert result.content.to_str() == content
    assert telemetry.outcomes() == [outcome]


@pytest.mark.asyncio
async def test_privacy_blocking_with_regex_detector_raises() -> None:
    async with ctx.scope("test", GuardrailsPrivacy(mode="blocking", detecting=_DETECTOR)):
        with pytest.raises(GuardrailsPrivacyException) as exc_info:
            await GuardrailsPrivacy.protect("mail me: a@b.example")

    assert set(exc_info.value.violations) == {"pii:email"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording", "redacting"))
@pytest.mark.parametrize(
    "part",
    (
        ResourceContent.of(b"\x89PNG", mime_type="image/png"),
        ResourceContent.of(b"plain", mime_type="text/plain"),
        ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
        ArtifactContent.of(TextContent.of("a@b.example")),
    ),
)
async def test_privacy_non_text_part_fails_the_check(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
    part: ResourceContent | ResourceReference | ArtifactContent,
) -> None:
    content = MultimodalContent(parts=(TextContent.of("hello"), part))
    async with ctx.scope("test", GuardrailsPrivacy(mode=mode, detecting=_DETECTOR)):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await GuardrailsPrivacy.protect(content)

    assert str(exc_info.value).startswith("Regex PII detector supports only text, got ")
    assert telemetry.outcomes() == ["failed"]


@pytest.mark.asyncio
async def test_privacy_concurrent_checks_keep_their_own_results() -> None:
    privacy = GuardrailsPrivacy(mode="redacting", detecting=_DETECTOR)
    emails = [f"user{index}@example.com" for index in range(50)]

    async def protected(email: str) -> str:
        result = await privacy.protect(f"write to {email}")
        assert result.content.to_str() == "write to [EMAIL_1]"
        assert result.restore is not None
        return (await result.restore(MultimodalContent.of("[EMAIL_1]"))).to_str()

    async with ctx.scope("test"):
        restored = await asyncio.gather(*(protected(email) for email in emails))

    assert restored == emails


_SENTINEL = "xyzzy-1@example.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("blocking", "recording", "redacting"))
async def test_regex_pii_keeps_content_out_of_telemetry_and_logs(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
) -> None:
    text = f"contact {_SENTINEL} or 4111111111111112"
    restore: GuardrailsRestoring | None = None
    async with ctx.scope("test", GuardrailsPrivacy(mode=mode, detecting=_DETECTOR)):
        try:
            result = await GuardrailsPrivacy.protect(text)
            assert mode != "blocking"
            restore = result.restore

        except GuardrailsPrivacyException as exc:
            assert mode == "blocking"
            assert _SENTINEL not in f"{exc} {exc.args!r} {exc.violations!r} {exc.meta!r}"

        recorded = len(telemetry.records)
        if restore is not None:
            restored = await restore(MultimodalContent.of("reply to [EMAIL_1]"))
            assert restored.to_str() == f"reply to {_SENTINEL}"
            # the restore records and logs nothing
            assert len(telemetry.records) == recorded

    rules = sorted(
        record["attributes"]["guardrails.rule"]
        for _, record in telemetry.records
        if "event" in record
    )
    assert rules == ["pii:card", "pii:email"]
    assert _SENTINEL not in repr(telemetry.records)
    assert "4111" not in repr(telemetry.records)
    assert telemetry.logs == []


# regex PII detector


@pytest.mark.asyncio
async def test_regex_pii_reports_every_category() -> None:
    text = "a@b.example, +48 600 700 800, 4111 1111 1111 1111, DE89 3704 0044 0532 0130 00"

    result = await _detected(text)

    assert result.assessment.findings == {
        "pii:email": GuardrailsViolation(score=None),
        "pii:iban": GuardrailsViolation(score=None),
        "pii:card": GuardrailsViolation(score=None),
        "pii:phone": GuardrailsViolation(score=None),
    }
    assert result.content.to_str() == "[EMAIL_1], [PHONE_1], [CARD_1], [IBAN_1]"
    for value in ("a@b.example", "600 700 800", "4111", "3704"):
        assert value not in result.content.to_str()


@pytest.mark.asyncio
async def test_regex_pii_without_personal_data_returns_input() -> None:
    content = MultimodalContent.of("no personal data")

    result = await _detected(content)

    assert result.assessment.findings == {}
    assert result.content is content
    assert result.restore is None


@pytest.mark.asyncio
async def test_regex_pii_empty_content() -> None:
    result = await _detected(MultimodalContent.empty)

    assert result.assessment.findings == {}
    assert result.content is MultimodalContent.empty
    assert result.restore is None


@pytest.mark.asyncio
async def test_regex_pii_numbers_placeholders_and_restores_its_own() -> None:
    result = await _detected("a@b.example, c@d.example, a@b.example")

    assert result.content.to_str() == "[EMAIL_1], [EMAIL_2], [EMAIL_1]"
    assert result.restore is not None
    restored = await result.restore(MultimodalContent.of("Write to [EMAIL_2] or [EMAIL_9]."))
    assert restored.to_str() == "Write to c@d.example or [EMAIL_9]."
    assert (await result.restore(result.content)).to_str() == (
        "a@b.example, c@d.example, a@b.example"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted"),
    (
        ("see [EMAIL_1] and a@b.example", "see [EMAIL_1] and [EMAIL_2]"),
        (
            "[EMAIL_2] a@b.example c@d.example e@f.example",
            "[EMAIL_2] [EMAIL_1] [EMAIL_3] [EMAIL_4]",
        ),
        # other categories and other spellings are not taken
        ("[PHONE_1] [EMAIL_01] a@b.example", "[PHONE_1] [EMAIL_01] [EMAIL_1]"),
    ),
)
async def test_regex_pii_skips_placeholders_in_content(text: str, redacted: str) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
async def test_regex_pii_skips_placeholders_of_later_parts() -> None:
    content = MultimodalContent(
        parts=(
            TextContent.of("a@b.example"),
            TextContent.of("[EMAIL_1] stays", meta={"part": 2}),
        )
    )

    result = await _detected(content)

    assert [part.text for part in result.content.texts()] == ["[EMAIL_2]", "[EMAIL_1] stays"]


@pytest.mark.asyncio
async def test_regex_pii_numbers_across_text_parts() -> None:
    content = MultimodalContent(
        parts=(
            TextContent.of("c@d.example 600 700 800", meta={"part": 1}),
            TextContent.of("a@b.example and c@d.example", meta={"part": 2}),
        )
    )

    result = await _detected(content)

    texts = result.content.texts()
    assert [part.text for part in texts] == ["[EMAIL_1] [PHONE_1]", "[EMAIL_2] and [EMAIL_1]"]
    assert [part.meta for part in texts] == [Meta.of({"part": 1}), Meta.of({"part": 2})]
    assert result.restore is not None
    restored = await result.restore(result.content)
    assert restored == content


@pytest.mark.asyncio
async def test_regex_pii_equal_values_share_placeholder_per_spelling() -> None:
    result = await _detected("4111 1111 1111 1111 / 4111111111111111 / 4111 1111 1111 1111")

    assert result.content.to_str() == "[CARD_1] / [CARD_2] / [CARD_1]"


@pytest.mark.asyncio
async def test_regex_pii_restore_leaves_other_parts_and_text() -> None:
    result = await _detected("a@b.example")
    assert result.restore is not None
    image = ResourceContent.of(b"\x89PNG", mime_type="image/png")
    content = MultimodalContent(parts=(TextContent.of("[EMAIL_1] [IBAN_1] [EMAIL_1"), image))

    restored = await result.restore(content)

    assert restored.parts == (TextContent.of("a@b.example [IBAN_1] [EMAIL_1"), image)


@pytest.mark.asyncio
async def test_regex_pii_restore_is_repeatable_concurrently(telemetry: _Telemetry) -> None:
    result = await _detected("a@b.example and 600 700 800")
    assert result.restore is not None
    recorded = len(telemetry.records)

    first, second = await asyncio.gather(
        result.restore(result.content),
        result.restore(result.content),
    )

    assert first == second
    assert first.to_str() == "a@b.example and 600 700 800"
    assert len(telemetry.records) == recorded
    assert telemetry.logs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "findings"),
    (
        ("4111 1111 1111 1111", {"pii:card": GuardrailsViolation}),
        ("4111111111111112", {"pii:card": GuardrailsNearMiss}),
        # its first three groups are a phone number once the card failed its check
        ("4111 1111 1111 1112", {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation}),
        ("4111-1111-1111-1111", {"pii:card": GuardrailsViolation}),
        ("4111111111111111", {"pii:card": GuardrailsViolation}),
        ("4111-1111 1111-1111", {"pii:card": GuardrailsViolation}),
        # 12 and 19 digits, both passing Luhn
        ("1234 5678 9015", {"pii:card": GuardrailsViolation}),
        ("4111 1111 1111 1111 110", {"pii:card": GuardrailsViolation}),
        # 11 digits are no card, only a phone number
        ("41111111111", {"pii:phone": GuardrailsViolation}),
        # runs of spaces count as one space
        ("4111  1111 1111 1111", {"pii:card": GuardrailsViolation}),
        # double dashes split the run, leaving a 12 digit candidate failing Luhn, which frees
        # those digits for the phone check
        (
            "4111--1111-1111-1111",
            {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation},
        ),
        # adjacent letters or digits
        ("a4111111111111111", {}),
        ("4111111111111111x", {}),
        ("DE89 3704 0044 0532 0130 00", {"pii:iban": GuardrailsViolation}),
        ("DE88370400440532013000", {"pii:iban": GuardrailsNearMiss}),
        ("DE89370400440532013000", {"pii:iban": GuardrailsViolation}),
        ("GB29 NWBK 6016 1331 9268 19", {"pii:iban": GuardrailsViolation}),
        ("xDE89370400440532013000", {}),
        ("de89370400440532013000", {}),
        # longer than 34 characters
        ("DE89370400440532013000DE89370400440532013000", {}),
        # both checks failing and passing, the violation wins
        (
            "4111111111111112 and 4111 1111 1111 1111",
            {"pii:card": GuardrailsViolation},
        ),
    ),
)
async def test_regex_pii_cards_and_ibans(text: str, findings: Mapping[str, type]) -> None:
    assert await _findings(text) == findings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    (
        "4111111111111112",
        "DE88370400440532013000",
    ),
)
async def test_regex_pii_failed_checks_stay_unredacted(text: str) -> None:
    content = MultimodalContent.of(text)

    result = await _detected(content)

    assert result.content is content
    assert result.restore is None
    assert all(
        isinstance(finding, GuardrailsNearMiss) and finding.score is None
        for finding in result.assessment.findings.values()
    )


@pytest.mark.asyncio
async def test_regex_pii_card_inside_iban_is_the_iban() -> None:
    # the card candidate 3704 0044 0532 0130 00 lies inside the IBAN
    assert await _findings("DE89 3704 0044 0532 0130 00") == {"pii:iban": GuardrailsViolation}


@pytest.mark.asyncio
async def test_regex_pii_failed_iban_frees_its_digits() -> None:
    # the card and phone checks still read the digits of an IBAN failing its check
    result = await _detected("DE88 3704 0044 0532 0130 00")

    assert result.content.to_str() == "DE88 [PHONE_1] 0130 00"
    assert {rule: type(finding) for rule, finding in result.assessment.findings.items()} == {
        "pii:iban": GuardrailsNearMiss,
        "pii:card": GuardrailsNearMiss,
        "pii:phone": GuardrailsViolation,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted", "findings"),
    (
        ("600700800@example.com", "[EMAIL_1]", {"pii:email": GuardrailsViolation}),
        # a 16 digit card failing Luhn is no phone either
        ("4111111111111112", "4111111111111112", {"pii:card": GuardrailsNearMiss}),
        # a card failing Luhn does not claim its digits: a phone number among them is redacted
        (
            "+44 20 7946 0958",
            "[PHONE_1]",
            {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation},
        ),
        (
            "+49 30 1234 5678",
            "[PHONE_1]",
            {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation},
        ),
        (
            "tel 0049 1512 3456789",
            "tel [PHONE_1]",
            {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation},
        ),
        (
            "4111 1111 1111 1112",
            "[PHONE_1] 1112",
            {"pii:card": GuardrailsNearMiss, "pii:phone": GuardrailsViolation},
        ),
        # 13 digits passing Luhn: a card, not a phone
        ("4222 2222 2222 2", "[CARD_1]", {"pii:card": GuardrailsViolation}),
        ("4111 1111 1111 1111 2026", "[CARD_1] 2026", {"pii:card": GuardrailsViolation}),
        (
            "a@b.example 600 700 800 a@b.example",
            "[EMAIL_1] [PHONE_1] [EMAIL_1]",
            {"pii:email": GuardrailsViolation, "pii:phone": GuardrailsViolation},
        ),
    ),
)
async def test_regex_pii_spans_go_to_the_first_category(
    text: str,
    redacted: str,
    findings: Mapping[str, type],
) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert {rule: type(finding) for rule, finding in result.assessment.findings.items()} == (
        findings
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted", "rule"),
    (
        ("4111 1111 1111 1111 123", "[CARD_1] 123", "pii:card"),
        ("card 4111 1111 1111 1111 12/27", "card [CARD_1] 12/27", "pii:card"),
        ("2026 4111 1111 1111 1111", "2026 [CARD_1]", "pii:card"),
        ("4111-1111-1111-1111-1", "[CARD_1]-1", "pii:card"),
        # overlapping passing runs merge into one span
        ("1000 4111 1111 1111 1111", "[CARD_1]", "pii:card"),
        ("4111 1111 1111 1111 0002", "[CARD_1]", "pii:card"),
        # a group adjacent to a letter is never part of a card
        ("x2026 4111 1111 1111 1111", "x2026 [CARD_1]", "pii:card"),
        ("DE89 3704 0044 0532 0130 00 BIC COBADEFFXXX", "[IBAN_1] BIC COBADEFFXXX", "pii:iban"),
        ("DE89 3704 0044 0532 0130 00 100 EUR", "[IBAN_1] 100 EUR", "pii:iban"),
        ("DE89370400440532013000 EUR", "[IBAN_1] EUR", "pii:iban"),
        ("XX12 DE89 3704 0044 0532 0130 00", "XX12 [IBAN_1]", "pii:iban"),
    ),
)
async def test_regex_pii_redacts_passing_runs_inside_a_failed_one(
    text: str,
    redacted: str,
    rule: str,
) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.assessment.findings == {rule: GuardrailsViolation(score=None)}
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted"),
    (
        # 0178 6483 4820 3417 passes by chance and overlaps the card 4820 3417 6848 7876
        ("ref 0178 6483 4820 3417 6848 7876 ok", "ref [CARD_1] ok"),
        # 2028 4566 7124 7912 passes by chance and overlaps the card 4566 7124 7912 0881
        ("paid 2028 4566 7124 7912 0881 thanks", "paid [CARD_1] thanks"),
        # passing parts apart from each other keep their own placeholders
        ("4111 1111 1111 1111 1 4111 1111 1111 1111", "[CARD_1] 1 [CARD_1]"),
    ),
)
async def test_regex_pii_merges_overlapping_passing_runs(text: str, redacted: str) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.assessment.findings == {"pii:card": GuardrailsViolation(score=None)}
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


def _luhn_completed(digits: str) -> str:
    for check in "0123456789":
        reversed_digits = (digits + check)[::-1]
        total = sum(int(digit) for digit in reversed_digits[::2]) + sum(
            sum(divmod(int(digit) * 2, 10)) for digit in reversed_digits[1::2]
        )
        if total % 10 == 0:
            return digits + check

    raise AssertionError("unreachable: one check digit always completes the number")


@pytest.mark.asyncio
async def test_regex_pii_redacts_every_digit_of_a_card_among_digit_groups() -> None:
    generator = random.Random(20261222)  # nosec: B311
    for _ in range(2_000):
        card = _luhn_completed("".join(generator.choices("0123456789", k=15)))
        before = [f"{generator.randrange(10_000):04d}" for _ in range(generator.randrange(4))]
        after = [f"{generator.randrange(10_000):04d}" for _ in range(generator.randrange(4))]
        groups = [*before, card[0:4], card[4:8], card[8:12], card[12:16], *after]
        text = "ref " + " ".join(groups) + " ok"

        result = await _detected(text)

        assert result.restore is not None
        # every group left in the text is unredacted, every placeholder stands for its groups
        covered: list[bool] = []
        for token in result.content.to_str().split(" ")[1:-1]:
            original = (await result.restore(MultimodalContent.of(token))).to_str()
            covered.extend([original != token] * len(original.split(" ")))

        assert covered[len(before) : len(before) + 4] == [True] * 4, text
        assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "email"),
    (
        ("mail a.b+c@mail.example.org.", "a.b+c@mail.example.org"),
        ("<x_y%z-1@sub-domain.example.co.uk>", "x_y%z-1@sub-domain.example.co.uk"),
        ("a@b.example, next", "a@b.example"),
    ),
)
async def test_regex_pii_emails(text: str, email: str) -> None:
    result = await _detected(text)

    assert result.assessment.findings == {"pii:email": GuardrailsViolation(score=None)}
    assert result.restore is not None
    assert (await result.restore(MultimodalContent.of("[EMAIL_1]"))).to_str() == email


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    (
        "user@localhost",
        "a@b.c",
        "a@b.example1",
        "@b.example",
    ),
)
async def test_regex_pii_not_emails(text: str) -> None:
    assert await _findings(text) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    (
        "+48 600 700 800",
        "600-700-800",
        "(22) 123 45 67",
        "+48600700",
        "+48 (22) 123 45 67",
        "(22)123.45.67",
        "600.700.800",
        "600  700 800",
        # dots are no card separators, so 15 digits stay a phone number
        "123.456.789.012.345",
        "+123.456.789.012.345",
    ),
)
async def test_regex_pii_phones(text: str) -> None:
    result = await _detected(text)

    assert result.assessment.findings == {"pii:phone": GuardrailsViolation(score=None)}
    assert result.content.to_str() == "[PHONE_1]"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    (
        "12345678",
        "2026-12-22",
        "22.12.2026",
        "+4860070",
        "+1234567",
        "600 700 800x",
        "x600700800",
        "(1) (2) 3 4 5 6 7 8 9",
        "+(48) 600",
    ),
)
async def test_regex_pii_not_phones(text: str) -> None:
    assert await _findings(text) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted"),
    (
        (
            "card \uff14\uff11\uff11\uff11 \uff11\uff11\uff11\uff11 \uff11\uff11\uff11\uff11 "
            "\uff11\uff11\uff11\uff11 end",
            "card [CARD_1] end",
        ),
        ("4111\u00a01111\u00a01111\u00a01111", "[CARD_1]"),
        ("4111\u202f1111\u20091111\u30001111", "[CARD_1]"),
        # the only space separator NFKC leaves as it is
        ("4111\u16801111\u16801111\u16801111", "[CARD_1]"),
        ("4111  1111 \u00a0 1111\u00a0\u00a01111", "[CARD_1]"),
        ("\uff24\uff25\uff18\uff19 3704 0044 0532 0130 00", "[IBAN_1]"),
        ("+\uff14\uff18 600\u00a0700\u00a0800", "[PHONE_1]"),
        (
            "mail \uff4a\uff4f\uff48\uff4e\uff20\uff45\uff58\uff41\uff4d\uff50\uff4c\uff45"
            "\uff0e\uff43\uff4f\uff4d now",
            "mail [EMAIL_1] now",
        ),
        # text outside the matches stays as written
        (
            "a\u00a0\u00a0b \uff14\uff12 \ufb01le: a@b.example \u00a0 x\u2474",
            "a\u00a0\u00a0b \uff14\uff12 \ufb01le: [EMAIL_1] \u00a0 x\u2474",
        ),
        # a match covers the whole of a character expanding to several
        ("\ufb01nance@example.com", "[EMAIL_1]"),
        # U+0149 is "\u02bcn" and U+0140 "l\u00b7": the email starts or ends inside them
        ("mail \u0149john@example.com now", "mail [EMAIL_1] now"),
        ("mail john@example.co\u0140 now", "mail [EMAIL_1] now"),
        # symbols that are not letters stay: U+2100 "a/c" and U+2474 "(1)" are not folded
        ("a@b.example\u2100d@e.example", "[EMAIL_1]\u2100[EMAIL_2]"),
        ("call \u2474 600 700 800", "call \u2474 [PHONE_1]"),
        # format and other invisible characters are dropped
        ("card 4111\u200b1111\u200b1111\u200b1111 x", "card [CARD_1] x"),
        ("card 4\u200b111 1111 1111 1111", "card [CARD_1]"),
        ("mail jo\u200bhn@exam\u200bple.com now", "mail [EMAIL_1] now"),
        ("4111\u00ad1111\u00ad1111\u00ad1111", "[CARD_1]"),
        ("4111\u20601111\ufeff1111\ufe0f1111", "[CARD_1]"),
        ("a\U000e0041@b.example \U000e0100x", "[EMAIL_1] \U000e0100x"),
        # decimal digits of other scripts
        (
            "card \u0664\u0661\u0661\u0661 \u0661\u0661\u0661\u0661 "
            "\u0661\u0661\u0661\u0661 \u0661\u0661\u0661\u0661 x",
            "card [CARD_1] x",
        ),
        ("call +\u096a\u096e 600 700 800", "call [PHONE_1]"),
        # dashes and the minus sign
        ("4111\u20131111\u20131111\u20131111", "[CARD_1]"),
        ("4111\u20111111\u20111111\u20111111", "[CARD_1]"),
        ("call 600\u2212700\u2212800", "call [PHONE_1]"),
        # tabs are spaces
        ("4111\t1111\t1111\t1111", "[CARD_1]"),
        ("4111 \t1111\t\u00a01111\t\t1111", "[CARD_1]"),
        # combining sequences are not composed across characters
        ("e\u0301 a@b.example \u1100\u1161", "e\u0301 [EMAIL_1] \u1100\u1161"),
    ),
)
async def test_regex_pii_matches_normalized_text(text: str, redacted: str) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted"),
    (
        # superscripts, subscripts, circled numbers, roman numerals and modifier letters are
        # other characters than the letters and digits they show, they do not join a value
        ("mail a@b.com\u00b9", "mail [EMAIL_1]\u00b9"),
        ("mail a@b.com\u2460 x", "mail [EMAIL_1]\u2460 x"),
        ("card 4111111111111111\u00b9 here", "card [CARD_1]\u00b9 here"),
        ("card 4111 1111 1111 1111\u00b2 here", "card [CARD_1]\u00b2 here"),
        ("card 4111 1111 1111 1111\u2460 here", "card [CARD_1]\u2460 here"),
        ("card 4111 1111 1111 1111\u2081 here", "card [CARD_1]\u2081 here"),
        ("card 4111 1111 1111 1111\u2163 here", "card [CARD_1]\u2163 here"),
        ("IBAN DE89370400440532013000\u1d2c x", "IBAN [IBAN_1]\u1d2c x"),
        ("IBAN DE89 3704 0044 0532 0130 00\u2460", "IBAN [IBAN_1]\u2460"),
        ("call 600 700 800\u00b2", "call [PHONE_1]\u00b2"),
        ("call \u207a48 600 700 800", "call \u207a[PHONE_1]"),
    ),
)
async def test_regex_pii_unfolded_characters_stay_apart(text: str, redacted: str) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "redacted"),
    (
        # a dash after the domain which does not continue it ends the address
        ("mail john.doe@example.com\u2014I will reply", "mail [EMAIL_1]\u2014I will reply"),
        ("john.doe@example.com\u2013 thanks", "[EMAIL_1]\u2013 thanks"),
        ("john.doe@example.com\u2212x", "[EMAIL_1]\u2212x"),
        ("john.doe@example.com- ascii", "[EMAIL_1]- ascii"),
        ("john.doe@example.com-", "[EMAIL_1]-"),
        # a dash continuing the domain keeps it whole
        ("john.doe@example.com-mail.org", "[EMAIL_1]"),
        ("john.doe@co-op.example", "[EMAIL_1]"),
    ),
)
async def test_regex_pii_email_ends_before_a_dash(text: str, redacted: str) -> None:
    result = await _detected(text)

    assert result.content.to_str() == redacted
    assert result.restore is not None
    assert (await result.restore(result.content)).to_str() == text


@pytest.mark.asyncio
async def test_regex_pii_does_not_join_lines() -> None:
    text = "4111\n1111\u20281111\u20291111"

    result = await _detected(text)

    assert result.content.to_str() == text


def test_normalized_text_is_read_only() -> None:
    normalized = NormalizedText("a\u00a0b")

    with pytest.raises(AttributeError):
        setattr(normalized, "text", "x")  # noqa: B010

    assert normalized.text == "a b"


def test_normalized_text_merges_spans_sharing_a_character() -> None:
    # U+FB01 is "fi": both spans take it, the merged span keeps the first payload
    normalized = NormalizedText("x \ufb01 y")

    assert normalized.text == "x fi y"
    assert list(normalized.original_spans(((2, 3, "f"), (3, 4, "i"), (5, 6, "y")))) == [
        (2, 3, "f"),
        (4, 5, "y"),
    ]


@pytest.mark.parametrize(
    "text",
    (
        "\ufdfa" * 200_000,
        "\ufb01x" * 200_000,
        "4111 1111 a@b.example " * 20_000,
        "\u00a0\u200b" * 200_000,
    ),
)
def test_normalized_text_memory_is_proportional_to_the_copy(text: str) -> None:
    tracemalloc.start()
    try:
        normalized = NormalizedText(text)
        _, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    # no bookkeeping per character of the copy, at most a segment and a piece per character
    # of the text when every other one is folded
    assert peak < 2 * (sys.getsizeof(normalized.text) + sys.getsizeof(text)) + 24 * len(text)


@pytest.mark.asyncio
async def test_regex_pii_restores_original_spelling() -> None:
    # 4111 1111 1111 1111 in full-width digits with no-break spaces
    full_width = "\u00a0".join(("\uff14\uff11\uff11\uff11", *("\uff11" * 4,) * 3))
    result = await _detected(f"{full_width} / 4111 1111 1111 1111 / {full_width}")

    assert result.content.to_str() == "[CARD_1] / [CARD_2] / [CARD_1]"
    assert result.assessment.findings == {"pii:card": GuardrailsViolation(score=None)}
    assert result.restore is not None
    restored = await result.restore(MultimodalContent.of("pay with [CARD_1]"))
    assert restored.to_str() == f"pay with {full_width}"
    assert (await result.restore(result.content)).to_str() == (
        f"{full_width} / 4111 1111 1111 1111 / {full_width}"
    )


@pytest.mark.asyncio
async def test_regex_pii_phone_inside_text() -> None:
    result = await _detected("call (600 700 800) today")

    assert result.content.to_str() == "call ([PHONE_1]) today"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    (
        "1" * 200_000,
        "1 " * 100_000,
        "1-" * 100_000,
        "1." * 100_000,
        "(1" * 100_000,
        "+1 " * 70_000,
        "1 (2) " * 35_000,
        "AB12 " * 40_000,
        "a@" * 100_000,
        "a@" + "b." * 100_000,
        "a@" + "b" * 100_000 + "!",
        "a." * 100_000 + "@",
        "4111 1111 1111 1112 " * 10_000,
        # one run, every sub-run from a group boundary checked
        "1 " * 100_000 + "x",
        "4111 1111 1111 1111 " * 25_000,
        "AB12 1 " * 30_000,
        "AB12 C D E F G H I J K L M N O P Q R S T U V W X Y Z " * 2_000,
        "DE89 3704 0044 0532 0130 00 " * 8_000,
    ),
)
async def test_regex_pii_long_adversarial_input_is_linear(text: str) -> None:
    started = time.perf_counter()

    await _detected(text)

    assert time.perf_counter() - started < 5.0


@pytest.mark.asyncio
async def test_regex_pii_ignores_extra_options() -> None:
    result = await _detected("a@b.example", mode="ignored")

    assert result.content.to_str() == "[EMAIL_1]"
