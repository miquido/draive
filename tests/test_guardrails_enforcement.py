import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from types import CoroutineType, ModuleType
from typing import Any, Literal

import pytest
from haiway import Meta, ctx

import draive
import draive.guardrails
from draive import (
    GuardrailsInputModerationException,
    GuardrailsModeration,
    GuardrailsOutputModerationException,
    GuardrailsPrivacy,
    GuardrailsPrivacyException,
    GuardrailsQualityException,
    GuardrailsQualityVerification,
    GuardrailsSafety,
    GuardrailsSafetyException,
)
from draive.guardrails._enforcement import enforced_assessment, enforced_protection
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsMode,
    GuardrailsNearMiss,
    GuardrailsProtectedContent,
    GuardrailsRedactingMode,
    GuardrailsRedaction,
    GuardrailsScore,
    GuardrailsUnredactable,
    GuardrailsViolation,
)
from draive.multimodal import MultimodalContent

type _Result = GuardrailsAssessment | GuardrailsRedaction | GuardrailsUnredactable
type _Raising = Literal["failure", "error", "guardrails_error"]
type _State = Literal["safety", "moderation.input", "moderation.output", "quality", "privacy"]
type _Case = Literal["clean", "violation", "unredactable", "near_miss", "error", "cancelled"]

_STATE_MODES: Sequence[tuple[_State, GuardrailsRedactingMode]] = (
    ("safety", "blocking"),
    ("safety", "recording"),
    ("safety", "redacting"),
    ("moderation.input", "blocking"),
    ("moderation.input", "recording"),
    ("moderation.output", "blocking"),
    ("moderation.output", "recording"),
    ("quality", "blocking"),
    ("quality", "recording"),
    ("privacy", "blocking"),
    ("privacy", "recording"),
    ("privacy", "redacting"),
)

_SENTINEL = "xyzzy-sentinel-1"
_INPUT = MultimodalContent.of(f"input {_SENTINEL}")
_REDACTED = MultimodalContent.of("input [REDACTED_1]")

_CLEAN = GuardrailsAssessment(findings={})
_VIOLATING = GuardrailsAssessment(
    findings={
        "hate": GuardrailsViolation(
            score=GuardrailsScore(value=0.9, threshold=0.5, worse="higher"),
        ),
        "sexual": GuardrailsNearMiss(
            score=GuardrailsScore(value=0.6, threshold=None, worse="higher"),
        ),
    },
    meta=Meta.of({"report": f"R-{_SENTINEL}"}),
)
_NEAR_MISSING = GuardrailsAssessment(
    findings={"sexual": GuardrailsNearMiss(score=None)},
    meta=Meta.of({"report": f"R-{_SENTINEL}"}),
)


async def _restore(content: MultimodalContent, /) -> MultimodalContent:
    return _INPUT


class _Blocked(GuardrailsException):
    __slots__ = ("assessment",)

    def __init__(self, assessment: GuardrailsAssessment) -> None:
        super().__init__(f"blocked: {', '.join(assessment.violations)}", meta=assessment.meta)
        self.assessment: GuardrailsAssessment = assessment


class _Telemetry:
    def __init__(self) -> None:
        self.records: list[tuple[str, Mapping[str, Any]]] = []
        self.logs: list[tuple[str, tuple[Any, ...], Mapping[str, Any]]] = []

    def recording(self, level: str) -> Callable[..., None]:
        def record(**kwargs: Any) -> None:
            self.records.append((level, kwargs))

        return record

    def logging(self, level: str) -> Callable[..., None]:
        def log(*args: Any, **kwargs: Any) -> None:
            self.logs.append((level, args, kwargs))

        return log

    def verdicts(self) -> list[Mapping[str, Any]]:
        return [
            record["attributes"]
            for _, record in self.records
            if record.get("metric") == "guardrails.verdicts"
        ]


@pytest.fixture
def telemetry(monkeypatch: pytest.MonkeyPatch) -> _Telemetry:
    telemetry = _Telemetry()
    monkeypatch.setattr(ctx, "record_info", telemetry.recording("info"))
    monkeypatch.setattr(ctx, "record_warning", telemetry.recording("warning"))
    for level in ("debug", "info", "warning", "error"):
        monkeypatch.setattr(ctx, f"log_{level}", telemetry.logging(level))

    return telemetry


def _returning[Result](result: Result) -> Callable[[], Awaitable[Result]]:
    async def call() -> Result:
        return result

    return call


def _raising(raising: _Raising) -> tuple[Callable[[], Awaitable[Any]], Exception]:
    error: Exception
    match raising:
        case "failure":
            error = GuardrailsFailure("provider down", cause=RuntimeError("network"))

        case "error":
            error = RuntimeError(f"boom {_SENTINEL}")

        case "guardrails_error":
            error = GuardrailsException("x")

    async def call() -> Any:
        raise error

    return call, error


def _assert_failure(
    raised: BaseException,
    /,
    *,
    error: Exception,
    label: str,
) -> None:
    if isinstance(error, GuardrailsFailure):
        assert raised is error  # unchanged

    else:
        assert isinstance(raised, GuardrailsFailure)
        assert str(raised) == f"{label} guardrails failed: {type(error).__name__}"
        assert raised.cause is error
        assert raised.__cause__ is None  # loggers print chained errors
        assert raised.__suppress_context__
        assert raised.meta["error_type"] == type(error).__name__


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "result", "outcome", "raises"),
    [
        ("blocking", _CLEAN, "passed", False),
        ("blocking", _VIOLATING, "blocked", True),
        ("blocking", _NEAR_MISSING, "passed", False),
        ("recording", _CLEAN, "passed", False),
        ("recording", _VIOLATING, "recorded", False),
        ("recording", _NEAR_MISSING, "passed", False),
    ],
)
async def test_assessment_modes(
    telemetry: _Telemetry,
    mode: GuardrailsMode,
    result: GuardrailsAssessment,
    outcome: str,
    raises: bool,
) -> None:
    async with ctx.scope("test"):
        if raises:
            with pytest.raises(_Blocked) as exc_info:
                await enforced_assessment(
                    _returning(result),
                    kind="moderation.input",
                    mode=mode,
                    blocked=_Blocked,
                )

            assert exc_info.value.assessment is result

        else:
            returned = await enforced_assessment(
                _returning(result),
                kind="moderation.input",
                mode=mode,
                blocked=_Blocked,
            )
            assert returned is result

    assert telemetry.verdicts() == [
        {
            "guardrails.kind": "moderation.input",
            "guardrails.mode": mode,
            "guardrails.outcome": outcome,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "result", "outcome", "expected"),
    [
        (
            "blocking",
            GuardrailsRedaction(content=_INPUT, assessment=_CLEAN, restore=None),
            "passed",
            "input",
        ),
        (
            "blocking",
            GuardrailsRedaction(content=_REDACTED, assessment=_VIOLATING, restore=_restore),
            "blocked",
            "raise",
        ),
        (
            "blocking",
            GuardrailsRedaction(content=_INPUT, assessment=_NEAR_MISSING, restore=None),
            "passed",
            "input",
        ),
        ("blocking", GuardrailsUnredactable(assessment=_VIOLATING), "blocked", "raise"),
        (
            "recording",
            GuardrailsRedaction(content=_INPUT, assessment=_CLEAN, restore=None),
            "passed",
            "input",
        ),
        (
            "recording",
            GuardrailsRedaction(content=_REDACTED, assessment=_VIOLATING, restore=_restore),
            "recorded",
            "input",
        ),
        (
            "recording",
            GuardrailsRedaction(content=_INPUT, assessment=_NEAR_MISSING, restore=None),
            "passed",
            "input",
        ),
        ("recording", GuardrailsUnredactable(assessment=_VIOLATING), "recorded", "input"),
        (
            "redacting",
            GuardrailsRedaction(content=_INPUT, assessment=_CLEAN, restore=None),
            "passed",
            "redaction",
        ),
        (
            "redacting",
            GuardrailsRedaction(content=_REDACTED, assessment=_VIOLATING, restore=_restore),
            "redacted",
            "redaction",
        ),
        (
            "redacting",
            GuardrailsRedaction(content=_INPUT, assessment=_NEAR_MISSING, restore=None),
            "passed",
            "redaction",
        ),
        ("redacting", GuardrailsUnredactable(assessment=_VIOLATING), "blocked", "raise"),
    ],
)
async def test_protection_modes(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
    result: GuardrailsRedaction | GuardrailsUnredactable,
    outcome: str,
    expected: Literal["input", "redaction", "raise"],
) -> None:
    async with ctx.scope("test"):
        match expected:
            case "raise":
                with pytest.raises(_Blocked) as exc_info:
                    await enforced_protection(
                        _returning(result),
                        kind="privacy",
                        mode=mode,
                        content=_INPUT,
                        blocked=_Blocked,
                    )

                assert exc_info.value.assessment is result.assessment

            case "input":
                assert await enforced_protection(
                    _returning(result),
                    kind="privacy",
                    mode=mode,
                    content=_INPUT,
                    blocked=_Blocked,
                ) == GuardrailsProtectedContent(
                    content=_INPUT,
                    assessment=result.assessment,
                    restore=None,
                )

            case "redaction":
                assert isinstance(result, GuardrailsRedaction)
                protected = await enforced_protection(
                    _returning(result),
                    kind="privacy",
                    mode=mode,
                    content=_INPUT,
                    blocked=_Blocked,
                )
                assert protected.content == result.content
                assert protected.assessment is result.assessment
                assert protected.restore is result.restore

    assert telemetry.verdicts() == [
        {
            "guardrails.kind": "privacy",
            "guardrails.mode": mode,
            "guardrails.outcome": outcome,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raising", ["failure", "error", "guardrails_error"])
@pytest.mark.parametrize(
    ("kind", "label"),
    [
        ("moderation.input", "Input moderation"),
        ("moderation.output", "Output moderation"),
        ("quality", "Quality"),
    ],
)
@pytest.mark.parametrize("mode", ["blocking", "recording"])
async def test_assessment_failures(
    telemetry: _Telemetry,
    raising: _Raising,
    kind: Literal["moderation.input", "moderation.output", "quality"],
    label: str,
    mode: GuardrailsMode,
) -> None:
    call, error = _raising(raising)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await enforced_assessment(call, kind=kind, mode=mode, blocked=_Blocked)

    _assert_failure(exc_info.value, error=error, label=label)
    assert [record["attributes"] for _, record in telemetry.records] == [
        {"guardrails.kind": kind, "guardrails.mode": mode, "guardrails.outcome": "failed"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raising", ["failure", "error", "guardrails_error"])
@pytest.mark.parametrize(("kind", "label"), [("safety", "Safety"), ("privacy", "Privacy")])
@pytest.mark.parametrize("mode", ["blocking", "recording", "redacting"])
async def test_protection_failures(
    telemetry: _Telemetry,
    raising: _Raising,
    kind: Literal["safety", "privacy"],
    label: str,
    mode: GuardrailsRedactingMode,
) -> None:
    call, error = _raising(raising)
    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await enforced_protection(
                call,
                kind=kind,
                mode=mode,
                content=_INPUT,
                blocked=_Blocked,
            )

    _assert_failure(exc_info.value, error=error, label=label)
    assert [record["attributes"] for _, record in telemetry.records] == [
        {"guardrails.kind": kind, "guardrails.mode": mode, "guardrails.outcome": "failed"}
    ]


@pytest.mark.asyncio
async def test_error_raised_when_starting_the_call_fails_the_check(
    telemetry: _Telemetry,
) -> None:
    error = TypeError("unexpected keyword argument")

    def call() -> Awaitable[GuardrailsAssessment]:
        raise error

    async with ctx.scope("test"):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await enforced_assessment(call, kind="quality", mode="recording", blocked=_Blocked)

    _assert_failure(exc_info.value, error=error, label="Quality")
    assert telemetry.verdicts() == [
        {
            "guardrails.kind": "quality",
            "guardrails.mode": "recording",
            "guardrails.outcome": "failed",
        }
    ]


def _cancellable_checks(
    blocking: Callable[[], Awaitable[Any]],
) -> Sequence[tuple[str, str, Callable[[], Coroutine[Any, Any, Any]]]]:
    return (
        *(
            (
                "moderation.output",
                mode,
                lambda mode=mode: enforced_assessment(
                    blocking, kind="moderation.output", mode=mode, blocked=_Blocked
                ),
            )
            for mode in ("blocking", "recording")
        ),
        *(
            (
                "safety",
                mode,
                lambda mode=mode: enforced_protection(
                    blocking, kind="safety", mode=mode, content=_INPUT, blocked=_Blocked
                ),
            )
            for mode in ("blocking", "recording", "redacting")
        ),
    )


@pytest.mark.asyncio
async def test_cancellation_records_cancelled_and_propagates(telemetry: _Telemetry) -> None:
    started = asyncio.Event()

    async def never_returning() -> Any:
        started.set()
        await asyncio.Event().wait()

    async with ctx.scope("test"):
        for kind, mode, check in _cancellable_checks(never_returning):
            telemetry.records.clear()
            started.clear()
            task = asyncio.create_task(check())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # only the verdict, no violation or near-miss records
            assert [record for _, record in telemetry.records] == [
                {
                    "metric": "guardrails.verdicts",
                    "value": 1,
                    "unit": "count",
                    "kind": "counter",
                    "attributes": {
                        "guardrails.kind": kind,
                        "guardrails.mode": mode,
                        "guardrails.outcome": "cancelled",
                    },
                }
            ]


_FINDINGS = GuardrailsAssessment(
    findings={
        "hate": GuardrailsViolation(
            score=GuardrailsScore(value=0.9, threshold=0.5, worse="higher"),
        ),
        "sexual": GuardrailsNearMiss(
            score=GuardrailsScore(value=0.6, threshold=None, worse="higher"),
        ),
        "violence": GuardrailsViolation(score=None),
        "harassment": GuardrailsNearMiss(score=None),
    },
    meta=Meta.of({"report": f"R-{_SENTINEL}"}),
)


def _finding_records(
    kind: str,
    mode: str,
) -> list[tuple[str, Mapping[str, Any]]]:
    def counter(metric: str, attributes: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "metric": metric,
            "value": 1,
            "unit": "count",
            "kind": "counter",
            "attributes": attributes,
        }

    def violation(
        rule: str, score: float | None, threshold: float | None
    ) -> list[tuple[str, Mapping[str, Any]]]:
        return [
            (
                "info",
                counter(
                    "guardrails.violations",
                    {"guardrails.kind": kind, "guardrails.mode": mode, "guardrails.rule": rule},
                ),
            ),
            (
                "warning",
                {
                    "event": "guardrails.violation",
                    "attributes": {
                        "guardrails.kind": kind,
                        "guardrails.mode": mode,
                        "guardrails.rule": rule,
                        "guardrails.score": score,
                        "guardrails.threshold": threshold,
                    },
                },
            ),
        ]

    def near_miss(
        rule: str, score: float | None, threshold: float | None
    ) -> list[tuple[str, Mapping[str, Any]]]:
        return [
            (
                "info",
                counter(
                    "guardrails.near_misses", {"guardrails.kind": kind, "guardrails.rule": rule}
                ),
            ),
            (
                "info",
                {
                    "event": "guardrails.near_miss",
                    "attributes": {
                        "guardrails.kind": kind,
                        "guardrails.rule": rule,
                        "guardrails.score": score,
                        "guardrails.threshold": threshold,
                    },
                },
            ),
        ]

    return [
        *violation("hate", 0.9, 0.5),
        *violation("violence", None, None),
        *near_miss("sexual", 0.6, None),
        *near_miss("harassment", None, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "outcome"),
    [("blocking", "blocked"), ("recording", "recorded")],
)
async def test_assessment_records_every_finding_before_returning_or_raising(
    telemetry: _Telemetry,
    mode: GuardrailsMode,
    outcome: str,
) -> None:
    async with ctx.scope("test"):
        try:
            await enforced_assessment(
                _returning(_FINDINGS),
                kind="quality",
                mode=mode,
                blocked=_Blocked,
            )

        except _Blocked:
            assert mode == "blocking"

        # recorded by the time the check raised or returned
        assert telemetry.records == [
            *_finding_records("quality", mode),
            (
                "info",
                {
                    "metric": "guardrails.verdicts",
                    "value": 1,
                    "unit": "count",
                    "kind": "counter",
                    "attributes": {
                        "guardrails.kind": "quality",
                        "guardrails.mode": mode,
                        "guardrails.outcome": outcome,
                    },
                },
            ),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "result", "outcome"),
    [
        ("blocking", GuardrailsUnredactable(assessment=_FINDINGS), "blocked"),
        ("recording", GuardrailsUnredactable(assessment=_FINDINGS), "recorded"),
        ("redacting", GuardrailsUnredactable(assessment=_FINDINGS), "blocked"),
        (
            "redacting",
            GuardrailsRedaction(content=_REDACTED, assessment=_FINDINGS, restore=None),
            "redacted",
        ),
    ],
)
async def test_protection_records_every_finding_before_returning_or_raising(
    telemetry: _Telemetry,
    mode: GuardrailsRedactingMode,
    result: GuardrailsRedaction | GuardrailsUnredactable,
    outcome: str,
) -> None:
    async with ctx.scope("test"):
        try:
            await enforced_protection(
                _returning(result),
                kind="safety",
                mode=mode,
                content=_INPUT,
                blocked=_Blocked,
            )

        except _Blocked:
            assert outcome == "blocked"

        assert telemetry.records == [
            *_finding_records("safety", mode),
            (
                "info",
                {
                    "metric": "guardrails.verdicts",
                    "value": 1,
                    "unit": "count",
                    "kind": "counter",
                    "attributes": {
                        "guardrails.kind": "safety",
                        "guardrails.mode": mode,
                        "guardrails.outcome": outcome,
                    },
                },
            ),
        ]


def _sentinel_checks() -> Sequence[Callable[[], Awaitable[Any]]]:
    rule = GuardrailsAssessment(
        findings={
            "hate": GuardrailsViolation(score=None),
            "sexual": GuardrailsNearMiss(score=None),
        },
        meta=Meta.of({"report": f"R-{_SENTINEL}", "content": _SENTINEL}),
    )
    redaction = GuardrailsRedaction(content=_INPUT, assessment=rule, restore=None)
    failing, _ = _raising("error")
    return (
        *(
            lambda mode=mode, call=call: enforced_assessment(
                call, kind="moderation.input", mode=mode, blocked=_Blocked
            )
            for mode in ("blocking", "recording")
            for call in (_returning(rule), failing)
        ),
        *(
            lambda mode=mode, call=call: enforced_protection(
                call, kind="privacy", mode=mode, content=_INPUT, blocked=_Blocked
            )
            for mode in ("blocking", "recording", "redacting")
            for call in (
                _returning(redaction),
                _returning(GuardrailsUnredactable(assessment=rule)),
                failing,
            )
        ),
    )


@pytest.mark.asyncio
async def test_no_content_or_meta_in_telemetry_or_logs(telemetry: _Telemetry) -> None:
    async with ctx.scope("test"):
        for check in _sentinel_checks():
            try:
                await check()

            except GuardrailsException:
                pass

    assert telemetry.records  # the checks were recorded
    assert _SENTINEL not in repr(telemetry.records)
    assert telemetry.logs == []


@pytest.mark.parametrize(
    "assessment",
    [
        GuardrailsAssessment(findings={}),
        GuardrailsAssessment(findings={"sexual": GuardrailsNearMiss(score=None)}),
    ],
)
def test_unredactable_requires_a_violation(assessment: GuardrailsAssessment) -> None:
    with pytest.raises(ValueError):
        GuardrailsUnredactable(assessment=assessment)


def test_assessment_derives_violations_and_near_misses() -> None:
    assert _FINDINGS.violations == {
        "hate": _FINDINGS.findings["hate"],
        "violence": _FINDINGS.findings["violence"],
    }
    assert _FINDINGS.near_misses == {
        "sexual": _FINDINGS.findings["sexual"],
        "harassment": _FINDINGS.findings["harassment"],
    }


@pytest.mark.asyncio
async def test_concurrent_checks_keep_their_own_results(telemetry: _Telemetry) -> None:
    async def redacting(index: int) -> GuardrailsRedaction:
        for _ in range(index % 5):  # interleave the checks
            await asyncio.sleep(0)

        return GuardrailsRedaction(
            content=MultimodalContent.of(f"redacted {index}"),
            assessment=GuardrailsAssessment(
                findings={"pii:email": GuardrailsViolation(score=None)},
                meta=Meta.of({"index": index}),
            ),
            restore=None,
        )

    async def check(index: int) -> GuardrailsProtectedContent:
        return await enforced_protection(
            lambda: redacting(index),
            kind="privacy",
            mode="redacting",
            content=MultimodalContent.of(f"input {index}"),
            blocked=_Blocked,
        )

    async with ctx.scope("test"):
        results = await asyncio.gather(*(check(index) for index in range(50)))

    for index, result in enumerate(results):
        assert result.content == MultimodalContent.of(f"redacted {index}")
        assert result.assessment.meta["index"] == index

    assert (
        telemetry.verdicts()
        == [
            {
                "guardrails.kind": "privacy",
                "guardrails.mode": "redacting",
                "guardrails.outcome": "redacted",
            }
        ]
        * 50
    )


def _checking(
    state: _State,
    mode: GuardrailsRedactingMode,
    backend: Callable[..., CoroutineType[Any, Any, Any]],
) -> tuple[Callable[[], Coroutine[Any, Any, Any]], type[GuardrailsException]]:
    match state:
        case "safety":
            safety = GuardrailsSafety(mode=mode, sanitization=backend)
            return (lambda: safety.sanitize(_INPUT)), GuardrailsSafetyException

        case "privacy":
            privacy = GuardrailsPrivacy(mode=mode, detecting=backend)
            return (lambda: privacy.protect(_INPUT)), GuardrailsPrivacyException

        case "moderation.input" | "moderation.output":
            assert mode != "redacting"
            moderation = GuardrailsModeration(
                input_checking=backend,
                input_mode=mode,
                output_checking=backend,
                output_mode=mode,
            )
            if state == "moderation.input":
                return (lambda: moderation.check_input(_INPUT)), GuardrailsInputModerationException

            return (lambda: moderation.check_output(_INPUT)), GuardrailsOutputModerationException

        case "quality":
            assert mode != "redacting"
            quality = GuardrailsQualityVerification(verifying=backend, mode=mode)
            return (lambda: quality.verify(_INPUT)), GuardrailsQualityException


def _backend_result(
    state: _State,
    case: Literal["clean", "violation", "unredactable", "near_miss"],
) -> _Result:
    assessment: GuardrailsAssessment
    match case:
        case "clean":
            assessment = _CLEAN

        case "violation":
            assessment = _VIOLATING

        case "unredactable":
            return GuardrailsUnredactable(assessment=_VIOLATING)

        case "near_miss":
            assessment = _NEAR_MISSING

    if state not in ("safety", "privacy"):
        return assessment

    return GuardrailsRedaction(
        content=_REDACTED if case == "violation" else _INPUT,
        assessment=assessment,
        restore=_restore if case == "violation" else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "mode", "case", "outcome"),
    [
        (state, mode, case, outcome)
        for state, mode in _STATE_MODES
        for case, outcome in (
            ("clean", "passed"),
            (
                "violation",
                {"blocking": "blocked", "recording": "recorded", "redacting": "redacted"}[mode],
            ),
            ("unredactable", "recorded" if mode == "recording" else "blocked"),
            ("near_miss", "passed"),
            ("error", "failed"),
            ("cancelled", "cancelled"),
        )
        # only the redacting kinds have content which a backend cannot redact
        if case != "unredactable" or state in ("safety", "privacy")
    ],
)
async def test_every_state_in_every_mode(
    telemetry: _Telemetry,
    state: _State,
    mode: GuardrailsRedactingMode,
    case: _Case,
    outcome: str,
) -> None:
    error = RuntimeError("backend down")
    started = asyncio.Event()

    async def backend(content: MultimodalContent, /, **extra: Any) -> _Result:
        match case:
            case "error":
                raise error

            case "cancelled":
                started.set()
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

            case "clean" | "violation" | "unredactable" | "near_miss":
                return _backend_result(state, case)

    check, kind_exception = _checking(state, mode, backend)
    async with ctx.scope("test"):
        match outcome:
            case "failed":
                with pytest.raises(GuardrailsFailure) as failure_info:
                    await check()

                assert failure_info.value.cause is error

            case "cancelled":
                task = asyncio.create_task(check())
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            case "blocked":
                with pytest.raises(kind_exception) as blocked_info:
                    await check()

                assert type(blocked_info.value) is kind_exception

            case _:  # passed, recorded and redacted return
                returned = await check()
                assessment = _NEAR_MISSING if case == "near_miss" else _CLEAN
                if case in ("violation", "unredactable"):
                    assessment = _VIOLATING

                if state in ("safety", "privacy"):
                    assert returned == GuardrailsProtectedContent(
                        content=_REDACTED if outcome == "redacted" else _INPUT,
                        assessment=assessment,
                        restore=_restore if outcome == "redacted" else None,
                    )

                else:
                    assert returned is assessment

    assert telemetry.verdicts() == [
        {
            "guardrails.kind": state,
            "guardrails.mode": mode,
            "guardrails.outcome": outcome,
        }
    ]


def test_public_names_are_importable_from_draive() -> None:
    from draive import (
        GuardrailsPrivacy,
        GuardrailsUnredactable,
        RegexSanitizationRule,
        guardrails_regex_pii_detector,
    )

    assert all(
        (
            GuardrailsPrivacy,
            GuardrailsUnredactable,
            RegexSanitizationRule,
            guardrails_regex_pii_detector,
        )
    )


@pytest.mark.parametrize("module", [draive, draive.guardrails])
@pytest.mark.parametrize(
    "name",
    [
        "GuardrailsAnonymization",
        "GuardrailsAnonymizedContent",
        "GuardrailsContentAnonymizing",
        "GuardrailsContentDeanonymizing",
        "GuardrailsSafetySanitization",
    ],
)
def test_removed_names_are_not_exported(module: ModuleType, name: str) -> None:
    assert name not in module.__all__
    assert name not in vars(module)
