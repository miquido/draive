from asyncio import CancelledError
from collections.abc import Awaitable, Callable
from typing import Literal

from haiway import ctx

from draive.evaluation._errors import EvaluationErrorLogging
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsMode,
    GuardrailsProtectedContent,
    GuardrailsRedactingMode,
    GuardrailsRedaction,
    GuardrailsUnredactable,
)
from draive.multimodal import MultimodalContent
from draive.utils._tasks import cancellation_requested

__all__ = (
    "enforced_assessment",
    "enforced_protection",
    "guardrails_failure",
)

type _AssessingKind = Literal["moderation.input", "moderation.output", "quality"]
type _RedactingKind = Literal["safety", "privacy"]
type _Kind = _AssessingKind | _RedactingKind
type _Outcome = Literal["passed", "blocked", "recorded", "redacted", "failed", "cancelled"]


async def enforced_assessment(
    checking: Callable[[], Awaitable[GuardrailsAssessment]],
    /,
    *,
    kind: _AssessingKind,
    mode: GuardrailsMode,
    blocked: Callable[[GuardrailsAssessment], GuardrailsException],
) -> GuardrailsAssessment:
    assessment: GuardrailsAssessment = await _checked(
        checking,
        kind=kind,
        mode=mode,
    )
    _record_findings(
        assessment,
        kind=kind,
        mode=mode,
    )

    if not assessment.violations:
        _record_verdict("passed", kind=kind, mode=mode)
        return assessment

    match mode:
        case "blocking":
            _record_verdict("blocked", kind=kind, mode=mode)
            raise blocked(assessment)

        case "recording":
            _record_verdict("recorded", kind=kind, mode=mode)
            return assessment


async def enforced_protection(
    redacting: Callable[[], Awaitable[GuardrailsRedaction | GuardrailsUnredactable]],
    /,
    *,
    kind: _RedactingKind,
    mode: GuardrailsRedactingMode,
    content: MultimodalContent,
    blocked: Callable[[GuardrailsAssessment], GuardrailsException],
) -> GuardrailsProtectedContent:
    result: GuardrailsRedaction | GuardrailsUnredactable = await _checked(
        redacting,
        kind=kind,
        mode=mode,
    )
    _record_findings(
        result.assessment,
        kind=kind,
        mode=mode,
    )

    outcome: _Outcome
    protected: GuardrailsProtectedContent
    match mode:
        case "blocking":
            if result.assessment.violations:
                _record_verdict("blocked", kind=kind, mode=mode)
                raise blocked(result.assessment)

            outcome = "passed"
            protected = GuardrailsProtectedContent(
                content=content,
                assessment=result.assessment,
                restore=None,
            )

        case "recording":
            outcome = "recorded" if result.assessment.violations else "passed"
            protected = GuardrailsProtectedContent(
                content=content,
                assessment=result.assessment,
                restore=None,
            )

        case "redacting":
            match result:
                case GuardrailsUnredactable():
                    _record_verdict("blocked", kind=kind, mode=mode)
                    raise blocked(result.assessment)

                case GuardrailsRedaction():
                    outcome = "redacted" if result.assessment.violations else "passed"
                    protected = GuardrailsProtectedContent(
                        content=result.content,
                        assessment=result.assessment,
                        restore=result.restore,
                    )

    _record_verdict(outcome, kind=kind, mode=mode)
    return protected


async def _checked[Result](
    call: Callable[[], Awaitable[Result]],
    /,
    *,
    kind: _Kind,
    mode: GuardrailsRedactingMode,
) -> Result:
    # the call is made here, so that errors raised while starting it fail the check too
    try:
        with ctx.updating(EvaluationErrorLogging(detail="type")):
            return await call()

    # the text of backend errors can quote the checked content and loggers print chained
    # errors, `from None` keeps them out of there - code gets the original from `cause`
    except GuardrailsFailure as exc:
        _record_verdict("failed", kind=kind, mode=mode)
        raise exc from None

    except Exception as exc:
        _record_verdict("failed", kind=kind, mode=mode)
        raise guardrails_failure(kind, exc, error_type=type(exc).__name__) from None

    except BaseException as exc:
        if isinstance(exc, CancelledError) and not cancellation_requested():
            # The backend awaited something cancelled, callers would take it for a cancellation
            # of their own. Its message could come from the backend.
            _record_verdict("failed", kind=kind, mode=mode)
            raise guardrails_failure(
                kind,
                RuntimeError("Guardrails backend was cancelled from within"),
                error_type="CancelledError",
            ) from None

        _record_verdict("cancelled", kind=kind, mode=mode)
        raise


def guardrails_failure(
    kind: _Kind,
    cause: Exception,
    /,
    *,
    error_type: str,
) -> GuardrailsFailure:
    return GuardrailsFailure(
        f"{_kind_label(kind)} guardrails failed: {error_type}",
        cause=cause,
        meta={"error_type": error_type},
    )


def _kind_label(
    kind: _Kind,
) -> str:
    match kind:
        case "safety":
            return "Safety"

        case "moderation.input":
            return "Input moderation"

        case "moderation.output":
            return "Output moderation"

        case "quality":
            return "Quality"

        case "privacy":
            return "Privacy"


def _record_findings(
    assessment: GuardrailsAssessment,
    /,
    *,
    kind: _Kind,
    mode: GuardrailsRedactingMode,
) -> None:
    # rules and scores only - content, matched text and meta never reach telemetry
    for rule, violation in assessment.violations.items():
        ctx.record_info(
            metric="guardrails.violations",
            value=1,
            unit="count",
            kind="counter",
            attributes={
                "guardrails.kind": kind,
                "guardrails.mode": mode,
                "guardrails.rule": rule,
            },
        )
        ctx.record_warning(
            event="guardrails.violation",
            attributes={
                "guardrails.kind": kind,
                "guardrails.mode": mode,
                "guardrails.rule": rule,
                "guardrails.score": None if violation.score is None else violation.score.value,
                "guardrails.threshold": None
                if violation.score is None
                else violation.score.threshold,
            },
        )

    for rule, near_miss in assessment.near_misses.items():
        ctx.record_info(
            metric="guardrails.near_misses",
            value=1,
            unit="count",
            kind="counter",
            attributes={
                "guardrails.kind": kind,
                "guardrails.rule": rule,
            },
        )
        ctx.record_info(
            event="guardrails.near_miss",
            attributes={
                "guardrails.kind": kind,
                "guardrails.rule": rule,
                "guardrails.score": None if near_miss.score is None else near_miss.score.value,
                "guardrails.threshold": None
                if near_miss.score is None
                else near_miss.score.threshold,
            },
        )


def _record_verdict(
    outcome: _Outcome,
    /,
    *,
    kind: _Kind,
    mode: GuardrailsRedactingMode,
) -> None:
    ctx.record_info(
        metric="guardrails.verdicts",
        value=1,
        unit="count",
        kind="counter",
        attributes={
            "guardrails.kind": kind,
            "guardrails.mode": mode,
            "guardrails.outcome": outcome,
        },
    )
