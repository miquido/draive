from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from haiway import Missing

from draive.guardrails.types import (
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.models import ModelOutputFailed
from draive.models.metrics import provider_rate_limit

__all__ = (
    "moderation_failure",
    "reported_finding",
    "verified_near_miss_floor",
)


@contextmanager
def moderation_failure(
    *,
    provider: str,
    model: str,
) -> Generator[None]:
    # the text of provider errors can quote the moderated content - it is neither logged nor
    # repeated, code can reach the original through the suppressed `__context__`
    try:
        yield

    except Exception as exc:
        reason: str = f"moderation request failed - {type(exc).__name__}"
        # the status is what tells apart errors of an sdk with a single error type
        if isinstance(status := getattr(exc, "status_code", None), int):
            reason = f"{reason} (HTTP {status})"

        raise (
            provider_rate_limit(provider=provider, model=model, error=exc)
            or ModelOutputFailed(
                provider=provider,
                model=model,
                reason=reason,
            )
        ) from None


def verified_near_miss_floor(
    value: Any,
) -> float | Missing:
    # provider scores are within [0, 1], a floor outside of it never or always matches
    if value is Missing or 0 <= value <= 1:
        return value

    raise ValueError(f"Near miss floor has to be a value between 0 and 1, received: {value}")


def reported_finding(
    *,
    score: float | None,
    flagged: bool,
    threshold: float | None,
    floor: float | Missing,
) -> GuardrailsFinding | None:
    if score is None:
        # without a score only the provider flag can tell
        return GuardrailsViolation(score=None) if flagged else None

    # a configured threshold replaces the provider flag, which decides
    # only for rules without a threshold
    violated: bool = flagged if threshold is None else score >= threshold
    guardrails_score = GuardrailsScore(
        value=score,
        threshold=threshold,
        worse="higher",
    )
    if violated:
        return GuardrailsViolation(score=guardrails_score)

    if floor is not Missing and score >= floor:
        return GuardrailsNearMiss(score=guardrails_score)

    return None
