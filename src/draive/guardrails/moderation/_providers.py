from typing import Any

from haiway import Missing

from draive.guardrails.types import (
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)

__all__ = (
    "reported_finding",
    "verified_near_miss_floor",
)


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
