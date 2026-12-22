from typing import Any

from haiway import Missing

from draive.guardrails.types import GuardrailsFinding, GuardrailsViolation

__all__ = (
    "merged_finding",
    "verified_near_miss_floor",
)


def verified_near_miss_floor(
    value: Any,
) -> float | Missing:
    # provider scores are within [0, 1], a floor outside of it never or always matches
    if value is Missing or 0 <= value <= 1:
        return value

    raise ValueError(f"Near miss floor has to be a value between 0 and 1, received: {value}")


def merged_finding(
    current: GuardrailsFinding | None,
    candidate: GuardrailsFinding,
    /,
) -> GuardrailsFinding:
    # one finding per rule across the results of a provider: a violation wins over a near
    # miss, and among findings of the same kind the worst score wins
    if current is None:
        return candidate

    if isinstance(current, GuardrailsViolation) is not isinstance(candidate, GuardrailsViolation):
        return current if isinstance(current, GuardrailsViolation) else candidate

    if candidate.score is None:
        return current

    if current.score is None:
        return candidate

    match candidate.score.worse:
        case "higher":
            return candidate if candidate.score.value > current.score.value else current

        case "lower":
            return candidate if candidate.score.value < current.score.value else current
