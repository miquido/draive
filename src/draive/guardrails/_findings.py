from draive.guardrails.types import GuardrailsFinding, GuardrailsViolation

__all__ = ("merged_finding",)


def merged_finding(
    current: GuardrailsFinding | None,
    candidate: GuardrailsFinding,
    /,
) -> GuardrailsFinding:
    # one finding per rule across the results of a backend: a violation wins over a near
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
