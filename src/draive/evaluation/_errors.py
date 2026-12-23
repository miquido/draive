from typing import Literal

from haiway import State, ctx

__all__ = (
    "EvaluationErrorLogging",
    "log_evaluation_error",
)


class EvaluationErrorLogging(State):
    # guardrails bind "type" around their backends - the text of an error can quote
    # the content they check
    detail: Literal["full", "type"] = "full"


def log_evaluation_error(
    subject: str,
    /,
    exception: Exception,
) -> None:
    match ctx.state(EvaluationErrorLogging).detail:
        case "full":
            ctx.log_error(
                f"{subject} failed due to an error",
                exception=exception,
            )

        case "type":
            ctx.log_error(f"{subject} failed due to {type(exception).__name__}")
