from typing import Literal

from haiway import Meta, State, ctx

__all__ = (
    "EvaluationErrorLogging",
    "error_meta",
    "error_type",
    "log_evaluation_error",
)


class EvaluationErrorLogging(State):
    # guardrails bind "type" around their backends - the text of an error can quote
    # the content they check
    detail: Literal["full", "type"] = "full"


def error_meta(
    exception: Exception,
    /,
) -> Meta:
    # results hold the text only, the type is what can be logged without quoting the content
    return Meta.empty.with_error(exception).updating(error_type=type(exception).__name__)


def error_type(
    meta: Meta,
    /,
) -> str:
    match meta.get("error_type"):
        case str() as name if name:
            return name

        case _:
            return Exception.__name__  # custom evaluators can store the text alone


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
