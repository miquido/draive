import math
import random
from collections.abc import Coroutine, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Final, cast

from haiway import Missing, ObservabilityAttribute, ctx, gather

from draive.models.types import (
    DecisionCheck,
    DecisionChoice,
    DecisionQuestion,
    DecisionRating,
    DecisionSelection,
    ModelException,
    ModelInputInvalid,
    ModelOutputFailed,
    ModelOutputSelection,
    ModelQuotaLimit,
    ModelRateLimit,
    ModelTools,
    ModelToolSpecification,
)

__all__ = (
    "INPUT_REFUSED_STATUSES",
    "RATE_LIMIT_STATUS",
    "bedrock_input_refused",
    "model_rate_limit",
    "provider_failure",
    "provider_gather",
    "provider_rate_limit",
    "record_decision_invocation",
    "record_decision_metrics",
    "record_embedding_invocation",
    "record_embedding_metrics",
    "record_guardrails_invocation",
    "record_model_invocation",
    "record_usage_metrics",
    "request_building",
    "zero_quota",
)


def record_model_invocation(
    *,
    provider: str,
    model: str,
    tools: ModelTools,
    output: ModelOutputSelection,
    **other: ObservabilityAttribute | Missing | None,
) -> None:
    """Record attributes describing a model invocation within the current scope.

    Parameters
    ----------
    provider : str
        Provider identifier used for the invocation.
    model : str
        Provider model identifier used for the invocation.
    tools : ModelTools
        Tools offered to the model, recorded by name together with the selection mode.
    output : ModelOutputSelection
        Requested output selection.
    **other : ObservabilityAttribute | Missing | None
        Additional provider specific attributes recorded with the ``model.`` prefix.
    """
    model_output: str
    if isinstance(output, type):
        model_output = f"state:{output.__name__}"

    else:
        model_output = str(output)

    model_tools_selection: str
    if isinstance(tools.selection, ModelToolSpecification):
        model_tools_selection = f"tool:{tools.selection.name}"

    else:
        model_tools_selection = tools.selection

    ctx.record_info(
        attributes={
            "model.provider": provider,
            "model.name": model,
            "model.tools": [tool.name for tool in tools.specification],
            "model.tools.selection": model_tools_selection,
            "model.output": model_output,
            **{f"model.{key}": value for key, value in other.items()},
        }
    )


def model_rate_limit(
    *,
    provider: str,
    model: str,
    retry_after: str | float | None,
    error_code: str | None = None,
    quota_limit: int | None = None,
) -> ModelRateLimit | ModelQuotaLimit:
    """Record a rate limit event and build the matching exception.

    Every provider reports rate limiting differently, recording it through a single
    helper keeps the observed attributes identical regardless of which one applied it.

    Parameters
    ----------
    provider : str
        Provider identifier that applied the limit.
    model : str
        Provider model identifier affected by the limit.
    retry_after : str | float | None
        Delay before a retry, either already resolved or as reported by the provider.
        A missing, unparseable or non finite value falls back to a randomized short delay, which
        spreads retries of concurrent requests instead of aligning them. Negative
        values are clamped to zero.
    error_code : str | None, default=None
        Structured provider error code, used to recognize exhausted quota.
    quota_limit : int | None, default=None
        Enforced capacity from structured quota failure details, when available.
        An explicit zero is a quota failure regardless of a reported retry delay.

    Returns
    -------
    ModelRateLimit | ModelQuotaLimit
        Exception to raise for the recorded limit. Explicit quota failures have no
        retry delay and are not subclasses of ``ModelRateLimit``.
    """
    reason: str | None = None
    if quota_limit == 0:
        reason = "Provider reported zero quota capacity"

    elif error_code in ("insufficient_quota", "billing_hard_limit_reached"):
        reason = f"Provider reported {error_code}"

    if reason is not None:
        ctx.record_warning(
            event="model.quota_limit",
            attributes={
                "model.provider": provider,
                "model.name": model,
                "model.quota_limit.reason": reason,
            },
        )
        return ModelQuotaLimit(
            provider=provider,
            model=model,
            reason=reason,
        )

    delay: float | None
    match retry_after:
        case float() as retry_delay:
            delay = retry_delay

        case int() as convertable:
            delay = float(convertable)

        case str() as described:
            try:
                delay = float(described)

            except ValueError:
                delay = _http_date_delay(described)

        case _:
            delay = None

    if delay is not None:
        delay = max(delay, 0.0) if math.isfinite(delay) else None

    ctx.record_warning(
        event="model.rate_limit",
        attributes={
            "model.provider": provider,
            "model.name": model,
            "model.retry_after": delay,
        },
    )

    return ModelRateLimit(
        provider=provider,
        model=model,
        retry_after=delay if delay is not None else random.uniform(0.3, 3.0),  # nosec: B311
    )


def _http_date_delay(
    value: str,
    /,
) -> float | None:
    try:
        moment: datetime = parsedate_to_datetime(value)

    except TypeError, ValueError, IndexError:
        return None

    if moment.tzinfo is None:  # HTTP dates are GMT, treat zone-less values as UTC
        moment = moment.replace(tzinfo=UTC)

    return (moment - datetime.now(UTC)).total_seconds()


def record_guardrails_invocation(
    *,
    provider: str,
    model: str | None = None,
    **other: ObservabilityAttribute,
) -> None:
    """Record attributes describing a guardrails provider invocation.

    Parameters
    ----------
    provider : str
        Provider identifier used for the invocation.
    model : str | None, default=None
        Provider model identifier, when the provider uses a model.
    **other : ObservabilityAttribute
        Additional attributes recorded with the ``guardrails.`` prefix.
    """
    ctx.record_info(
        attributes={
            "guardrails.provider": provider,
            "guardrails.model": model,
            **{f"guardrails.{key}": value for key, value in other.items()},
        }
    )


def record_decision_invocation(
    *,
    provider: str,
    model: str | None = None,
    questions: Sequence[DecisionQuestion],
    **other: ObservabilityAttribute,
) -> None:
    """Record attributes describing a decision invocation within the current scope.

    Parameters
    ----------
    provider : str
        Provider identifier used for the invocation.
    model : str | None, default=None
        Provider model identifier, when the backend uses a model.
    questions : Sequence[DecisionQuestion]
        Questions asked, recorded by identifier together with their kinds.
    **other : ObservabilityAttribute
        Additional attributes recorded with the ``decision.`` prefix.
    """
    ctx.record_info(
        attributes={
            "decision.provider": provider,
            "decision.model": model,
            "decision.questions": [question.identifier for question in questions],
            "decision.question_types": [_question_type(question) for question in questions],
            **{f"decision.{key}": value for key, value in other.items()},
        }
    )


def _question_type(
    question: DecisionQuestion,
    /,
) -> str:
    match question:
        case DecisionCheck():
            return "check"

        case DecisionChoice():
            return "choice"

        case DecisionSelection():
            return "selection"

        case DecisionRating():
            return "rating"


def record_decision_metrics(
    *,
    provider: str,
    model: str | None = None,
    questions: int | None = None,
    requests: int | None = None,
) -> None:
    """Record counters describing the work done by a decision backend.

    Parameters
    ----------
    provider : str
        Provider identifier used for the request.
    model : str | None, default=None
        Provider model identifier, when the backend uses a model.
    questions : int | None, default=None
        Number of questions sent to the backend, a selection counts every option
        it is resolved into.
    requests : int | None, default=None
        Number of requests the questions were sent within, i.e. one completion per
        question for completion based decisions.
    """
    attributes: dict[str, str] = {"decision.provider": provider}
    if model is not None:
        attributes["decision.model"] = model

    if questions is not None:
        ctx.record_info(
            metric="decision.questions",
            value=questions,
            unit="count",
            kind="counter",
            attributes=attributes,
        )

    if requests is not None:
        ctx.record_info(
            metric="decision.requests",
            value=requests,
            unit="count",
            kind="counter",
            attributes=attributes,
        )


def record_embedding_invocation(
    *,
    provider: str,
    model: str,
    embedding_type: str,
    batch_size: int,
    **other: ObservabilityAttribute,
) -> None:
    """Record attributes describing an embedding invocation within the current scope.

    Parameters
    ----------
    provider : str
        Provider identifier used for the invocation.
    model : str
        Provider model identifier used for the invocation.
    embedding_type : str
        Kind of embedded values, i.e. ``"text"`` or ``"image"``.
    batch_size : int
        Maximum number of values sent within a single request.
    **other : ObservabilityAttribute
        Additional attributes recorded with the ``embedding.`` prefix.
    """
    ctx.record_info(
        attributes={
            "embedding.provider": provider,
            "embedding.model": model,
            "embedding.type": embedding_type,
            "embedding.batch_size": batch_size,
            **{f"embedding.{key}": value for key, value in other.items()},
        }
    )


def record_embedding_metrics(
    *,
    provider: str,
    model: str,
    embedding_type: str,
    items: int | None = None,
    batches: int | None = None,
    input_tokens: int | None = None,
) -> None:
    """Record counters describing the work done by an embedding request.

    Parameters
    ----------
    provider : str
        Provider identifier used for the request.
    model : str
        Provider model identifier used for the request.
    embedding_type : str
        Kind of embedded values, i.e. ``"text"`` or ``"image"``.
    items : int | None, default=None
        Number of embedded values.
    batches : int | None, default=None
        Number of requests the values were split into.
    input_tokens : int | None, default=None
        Number of input tokens reported by the provider.
    """
    attributes: dict[str, str] = {
        "embedding.provider": provider,
        "embedding.model": model,
        "embedding.type": embedding_type,
    }

    if items is not None:
        ctx.record_info(
            metric="embedding.items",
            value=items,
            unit="count",
            kind="counter",
            attributes=attributes,
        )

    if batches is not None:
        ctx.record_info(
            metric="embedding.batches",
            value=batches,
            unit="count",
            kind="counter",
            attributes=attributes,
        )

    if input_tokens is not None:
        ctx.record_info(
            metric="embedding.input_tokens",
            value=input_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )


def record_usage_metrics(
    *,
    provider: str,
    model: str,
    input_tokens: int | None = None,
    cached_input_tokens: int | None = None,
    cache_write_input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_output_tokens: int | None = None,
) -> None:
    """Record token usage counters of a model invocation.

    Parameters
    ----------
    provider : str
        Provider identifier used for the invocation.
    model : str
        Provider model identifier used for the invocation.
    input_tokens : int | None, default=None
        Number of input tokens.
    cached_input_tokens : int | None, default=None
        Number of input tokens served from the provider cache.
    cache_write_input_tokens : int | None, default=None
        Number of input tokens written to the provider cache.
    output_tokens : int | None, default=None
        Number of output tokens.
    reasoning_output_tokens : int | None, default=None
        Number of output tokens spent on reasoning.
    """
    attributes: dict[str, str] = {
        "model.provider": provider,
        "model.name": model,
    }

    if input_tokens is not None:
        ctx.record_info(
            metric="model.input_tokens",
            value=input_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )

    if cached_input_tokens is not None:
        ctx.record_info(
            metric="model.input_tokens.cached",
            value=cached_input_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )

    if cache_write_input_tokens is not None:
        ctx.record_info(
            metric="model.input_tokens.cache_write",
            value=cache_write_input_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )

    if output_tokens is not None:
        ctx.record_info(
            metric="model.output_tokens",
            value=output_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )

    if reasoning_output_tokens is not None:
        ctx.record_info(
            metric="model.output_tokens.reasoning",
            value=reasoning_output_tokens,
            unit="tokens",
            kind="counter",
            attributes=attributes,
        )


@contextmanager
def provider_failure(
    *,
    provider: str,
    model: str,
    operation: str,
) -> Generator[None]:
    """Translate unexpected provider SDK errors into a typed model exception.

    Wraps a single provider call outside of the chat completion flow, i.e. embedding,
    moderation or image generation. Model exceptions already raised within, rate limits
    among them, are passed through untouched and cancellation is never intercepted.

    Parameters
    ----------
    provider : str
        Provider identifier used for the request.
    model : str
        Provider model identifier used for the request.
    operation : str
        Short operation name included in the error, i.e. ``"embedding"``.

    Raises
    ------
    ModelRateLimit
        When the provider answers with a rate limiting status.
    ModelOutputFailed
        When the wrapped call fails with any other exception.
    """
    try:
        yield

    except ModelException:
        raise

    except Exception as exc:
        rate_limit = provider_rate_limit(provider=provider, model=model, error=exc)
        if rate_limit is not None:
            raise rate_limit from exc

        ctx.log_error(
            f"{provider} {operation} request failed",
            exception=exc,
        )
        raise ModelOutputFailed(
            provider=provider,
            model=model,
            reason=f"{operation} request failed - {type(exc).__name__}: {exc}",
        ) from exc


@contextmanager
def request_building(
    *,
    provider: str,
    model: str,
) -> Generator[None]:
    """Translate errors raised while building a provider request into an input error.

    Wraps the preparation of a completion request, which runs before any provider call.
    An unsupported capability is not an invalid input, ``NotImplementedError`` is passed
    through untouched.

    Parameters
    ----------
    provider : str
        Provider identifier used for the request.
    model : str
        Provider model identifier used for the request.

    Raises
    ------
    NotImplementedError
        When the request uses a capability that is not supported.
    ModelInputInvalid
        When building the request fails with any other exception.
    """
    try:
        yield

    except NotImplementedError:
        raise

    except Exception as exc:
        raise ModelInputInvalid(
            provider=provider,
            model=model,
            reason=str(exc) or type(exc).__name__,
        ) from exc


async def provider_gather[Result](
    *awaitables: Coroutine[None, None, Result],
    provider: str,
    model: str,
    operation: str,
) -> Sequence[Result]:
    """Run provider calls concurrently translating failures into typed exceptions.

    The remaining calls are cancelled when one of them fails. When several fail together
    the first model exception is raised, or the first failure of any other kind.

    Parameters
    ----------
    *awaitables : Coroutine[None, None, Result]
        Provider calls to run concurrently.
    provider : str
        Provider identifier used for the requests.
    model : str
        Provider model identifier used for the requests.
    operation : str
        Short operation name included in the error, i.e. ``"embedding"``.

    Returns
    -------
    Sequence[Result]
        Results in the order of the given calls.

    Raises
    ------
    ModelOutputFailed
        When any of the calls fails with an unexpected exception.
    """
    with provider_failure(provider=provider, model=model, operation=operation):
        try:
            return await gather(*awaitables)

        except ExceptionGroup as group:
            # calls failing together are reported as a group, surface the primary failure
            # to keep typed exceptions, i.e. rate limits, recognizable
            raise _primary_failure(group) from None


def _primary_failure(
    group: BaseExceptionGroup[BaseException],
    /,
) -> BaseException:
    failures: list[BaseException] = []
    pending: list[BaseException] = list(group.exceptions)
    while pending:
        failure: BaseException = pending.pop(0)
        if isinstance(failure, BaseExceptionGroup):
            # nested groups keep their order
            pending[:0] = cast(BaseExceptionGroup[BaseException], failure).exceptions

        else:
            failures.append(failure)

    return next(
        (failure for failure in failures if isinstance(failure, ModelException)),
        failures[0],
    )


RATE_LIMIT_STATUS: Final[int] = 429
# answers to a request refused for what it contains, 400 can have other causes as well
INPUT_REFUSED_STATUSES: Final[frozenset[int]] = frozenset((400, 413, 422))
# Bedrock reports these matters of the account and of the model with the error of refused content,
# the beginning of the message is all that tells them apart. Any other message counts as a refusal.
_BEDROCK_SETUP_MESSAGES: Final[tuple[str, ...]] = (
    "Operation not allowed",
    "The provided model identifier is invalid",
    "Invocation of model ID ",  # with on-demand throughput isn't supported
    "data retention mode ",  # is not available for this model
)


def bedrock_input_refused(
    message: str,
    /,
) -> bool:
    # takes the message of a validation error, shared by all adapters using Bedrock
    return not message.startswith(_BEDROCK_SETUP_MESSAGES)


def zero_quota(
    headers: Mapping[str, str],
    names: Sequence[str],
    /,
) -> int | None:
    """Recognize a rate limit caused by a quota of zero in response headers.

    Parameters
    ----------
    headers : Mapping[str, str]
        Headers of the rate limited response.
    names : Sequence[str]
        Names of the headers reporting a quota capacity.

    Returns
    -------
    int | None
        ``0`` when any of the named headers reports a capacity of zero, otherwise ``None``.
        Values which are not numbers are ignored.
    """
    for name in names:
        value: str | None = headers.get(name)
        if value is None:
            continue

        try:
            if float(value) == 0:
                return 0

        except ValueError:
            continue

    return None


def provider_rate_limit(
    *,
    provider: str,
    model: str,
    error: Exception,
) -> ModelRateLimit | ModelQuotaLimit | None:
    """Recognize a rate limiting answer of a provider SDK.

    Provider SDKs share no common error type, they all expose the status of a failed
    request though, which is what is used to recognize the limit.

    Parameters
    ----------
    provider : str
        Provider identifier used for the request.
    model : str
        Provider model identifier used for the request.
    error : Exception
        Error raised by the provider SDK.

    Returns
    -------
    ModelRateLimit | ModelQuotaLimit | None
        Exception to raise when the error is a rate limit, otherwise ``None``.
    """
    if not _is_rate_limited(error):
        return None

    return model_rate_limit(
        provider=provider,
        model=model,
        retry_after=_retry_after(error),
    )


def _is_rate_limited(
    error: Exception,
    /,
) -> bool:
    # provider SDKs share no common error type, they all expose the status of a failed
    # request though, as `status_code` or `code`
    status: object = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)

    return status == RATE_LIMIT_STATUS


def _retry_after(
    error: Exception,
    /,
) -> str | None:
    # response headers are exposed directly or by the response depending on the SDK
    headers: object = getattr(error, "headers", None)
    if headers is None:
        headers = getattr(getattr(error, "response", None), "headers", None)

    if isinstance(headers, Mapping):
        for key, value in cast(Mapping[object, object], headers).items():
            if str(key).lower() == "retry-after" and isinstance(value, str):
                return value

    return None
