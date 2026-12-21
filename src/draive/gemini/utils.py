from collections.abc import Callable
from typing import Any, Literal, cast, overload

from google.genai.errors import APIError
from google.genai.types import SpeechConfigDict, ThinkingConfigDict, ThinkingLevel
from haiway import BasicValue, Missing

from draive.gemini.config import GeminiConfig
from draive.models import ModelException, ModelOutputFailed, model_rate_limit
from draive.models.metrics import RATE_LIMIT_STATUS as RATE_LIMIT_STATUS_CODE

__all__ = (
    "RATE_LIMIT_STATUS_CODE",
    "UNAVAILABLE_STATUS_CODE",
    "api_failure",
    "combined_input_tokens",
    "quota_limit",
    "quota_limit_details",
    "speech_config",
    "thinking_config",
    "unwrap_missing",
)

UNAVAILABLE_STATUS_CODE = 503


@overload
def unwrap_missing[Value](
    value: Value | Missing,
    /,
    default: Value,
) -> Value: ...


@overload
def unwrap_missing[Value](
    value: Value | Missing,
    /,
    default: Value | None = None,
) -> Value | None: ...


@overload
def unwrap_missing[Value, Result](
    value: Value | Missing,
    /,
    default: Value,
    *,
    transform: Callable[[Value], Result],
) -> Result: ...


@overload
def unwrap_missing[Value, Result](
    value: Value | Missing,
    /,
    default: Value | None = None,
    *,
    transform: Callable[[Value], Result],
) -> Result | None: ...


def unwrap_missing[Value, Result](
    value: Value | Missing,
    /,
    default: Result | Value | None = None,
    *,
    transform: Callable[[Value], Result] | None = None,
) -> Result | Value | None:
    if value is Missing:
        return default

    elif transform is not None:
        return transform(cast(Value, value))

    else:
        return cast(Result, value)


def combined_input_tokens(
    prompt_tokens: int | None,
    tool_use_prompt_tokens: int | None,
    /,
) -> int | None:
    # tool use prompt tokens are reported separately from the prompt tokens
    if prompt_tokens is None:
        return tool_use_prompt_tokens

    if tool_use_prompt_tokens is None:
        return prompt_tokens

    return prompt_tokens + tool_use_prompt_tokens


def speech_config(
    config: GeminiConfig,
    /,
) -> SpeechConfigDict | None:
    if config.speech_voice_name is Missing and config.speech_language_code is Missing:
        return None

    speech_config: SpeechConfigDict = {}
    if config.speech_voice_name is not Missing:
        speech_config["voice_config"] = {
            "prebuilt_voice_config": {
                "voice_name": config.speech_voice_name,
            },
        }

    if config.speech_language_code is not Missing:
        speech_config["language_code"] = config.speech_language_code

    return speech_config


def thinking_config(
    config: GeminiConfig,
    /,
) -> ThinkingConfigDict | None:
    if config.thinking_level is Missing:
        return None

    return {
        "include_thoughts": True,
        "thinking_level": _resolve_thinking_level(config.thinking_level),
    }


def _resolve_thinking_level(
    level: Literal["minimal", "low", "medium", "high", "xhigh"],
    /,
) -> ThinkingLevel:
    match level:
        case "minimal":
            return ThinkingLevel.MINIMAL

        case "low":
            return ThinkingLevel.LOW

        case "medium":
            return ThinkingLevel.MEDIUM

        case "high":
            return ThinkingLevel.HIGH

        case "xhigh":
            return ThinkingLevel.XHIGH


def api_failure(
    error: APIError,
    /,
    *,
    provider: str,
    model: str,
) -> ModelException:
    """Translate a Gemini SDK error into a typed model failure.

    Parameters
    ----------
    error
        SDK error raised by the request.
    provider
        Provider identifier used for the request.
    model
        Provider model identifier used for the request.

    Returns
    -------
    ModelException
        Rate limit for exhausted quotas, retryable rate limit for temporary unavailability
        and a generic output failure for any other error.
    """
    # the Live API reports failures through websocket close codes, so the failure
    # is also recognized from the reason carried within the error message
    details: str = str(error)
    if (
        error.code == RATE_LIMIT_STATUS_CODE
        or "RESOURCE_EXHAUSTED" in details
        or "quota" in details.lower()
    ):
        return model_rate_limit(
            provider=provider,
            model=model,
            retry_after=None,
            quota_limit=quota_limit(error),
        )

    if (
        error.code == UNAVAILABLE_STATUS_CODE
        or error.status == "UNAVAILABLE"
        or "UNAVAILABLE" in details
    ):
        # temporary capacity failures are retryable, same as rate limits
        return model_rate_limit(
            provider=provider,
            model=model,
            retry_after=None,
            error_code="unavailable",
        )

    return ModelOutputFailed(
        provider=provider,
        model=model,
        reason=details,
    )


def quota_limit(error: APIError) -> int | None:
    """Read the smallest enforced capacity from a Gemini quota failure.

    Parameters
    ----------
    error
        SDK error containing decoded JSON details.

    Returns
    -------
    int | None
        Smallest explicitly reported nonnegative quota, or None when unavailable.
        Missing values are not interpreted as zero.
    """
    # The SDK exposes decoded JSON as Any
    return quota_limit_details(cast(Any, error).details)


def quota_limit_details(details: Any) -> int | None:
    """Read the smallest enforced capacity from decoded Gemini error details.

    Parameters
    ----------
    details
        Decoded JSON error payload.

    Returns
    -------
    int | None
        Smallest explicitly reported nonnegative quota, or None when unavailable.
        Missing values are not interpreted as zero.
    """
    # Only structured QuotaFailure entries establish capacity.
    # Missing quotaValue must never be interpreted as zero.
    payload: BasicValue = details
    match payload:
        case {"error": {"details": list() as entries}} | {"details": list() as entries}:
            pass

        case _:
            return None

    limit: int | None = None
    for entry in entries:
        match entry:
            case {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure" | "google.rpc.QuotaFailure",
                "violations": list() as violations,
            }:
                for violation in violations:
                    match violation:
                        case {"quotaValue": str() | int() as value} if not isinstance(value, bool):
                            try:
                                resolved = int(value)

                            except ValueError:
                                continue

                            if resolved >= 0:
                                limit = resolved if limit is None else min(limit, resolved)

                        case _:
                            continue

            case _:
                continue

    return limit
