from collections.abc import Collection, Mapping
from typing import Any, Final, cast

from botocore.exceptions import ClientError

from draive.aws.types import AWSAccessDenied, AWSError, AWSResourceNotFound

__all__ = (
    "client_error_code",
    "contextual_message",
    "translated_client_error",
)

_ACCESS_DENIED_CODES: Final[frozenset[str]] = frozenset(
    {
        "accessdenied",
        "accessdeniedexception",
        "invalidaccesskeyid",
        "signaturedoesnotmatch",
    }
)
_ACCESS_DENIED_STATUSES: Final[frozenset[int]] = frozenset({401, 403})
_NOT_FOUND_STATUS: Final[int] = 404


def _response(
    error: ClientError,
    /,
) -> Mapping[str, Any]:
    # botocore leaves the parsed response untyped
    return cast(Mapping[str, Any], error.response)


def client_error_code(
    error: ClientError,
    /,
) -> str:
    return str(_response(error).get("Error", {}).get("Code") or "").strip()


def contextual_message(
    message: str,
    /,
    *,
    service: str,
    operation: str,
    resource: str,
) -> str:
    return (
        f"{message or 'AWS request failed'}"
        f" [provider=aws_{service} operation={operation} resource={resource}]"
    )


def translated_client_error(
    error: ClientError,
    /,
    *,
    service: str,
    operation: str,
    resource: str,
    uri: str,
    not_found: Collection[str],
) -> AWSError:
    response: Mapping[str, Any] = _response(error)
    error_info: Mapping[str, Any] = response.get("Error", {})
    status_code: int | None = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    code: str = client_error_code(error)
    message: str = contextual_message(
        str(error_info.get("Message") or str(error)).strip(),
        service=service,
        operation=operation,
        resource=resource,
    )

    # access is checked first, a denied request may also report the resource as missing
    if code.lower() in _ACCESS_DENIED_CODES or status_code in _ACCESS_DENIED_STATUSES:
        return AWSAccessDenied(
            uri=uri,
            code=code or None,
            message=message,
        )

    if code.lower() in not_found or status_code == _NOT_FOUND_STATUS:
        return AWSResourceNotFound(
            uri=uri,
            code=code or None,
            message=message,
        )

    return AWSError(
        uri=uri,
        code=code or None,
        message=message,
    )
