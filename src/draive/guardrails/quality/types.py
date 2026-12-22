from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from haiway import Meta, MetaValues

from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsException,
    GuardrailsViolation,
)
from draive.multimodal import MultimodalContent

__all__ = (
    "GuardrailsQualityException",
    "GuardrailsQualityVerifying",
)


class GuardrailsQualityException(GuardrailsException):
    """Content did not meet the quality requirements of a blocking check.

    Parameters
    ----------
    *args : object
        Exception arguments, the message names the violated rules.
    violations : Mapping[str, GuardrailsViolation]
        Violations of the assessment, keyed by rule identifier.
    content : MultimodalContent
        The checked content.
    meta : Meta | MetaValues | None
        Metadata of the assessment.
    """

    __slots__ = (
        "content",
        "violations",
    )

    def __init__(
        self,
        *args: object,
        violations: Mapping[str, GuardrailsViolation],
        content: MultimodalContent,
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(*args, meta=meta)
        self.violations: Mapping[str, GuardrailsViolation] = violations
        self.content: MultimodalContent = content


@runtime_checkable
class GuardrailsQualityVerifying(Protocol):
    """Quality backend, reporting what it found by its assessment."""

    async def __call__(
        self,
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...
