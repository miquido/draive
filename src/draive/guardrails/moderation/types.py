from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from haiway import Meta, MetaValues

from draive.guardrails.types import GuardrailsAssessment, GuardrailsException, GuardrailsViolation
from draive.multimodal import MultimodalContent

__all__ = (
    "GuardrailsInputModerationException",
    "GuardrailsModerationChecking",
    "GuardrailsModerationException",
    "GuardrailsOutputModerationException",
)


class GuardrailsModerationException(GuardrailsException):
    """Content violated the moderation rules of a blocking check.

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

    __slots__ = ("content", "violations")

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


class GuardrailsInputModerationException(GuardrailsModerationException):
    """Input violated the moderation rules of a blocking check."""


class GuardrailsOutputModerationException(GuardrailsModerationException):
    """Output violated the moderation rules of a blocking check."""


@runtime_checkable
class GuardrailsModerationChecking(Protocol):
    """Moderation backend, reporting violations and near misses by its assessment."""

    async def __call__(
        self,
        content: MultimodalContent,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...
