from collections.abc import Mapping

from haiway import Meta, MetaValues

from draive.guardrails.types import GuardrailsException, GuardrailsViolation
from draive.multimodal import MultimodalContent

__all__ = ("GuardrailsSafetyException",)


class GuardrailsSafetyException(GuardrailsException):
    """Content violated the safety rules of a check.

    Raised in blocking mode on any violation, and in redacting mode on a violation the
    sanitizer cannot redact.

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
