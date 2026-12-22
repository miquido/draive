from collections.abc import Mapping

from haiway import Meta, MetaValues

from draive.guardrails.types import GuardrailsException, GuardrailsViolation
from draive.multimodal import MultimodalContent

__all__ = ("GuardrailsSafetyException",)


class GuardrailsSafetyException(GuardrailsException):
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
