from typing import Any, overload

from haiway import State, statemethod

from draive.guardrails._enforcement import enforced_protection
from draive.guardrails.safety.regex import guardrails_regex_sanitizer
from draive.guardrails.safety.types import GuardrailsSafetyException
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsProtectedContent,
    GuardrailsRedacting,
    GuardrailsRedactingMode,
)
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsSafety",)


class GuardrailsSafety(State):
    """Safety guardrails checking content for prompt injection.

    Parameters
    ----------
    mode : GuardrailsRedactingMode
        What a check does with the assessment: ``blocking`` raises on any violation,
        ``recording`` lets the content through unchanged, ``redacting`` hands onward the
        content as the sanitizer redacted it and raises on a violation it cannot redact.
    sanitization : GuardrailsRedacting
        Sanitizer assessing and redacting the content, the default regex rules when omitted.
    """

    @overload
    @classmethod
    async def sanitize(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent: ...

    @overload
    async def sanitize(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent: ...

    @statemethod
    async def sanitize(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent:
        """Check the content for prompt injection and apply the mode.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the sanitizer.

        Returns
        -------
        GuardrailsProtectedContent
            The content to use onward with the sanitizer's assessment: the redacted content in
            redacting mode, the input otherwise.

        Raises
        ------
        GuardrailsSafetyException
            When the content has a violation in blocking mode, or a violation the sanitizer
            cannot redact in redacting mode.
        GuardrailsFailure
            When the sanitizer fails.
        ContextStateMissing
            When called on the class with no safety guardrails bound in the context.
        """
        checked: MultimodalContent = MultimodalContent.of(content)

        def blocked(assessment: GuardrailsAssessment) -> GuardrailsSafetyException:
            return GuardrailsSafetyException(
                f"Safety guardrails triggered: {', '.join(sorted(assessment.violations))}",
                violations=assessment.violations,
                content=checked,
                meta=assessment.meta,
            )

        return await enforced_protection(
            lambda: self._sanitization(
                checked,
                **extra,
            ),
            kind="safety",
            mode=self.mode,
            content=checked,
            blocked=blocked,
        )

    mode: GuardrailsRedactingMode
    _sanitization: GuardrailsRedacting

    def __init__(
        self,
        mode: GuardrailsRedactingMode,
        sanitization: GuardrailsRedacting = guardrails_regex_sanitizer(),  # noqa: B008
    ) -> None:
        super().__init__(
            mode=mode,
            _sanitization=sanitization,
        )
