from typing import Any, overload

from haiway import State, statemethod

from draive.guardrails._enforcement import enforced_protection
from draive.guardrails.privacy.types import GuardrailsPrivacyException
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsProtectedContent,
    GuardrailsRedacting,
    GuardrailsRedactingMode,
)
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsPrivacy",)


class GuardrailsPrivacy(State):
    """Privacy guardrails checking content for personal data.

    Parameters
    ----------
    mode : GuardrailsRedactingMode
        What a check does with the assessment: ``blocking`` raises on any violation,
        ``recording`` lets the content through unchanged, ``redacting`` hands onward the
        content as the detector redacted it, with its restore.
    detecting : GuardrailsRedacting
        Detector assessing and redacting the content, e.g. ``guardrails_regex_pii_detector()``.
    """

    @overload
    @classmethod
    async def protect(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent: ...

    @overload
    async def protect(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent: ...

    @statemethod
    async def protect(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsProtectedContent:
        """Check the content for personal data and apply the mode.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the detector.

        Returns
        -------
        GuardrailsProtectedContent
            The content to use onward with the detector's assessment: the redacted content and
            its restore in redacting mode, the input otherwise.

        Raises
        ------
        GuardrailsPrivacyException
            When the content has a violation in blocking mode, or one the detector cannot
            redact in redacting mode.
        GuardrailsFailure
            When the detector fails.
        ContextStateMissing
            When called on the class with no privacy guardrails bound in the context.
        """
        checked: MultimodalContent = MultimodalContent.of(content)

        def blocked(assessment: GuardrailsAssessment) -> GuardrailsPrivacyException:
            return GuardrailsPrivacyException(
                f"Privacy guardrails triggered: {', '.join(sorted(assessment.violations))}",
                violations=assessment.violations,
                meta=assessment.meta,
            )

        return await enforced_protection(
            lambda: self._detecting(
                checked,
                **extra,
            ),
            kind="privacy",
            mode=self.mode,
            content=checked,
            blocked=blocked,
        )

    mode: GuardrailsRedactingMode
    _detecting: GuardrailsRedacting

    def __init__(
        self,
        mode: GuardrailsRedactingMode,
        detecting: GuardrailsRedacting,
    ) -> None:
        super().__init__(
            mode=mode,
            _detecting=detecting,
        )
