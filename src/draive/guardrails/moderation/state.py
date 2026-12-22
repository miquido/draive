from collections.abc import Callable
from typing import Any, overload

from haiway import State, statemethod

from draive.guardrails._enforcement import enforced_assessment
from draive.guardrails.moderation.types import (
    GuardrailsInputModerationException,
    GuardrailsModerationChecking,
    GuardrailsModerationException,
    GuardrailsOutputModerationException,
)
from draive.guardrails.types import GuardrailsAssessment, GuardrailsMode
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsModeration",)


def _blocked[Blocked: GuardrailsModerationException](
    exception: type[Blocked],
    /,
    *,
    label: str,
    content: MultimodalContent,
) -> Callable[[GuardrailsAssessment], Blocked]:
    def blocked(assessment: GuardrailsAssessment) -> Blocked:
        # rule identifiers only, the message never carries the content
        return exception(
            f"{label} moderation guardrails triggered: {', '.join(sorted(assessment.violations))}",
            violations=assessment.violations,
            content=content,
            meta=assessment.meta,
        )

    return blocked


class GuardrailsModeration(State):
    """Moderation of input and output content, each direction with its backend and mode.

    Parameters
    ----------
    input_checking : GuardrailsModerationChecking
        Backend checking input content.
    input_mode : GuardrailsMode
        Mode of input checks.
    output_checking : GuardrailsModerationChecking
        Backend checking output content.
    output_mode : GuardrailsMode
        Mode of output checks.
    """

    @overload
    @classmethod
    async def check_input(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @overload
    async def check_input(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @statemethod
    async def check_input(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Check user input against the moderation rules in the input mode.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the input backend.

        Returns
        -------
        GuardrailsAssessment
            The backend's assessment, when the check does not raise.

        Raises
        ------
        GuardrailsInputModerationException
            When the input has a violation in blocking mode.
        GuardrailsFailure
            When the moderation itself fails, in every mode.
        ContextStateMissing
            When called on the class with no moderation bound in the context.
        """
        checked: MultimodalContent = MultimodalContent.of(content)
        return await enforced_assessment(
            lambda: self._input_checking(checked, **extra),
            kind="moderation.input",
            mode=self.input_mode,
            blocked=_blocked(GuardrailsInputModerationException, label="Input", content=checked),
        )

    @overload
    @classmethod
    async def check_output(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @overload
    async def check_output(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @statemethod
    async def check_output(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Check model output against the moderation rules in the output mode.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the output backend.

        Returns
        -------
        GuardrailsAssessment
            The backend's assessment, when the check does not raise.

        Raises
        ------
        GuardrailsOutputModerationException
            When the output has a violation in blocking mode.
        GuardrailsFailure
            When the moderation itself fails, in every mode.
        ContextStateMissing
            When called on the class with no moderation bound in the context.
        """
        checked: MultimodalContent = MultimodalContent.of(content)
        return await enforced_assessment(
            lambda: self._output_checking(checked, **extra),
            kind="moderation.output",
            mode=self.output_mode,
            blocked=_blocked(GuardrailsOutputModerationException, label="Output", content=checked),
        )

    input_mode: GuardrailsMode
    output_mode: GuardrailsMode
    _input_checking: GuardrailsModerationChecking
    _output_checking: GuardrailsModerationChecking

    def __init__(
        self,
        input_checking: GuardrailsModerationChecking,
        input_mode: GuardrailsMode,
        output_checking: GuardrailsModerationChecking,
        output_mode: GuardrailsMode,
    ) -> None:
        super().__init__(
            input_mode=input_mode,
            output_mode=output_mode,
            _input_checking=input_checking,
            _output_checking=output_checking,
        )
