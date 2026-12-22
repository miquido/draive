from collections.abc import Callable, Mapping
from typing import Any, overload

from haiway import State, statemethod

from draive.guardrails._translation import translated
from draive.guardrails.metrics import guardrails_verdict
from draive.guardrails.moderation.types import (
    GuardrailsInputModerationException,
    GuardrailsModerationChecking,
    GuardrailsModerationException,
    GuardrailsOutputModerationException,
)
from draive.guardrails.types import GuardrailsException
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsModeration",)


async def _no_moderation(
    content: MultimodalContent,
    /,
    **extra: Any,
) -> None:
    pass


def _blocked[Verdict: GuardrailsModerationException](
    verdict: type[Verdict],
    /,
    *,
    label: str,
    content: MultimodalContent,
) -> Callable[[GuardrailsException], Verdict]:
    def blocked(exc: GuardrailsException) -> Verdict:
        violations: Mapping[str, float]
        replacement: MultimodalContent | None
        match exc:
            case GuardrailsModerationException():
                violations = exc.violations
                replacement = exc.replacement

            case _:  # any other guardrails exception is a single violation
                violations = {str(exc): 1.0}
                replacement = None

        return verdict(
            f"{label} moderation guardrails triggered: {exc}",
            content=content,
            violations=violations,
            replacement=replacement,
            meta=exc.meta,
        )

    return blocked


class GuardrailsModeration(State):
    @overload
    @classmethod
    async def check_input(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None: ...

    @overload
    async def check_input(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None: ...

    @statemethod
    @guardrails_verdict("moderation.input")
    async def check_input(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None:
        """Check user input against the moderation rules.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the guardrails implementation.

        Raises
        ------
        GuardrailsInputModerationException
            When the input violates the moderation rules.
        GuardrailsFailure
            When the moderation itself fails.
        """
        content = MultimodalContent.of(content)

        await translated(
            self._input_checking(
                content,
                **extra,
            ),
            verdict=GuardrailsInputModerationException,
            blocked=_blocked(GuardrailsInputModerationException, label="Input", content=content),
            failure="Input moderation guardrails failed",
        )

    @overload
    @classmethod
    async def check_output(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None: ...

    @overload
    async def check_output(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None: ...

    @statemethod
    @guardrails_verdict("moderation.output")
    async def check_output(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> None:
        """Check model output against the moderation rules.

        Parameters
        ----------
        content : Multimodal
            Content to check.
        **extra : Any
            Additional options forwarded to the guardrails implementation.

        Raises
        ------
        GuardrailsOutputModerationException
            When the output violates the moderation rules.
        GuardrailsFailure
            When the moderation itself fails.
        """
        content = MultimodalContent.of(content)

        await translated(
            self._output_checking(
                content,
                **extra,
            ),
            verdict=GuardrailsOutputModerationException,
            blocked=_blocked(GuardrailsOutputModerationException, label="Output", content=content),
            failure="Output moderation guardrails failed",
        )

    _input_checking: GuardrailsModerationChecking = _no_moderation
    _output_checking: GuardrailsModerationChecking

    def __init__(
        self,
        input_checking: GuardrailsModerationChecking = _no_moderation,
        output_checking: GuardrailsModerationChecking = _no_moderation,
    ) -> None:
        super().__init__(
            _input_checking=input_checking,
            _output_checking=output_checking,
        )
