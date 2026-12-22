from collections.abc import Mapping, Sequence
from operator import attrgetter
from typing import Any, Self, overload

from haiway import Meta, State, statemethod

from draive.evaluation import (
    EvaluatorResult,
    EvaluatorScenarioResult,
    PreparedEvaluator,
    PreparedEvaluatorScenario,
)
from draive.guardrails._enforcement import enforced_assessment
from draive.guardrails.quality.types import GuardrailsQualityException, GuardrailsQualityVerifying
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFailure,
    GuardrailsMode,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsQualityVerification",)


class GuardrailsQualityVerification(State):
    @classmethod
    def of(
        cls,
        evaluator: PreparedEvaluatorScenario[MultimodalContent]
        | PreparedEvaluator[MultimodalContent],
        *,
        mode: GuardrailsMode,
    ) -> Self:
        """Create a verification backed by an evaluator or an evaluator scenario.

        Parameters
        ----------
        evaluator : PreparedEvaluatorScenario | PreparedEvaluator
            Evaluation of the content. Each result which has not passed is a violation keyed
            by the evaluator name; a scenario without results is a violation keyed by the
            scenario name. No near misses are reported.
        mode : GuardrailsMode
            Whether violations raise or are only recorded.

        Returns
        -------
        Self
            The verification State.
        """

        async def verifying(
            content: MultimodalContent,
            /,
            **extra: Any,
        ) -> GuardrailsAssessment:
            result: EvaluatorScenarioResult | EvaluatorResult = await evaluator(content)
            results: Sequence[EvaluatorResult] = (
                (result,) if isinstance(result, EvaluatorResult) else result.results
            )

            # an evaluation that errored is an infrastructure failure, not a quality verdict
            for evaluated in results:
                if (error := evaluated.meta.error) is not None:
                    raise GuardrailsFailure(
                        f"Quality guardrails failed: {error}",
                        cause=error,
                        meta={"error_type": error.__class__.__name__},
                    ) from error

            if result.passed:
                return GuardrailsAssessment(findings={})

            findings: Mapping[str, GuardrailsViolation]
            if isinstance(result, EvaluatorScenarioResult) and not result.results:
                findings = {result.scenario: GuardrailsViolation(score=None)}

            else:
                # sorted so that the lowest score wins for a repeated evaluator
                findings = {
                    evaluated.evaluator: GuardrailsViolation(
                        score=GuardrailsScore(
                            value=evaluated.score,
                            threshold=evaluated.threshold,
                            worse="lower",
                        ),
                    )
                    for evaluated in sorted(results, key=attrgetter("score"), reverse=True)
                    if not evaluated.passed
                }

            return GuardrailsAssessment(
                findings=findings,
                meta=Meta.of(
                    {
                        "performance": result.performance,
                        "report": result.report(detailed=True),
                    }
                ),
            )

        return cls(
            verifying=verifying,
            mode=mode,
        )

    @overload
    @classmethod
    async def verify(
        cls,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @overload
    async def verify(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment: ...

    @statemethod
    async def verify(
        self,
        content: Multimodal,
        /,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Verify the quality of the content.

        Parameters
        ----------
        content : Multimodal
            Content to verify.
        **extra : Any
            Additional options forwarded to the guardrails implementation.

        Returns
        -------
        GuardrailsAssessment
            What the verification found.

        Raises
        ------
        GuardrailsQualityException
            When the content does not meet the quality requirements in blocking mode.
        GuardrailsFailure
            When the verification itself fails, i.e. the evaluator errors.
        """
        content = MultimodalContent.of(content)

        return await enforced_assessment(
            lambda: self._verifying(
                content,
                **extra,
            ),
            kind="quality",
            mode=self.mode,
            blocked=lambda assessment: GuardrailsQualityException(
                f"Quality guardrails triggered: {', '.join(sorted(assessment.violations))}",
                violations=assessment.violations,
                content=content,
                meta=assessment.meta,
            ),
        )

    _verifying: GuardrailsQualityVerifying
    mode: GuardrailsMode

    def __init__(
        self,
        verifying: GuardrailsQualityVerifying,
        mode: GuardrailsMode,
    ) -> None:
        super().__init__(
            _verifying=verifying,
            mode=mode,
        )
