from collections.abc import Sequence
from typing import Any, Self, overload

from haiway import Meta, State, statemethod

from draive.evaluation import (
    EvaluatorResult,
    EvaluatorScenarioResult,
    PreparedEvaluator,
    PreparedEvaluatorScenario,
)
from draive.evaluation._errors import error_type
from draive.guardrails._enforcement import enforced_assessment, guardrails_failure
from draive.guardrails._findings import merged_finding
from draive.guardrails.quality.types import GuardrailsQualityException, GuardrailsQualityVerifying
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFinding,
    GuardrailsMode,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.multimodal import Multimodal, MultimodalContent

__all__ = ("GuardrailsQualityVerification",)


class GuardrailsQualityVerification(State):
    """Quality guardrails verifying content against quality requirements.

    Parameters
    ----------
    verifying : GuardrailsQualityVerifying
        Backend assessing the content; ``of`` creates one from an evaluator.
    mode : GuardrailsMode
        What a check does with the assessment: ``blocking`` raises on any violation,
        ``recording`` returns the assessment and lets the content through.
    """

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
            scenario name. No near misses are reported. An error of the evaluation is
            raised as ``GuardrailsFailure`` naming its type. Results keep only the text
            of an error, so its ``cause`` is a plain ``Exception`` holding that text.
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
                    raise guardrails_failure(
                        "quality",
                        error,  # rebuilt by the result, which keeps no original
                        error_type=error_type(evaluated.meta),
                    )

            if result.passed:
                return GuardrailsAssessment(findings={})

            findings: dict[str, GuardrailsFinding] = {}
            if isinstance(result, EvaluatorScenarioResult) and not result.results:
                findings[result.scenario] = GuardrailsViolation(score=None)

            else:
                for evaluated in results:
                    if not evaluated.passed:
                        findings[evaluated.evaluator] = merged_finding(
                            findings.get(evaluated.evaluator),
                            GuardrailsViolation(
                                score=GuardrailsScore(
                                    value=evaluated.score,
                                    threshold=evaluated.threshold,
                                    worse="lower",
                                ),
                            ),
                        )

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
        ContextStateMissing
            When called on the class with no verification bound in the context.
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
