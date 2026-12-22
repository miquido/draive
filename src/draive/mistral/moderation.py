from collections.abc import Mapping
from typing import Any

from haiway import Missing, ctx
from mistralai.client.models import ModerationResponse

from draive.guardrails import GuardrailsFailure
from draive.guardrails.moderation._providers import merged_finding
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.mistral.api import MistralAPI
from draive.mistral.config import MistralModerationConfig
from draive.mistral.utils import mistral_failures
from draive.models import provider_failure, record_guardrails_invocation
from draive.multimodal import Multimodal, MultimodalContent
from draive.multimodal.artifact import ArtifactContent
from draive.multimodal.text import TextContent
from draive.resources.types import ResourceContent, ResourceReference

__all__ = ("MistralContentModeration",)


class MistralContentModeration(MistralAPI):
    async def content_verification(
        self,
        content: Multimodal,
        /,
        config: MistralModerationConfig | None = None,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Moderate content with the Mistral moderation endpoint.

        Parameters
        ----------
        content : Multimodal
            Content to moderate, text and visible artifacts are sent to the provider.
        config : MistralModerationConfig | None
            Moderation configuration, the contextual one when not given.
        **extra : Any
            Ignored, accepted for compatibility with ``GuardrailsModerationChecking``.

        Returns
        -------
        GuardrailsAssessment
            Violations and near misses of the moderation categories, empty when nothing
            was left to send.

        Raises
        ------
        GuardrailsFailure
            When the content has a resource, without calling the provider.
        """
        moderation_config: MistralModerationConfig = config or ctx.state(MistralModerationConfig)
        async with ctx.scope("guardrails.invocation"):
            record_guardrails_invocation(
                provider="mistral",
                model=moderation_config.model,
            )
            moderated_content: list[str] = []
            for part in MultimodalContent.of(content).parts:
                if isinstance(part, TextContent):
                    moderated_content.append(part.text)

                elif isinstance(part, ResourceContent | ResourceReference):
                    # the endpoint accepts text only, the uri of a reference is omitted
                    # as it can carry credentials within its userinfo or query
                    raise GuardrailsFailure(
                        f"Mistral moderation supports only text, got {part.mime_type}",
                        cause=ValueError(f"Unsupported media type: {part.mime_type}"),
                    )

                else:
                    assert isinstance(part, ArtifactContent)  # nosec: B101
                    if part.hidden:
                        continue  # skip hidden

                    moderated_content.append(part.to_str())

            if not moderated_content:
                # only hidden artifacts, which are not moderated by design
                return GuardrailsAssessment(findings={})

            response: ModerationResponse
            with provider_failure(
                provider="mistral",
                model=moderation_config.model,
                operation="moderation",
            ):
                with mistral_failures(model=moderation_config.model):
                    response = await self._client.classifiers.moderate_async(
                        model=moderation_config.model,
                        inputs=moderated_content,
                    )

            thresholds: Mapping[str, float] = (
                {}
                if moderation_config.category_thresholds is Missing
                else moderation_config.category_thresholds
            )
            findings: dict[str, GuardrailsFinding] = {}
            for result in response.results:
                flags: Mapping[str, bool] = result.categories or {}
                scores: Mapping[str, float] = result.category_scores or {}
                for category in dict.fromkeys((*flags, *scores)):
                    finding: GuardrailsFinding | None = _finding(
                        score=scores.get(category),
                        flagged=flags.get(category, False),
                        threshold=thresholds.get(category),
                        floor=moderation_config.near_miss_floor,
                    )
                    if finding is not None:
                        findings[category] = merged_finding(findings.get(category), finding)

            return GuardrailsAssessment(findings=findings)


def _finding(
    *,
    score: float | None,
    flagged: bool,
    threshold: float | None,
    floor: float | Missing,
) -> GuardrailsFinding | None:
    if score is None:
        # without a score only the provider flag can tell
        return GuardrailsViolation(score=None) if flagged else None

    # a configured threshold replaces the provider flag, which decides
    # only for categories without a threshold
    violated: bool = flagged if threshold is None else score >= threshold
    guardrails_score = GuardrailsScore(
        value=score,
        threshold=threshold,
        worse="higher",
    )
    if violated:
        return GuardrailsViolation(score=guardrails_score)

    if floor is not Missing and score >= floor:
        return GuardrailsNearMiss(score=guardrails_score)

    return None
