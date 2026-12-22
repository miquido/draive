from collections.abc import Generator, Sequence
from typing import Any, Final

from haiway import Missing, ctx
from openai.types import ModerationCreateResponse, ModerationMultiModalInputParam

from draive.guardrails import GuardrailsFailure
from draive.guardrails.moderation._providers import merged_finding
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.models import provider_failure, record_guardrails_invocation
from draive.multimodal import ArtifactContent, Multimodal, MultimodalContent, TextContent
from draive.openai.api import OpenAIAPI
from draive.openai.config import OpenAIModerationConfig
from draive.resources import ResourceContent, ResourceReference

__all__ = ("OpenAIContentModeration",)

# categories reported by the moderation models, each one pairing a flag within
# `categories` with a score within `category_scores` and a `<name>_threshold`
# configuration field
_MODERATION_CATEGORIES: Final[Sequence[str]] = (
    "harassment",
    "harassment_threatening",
    "hate",
    "hate_threatening",
    "illicit",
    "illicit_violent",
    "self_harm",
    "self_harm_instructions",
    "self_harm_intent",
    "sexual",
    "sexual_minors",
    "violence",
    "violence_graphic",
)


class OpenAIContentModeration(OpenAIAPI):
    async def content_moderation(
        self,
        content: Multimodal,
        /,
        *,
        config: OpenAIModerationConfig | None = None,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Moderate content with the OpenAI moderation endpoint.

        Parameters
        ----------
        content : Multimodal
            Content to moderate, text and images are sent to the provider.
        config : OpenAIModerationConfig | None
            Moderation configuration, the contextual one when not given.
        **extra : Any
            Ignored, accepted for compatibility with ``GuardrailsModerationChecking``.

        Returns
        -------
        GuardrailsAssessment
            Violations and near misses of the moderation categories.

        Raises
        ------
        GuardrailsFailure
            When the content has a resource which is not an image, without calling the
            provider.
        """
        moderation_config: OpenAIModerationConfig = config or ctx.state(OpenAIModerationConfig)
        async with ctx.scope("guardrails.invocation"):
            record_guardrails_invocation(
                provider="openai",
                model=moderation_config.model,
            )
            moderated_content: list[ModerationMultiModalInputParam] = list(
                _moderated_parts(MultimodalContent.of(content))
            )

            response: ModerationCreateResponse
            with provider_failure(
                provider="openai",
                model=moderation_config.model,
                operation="moderation",
            ):
                response = await self._client.moderations.create(
                    model=moderation_config.model,
                    input=moderated_content,
                )

            findings: dict[str, GuardrailsFinding] = {}
            for result in response.results:
                for category in _MODERATION_CATEGORIES:
                    finding: GuardrailsFinding | None = _finding(
                        score=getattr(result.category_scores, category),
                        flagged=bool(getattr(result.categories, category)),
                        threshold=getattr(moderation_config, f"{category}_threshold"),
                        floor=moderation_config.near_miss_floor,
                    )
                    if finding is not None:
                        findings[category] = merged_finding(findings.get(category), finding)

            return GuardrailsAssessment(findings=findings)


def _finding(
    *,
    score: float,
    flagged: bool,
    threshold: float | Missing,
    floor: float | Missing,
) -> GuardrailsFinding | None:
    # a configured threshold replaces the model provided category flag,
    # the flag is used only when no threshold was configured
    violated: bool = flagged if threshold is Missing else score >= threshold
    guardrails_score = GuardrailsScore(
        value=score,
        threshold=None if threshold is Missing else threshold,
        worse="higher",
    )
    if violated:
        return GuardrailsViolation(score=guardrails_score)

    if floor is not Missing and score >= floor:
        return GuardrailsNearMiss(score=guardrails_score)

    return None


def _moderated_parts(
    content: MultimodalContent,
    /,
) -> Generator[ModerationMultiModalInputParam]:
    # the endpoint accepts text and images only, anything else fails the check instead
    # of being reported as moderated
    for part in content.parts:
        if isinstance(part, TextContent):
            yield {
                "type": "text",
                "text": part.text,
            }

        elif isinstance(part, ResourceContent):
            if not part.mime_type.startswith("image"):
                raise _unsupported(part.mime_type)

            yield {
                "type": "image_url",
                "image_url": {"url": part.to_data_uri()},
            }

        elif isinstance(part, ResourceReference):
            if not part.mime_type.startswith("image"):
                # the uri is omitted, it can carry credentials within its userinfo or query
                raise _unsupported(part.mime_type)

            yield {
                "type": "image_url",
                "image_url": {"url": part.uri},
            }

        else:
            assert isinstance(part, ArtifactContent)  # nosec: B101
            if part.hidden:
                continue  # skip hidden

            yield {
                "type": "text",
                "text": part.to_str(),
            }


def _unsupported(
    mime_type: str,
    /,
) -> GuardrailsFailure:
    return GuardrailsFailure(
        f"OpenAI moderation supports only text and images, got {mime_type}",
        cause=ValueError(f"Unsupported media type: {mime_type}"),
    )
