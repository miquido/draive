from collections.abc import Generator, Mapping
from typing import Any

from haiway import Missing, ctx
from openai.types import ModerationCreateResponse, ModerationMultiModalInputParam

from draive.guardrails import GuardrailsFailure
from draive.guardrails._findings import merged_finding
from draive.guardrails.moderation._providers import moderation_failure, reported_finding
from draive.guardrails.types import GuardrailsAssessment, GuardrailsFinding
from draive.models import record_guardrails_invocation
from draive.multimodal import ArtifactContent, Multimodal, MultimodalContent, TextContent
from draive.openai.api import OpenAIAPI
from draive.openai.config import OpenAIModerationConfig
from draive.resources import ResourceContent, ResourceReference

__all__ = ("OpenAIContentModeration",)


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
            Content to moderate, text, images and visible artifacts are sent to the provider.
        config : OpenAIModerationConfig | None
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
            When the content has a resource which is not an image, without calling the
            provider.
        ModelRateLimit
            When the provider answers with a rate limiting status.
        ModelOutputFailed
            When the provider call fails otherwise, naming only the type and status of the error.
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
            if not moderated_content:
                # only hidden artifacts, which are not moderated by design
                return GuardrailsAssessment(findings={})

            response: ModerationCreateResponse
            with moderation_failure(
                provider="openai",
                model=moderation_config.model,
            ):
                response = await self._client.moderations.create(
                    model=moderation_config.model,
                    input=moderated_content,
                )

            findings: dict[str, GuardrailsFinding] = {}
            for result in response.results:
                # the sdk mappings hold what was responded, including the categories
                # it does not declare, keyed by their wire names
                flags: Mapping[str, bool | None] = result.categories.model_dump(by_alias=True)
                scores: Mapping[str, float | None] = result.category_scores.model_dump(
                    by_alias=True
                )
                for wire_name in dict.fromkeys((*flags, *scores)):
                    category: str = wire_name.replace("/", "_").replace("-", "_")
                    threshold: float | Missing = getattr(
                        moderation_config,
                        f"{category}_threshold",
                        Missing,
                    )
                    finding: GuardrailsFinding | None = reported_finding(
                        score=scores.get(wire_name),
                        flagged=bool(flags.get(wire_name)),
                        threshold=None if threshold is Missing else threshold,
                        floor=moderation_config.near_miss_floor,
                    )
                    if finding is not None:
                        findings[category] = merged_finding(findings.get(category), finding)

            return GuardrailsAssessment(findings=findings)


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
