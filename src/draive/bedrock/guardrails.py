from base64 import b64decode
from collections.abc import Generator, Mapping, Sequence
from typing import Any, Final, Literal

from haiway import asynchronous, ctx

from draive.bedrock.api import BedrockAPI
from draive.bedrock.config import BedrockInputGuardrailsConfig, BedrockOutputGuardrailsConfig
from draive.guardrails import GuardrailsFailure
from draive.guardrails._findings import merged_finding
from draive.guardrails.types import (
    GuardrailsAssessment,
    GuardrailsFinding,
    GuardrailsNearMiss,
    GuardrailsScore,
    GuardrailsViolation,
)
from draive.models import record_guardrails_invocation
from draive.multimodal import Multimodal, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference
from draive.resources._mime import is_text_mime_type

__all__ = ("BedrockGuardrails",)


# entries named by a field holding a provider type or a configured name:
# (policy, entries, naming field, rule prefix)
_NAMED_ENTRIES: Final[Sequence[tuple[str, str, str, str]]] = (
    ("contentPolicy", "filters", "type", ""),
    ("topicPolicy", "topics", "name", "topic:"),
    ("sensitiveInformationPolicy", "piiEntities", "type", "pii:"),
    ("contextualGroundingPolicy", "filters", "type", "grounding:"),
)
# word entries carry only the text they found, which never names a rule:
# (policy, entries, rule)
_WORD_ENTRIES: Final[Sequence[tuple[str, str, str]]] = (
    ("wordPolicy", "customWords", "word:custom"),
    ("wordPolicy", "managedWordLists", "word:managed"),
)


def _assessed_entries(
    response: Mapping[str, Any],
    /,
) -> Generator[tuple[str, str, Mapping[str, Any]]]:
    assessment: Mapping[str, Any]
    entry: Mapping[str, Any]
    for assessment in response.get("assessments", ()):
        for policy, entries, field, prefix in _NAMED_ENTRIES:
            for entry in assessment.get(policy, {}).get(entries, ()):
                if field in entry:
                    yield policy, f"{prefix}{entry[field]}", entry

        # the name of a regex is optional, its other fields hold content or a pattern
        for entry in assessment.get("sensitiveInformationPolicy", {}).get("regexes", ()):
            rule: str = f"regex:{entry['name']}" if "name" in entry else "regex"
            yield "sensitiveInformationPolicy", rule, entry

        for policy, entries, rule in _WORD_ENTRIES:
            for entry in assessment.get(policy, {}).get(entries, ()):
                yield policy, rule, entry


def _finding(
    policy: str,
    entry: Mapping[str, Any],
    /,
) -> GuardrailsFinding | None:
    action: Any = entry.get("action")
    if action in ("BLOCKED", "ANONYMIZED"):
        return GuardrailsViolation(score=_score(policy, entry))

    # detected but let through (detect mode), or rated by a content filter at any
    # confidence the filter strength let through
    if action == "NONE" and (
        entry.get("detected") is True
        or (policy == "contentPolicy" and entry.get("confidence") in ("LOW", "MEDIUM", "HIGH"))
    ):
        return GuardrailsNearMiss(score=_score(policy, entry))

    return None


def _score(
    policy: str,
    entry: Mapping[str, Any],
    /,
) -> GuardrailsScore | None:
    # only contextual grounding reports numbers, content scoring below the threshold
    # is detected
    if policy != "contextualGroundingPolicy":
        return None

    score: Any = entry.get("score")
    threshold: Any = entry.get("threshold")
    if score is None or threshold is None:
        return None

    return GuardrailsScore(
        value=score,
        threshold=threshold,
        worse="lower",
    )


def _assessment(
    response: Mapping[str, Any],
    /,
    *,
    guardrail: str,
) -> GuardrailsAssessment:
    findings: dict[str, GuardrailsFinding] = {}
    for policy, rule, entry in _assessed_entries(response):
        finding: GuardrailsFinding | None = _finding(policy, entry)
        if finding is not None:
            findings[rule] = merged_finding(findings.get(rule), finding)

    # an intervention without an entry telling why is reported as a violation of the
    # whole guardrail
    if response.get("action") == "GUARDRAIL_INTERVENED" and not any(
        isinstance(finding, GuardrailsViolation) for finding in findings.values()
    ):
        findings[guardrail] = GuardrailsViolation(score=None)

    return GuardrailsAssessment(findings=findings)


class BedrockGuardrails(BedrockAPI):
    async def content_input_verification(
        self,
        content: Multimodal,
        /,
        *,
        config: BedrockInputGuardrailsConfig | None = None,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Check input content with a Bedrock guardrail.

        Parameters
        ----------
        content : Multimodal
            Content to check. Text, ``text/*`` resources and visible artifacts are sent to
            the service as text, png and jpeg images as images.
        config : BedrockInputGuardrailsConfig | None
            Guardrail configuration, the contextual one when not given.
        **extra : Any
            Ignored, accepted for compatibility with ``GuardrailsModerationChecking``.

        Returns
        -------
        GuardrailsAssessment
            Violations and near misses reported by the guardrail.

        Raises
        ------
        GuardrailsFailure
            When the content has a resource reference or media the service does not
            support, without calling the service, or when the service call fails. The
            message names only the type of the service error, held by ``cause``.
        """
        return await self._content_verification(
            content,
            source="input",
            config=config or ctx.state(BedrockInputGuardrailsConfig),
        )

    async def content_output_verification(
        self,
        content: Multimodal,
        /,
        *,
        config: BedrockOutputGuardrailsConfig | None = None,
        **extra: Any,
    ) -> GuardrailsAssessment:
        """Check output content with a Bedrock guardrail.

        Parameters
        ----------
        content : Multimodal
            Content to check. Text, ``text/*`` resources and visible artifacts are sent to
            the service as text, png and jpeg images as images.
        config : BedrockOutputGuardrailsConfig | None
            Guardrail configuration, the contextual one when not given.
        **extra : Any
            Ignored, accepted for compatibility with ``GuardrailsModerationChecking``.

        Returns
        -------
        GuardrailsAssessment
            Violations and near misses reported by the guardrail.

        Raises
        ------
        GuardrailsFailure
            When the content has a resource reference or media the service does not
            support, without calling the service, or when the service call fails. The
            message names only the type of the service error, held by ``cause``.
        """
        return await self._content_verification(
            content,
            source="output",
            config=config or ctx.state(BedrockOutputGuardrailsConfig),
        )

    async def _content_verification(
        self,
        content: Multimodal,
        /,
        *,
        source: Literal["input", "output"],
        config: BedrockInputGuardrailsConfig | BedrockOutputGuardrailsConfig,
    ) -> GuardrailsAssessment:
        async with ctx.scope("guardrails.invocation"):
            record_guardrails_invocation(
                provider="bedrock",
                identifier=config.guardrail_identifier,
                version=config.guardrail_version,
                source=source,
            )

            # converted within the scope - the verification runs outside of the context
            moderated_content: list[dict[str, Any]] = self._convert_content(
                MultimodalContent.of(content),
                qualifier="query" if source == "input" else "guard_content",
            )
            if not moderated_content:
                # nothing to verify, the service rejects empty content
                return GuardrailsAssessment(findings={})

            response: Mapping[str, Any]
            try:
                response = await self._apply_guardrail(
                    moderated_content,
                    source=source,
                    config=config,
                )

            except Exception as exc:
                # the text of the error can quote the content, it must not reach the logs
                raise GuardrailsFailure(
                    f"Bedrock guardrails failed: {type(exc).__name__}",
                    cause=exc,
                    meta={"error_type": type(exc).__name__},
                ) from None

            return _assessment(
                response,
                guardrail=config.guardrail_identifier,
            )

    @asynchronous
    def _apply_guardrail(
        self,
        moderated_content: list[dict[str, Any]],
        /,
        *,
        source: Literal["input", "output"],
        config: BedrockInputGuardrailsConfig | BedrockOutputGuardrailsConfig,
    ) -> Mapping[str, Any]:
        # the full scope reports also the entries the guardrail did not act on
        return self._client.apply_guardrail(
            guardrailIdentifier=config.guardrail_identifier,
            guardrailVersion=config.guardrail_version,
            source=source.upper(),
            content=moderated_content,
            outputScope="FULL",
        )

    def _convert_content(
        self,
        content: MultimodalContent,
        /,
        *,
        qualifier: Literal["guard_content", "query"],
    ) -> list[dict[str, Any]]:
        moderated_content: list[dict[str, Any]] = []
        for part in content.parts:
            match part:
                case TextContent() as text:
                    if not text.text.strip():
                        continue  # blank text is rejected by the service

                    moderated_content.append(
                        {
                            "text": {
                                "text": text.text,
                                "qualifiers": [qualifier],
                            },
                        }
                    )

                case ResourceContent() as content_part:
                    converted: dict[str, Any] | None = _convert_resource(
                        content_part,
                        qualifier=qualifier,
                    )
                    if converted is not None:
                        moderated_content.append(converted)

                case ResourceReference() as ref:
                    raise GuardrailsFailure(
                        "Bedrock guardrails require content bytes, got a resource reference",
                        cause=ValueError(f"Unsupported resource reference: {ref.mime_type}"),
                    )

                case other:
                    ctx.log_warning(
                        f"Attempting to use guardrails on unsupported content ({type(other)}),"
                        " verifying as text..."
                    )
                    other_text: str = other.to_str()
                    if other_text.strip():
                        moderated_content.append(
                            {
                                "text": {
                                    "text": other_text,
                                    "qualifiers": [qualifier],
                                }
                            }
                        )

        return moderated_content


def _convert_resource(
    resource: ResourceContent,
    /,
    *,
    qualifier: str,
) -> dict[str, Any] | None:
    # only png and jpeg images and text are supported by Bedrock guardrails
    if resource.mime_type in ("image/jpeg", "image/png"):
        return {
            "image": {
                "format": resource.mime_type.removeprefix("image/"),
                "source": {"bytes": b64decode(resource.data)},
            }
        }

    if is_text_mime_type(resource.mime_type):
        text: str = resource.to_bytes().decode("utf-8", errors="replace")
        if not text.strip():
            return None

        return {"text": {"text": text, "qualifiers": [qualifier]}}

    # verifying a placeholder as text would report unverified content as safe
    raise GuardrailsFailure(
        f"Bedrock guardrails support only png and jpeg images and text, got {resource.mime_type}",
        cause=ValueError(f"Unsupported media type: {resource.mime_type}"),
    )
