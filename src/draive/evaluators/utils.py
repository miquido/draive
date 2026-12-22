from typing import Final, cast

from draive.evaluation import EvaluationScore, EvaluationScoreValue
from draive.models import (
    ModelContext,
    ModelInput,
    ModelOutput,
    ModelToolRequest,
)
from draive.multimodal import Multimodal, MultimodalContent, MultimodalTag
from draive.steps import Step

__all__ = (
    "FORMAT_INSTRUCTION",
    "extract_evaluation_result",
    "is_empty_content",
    "model_context_multimodal",
)


FORMAT_INSTRUCTION: Final[str] = """\
<FORMAT>
Respond using exactly the following XML structure and include no other text before or after it.
Include both the justification and the rating tags exactly once as follows:

  <justification>Concise, step-by-step justification that supports the rating. Do not leave empty.</justification>
  <rating>Single, lowercase rating name chosen from the available ratings list (no quotes or extra text).</rating>

</FORMAT>\
"""  # noqa: E501

_EMPTY_CONTEXT_SCORE: Final[EvaluationScore] = EvaluationScore.of(
    0.0,
    meta={"comment": "Input context was empty!"},
)


def is_empty_content(
    content: Multimodal,
    /,
) -> bool:
    """
    Check whether multimodal content has no assessable payload.

    Parameters
    ----------
    content : Multimodal
        Content to inspect.

    Returns
    -------
    bool
        True when content has no parts or only whitespace-only text. Resource
        and artifact parts are considered assessable payloads.
    """
    multimodal_content: MultimodalContent = MultimodalContent.of(content)

    if not multimodal_content:
        return True

    if multimodal_content.contains_resources or multimodal_content.contains_artifacts:
        return False

    return not multimodal_content.to_str().strip()


def extract_evaluation_result(
    content: MultimodalContent,
    /,
) -> EvaluationScore:
    rating_tag: MultimodalTag | None = None
    comment_tag: MultimodalTag | None = None

    for tag in content.tags():
        if tag.name.lower() == "rating":
            if rating_tag is not None:
                raise ValueError("Invalid evaluator result - multiple rating tags")

            rating_tag = tag

        elif tag.name.lower() == "justification":
            if comment_tag is not None:
                raise ValueError("Invalid evaluator result - multiple comment tags")

            comment_tag = tag

    if rating_tag is None:
        raise ValueError("Invalid evaluator result - invalid or missing rating tag")

    try:
        return EvaluationScore.of(
            cast(EvaluationScoreValue, rating_tag.content.to_str().strip().lower()),
            meta={
                "comment": comment_tag.content.to_str().strip() if comment_tag is not None else None
            },
        )

    except Exception as exc:
        # judge output is left out, it may repeat the evaluated content
        raise ValueError(f"Invalid evaluator result - {exc}") from exc


def model_context_multimodal(
    context: ModelContext,
    /,
) -> MultimodalContent:
    parts: list[str | MultimodalContent] = []
    for index, element in enumerate(context, start=1):
        if isinstance(element, ModelOutput):
            parts.append(f"\n<CONTEXT_ELEMENT index='{index}' role='model'>")
            for block in element.output:
                if isinstance(block, MultimodalContent):
                    parts.append(block)

                elif isinstance(block, ModelToolRequest):
                    parts.append(f"<TOOL_CALL tool='{block.tool}'/>")

                # ModelReasoning intentionally skipped
            parts.append("</CONTEXT_ELEMENT>")

        else:  # ModelInput
            parts.append(f"\n<CONTEXT_ELEMENT index='{index}' role='user'>")
            for block in element.input:
                if isinstance(block, MultimodalContent):
                    parts.append(block)

                else:
                    parts.append(f"<TOOL_RESPONSE tool='{block.tool}' status='{block.status}'>")
                    parts.append(block.content)
                    parts.append("</TOOL_RESPONSE>")

            parts.append("</CONTEXT_ELEMENT>")

    return MultimodalContent.of(*parts)


async def judged(
    instructions: str,
    /,
    *content: Multimodal,
    guidelines: str | None,
) -> EvaluationScore:
    return extract_evaluation_result(
        await Step.generating_completion(
            instructions=instructions.format(
                guidelines=f"\n<GUIDELINES>\n{guidelines}\n</GUIDELINES>\n" if guidelines else "",
            ),
        ).run((ModelInput.of(MultimodalContent.of(*content)),))
    )


def rendered_context(
    evaluated: ModelContext,
    /,
    *,
    empty: EvaluationScore = _EMPTY_CONTEXT_SCORE,
) -> MultimodalContent | EvaluationScore:
    rendered: MultimodalContent = model_context_multimodal(evaluated)

    if is_empty_content(rendered):
        return empty

    return rendered
