from collections.abc import Sequence
from typing import Any, Literal

from draive.generation.types import GenerationOutputMissing
from draive.models import (
    ModelInput,
    ModelInstructions,
)
from draive.multimodal import Multimodal, MultimodalContent
from draive.resources import ResourceContent, ResourceReference
from draive.steps import Step


async def generate_media(
    kind: Literal["image", "audio"],
    /,
    *,
    instructions: ModelInstructions,
    input: Multimodal,  # noqa: A002
    **extra: Any,
) -> ResourceContent | ResourceReference:
    completion: MultimodalContent = await Step.generating_completion(
        instructions=instructions,
        output=kind,
        **extra,
    ).run((ModelInput.of(MultimodalContent.of(input)),))

    match kind:
        case "image":
            media: Sequence[ResourceContent | ResourceReference] = completion.images()

        case "audio":
            media = completion.audio()

    if media:
        return media[-1]

    raise GenerationOutputMissing(f"Generation completed without a valid {kind} output")
