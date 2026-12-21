from typing import Any

from draive.generation._media import generate_media
from draive.models import ModelInstructions
from draive.multimodal import Multimodal
from draive.resources import ResourceContent, ResourceReference

__all__ = ("generate_audio",)


async def generate_audio(
    *,
    instructions: ModelInstructions,
    input: Multimodal,  # noqa: A002
    **extra: Any,
) -> ResourceContent | ResourceReference:
    return await generate_media(
        "audio",
        instructions=instructions,
        input=input,
        **extra,
    )
