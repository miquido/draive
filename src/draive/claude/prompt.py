from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference

__all__ = ("prompt_blocks",)

_PDF = "application/pdf"
_PLAIN_TEXT = "text/plain"
_IMAGES = ("image/png", "image/jpeg", "image/gif", "image/webp")


def _media_type(
    mime_type: str,
    /,
) -> str:
    # parameters, i.e. a charset, do not change what the content is
    return mime_type.partition(";")[0].strip().lower()


def _inline_block(
    part: ResourceContent,
    /,
) -> dict[str, Any]:
    media_type = _media_type(part.mime_type)
    if media_type.startswith("image/"):
        if media_type not in _IMAGES:
            raise ValueError(f"Claude Code does not accept {part.mime_type} images")

        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": part.data},
        }

    if media_type == _PDF:
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": _PDF, "data": part.data},
        }

    if media_type == _PLAIN_TEXT:
        try:
            text: str = part.to_bytes().decode()

        except ValueError:
            raise ValueError(
                "Claude Code requires plain text documents to be valid UTF-8"
            ) from None

        return {
            "type": "document",
            "source": {"type": "text", "media_type": _PLAIN_TEXT, "data": text},
        }

    raise ValueError(
        "Claude Code accepts images, PDF and plain text documents as inline resources,"
        f" got {part.mime_type}"
    )


def _reference_block(
    part: ResourceReference,
    /,
) -> dict[str, Any]:
    # a reference is fetched by the API, never by the agent - local locations are never accepted
    location = urlsplit(part.uri)
    if location.scheme not in ("http", "https") or not location.netloc:
        raise ValueError("Claude Code accepts http and https resource references only")

    media_type = _media_type(part.mime_type)
    if media_type.startswith("image/"):
        if media_type not in _IMAGES:
            raise ValueError(f"Claude Code does not accept {part.mime_type} images")

        return {"type": "image", "source": {"type": "url", "url": part.uri}}

    if media_type == _PDF:
        return {"type": "document", "source": {"type": "url", "url": part.uri}}

    raise ValueError(
        f"Claude Code accepts images and PDF documents as resource references, got {part.mime_type}"
    )


def prompt_blocks(
    content: MultimodalContent,
    /,
) -> Sequence[Mapping[str, Any]]:
    """Prepare the content blocks of the user message.

    Parameters
    ----------
    content
        Content of the message. Supported are text, inline PNG, JPEG, GIF and WebP images, PDF
        and plain text documents, and references to such images and PDF documents by an ``http``
        or ``https`` URI - which are fetched by the API, never read by the agent. Hidden
        artifacts are left out.

    Returns
    -------
    Sequence[Mapping[str, Any]]
        Content blocks of the message.

    Raises
    ------
    ValueError
        When the content has a part which can not be sent - including a reference with
        any other scheme - or nothing to send.
    """
    blocks: list[dict[str, Any]] = []
    for part in content.parts:
        match part:
            case TextContent():
                blocks.append({"type": "text", "text": part.text})

            case ResourceContent():
                blocks.append(_inline_block(part))

            case ResourceReference():
                blocks.append(_reference_block(part))

            case ArtifactContent(hidden=True):
                continue

            case ArtifactContent():
                raise ValueError("Claude Code does not accept artifacts which are not hidden")

    if not any(block["type"] != "text" or block["text"].strip() for block in blocks):
        raise ValueError("Claude Code requires a message to answer")

    return tuple(blocks)
