import json
from base64 import b64encode
from typing import Any

import pytest

from draive import MultimodalContent
from draive.claude.prompt import prompt_blocks
from draive.multimodal import ArtifactContent
from draive.resources import ResourceContent, ResourceReference

PDF_DATA = b64encode(b"%PDF-1.4 fake").decode()


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            ResourceContent.of(b"png", mime_type="image/png"),
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64encode(b"png").decode(),
                },
            },
        ),
        (
            ResourceContent.of(b"%PDF-1.4 fake", mime_type="application/pdf"),
            {
                "type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_DATA},
            },
        ),
        (
            ResourceContent.of("héllo".encode(), mime_type="text/plain"),
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "héllo"},
            },
        ),
        (
            ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        ),
        (
            ResourceReference.of("http://example.com/a.pdf", mime_type="application/pdf"),
            {"type": "document", "source": {"type": "url", "url": "http://example.com/a.pdf"}},
        ),
    ],
)
def test_resources_become_blocks(part: Any, expected: dict[str, Any]) -> None:
    blocks = prompt_blocks(MultimodalContent.of("look", part))

    assert list(blocks) == [{"type": "text", "text": "look"}, expected]


def test_image_media_types_are_normalized() -> None:
    blocks = prompt_blocks(
        MultimodalContent.of(
            ResourceContent.of(b"jpg", mime_type="IMAGE/JPEG; q=1"),
            ResourceReference.of("https://example.com/a.webp", mime_type="Image/WebP"),
        )
    )

    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert blocks[1]["source"] == {"type": "url", "url": "https://example.com/a.webp"}


@pytest.mark.parametrize(
    "part",
    [
        ResourceContent.of(b"<svg/>", mime_type="image/svg+xml"),
        ResourceReference.of("https://example.com/a.tiff", mime_type="image/tiff"),
    ],
)
def test_unsupported_images_are_rejected(part: Any) -> None:
    with pytest.raises(ValueError, match="does not accept"):
        prompt_blocks(MultimodalContent.of("look", part))


def test_a_document_alone_is_a_message() -> None:
    blocks = prompt_blocks(
        MultimodalContent.of(ResourceContent.of(b"%PDF-1.4 fake", mime_type="application/pdf"))
    )

    assert [block["type"] for block in blocks] == ["document"]


def test_hidden_artifacts_are_left_out() -> None:
    blocks = prompt_blocks(
        MultimodalContent.of(
            "text", ArtifactContent.of({"internal": True}, category="hidden", hidden=True)
        )
    )

    assert json.dumps(list(blocks)) == json.dumps([{"type": "text", "text": "text"}])


@pytest.mark.parametrize(
    "uri",
    [
        "file:///etc/passwd",
        "/etc/passwd",
        "ftp://example.com/a.pdf",
        "data:application/pdf;base64,AAAA",
        "s3://bucket/a.pdf",
        "https:///a.pdf",
    ],
)
def test_references_outside_of_http_are_refused(uri: str) -> None:
    with pytest.raises(ValueError):
        prompt_blocks(
            MultimodalContent.of("text", ResourceReference.of(uri, mime_type="application/pdf"))
        )


@pytest.mark.parametrize("mime_type", ["text/plain", "audio/wav", "application/octet-stream"])
def test_references_of_other_types_are_refused(mime_type: str) -> None:
    with pytest.raises(ValueError):
        prompt_blocks(
            MultimodalContent.of(
                "text", ResourceReference.of("https://example.com/a", mime_type=mime_type)
            )
        )


@pytest.mark.parametrize("mime_type", ["audio/wav", "video/mp4", "application/zip"])
def test_inline_resources_of_other_types_are_refused(mime_type: str) -> None:
    with pytest.raises(ValueError):
        prompt_blocks(MultimodalContent.of("text", ResourceContent.of(b"x", mime_type=mime_type)))


def test_plain_text_which_is_not_utf8_is_refused() -> None:
    with pytest.raises(ValueError):
        prompt_blocks(
            MultimodalContent.of("text", ResourceContent.of(b"\xff\xfe", mime_type="text/plain"))
        )


def test_plain_text_with_parameters_is_a_text_document() -> None:
    blocks = prompt_blocks(
        MultimodalContent.of(
            ResourceContent.of(b"hello", mime_type="text/plain; charset=utf-8"),
        )
    )
    assert blocks == (
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "hello"},
        },
    )
