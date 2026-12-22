import pytest

from draive.codex import (
    CodexApiKey,
    CodexChatGPTToken,
    CodexConfig,
    CodexCredential,
    CodexRequest,
    codex_agent,
)
from draive.codex.tools import input_parts, specifications
from draive.multimodal import ArtifactContent, MultimodalContent
from draive.resources import ResourceContent
from draive.tools import Toolbox, tool


@pytest.mark.parametrize("tool_output", [False, True])
def test_inline_images_and_text_preserve_content(tool_output: bool) -> None:
    image = ResourceContent.of(b"image-bytes", mime_type="image/png")
    content = MultimodalContent.of(
        "Look at this",
        image,
        ArtifactContent.of({"private": True}, category="internal", hidden=True),
    )
    parts = input_parts(content, tool_output=tool_output)
    assert len(parts) == 2
    assert parts[0]["text"] == "Look at this"
    assert parts[1]["imageUrl" if tool_output else "url"] == (f"data:image/png;base64,{image.data}")


@pytest.mark.parametrize(
    "content",
    [
        MultimodalContent.of("  "),
        MultimodalContent.of(ResourceContent.of(b"audio", mime_type="audio/wav")),
        MultimodalContent.of(ArtifactContent.of({"visible": True}, category="visible")),
    ],
)
def test_unsupported_or_empty_input_is_rejected(content: MultimodalContent) -> None:
    with pytest.raises(ValueError):
        input_parts(content)


def test_tool_parameters_reach_the_specification_as_they_are() -> None:
    @tool
    async def ping() -> str:
        return "pong"

    @tool
    async def echo(text: str) -> str:
        return text

    specs = specifications(Toolbox.of(ping, echo))
    assert [spec["inputSchema"] for spec in specs] == [
        ping.specification.parameters,
        echo.specification.parameters,
    ]
    assert specs[0]["inputSchema"] == {
        "type": "object",
        "properties": {},
        "required": (),
        "additionalProperties": False,
    }


def test_nonresponse_tools_are_rejected_before_launch() -> None:
    @tool(handling="output")
    async def output_only() -> str:
        return "output"

    with pytest.raises(ValueError, match="response handling"):
        codex_agent("invalid", tools=(output_only,))


@pytest.mark.parametrize(
    "credential",
    (
        CodexApiKey(value="secret-api-key"),
        CodexChatGPTToken(access_token="secret-token", account_id="account"),
    ),
)
def test_credentials_never_appear_in_request_representations(credential: CodexCredential) -> None:
    request = CodexRequest(
        binary="codex",
        credential=credential,
        config=CodexConfig(),
        instructions="",
        content=MultimodalContent.of("hello"),
    )
    assert "secret-api-key" not in repr(request)
    assert "secret-token" not in repr(request)
