import re
from collections.abc import Mapping, Sequence
from typing import Any

from draive.multimodal import MultimodalContent, TextContent
from draive.multimodal.artifact import ArtifactContent
from draive.resources import ResourceContent
from draive.tools import Toolbox


def verify_tools(toolbox: Toolbox) -> None:
    for name, tool in toolbox.tools.items():
        if tool.handling != "response":
            raise ValueError(f"Codex tool '{name}' must use response handling")
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) is None:
            raise ValueError(
                "Codex tool names must contain 1-64 letters, digits, underscores or hyphens"
            )


def specifications(toolbox: Toolbox) -> Sequence[Mapping[str, Any]]:
    return tuple(
        {
            "type": "function",
            "name": name,
            "description": tool.specification.description or "",
            "inputSchema": tool.specification.parameters or {"type": "object", "properties": {}},
        }
        for name, tool in toolbox.tools.items()
    )


def input_parts(
    content: MultimodalContent, *, tool_output: bool = False
) -> Sequence[Mapping[str, Any]]:
    parts: list[Mapping[str, Any]] = []
    for part in content.parts:
        if isinstance(part, TextContent):
            parts.append({"type": "inputText" if tool_output else "text", "text": part.text})
        elif isinstance(part, ResourceContent) and part.mime_type.startswith("image/"):
            parts.append(
                {
                    "type": "inputImage" if tool_output else "image",
                    "imageUrl"
                    if tool_output
                    else "url": f"data:{part.mime_type};base64,{part.data}",
                }
            )
        elif isinstance(part, ArtifactContent) and part.hidden:
            continue
        else:
            raise ValueError(f"Codex accepts text and image content, got {type(part).__name__}")
    if not tool_output and not any(
        part.get("text", "").strip() or part.get("url") for part in parts
    ):
        raise ValueError("Codex requires a nonempty message")
    return tuple(parts)
