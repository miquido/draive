from collections.abc import Mapping

import pytest
from haiway import BasicValue, ValidationError

from draive.claude import ClaudeCodeConfig


@pytest.mark.parametrize(
    "server",
    [
        {"command": "npx"},
        {"url": "https://a.example/mcp"},
        {"type": "stdio", "command": "npx"},
        {"type": "stdio"},
        {"type": "http", "command": "npx"},
    ],
    ids=["command", "no-type", "stdio", "stdio-without-command", "http-with-command"],
)
def test_servers_other_than_http_are_refused_by_name(server: Mapping[str, BasicValue]) -> None:
    with pytest.raises(ValidationError, match="'x'"):
        ClaudeCodeConfig(mcp_servers={"docs": {"type": "http", "url": "https://d"}, "x": server})


@pytest.mark.parametrize("transport", ["http", "sse"])
def test_http_servers_are_accepted(transport: str) -> None:
    server = {"type": transport, "url": "https://a.example/mcp", "headers": {"X-Key": "k"}}

    assert ClaudeCodeConfig(mcp_servers={"x": server}).mcp_servers == {"x": server}
