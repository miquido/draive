import re
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from secrets import token_bytes
from typing import Final, Self, final

from haiway import BasicValue

from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.skills import Skill
from draive.tools import Toolbox

__all__ = (
    "TOOLS_SERVER_KEY",
    "TOOLS_SERVER_RULE",
    "ClaudeCodeToolsBridge",
)

TOOLS_SERVER_KEY: Final[str] = "draive"
TOOLS_SERVER_RULE: Final[str] = f"mcp__{TOOLS_SERVER_KEY}"

_TOOL_PREFIX: Final[str] = f"{TOOLS_SERVER_RULE}__"
_NAME_LIMIT: Final[int] = 128  # Claude Code silently drops the tools with longer names
_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]+")


@final
class ClaudeCodeToolsBridge:
    """Serves draive tools to a single Claude Code run as an MCP server.

    Claude Code connects MCP servers of its own, while the tools live in the process of the
    agent. The bridge serves them over HTTP on loopback, within the context of the agent, and
    Claude Code reaches it with the bearer token of the run.
    """

    __slots__ = ("_token", "_url")

    def __init__(
        self,
        url: str,
        token: str,
        /,
    ) -> None:
        self._url: Final[str] = url
        self._token: Final[str] = token

    @staticmethod
    def verify(
        toolbox: Toolbox,
        /,
    ) -> None:
        """Verify that all tools can be served to Claude Code.

        Parameters
        ----------
        toolbox
            Tools to be served.

        Raises
        ------
        ValueError
            When a tool does not return its results to the model, or its name is not accepted
            by Claude Code.
        """
        for name, tool in toolbox.tools.items():
            if tool.handling != "response":
                raise ValueError(
                    f"Tool '{name}' of Claude Code uses '{tool.handling}' handling, only tools"
                    " with 'response' handling are supported - only their results are returned"
                    " to the model"
                )

            if _NAME_PATTERN.fullmatch(name) is None:
                raise ValueError(
                    f"Tool name '{name}' is not supported by Claude Code,"
                    " only letters, digits, '_' and '-' are allowed"
                )

            if len(_TOOL_PREFIX) + len(name) > _NAME_LIMIT:
                raise ValueError(
                    f"Tool name '{name}' is too long for Claude Code, at most"
                    f" {_NAME_LIMIT - len(_TOOL_PREFIX)} characters are allowed"
                )

    @classmethod
    @asynccontextmanager
    async def serve(
        cls,
        toolbox: Toolbox,
        /,
        *,
        skills: Sequence[Skill] = (),
        grace: float,
    ) -> AsyncGenerator[Self]:
        """Serve tools and skills until the context exits, within the current context.

        The tools are served over HTTP on a loopback port the operating system assigns, to the
        holder of a token made for the run only. When the context exits the port is closed, calls
        in flight are given the grace to complete and the ones still running then are cancelled.

        Parameters
        ----------
        toolbox
            Tools to be served.
        skills
            Skills to be served next to the tools.
        grace
            Time the exit waits for the calls in flight, in seconds.

        Raises
        ------
        ClaudeCodeUnavailable
            When the ``mcp`` extra is not installed or the server fails to start, which includes
            the failure of preparing the entries of the skills.
        ValueError
            When two skills have one name, a skill description holds a control character other
            than whitespace, a skill file path holds a control, space or bidirectional character,
            or a skill is dynamic, as of an ``MCPSkillsClient``; the server serves only skills
            listing their files.
        """
        try:
            from draive.claude._bridge import bridged

        except ImportError as exc:
            raise ClaudeCodeUnavailable(
                "draive tools of Claude Code need the mcp extra, install draive[mcp]"
            ) from exc

        # 256 bits, never an argument nor a part of a file - only within the initialize request
        token: str = urlsafe_b64encode(token_bytes(32)).rstrip(b"=").decode()
        async with bridged(toolbox, skills, token, grace=grace) as url:
            yield cls(url, token)

    @property
    def mcp_server(self) -> Mapping[str, BasicValue]:
        """MCP server entry of Claude Code, the HTTP endpoint of the bridge with its token."""
        return {
            "type": "http",
            "url": self._url,
            "headers": {"Authorization": f"Bearer {self._token}"},
        }
