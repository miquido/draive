from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, Protocol, final, runtime_checkable

from haiway import BasicValue, Default, Missing, State, Verifier

__all__ = (
    "DENIED_WITHOUT_HANDLER",
    "ClaudeCodePermissionAllow",
    "ClaudeCodePermissionDecision",
    "ClaudeCodePermissionDeny",
    "ClaudeCodePermissionHandling",
    "ClaudeCodePermissionRequest",
    "ClaudeCodePermissionRule",
)

# what the model is told when nothing is there to approve a tool
DENIED_WITHOUT_HANDLER: Final[str] = "The tool use is not permitted, nothing approves it"


def _not_empty_tool(
    value: str,
) -> str:
    if not value:
        raise ValueError("A permission rule needs the name of a tool")

    return value


@final
class ClaudeCodePermissionRule(State):
    """Permission rule of a tool, i.e. ``Bash`` for the commands matching ``npm test:*``.

    Attributes
    ----------
    tool
        Name of the tool the rule applies to, not empty.
    behavior
        What the rule does with a matching tool use.
    content
        What the rule matches within the tool, i.e. a command prefix, any use of the tool when
        not set.
    """

    tool: Annotated[str, Verifier(_not_empty_tool)]
    behavior: Literal["allow", "deny", "ask"]
    content: str | None = None


@final
class ClaudeCodePermissionRequest(State):
    """Request of Claude Code to approve a tool use the permission rules do not decide.

    Attributes
    ----------
    tool_name
        Name of the tool, i.e. ``Write`` or ``Bash``.
    input
        Arguments of the tool use. They can carry sensitive content and must not be logged in
        full.
    tool_use_id
        Identifier of the tool use within the conversation of the model.
    description
        Short description of what the tool is going to do, when reported.
    decision_reason
        Why the use needs an approval, when reported.
    suggested_rules
        Permission rules Claude Code suggests, a handler can return them with
        ``ClaudeCodePermissionAllow.session_rules`` to apply them to the rest of the run. Other
        suggestions, i.e. changing the mode or the directories, are not offered. Empty when
        Claude Code asks not to offer a persistent rule for the request
        (``suppress_always_allow_rule``).
    blocked_path
        Path outside of the allowed directories which blocked the tool use, when reported.
    title
        Title of the request to display, when reported.
    display_name
        Short label of the tool to display, when reported.
    agent_id
        Identifier of the subagent which uses the tool, not set for the main agent.
    """

    tool_name: str
    input: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])
    tool_use_id: str | None = None
    description: str | None = None
    decision_reason: str | None = None
    suggested_rules: Sequence[ClaudeCodePermissionRule] = ()
    blocked_path: str | None = None
    title: str | None = None
    display_name: str | None = None
    agent_id: str | None = None


@final
class ClaudeCodePermissionAllow(State):
    """The tool use is allowed.

    Attributes
    ----------
    updated_input
        Arguments the tool runs with instead of the requested ones, the requested ones when not
        set.
    session_rules
        Permission rules applied along with the approval, i.e. entries of ``suggested_rules`` of
        the request. They last for the session of the run only, nothing is written to the
        settings files.
    """

    updated_input: Mapping[str, BasicValue] | Missing = Missing
    session_rules: Sequence[ClaudeCodePermissionRule] = ()
    type: Literal["allow"] = "allow"


@final
class ClaudeCodePermissionDeny(State):
    """The tool use is denied.

    Attributes
    ----------
    message
        What the model is told about the denial.
    interrupt
        Whether the turn of the model ends with the denial, which then reports a failed result.
    """

    message: str
    interrupt: bool = False
    type: Literal["deny"] = "deny"


type ClaudeCodePermissionDecision = ClaudeCodePermissionAllow | ClaudeCodePermissionDeny


@runtime_checkable
class ClaudeCodePermissionHandling(Protocol):
    """Application handler of the tool uses Claude Code asks to approve.

    Calls run inside the agent context and share the deadline of the run. A request is asked
    for only when the permission rules of the run do not decide the tool use - tools allowed
    by the configuration never get here. Without a handler every request is denied. A handler
    has to cooperate with cancellation: it is cancelled when Claude Code withdraws the request
    or the run ends, and gets up to ``stop_grace`` seconds to clean up, slower cleanup is left
    to a background task. Its exceptions fail the run without exposing their text.
    """

    async def __call__(
        self,
        request: ClaudeCodePermissionRequest,
        /,
    ) -> ClaudeCodePermissionDecision:
        """Decide a request.

        Parameters
        ----------
        request
            The tool use to approve.

        Returns
        -------
        ClaudeCodePermissionDecision
            Allowing it - optionally with other arguments - or denying it. An allow can run
            what the sandbox and the permission rules would otherwise stop.
        """
        ...
