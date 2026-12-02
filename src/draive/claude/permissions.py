from collections.abc import Mapping, Sequence
from typing import Final, Literal, Protocol, final, runtime_checkable

from haiway import BasicValue, Default, Missing, State

__all__ = (
    "DENIED_WITHOUT_HANDLER",
    "ClaudeCodePermissionAllow",
    "ClaudeCodePermissionDecision",
    "ClaudeCodePermissionDeny",
    "ClaudeCodePermissionHandling",
    "ClaudeCodePermissionRequest",
)

# what the model is told when nothing is there to approve a tool
DENIED_WITHOUT_HANDLER: Final[str] = "The tool use is not permitted, nothing approves it"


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
    suggestions
        Permission updates Claude Code suggests, as it reported them.
    """

    tool_name: str
    input: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])
    tool_use_id: str | None = None
    description: str | None = None
    decision_reason: str | None = None
    suggestions: Sequence[BasicValue] = ()


@final
class ClaudeCodePermissionAllow(State):
    """The tool use is allowed.

    Attributes
    ----------
    updated_input
        Arguments the tool runs with instead of the requested ones, the requested ones when not
        set.
    """

    updated_input: Mapping[str, BasicValue] | Missing = Missing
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
