from collections.abc import AsyncGenerator
from typing import Protocol, final, runtime_checkable

from haiway import Missing, State

from draive.claude.credentials import ClaudeCodeCredential
from draive.claude.events import ClaudeCodeEvent
from draive.claude.exceptions import (
    ClaudeCodeAuthenticationFailed,
    ClaudeCodeEnded,
    ClaudeCodeErrored,
    ClaudeCodeException,
    ClaudeCodeFailed,
    ClaudeCodeHandlerFailed,
    ClaudeCodeLoginUnusable,
    ClaudeCodeOutputTooLarge,
    ClaudeCodeSessionBusy,
    ClaudeCodeSessionExists,
    ClaudeCodeSessionMissing,
    ClaudeCodeStructuredOutputMissing,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.permissions import ClaudeCodePermissionHandling

__all__ = (
    "ClaudeCodeAuthenticationFailed",
    "ClaudeCodeEnded",
    "ClaudeCodeErrored",
    "ClaudeCodeException",
    "ClaudeCodeFailed",
    "ClaudeCodeHandlerFailed",
    "ClaudeCodeLoginUnusable",
    "ClaudeCodeOutputTooLarge",
    "ClaudeCodeRunner",
    "ClaudeCodeRunning",
    "ClaudeCodeSessionBusy",
    "ClaudeCodeSessionExists",
    "ClaudeCodeSessionMissing",
    "ClaudeCodeStructuredOutputMissing",
    "ClaudeCodeTimedOut",
    "ClaudeCodeUnavailable",
    "ClaudeCodeUnfinished",
)


@runtime_checkable
class ClaudeCodeRunning(Protocol):
    """Protocol of the run of a prepared Claude Code launch, streaming its events.

    The process is driven through the ``stream-json`` input and output: the prompt is a user
    message, the input stays open for the single turn and carries control messages - the
    process asks to approve a tool use with a ``control_request`` of the ``can_use_tool``
    subtype, to be answered by the permission handler of the launch (``launch.handling``, a
    denial without one) with a ``control_response``, and withdraws it with a
    ``control_cancel_request``. Requests of other subtypes are answered with an error, keep
    alive lines are ignored. Stopping a turn is an ``interrupt`` control request followed by the
    end of the input, a signal is the last resort.

    Implementations release the process within their own ``try``/``finally``, so ending,
    closing or finalizing the stream stops the run.
    """

    def __call__(
        self,
        launch: ClaudeCodeLaunch,
        /,
    ) -> AsyncGenerator[ClaudeCodeEvent]: ...


@final
class ClaudeCodeRunner(State):
    """Installed capability of running Claude Code, prepared by ``ClaudeCode``.

    Attributes
    ----------
    binary
        Absolute path of the Claude Code executable.
    running
        Implementation of the run, replace it to fake the process in tests.
    credential
        The only credential of the runs, never part of the representation of the state. A local
        login is reached by each run in its own store, see ``ClaudeCodeLocalLogin``.
    base_url
        Custom API endpoint, i.e. a gateway.
    handling
        Handler of the tool uses Claude Code asks to approve, without one they are all denied.
    """

    binary: str
    running: ClaudeCodeRunning
    credential: ClaudeCodeCredential | Missing = Missing
    base_url: str | Missing = Missing
    handling: ClaudeCodePermissionHandling | Missing = Missing
