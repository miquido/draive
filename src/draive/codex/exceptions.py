from typing import final

from draive.agents.types import AgentException

__all__ = (
    "CodexException",
    "CodexSessionBusy",
    "CodexSessionExists",
    "CodexSessionMissing",
    "CodexUnavailable",
)


class CodexException(AgentException):
    """Base exception of the Codex agent integration."""


class CodexUnavailable(CodexException):
    """Codex could not start or accept the requested configuration.

    Raised for missing executables or credentials, rejected app-server login or thread
    configuration, unavailable native thread state, unreadable project guidance, and an
    app-server which could not be stopped after a successful run.
    Messages omit credentials and raw provider payloads.
    """


@final
class CodexSessionMissing(CodexException):
    """A session to fork has no usable record - it was never stored or its thread did not start."""

    def __init__(self) -> None:
        super().__init__("The session to fork is missing - it has no record or no started thread")


@final
class CodexSessionExists(CodexException):
    """A fork would replace a session of the destination thread."""

    def __init__(self) -> None:
        super().__init__("The session of the destination thread exists already")


@final
class CodexSessionBusy(CodexException):
    """The lock of a session is held for longer than the call waits for it."""

    def __init__(self) -> None:
        super().__init__("The session is in use, its lock was not released in time")
