from abc import ABC, abstractmethod
from typing import final

from draive.agents.types import AgentException
from draive.claude.events import ClaudeCodeErrorKind, ClaudeCodeFailure

__all__ = (
    "ClaudeCodeAuthenticationFailed",
    "ClaudeCodeEnded",
    "ClaudeCodeErrored",
    "ClaudeCodeException",
    "ClaudeCodeFailed",
    "ClaudeCodeHandlerFailed",
    "ClaudeCodeLoginUnusable",
    "ClaudeCodeOutputTooLarge",
    "ClaudeCodeSessionBusy",
    "ClaudeCodeSessionExists",
    "ClaudeCodeSessionMissing",
    "ClaudeCodeStructuredOutputMissing",
    "ClaudeCodeTimedOut",
    "ClaudeCodeUnavailable",
    "ClaudeCodeUnfinished",
)


class ClaudeCodeException(AgentException):
    """Base exception of Claude Code runs."""


class ClaudeCodeUnavailable(ClaudeCodeException):
    """Raised when Claude Code can not be started - missing binary or credentials, bad setup -
    or can not work with its credentials.

    Also raised after a run delivered its result when its process, or what it left running,
    could not be stopped. ``ClaudeCodeLoginUnusable`` is the only variant of it, raised once
    Claude Code reported during the run that it can not use the login.

    Parameters
    ----------
    reason
        Description of what is missing or invalid, never carrying credentials.
    """

    __slots__ = ("reason",)

    def __init__(
        self,
        reason: str,
    ) -> None:
        super().__init__(reason)
        self.reason: str = reason

    def __str__(self) -> str:
        return f"Claude Code is unavailable: {self.reason}"


@final
class ClaudeCodeSessionMissing(ClaudeCodeException):
    """Raised when a session to fork has no record or no transcript to continue."""

    def __init__(self) -> None:
        super().__init__("The session to fork is missing - it has no record or no transcript")


@final
class ClaudeCodeSessionExists(ClaudeCodeException):
    """Raised when a fork would replace a session of the destination thread."""

    def __init__(self) -> None:
        super().__init__("The session of the destination thread exists already")


@final
class ClaudeCodeSessionBusy(ClaudeCodeException):
    """Raised when the lock of a session is held for longer than the call waits for it."""

    def __init__(self) -> None:
        super().__init__("The session is in use, its lock was not released in time")


@final
class ClaudeCodeLoginUnusable(ClaudeCodeUnavailable):
    """Claude Code reported the ``ClaudeCodeLocalLogin`` of a run unusable - log in again.

    Raised during the run, not before it starts: the run failed after Claude Code reported it
    could not authenticate with the login - it is not logged in, the login expired and could
    not be renewed, or the API rejected it. draive never reads nor renews a login: logging in
    again with ``claude /login``, as the user of the login and with its configuration directory,
    is what helps. Still a ``ClaudeCodeUnavailable``.

    Parameters
    ----------
    reason
        What Claude Code reported, i.e. ``Not logged in · Please run /login``, redacted and
        bounded.
    """

    __slots__ = ()


class ClaudeCodeFailed(ClaudeCodeException, ABC):
    """Base of the failures of Claude Code runs, raised as one of its subclasses.

    ``ClaudeCodeErrored``, ``ClaudeCodeTimedOut``, ``ClaudeCodeEnded``, ``ClaudeCodeUnfinished``,
    ``ClaudeCodeStructuredOutputMissing`` and ``ClaudeCodeOutputTooLarge`` carry what is known of
    their kind.

    Parameters
    ----------
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("session_id",)

    def __init__(
        self,
        *,
        session_id: str | None = None,
    ) -> None:
        super().__init__()
        self.session_id: str | None = session_id

    @property
    @abstractmethod
    def reason(self) -> str:
        """Description of the failure."""

    def __str__(self) -> str:
        return f"Claude Code run failed: {self.reason}"


@final
class ClaudeCodeTimedOut(ClaudeCodeFailed):
    """The run did not end before its deadline.

    Parameters
    ----------
    timeout
        Limit of the run duration which passed, in seconds.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("timeout",)

    def __init__(
        self,
        *,
        timeout: float,
        session_id: str | None = None,
    ) -> None:
        super().__init__(session_id=session_id)
        self.timeout: float = timeout

    @property
    def reason(self) -> str:
        return f"timed out after {self.timeout:g} seconds"


@final
class ClaudeCodeEnded(ClaudeCodeFailed):
    """The process ended without reporting a result.

    Parameters
    ----------
    exit_code
        Exit code of the process.
    stderr
        Tail of the process error output with credentials redacted.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("exit_code", "stderr")

    def __init__(
        self,
        *,
        exit_code: int,
        stderr: str = "",
        session_id: str | None = None,
    ) -> None:
        super().__init__(session_id=session_id)
        self.exit_code: int = exit_code
        self.stderr: str = stderr

    @property
    def reason(self) -> str:
        return "the process ended without a result"


@final
class ClaudeCodeUnfinished(ClaudeCodeFailed):
    """The output of the run ended without a result, and no exit of its process is known.

    The process closed its output and kept running, or a custom runner ended its stream
    without reporting a result.

    Parameters
    ----------
    stderr
        Tail of the process error output with credentials redacted, ``None`` when a custom
        runner had no process output to read.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("stderr",)

    def __init__(
        self,
        *,
        stderr: str | None = None,
        session_id: str | None = None,
    ) -> None:
        super().__init__(session_id=session_id)
        self.stderr: str | None = stderr

    @property
    def reason(self) -> str:
        return "the output ended without a result"


class ClaudeCodeErrored(ClaudeCodeFailed):
    """The run ended with an error reported by Claude Code.

    ``ClaudeCodeAuthenticationFailed`` is the only variant of it.

    Parameters
    ----------
    failure
        The error the run ended with.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("failure",)

    def __init__(
        self,
        *,
        failure: ClaudeCodeFailure,
        session_id: str | None = None,
    ) -> None:
        if failure.authentication_failed and not isinstance(self, ClaudeCodeAuthenticationFailed):
            raise ValueError("An authentication failure is ClaudeCodeAuthenticationFailed")

        super().__init__(session_id=session_id)
        self.failure: ClaudeCodeFailure = failure

    @staticmethod
    def of(
        failure: ClaudeCodeFailure,
        *,
        session_id: str | None = None,
    ) -> ClaudeCodeErrored:
        """Prepare the exception of the failure - the variant when the credential was rejected.

        Parameters
        ----------
        failure
            The error the run ended with.
        session_id
            Claude Code session of the run, when it got to report one.

        Returns
        -------
        ClaudeCodeErrored
            ``ClaudeCodeAuthenticationFailed`` for an authentication failure, the base otherwise.
        """
        if failure.authentication_failed:
            return ClaudeCodeAuthenticationFailed(failure=failure, session_id=session_id)

        return ClaudeCodeErrored(failure=failure, session_id=session_id)

    @property
    def reason(self) -> str:
        return self.failure.reason

    @property
    def kind(self) -> ClaudeCodeErrorKind:
        """What kind of failure ended the run."""
        return self.failure.kind

    @property
    def api_error_status(self) -> int | None:
        """HTTP status of the API failure which ended the run, when it was one."""
        return self.failure.api_error_status

    @property
    def terminal_reason(self) -> str | None:
        """Reason reported by Claude Code for ending the run, i.e. ``api_error``."""
        return self.failure.terminal_reason


@final
class ClaudeCodeAuthenticationFailed(ClaudeCodeErrored):
    """The API rejected the credential of the run - HTTP 401 or an authentication error.

    A run with a ``ClaudeCodeLocalLogin`` whose login Claude Code reports unusable fails with
    ``ClaudeCodeLoginUnusable`` instead. Still a ``ClaudeCodeErrored``.

    Parameters
    ----------
    failure
        The error the run ended with, it never carries the credential.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ()

    def __init__(
        self,
        *,
        failure: ClaudeCodeFailure,
        session_id: str | None = None,
    ) -> None:
        if not failure.authentication_failed:
            raise ValueError("The failure is not an authentication failure")

        super().__init__(failure=failure, session_id=session_id)


@final
class ClaudeCodeStructuredOutputMissing(ClaudeCodeFailed):
    """The run succeeded without the structured output it was required to produce."""

    __slots__ = ()

    @property
    def reason(self) -> str:
        return "the run ended without its structured output"


@final
class ClaudeCodeOutputTooLarge(ClaudeCodeFailed):
    """The output was larger than the run can read, as a whole or in a single line."""

    @property
    def reason(self) -> str:
        return "the output is too large"


@final
class ClaudeCodeHandlerFailed(ClaudeCodeFailed):
    """The permission handler of the run failed, the run was stopped.

    Parameters
    ----------
    error
        Type of the exception the handler failed with, its text is never kept.
    session_id
        Claude Code session of the run, when it got to report one.
    """

    __slots__ = ("error",)

    def __init__(
        self,
        *,
        error: str,
        session_id: str | None = None,
    ) -> None:
        super().__init__(session_id=session_id)
        self.error: str = error

    @property
    def reason(self) -> str:
        return f"the permission handler failed with {self.error}"
