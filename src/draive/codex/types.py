from collections.abc import AsyncGenerator, Mapping
from typing import Literal, Protocol, final

from haiway import BasicValue, State

from draive.codex.config import CodexConfig
from draive.codex.credentials import CodexCredential
from draive.codex.exceptions import CodexException, CodexUnavailable
from draive.codex.sessions import CodexSession
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.tools import Toolbox
from draive.utils import ProcessingEvent

__all__ = (
    "CodexApprovalAccept",
    "CodexApprovalDecision",
    "CodexApprovalDecline",
    "CodexApprovalHandling",
    "CodexApprovalRequest",
    "CodexAuthenticationFailed",
    "CodexCommandApproval",
    "CodexEnded",
    "CodexErrorKind",
    "CodexErrored",
    "CodexException",
    "CodexFailed",
    "CodexFileChangeApproval",
    "CodexNetworkApproval",
    "CodexOutputTooLarge",
    "CodexProtocolError",
    "CodexRequest",
    "CodexRunner",
    "CodexRunning",
    "CodexTimedOut",
    "CodexUnavailable",
)


class CodexFailed(CodexException):
    """A Codex run failed with a redacted description and optional native thread ID.

    Parameters
    ----------
    reason : str
        Safe description of the failure.
    thread_id : str | None, default=None
        Native Codex thread identifier, if known.
    """

    def __init__(self, reason: str, *, thread_id: str | None = None) -> None:
        super().__init__(reason)
        self.thread_id: str | None = thread_id


class CodexTimedOut(CodexFailed):
    """A session lock, preparation step, process or callback exceeded the deadline.

    Parameters
    ----------
    reason : str, default="Codex run timed out"
        Safe description of the step which timed out.
    thread_id : str | None, default=None
        Native Codex thread identifier, if known.
    """

    def __init__(
        self, reason: str = "Codex run timed out", *, thread_id: str | None = None
    ) -> None:
        super().__init__(reason, thread_id=thread_id)


class CodexProtocolError(CodexFailed):
    """The app-server emitted malformed or inconsistent protocol messages.

    Also raised when a requested structured output is missing or is not a JSON object.
    """


class CodexOutputTooLarge(CodexFailed):
    """The app-server exceeded the configured output limit."""


type CodexErrorKind = Literal[
    "authentication",
    "rate_limit",
    "usage_limit",
    "context_overflow",
    "model_unavailable",
    "overloaded",
    "sandbox",
    "interrupted",
    "other",
]
"""Kind of an error Codex reported for a turn, mapped from its native ``codexErrorInfo``.

``interrupted`` is not a native error: it marks a turn which ended interrupted, i.e. by a
declined approval with ``interrupt=True``.
"""


class CodexErrored(CodexFailed):
    """A turn ended with an error reported by Codex.

    ``CodexAuthenticationFailed`` is the only variant of it: an error of the kind
    ``authentication`` is not constructible otherwise, use ``CodexErrored.of`` to pick the
    right one.

    Parameters
    ----------
    reason : str
        Safe description of the failure. Provider messages are not included.
    kind : CodexErrorKind
        Kind of the error mapped from the native ``codexErrorInfo``.
    native : str | None, default=None
        Native ``codexErrorInfo`` tag, such as ``rateLimitExceeded`` or
        ``httpConnectionFailed``. ``None`` when Codex reported none.
    thread_id : str | None, default=None
        Native Codex thread identifier, if known.
    """

    def __init__(
        self,
        reason: str,
        *,
        kind: CodexErrorKind,
        native: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        if kind == "authentication" and not isinstance(self, CodexAuthenticationFailed):
            raise ValueError("Authentication errors are CodexAuthenticationFailed")
        super().__init__(reason, thread_id=thread_id)
        self.kind: CodexErrorKind = kind
        self.native: str | None = native

    @staticmethod
    def of(
        kind: CodexErrorKind,
        native: str | None = None,
        *,
        reason: str,
        thread_id: str | None = None,
    ) -> CodexErrored:
        """Create the error of the given kind.

        Parameters
        ----------
        kind : CodexErrorKind
            Kind of the error. ``authentication`` results in ``CodexAuthenticationFailed``.
        native : str | None, default=None
            Native ``codexErrorInfo`` tag.
        reason : str
            Safe description of the failure, not used for authentication errors.
        thread_id : str | None, default=None
            Native Codex thread identifier, if known.

        Returns
        -------
        CodexErrored
            The matching variant of the error.
        """
        if kind == "authentication":
            return CodexAuthenticationFailed(native=native, thread_id=thread_id)
        return CodexErrored(reason, kind=kind, native=native, thread_id=thread_id)


@final
class CodexAuthenticationFailed(CodexErrored):
    """The model provider rejected the credential during a turn.

    Rejection of the app-server login itself is reported as ``CodexUnavailable``.

    Parameters
    ----------
    native : str | None, default=None
        Native ``codexErrorInfo`` tag.
    thread_id : str | None, default=None
        Native Codex thread identifier, if known.
    """

    def __init__(self, *, native: str | None = None, thread_id: str | None = None) -> None:
        super().__init__(
            "Codex authentication failed", kind="authentication", native=native, thread_id=thread_id
        )


@final
class CodexEnded(CodexFailed):
    """The app-server process ended or closed its streams while the run was in progress.

    Parameters
    ----------
    reason : str
        Safe description of the failure.
    exit_code : int | None
        Exit code of the process, ``None`` when it is still running or unknown.
    stderr : str
        Tail of the process error output (up to 8 KiB) with the credentials of the run
        redacted. It is not part of the exception message and can carry other sensitive
        information.
    thread_id : str | None, default=None
        Native Codex thread identifier, if known.
    """

    def __init__(
        self,
        reason: str,
        *,
        exit_code: int | None,
        stderr: str = "",
        thread_id: str | None = None,
    ) -> None:
        super().__init__(reason, thread_id=thread_id)
        self.exit_code: int | None = exit_code
        self.stderr: str = stderr


@final
class CodexNetworkApproval(State):
    """Managed-network access a command asks for.

    Attributes
    ----------
    host
        Host the command wants to reach.
    protocol
        Protocol of the access as given by Codex.
    """

    host: str
    protocol: Literal["http", "https", "socks5Tcp", "socks5Udp"]


@final
class CodexCommandApproval(State):
    """Request of Codex to approve running a command, possibly outside of the sandbox.

    Attributes
    ----------
    item_id
        Identifier of the native item the approval belongs to.
    command
        Command to run, when reported.
    cwd
        Working directory of the command, when reported.
    reason
        Why the approval is needed, when reported.
    kind
        Kind of the action under review as given by Codex: ``command`` for a command,
        ``writeStdin`` for input sent to a running command and ``humanCommand`` for a
        checkpoint which only accepts a plain accept or decline, not ``for_session``.
        Codex sends no ``humanCommand`` requests today, draive does not enable its
        experimental ``requiredHumanApproval`` capability.
        Decisions which Codex does not offer for the request fail the run.
    network
        Managed-network access the command asks for, when it is a network approval.
    additional_permissions
        Raw additional permission profile of the protocol the command asks for, when any.
        Accepting the request grants these permissions.
    accept_for_session
        Whether ``CodexApprovalAccept(for_session=True)`` is offered for the request, true
        when Codex lists no decisions. Returning it when false fails the run.

    Notes
    -----
    Execution policy and network policy amendments Codex proposes are applied only by
    amendment decisions, which are never sent, so they are not exposed.
    """

    item_id: str
    command: str | None = None
    cwd: str | None = None
    reason: str | None = None
    kind: Literal["command", "writeStdin", "humanCommand"]
    network: CodexNetworkApproval | None = None
    additional_permissions: Mapping[str, BasicValue] | None = None
    accept_for_session: bool = True


@final
class CodexFileChangeApproval(State):
    """Request of Codex to approve applying file changes.

    Attributes
    ----------
    item_id
        Identifier of the native item the approval belongs to.
    reason
        Why the approval is needed, when reported.
    grant_root
        When set, Codex asks to allow writes under this root for the rest of the session.
    """

    item_id: str
    reason: str | None = None
    grant_root: str | None = None


type CodexApprovalRequest = CodexCommandApproval | CodexFileChangeApproval
"""Approval requested by Codex, which a ``CodexApprovalHandling`` decides."""


@final
class CodexApprovalAccept(State):
    """The request is approved.

    Attributes
    ----------
    for_session
        Whether similar requests are approved for the rest of the native session as well.
    """

    for_session: bool = False
    type: Literal["accept"] = "accept"


@final
class CodexApprovalDecline(State):
    """The request is declined.

    Attributes
    ----------
    interrupt
        Whether the turn ends with the decline, which then fails the run. Otherwise Codex
        continues the turn and tries something else.
    """

    interrupt: bool = False
    type: Literal["decline"] = "decline"


type CodexApprovalDecision = CodexApprovalAccept | CodexApprovalDecline
"""Decision of a ``CodexApprovalHandling``."""


class CodexApprovalHandling(Protocol):
    """Application handler of the command and file change approvals Codex asks for.

    Calls run inside the agent context and share the invocation deadline. Only approvals
    reach the handler: permission requests grant nothing, elicitations are cancelled,
    user-input answers are empty and unknown methods receive an unsupported-method
    response, whatever the handler is. Without a handler every approval is declined.
    Cancelled handlers and their scoped children get up to ``stop_grace`` seconds to
    finish cleanup; slower cleanup is supervised independently while native cleanup
    proceeds. They must cooperate with cancellation and stop using caller-owned
    resources; cleanup exceeding the grace period can outlive the invocation.
    """

    async def __call__(self, request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        """Decide an approval request.

        Parameters
        ----------
        request : CodexApprovalRequest
            The command or file changes to approve. Commands can carry sensitive
            content and must not be logged in full.

        Returns
        -------
        CodexApprovalDecision
            Accepting it or declining it. An accept can authorize execution outside
            of the sandbox.

        Notes
        -----
        Handler exceptions fail the invocation as ``CodexFailed`` without exposing
        their text. Exhausting the invocation deadline raises ``CodexTimedOut``.
        """
        ...


@final
class CodexRequest(State):
    """Prepared execution passed to an injectable Codex runner.

    Attributes
    ----------
    binary
        Resolved app-server executable.
    credential
        Explicit authentication, excluded from credential representations.
    config
        Configuration of this invocation.
    instructions
        Resolved developer instructions. Native sessions retain their initial
        instructions when resumed.
    content
        User input content.
    tools
        Application response tools executed in the calling Python context, outside
        the native command sandbox. Empty by default.
    session
        Optional native thread persistence with a verified conversation identity.
    handling
        Optional application handler for approvals.
    """

    binary: str
    credential: CodexCredential
    config: CodexConfig
    instructions: str
    content: MultimodalContent
    tools: Toolbox = Toolbox.empty
    session: CodexSession | None = None
    handling: CodexApprovalHandling | None = None


class CodexRunning(Protocol):
    """Streaming execution boundary used by the scoped runner.

    Implementations own and release resources even when their stream is closed or
    cancelled. The default implementation manages one app-server process per call.
    """

    def __call__(
        self, request: CodexRequest, /
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Execute a prepared Codex invocation.

        Parameters
        ----------
        request : CodexRequest
            Resolved executable, authentication, configuration and agent input.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Text and progress stream. Close it explicitly when abandoning iteration.
            A completed run yields a ``codex.result`` event; ``codex_agent`` raises
            ``CodexFailed`` for a stream that ends without one. A requested structured
            output is yielded as an ``ArtifactContent`` before it.

        Raises
        ------
        CodexUnavailable
            When setup or native thread state is unavailable, or app-server login
            is rejected. Provider errors during execution raise ``CodexFailed``.
        CodexFailed
            When execution fails, times out or violates the protocol or output limit.
            ``CodexErrored`` reports an error of the model provider with its kind,
            ``CodexEnded`` an app-server process which ended during the run.
        ValueError
            When content, persisted session metadata or configuration is invalid.
        """
        ...


@final
class CodexRunner(State):
    """Scoped Codex execution capability, installed by the Codex disposable.

    Attributes
    ----------
    binary
        Absolute executable path resolved when entering the disposable.
    credential
        Authentication passed to each isolated invocation.
    running
        Streaming execution implementation; replace it to test without a subprocess.
    handling
        Optional handler for approvals in the calling context.
    """

    binary: str
    credential: CodexCredential
    running: CodexRunning
    handling: CodexApprovalHandling | None = None
