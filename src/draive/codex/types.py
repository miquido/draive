from collections.abc import AsyncGenerator, Mapping
from typing import Protocol, final

from haiway import BasicValue, State

from draive.agents.types import AgentException
from draive.codex.config import CodexConfig
from draive.codex.credentials import CodexCredential
from draive.codex.sessions import CodexSession
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.tools import Toolbox
from draive.utils import ProcessingEvent

__all__ = (
    "CodexException",
    "CodexFailed",
    "CodexOutputTooLarge",
    "CodexProtocolError",
    "CodexRequest",
    "CodexRequestHandling",
    "CodexRunner",
    "CodexRunning",
    "CodexTimedOut",
    "CodexUnavailable",
)


class CodexException(AgentException):
    """Base exception of the Codex agent integration."""


class CodexUnavailable(CodexException):
    """Codex could not start or accept the requested configuration.

    Raised for missing executables or credentials, rejected app-server login or thread
    configuration, unavailable native thread state, and unreadable project guidance.
    Messages omit credentials and raw provider payloads.
    """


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
        self.reason: str = reason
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
    """The app-server emitted malformed or inconsistent protocol messages."""


class CodexOutputTooLarge(CodexFailed):
    """The app-server exceeded the configured output limit."""


class CodexRequestHandling(Protocol):
    """Optional application handler for approvals, elicitation and token refresh requests.

    Calls run inside the agent context and share the invocation deadline. A supplied
    handler receives all native server requests except Draive dynamic tool calls and
    returns ``None`` for requests it does not handle. Unhandled requests get the
    built-in replies: approvals are declined, permission requests grant nothing,
    elicitations are cancelled, user-input answers are empty, and unknown methods
    receive an unsupported-method response.
    Cancelled handlers and their scoped children get up to ``stop_grace`` seconds to
    finish cleanup; slower cleanup is supervised independently while native cleanup
    proceeds. They must cooperate with cancellation and stop using caller-owned
    resources; cleanup exceeding the grace period can outlive the invocation.
    """

    async def __call__(
        self, method: str, parameters: Mapping[str, BasicValue], /
    ) -> Mapping[str, BasicValue] | None:
        """Handle a native app-server request.

        Parameters
        ----------
        method : str
            Native method name, such as ``item/commandExecution/requestApproval``
            or ``account/chatgptAuthTokens/refresh``.
        parameters : Mapping[str, BasicValue]
            Request parameters decoded from JSON. These can contain sensitive
            information and must not be logged in full.

        Returns
        -------
        Mapping[str, BasicValue] | None
            The method's native result payload, without the JSON-RPC envelope, or
            ``None`` to apply the built-in reply. Returning approval decisions can
            authorize execution outside the sandbox.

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
        Optional application handler for server requests.
    """

    binary: str
    credential: CodexCredential
    config: CodexConfig
    instructions: str
    content: MultimodalContent
    tools: Toolbox = Toolbox.empty
    session: CodexSession | None = None
    handling: CodexRequestHandling | None = None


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
            ``CodexFailed`` for a stream that ends without one.

        Raises
        ------
        CodexUnavailable
            When setup or native thread state is unavailable, or app-server login
            is rejected. Provider errors during execution raise ``CodexFailed``.
        CodexFailed
            When execution fails, times out or violates the protocol or output limit.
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
        Optional handler for native server requests in the calling context.
    """

    binary: str
    credential: CodexCredential
    running: CodexRunning
    handling: CodexRequestHandling | None = None
