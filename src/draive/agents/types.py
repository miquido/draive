from collections.abc import AsyncGenerator, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, Self, final, runtime_checkable
from urllib.parse import quote
from uuid import UUID, uuid4

from haiway import Default, Meta, MetaValues, State

from draive.guardrails import (
    GuardrailsModeration,
    GuardrailsPrivacy,
    GuardrailsQualityVerification,
    GuardrailsSafety,
)
from draive.models.types import (
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelToolResponse,
)
from draive.multimodal import Multimodal, MultimodalContent, MultimodalContentPart
from draive.tools import Tool
from draive.utils import ProcessingEvent

__all__ = (
    "AgentDiscarding",
    "AgentException",
    "AgentExecuting",
    "AgentGuardrail",
    "AgentGuardrails",
    "AgentIdentity",
    "AgentMailboxFull",
    "AgentMemoryAcquiring",
    "AgentMemoryBeginning",
    "AgentMemoryDiscarding",
    "AgentMemoryEnqueuing",
    "AgentMemoryFinishing",
    "AgentMemoryPreparing",
    "AgentMemoryRecalling",
    "AgentMemoryReceiving",
    "AgentMemoryRecording",
    "AgentMemoryReleasing",
    "AgentMemoryRemembering",
    "AgentMemoryTurns",
    "AgentMessage",
    "AgentMessageHandled",
    "AgentReentrant",
    "AgentRequestAccepted",
    "AgentRequestRejected",
    "AgentResuming",
    "AgentSending",
    "AgentThread",
    "AgentThreadBusy",
    "AgentTurnLost",
    "AgentUnavailable",
    "AgentUnsupported",
)


type AgentGuardrail = (
    GuardrailsSafety | GuardrailsPrivacy | GuardrailsModeration | GuardrailsQualityVerification
)
"""Guardrail an agent can run, its own mode decides what it does with a violation."""


@final
class AgentGuardrails(State):
    """Guardrails an agent runs on its messages, tool results and answers.

    Guardrails of each field run one after another in the given order, each on the content the
    previous one returned, so the order decides what a provider used by a guardrail can see.
    Instructions, metadata, events, reasoning, tool arguments and text beside tool requests
    are not checked.

    Parameters
    ----------
    input : Sequence[AgentGuardrail], default=()
        Guardrails of messages, run before a message is stored. When they raise, so does
        ``respond`` or ``send`` and nothing is stored.
    tools : Sequence[AgentGuardrail], default=()
        Guardrails of tool results, run before a result is stored or passed to the model.
        When they raise, the model gets an error in place of the result and the turn goes on.
        Moderation uses its input direction.
    output : Sequence[AgentGuardrail], default=()
        Guardrails of final answers, run before an answer is passed to the caller and stored.
        When they raise, so does ``respond`` or ``resume`` and the answer is not stored. They
        also run on results of tools handled as output, which are treated as tool results.
    output_streaming : bool, default=False
        Whether content is streamed while it is produced and checked only at its end. By default
        each completion is held until it ends when there are ``output`` guardrails, and output of
        tools until its check when there are ``output`` or ``tools`` ones, so the caller receives
        only what passed. When streaming, it can receive what is then blocked or redacted. Events
        are never held.
    """

    input: Sequence[AgentGuardrail] = ()
    tools: Sequence[AgentGuardrail] = ()
    output: Sequence[AgentGuardrail] = ()
    output_streaming: bool = False


class AgentException(Exception):
    """Base exception raised by agent helpers.

    Raises
    ------
    AgentException
        Raised when agent operations fail with a framework-level error.
    """


@final
class AgentUnavailable(AgentException):
    """Raised when a referenced agent cannot be accessed.

    Raises
    ------
    AgentUnavailable
        Raised when an agent reference points to an unavailable or unknown agent.
    """


@final
class AgentThreadBusy(AgentException):
    """Raised when the turn of a thread was not granted in time.

    Raises
    ------
    AgentThreadBusy
        Raised when waiting for the turn exceeded the limit, nothing of the call was stored.
    """


@final
class AgentReentrant(AgentException):
    """Raised when a call would wait for a turn which waits for that call.

    Raises
    ------
    AgentReentrant
        Raised when an agent reaches its own thread from within its current turn, or when
        waiting would close a circle of agents sharing a memory and waiting for each other.
    """


@final
class AgentMessageHandled(AgentException):
    """Raised when a repeated message has already been answered.

    Raises
    ------
    AgentMessageHandled
        Raised when the answer is already part of the thread history, it needs no retry.
    """


@final
class AgentMailboxFull(AgentException):
    """Raised when a thread can't queue more messages.

    Raises
    ------
    AgentMailboxFull
        Raised when the limit of messages waiting for a turn is reached.
    """


@final
class AgentUnsupported(AgentException):
    """Raised when an agent or its memory lacks the requested operation.

    Raises
    ------
    AgentUnsupported
        Raised when the operation requires a memory with turns and there is none.
    """


@final
class AgentTurnLost(AgentException):
    """Raised when a turn operation is used without owning the turn.

    Raises
    ------
    AgentTurnLost
        Raised when beginning, receiving, recording, finishing or discarding while the
        calling execution does not own the turn, nothing was changed.
    """


@final
class AgentIdentity(State, serializable=True):
    """Identity and description of an agent instance.

    Parameters
    ----------
    uri : str
        Stable URI identifying the agent, memories store its threads under it.
    name : str
        Human-readable agent name.
    description : str
        Short description of the agent's purpose.
    meta : Meta
        Additional metadata attached to the identity.
    """

    @classmethod
    def of(
        cls,
        uri: str | None = None,
        *,
        name: str,
        description: str = "",
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an agent identity.

        Parameters
        ----------
        uri : str | None, default=None
            Explicit agent URI. When omitted, it is ``agent://`` followed by the
            percent-encoded name, so agents created with the same name share it.
        name : str
            Human-readable agent name.
        description : str, default=""
            Short description of the agent's purpose.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the identity.

        Returns
        -------
        Self
            New immutable identity instance.
        """
        return cls(
            uri=uri if uri else f"agent://{quote(name, safe='')}",
            name=name,
            description=description,
            meta=Meta.of(meta),
        )

    uri: str
    name: str
    description: str
    meta: Meta = Meta.empty


@final
class AgentMessage(State, serializable=True):
    """Single message delivered to an agent.

    Parameters
    ----------
    thread : UUID
        Conversation thread identifier associated with the message.
    created : datetime
        UTC timestamp recording when the message was created.
    content : MultimodalContent
        Normalized multimodal message payload.
    meta : Meta
        Additional message metadata.
    identifier : UUID
        Identifier of the message, unique for each new one. Delivering a message
        with the same identifier again repeats it instead of adding another one.
    """

    @classmethod
    def of(
        cls,
        content: Multimodal,
        *,
        thread: UUID | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an agent message.

        Parameters
        ----------
        content : Multimodal
            Message payload converted into ``MultimodalContent``.
        thread : UUID | None, default=None
            Conversation thread identifier. When omitted, a new thread is created.
        meta : Meta | MetaValues | None, default=None
            Additional message metadata.

        Returns
        -------
        Self
            New immutable message instance.
        """
        return cls(
            thread=thread if thread is not None else uuid4(),
            created=datetime.now(UTC),
            content=MultimodalContent.of(content),
            meta=Meta.of(meta),
        )

    thread: UUID = Default(factory=uuid4)
    created: datetime = Default(factory=lambda: datetime.now(UTC))
    content: MultimodalContent
    meta: Meta = Meta.empty
    identifier: UUID = Default(factory=uuid4)


@final
class AgentThread(State):
    """Scoped runtime context of the executing agent within a conversation thread.

    The ``identifier`` names the conversation thread - a connected series of
    messages shared across nested agent calls - while ``agent_uri`` marks
    which agent is currently executing within it. ``Agent.respond`` binds a
    thread stamped with its own agent URI in scope for the duration of
    message handling; nested agent calls rebind it with the same identifier
    and their own URI. Memory operations are scoped by both.

    Parameters
    ----------
    identifier : UUID
        Thread identifier propagated through nested calls.
    agent_uri : str
        URI of the agent currently executing within the thread.
    created : datetime
        UTC timestamp recording when the thread context was created.
    meta : Meta
        Metadata shared within the active agent execution scope.
    execution : UUID
        Identifier of the single agent call using the thread, unique for each
        one. It names the owner of the thread turn.
    enclosing : Sequence[UUID]
        Executions this one runs inside of, outermost first.
    """

    @classmethod
    def of(
        cls,
        identifier: UUID,
        *,
        agent_uri: str,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an agent thread execution context.

        Parameters
        ----------
        identifier : UUID
            Conversation thread identifier.
        agent_uri : str
            URI of the agent executing within the thread. Agents stamp their
            own URI when binding the thread in scope.
        meta : Meta | MetaValues | None, default=None
            Metadata propagated through the active context scope.

        Returns
        -------
        Self
            New immutable agent context instance.
        """
        return cls(
            identifier=identifier,
            agent_uri=agent_uri,
            meta=Meta.of(meta),
        )

    identifier: UUID
    agent_uri: str
    created: datetime = Default(factory=lambda: datetime.now(UTC))
    meta: Meta = Meta.empty
    execution: UUID = Default(factory=uuid4)
    enclosing: Sequence[UUID] = ()


@final
class AgentRequestRejected(State, serializable=True):
    """Record of unfinished work telling that the model provider rejected its last request.

    Agents record it when a completion fails with ``ModelInputInvalid`` ahead of any output. It is
    not a part of the model context. ``AgentMemoryBeginning`` describes what it changes when the
    next turn begins, ``AgentMemoryDiscarding`` when the work is discarded.
    """


@final
class AgentRequestAccepted(State, serializable=True):
    """Record of a thread telling that a model provider accepted its last answer.

    Agents record it only for an answer made of direct output of tools, which no provider has
    seen when it is stored: when the first item of a reply to a request with that answer arrives,
    whatever happens to the rest of the reply. An answer of the model needs no such record, and
    neither does a reply whose first item is already the whole output, as recording that output
    tells the same.

    It is not a part of the model context nor of the unfinished work, it is about the answer. That
    answer is not replaced when a later request is rejected, see ``AgentMemoryBeginning``.
    """


@runtime_checkable
class AgentExecuting(Protocol):
    """Runtime contract implemented by agent executors.

    Returns
    -------
    AsyncGenerator[MultimodalContentPart | ProcessingEvent]
        Stream produced by the executor for each processed message.
    """

    def __call__(
        self,
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Execute an agent for a single message.

        Parameters
        ----------
        message : AgentMessage
            Fully prepared agent message with thread and metadata.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of visible output chunks and processing events.
        """
        ...


@runtime_checkable
class AgentSending(Protocol):
    """Runtime contract implemented by callables queuing messages for an agent.

    Returns
    -------
    None
        Completes once the message has been stored.
    """

    async def __call__(
        self,
        message: AgentMessage,
    ) -> None:
        """Queue a message for the current or a later turn of its thread.

        Parameters
        ----------
        message : AgentMessage
            Fully prepared agent message with thread and metadata.

        Returns
        -------
        None
            Completes once the message has been stored, without waiting for an answer.
        """
        ...


@runtime_checkable
class AgentResuming(Protocol):
    """Runtime contract implemented by callables continuing the work of an agent.

    Returns
    -------
    AsyncGenerator[MultimodalContentPart | ProcessingEvent]
        Stream produced while continuing the thread.
    """

    def __call__(self) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Continue the thread of the ``AgentThread`` bound in scope.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of visible output chunks and processing events, empty when there
            is nothing to continue.
        """
        ...


@runtime_checkable
class AgentDiscarding(Protocol):
    """Runtime contract implemented by callables dropping unfinished work of an agent.

    Returns
    -------
    None
        Completes once the work has been dropped.
    """

    async def __call__(self) -> None:
        """Drop unfinished work of the ``AgentThread`` bound in scope.

        Returns
        -------
        None
            Completes once the work has been dropped.
        """
        ...


@runtime_checkable
class AgentMemoryPreparing(Protocol):
    """Runtime contract implemented by ``AgentMemory`` prepare callables.

    Called before each turn is granted, so it can run while another call owns
    the turn of the thread, and for a turn which is never granted.
    Implementations must be idempotent per agent and thread - only the memory
    implementation knows whether an agent-thread pair is already prepared.

    Returns
    -------
    Sequence[Tool] | None
        Tools contributed by the memory for the prepared turn, if any.
    """

    async def __call__(
        self,
        thread: AgentThread,
        instructions: ModelInstructions,
        **extra: Any,
    ) -> Sequence[Tool] | None:
        """Prepare memory for the agent based on its instructions.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the preparation is applied to -
            implementations key state by the executing agent (``agent_uri``)
            together with the thread ``identifier``.
        instructions : ModelInstructions
            Instructions of the agent utilizing the memory, resolved before
            the turn is granted. Completions of the turn use the same ones.
        **extra : Any
            Additional implementation-specific arguments.

        Returns
        -------
        Sequence[Tool] | None
            Tools contributed by the memory for the prepared turn, merged into
            the agent toolbox for its duration. ``None`` or empty when the
            memory contributes no tools.
        """
        ...


@runtime_checkable
class AgentMemoryRecalling(Protocol):
    """Runtime contract implemented by ``AgentMemory`` recall callables.

    Returns
    -------
    ModelContext
        Complete context to use for the upcoming completion, typically stored
        history followed by the provided turn context.
    """

    async def __call__(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> ModelContext:
        """Resolve the complete model context to use for a new turn.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the recalled context belongs to -
            implementations key stored context by the executing agent
            (``agent_uri``) together with the thread ``identifier``.
        context : ModelContext
            Context accumulated so far for the current turn, not yet part of
            any stored context. Implementations must not assume it is a
            single input - preceding steps may have accumulated more.
        **extra : Any
            Additional implementation-specific arguments.

        Returns
        -------
        ModelContext
            Complete context to use for the upcoming completion, typically
            stored history followed by the provided turn context.
        """
        ...


@runtime_checkable
class AgentMemoryRemembering(Protocol):
    """Runtime contract implemented by ``AgentMemory`` remember callables.

    Returns
    -------
    None
        Completes once the context has been persisted.
    """

    async def __call__(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> None:
        """Persist context produced after a turn completes.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the persisted context belongs to -
            implementations key stored context by the executing agent
            (``agent_uri``) together with the thread ``identifier``.
        context : ModelContext
            Full context accumulated for the turn.
        **extra : Any
            Additional implementation-specific arguments.

        Returns
        -------
        None
            Completes once the context has been persisted.
        """
        ...


@runtime_checkable
class AgentMemoryAcquiring(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` acquire callables.

    A thread has one owner of its turn at a time, waiting executions are granted
    the turn in the order in which they started waiting. A call running inside of
    the turn would wait for itself: when the owner is the ``execution`` of the thread
    or one of its ``enclosing`` executions, implementations must raise
    ``AgentReentrant`` instead of waiting. They should do the same for longer circles, when
    that owner waits for the call through turns of other agents or threads.
    """

    async def __call__(
        self,
        thread: AgentThread,
    ) -> None:
        """Wait for the turn of the thread and take it.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to take the turn of, for its ``execution``.

        Returns
        -------
        None
            Completes once the turn has been granted.

        Raises
        ------
        AgentThreadBusy
            Raised when the turn was not granted in time. Log a warning as well, nobody
            gets the error of a turn started in the background.
        AgentReentrant
            Raised when the owner of the turn is the calling execution or one
            enclosing it.
        """
        ...


@runtime_checkable
class AgentMemoryReleasing(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` release callables.

    It is used for cleanup: it is not async, must not raise and has no effect when
    the calling execution does not own the turn. Stored work is left unchanged.
    """

    def __call__(
        self,
        thread: AgentThread,
    ) -> None:
        """End the turn when the calling execution owns it.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to end the turn of.

        Returns
        -------
        None
            Completes once the turn has ended.
        """
        ...


@runtime_checkable
class AgentMemoryBeginning(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` begin callables.

    Implementations store everything or nothing. Unfinished work are the items recorded
    and the messages taken since the context was last stored, in the order of storing them.

    The resulting context is the stored one with the unfinished work added item by item.
    A round is the last output with the inputs after it:

    - A ``ModelInput`` goes to the end.
    - A ``ModelToolResponse`` joins the input placed directly after the output of the
      round, ahead of messages which came in the meantime. That input holds responses in
      the order of requests of the output, followed by its other content, and is created
      by the first response. A response to no request of the output, or to one already
      answered, is skipped. Requests sharing an identifier take one response each.
    - A ``ModelOutput`` goes to the end and starts the next round, except for the direct
      output of tools. That one has nothing but content, each part of it with
      the identifier of a request of the round under ``request`` in its metadata. It goes
      directly after the input with responses, other messages of the round stay behind it.

    A message is answered when a final output, a ``ModelOutput`` without tool requests, was
    stored after it and follows it in that context. Beginning a turn:

    1. The unfinished work up to its last final output joins the stored context, also when
       the message is then rejected. Messages of that work which stay behind the output
       are not answered by it, they remain unfinished work.
    2. A message which is already answered is rejected with ``AgentMessageHandled``.
    3. A message which is not a part of the unfinished work closes that work. Its queued
       messages return to the front of the queue in their order. The rest joins the stored
       context with an interruption error for each call without a response, followed by
       a fixed output which tells that the request was stopped. The closed message has its
       ``identifier`` moved to ``closed_identifier`` in its metadata, so it is not an answered
       one and can be given again. The fixed output has ``closed`` in its metadata.
       When that work has an ``AgentRequestRejected``, what follows its last ``ModelOutput``,
       or all of it without one, is not sent to the provider again, as nothing tells which part
       of it was rejected. Messages from there are dropped, also those which were queued. Each
       response is replaced by one with the same ``identifier`` and ``tool``, the ``error``
       status and a fixed text telling the model that the result was refused, except for an
       interruption error, which has no result. When nothing is left, there is nothing to close.
       When that work also has no ``ModelOutput``, the last one of the stored context is
       direct output of tools and there is no ``AgentRequestAccepted`` for it, no provider has
       accepted that output either. Fixed outputs of closed work do not count as the last one.
       All responses of its round are replaced the same way, and the output with one holding only
       a fixed text telling that the content was refused. The rest of the stored context stays
       equal, closed work behind it included, so the message of that round is still an answered
       one.
    4. Queued messages move to the end of the unfinished work. The queue is left alone
       when the given message is already a part of the unfinished work.
    5. The message is added to the end of the unfinished work, unless it is already stored.

    A recorded ``AgentRequestRejected`` is a part of the unfinished work, but never of a context.
    It is removed when a turn continues, closes or drops its work, as it tells how the last
    attempt ended. A turn continuing the work uses the original messages, responses and stored
    context. An implementation which ignores it closes a rejected message or tool result, or
    queues the message again, and it is then sent with every later request, as is a refused
    direct output of tools.

    A recorded ``AgentRequestAccepted`` stays when a turn continues, closes or drops work. It is
    not unfinished work: with nothing else stored there is nothing to continue.

    A turn started in the background for a queued message begins without a message as well.
    The memories of this library take it for a turn given that message, following the rules above,
    and leave everything stored alone when the message is not queued anymore. Any other
    implementation can't tell it from a turn which only continues the stored work.

    Messages are the same when the ``identifier`` in their metadata is the same canonical text
    of a UUID, as agents store it. A message without one is always new.
    """

    async def __call__(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        """Store the message and resolve the context to continue from.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.
        message : ModelInput | None
            Message to answer, ``None`` when only continuing the stored work.

        Returns
        -------
        ModelContext
            Stored context followed by all work and messages not answered yet.

        Raises
        ------
        AgentMessageHandled
            Raised when the message has already been answered.
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        ...


@runtime_checkable
class AgentMemoryReceiving(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` receive callables.

    Taken messages belong to the turn, they are no longer queued.
    """

    async def __call__(
        self,
        thread: AgentThread,
    ) -> Sequence[ModelInput]:
        """Take all of the queued messages into the turn.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.

        Returns
        -------
        Sequence[ModelInput]
            Taken messages in the order they were queued, empty when there are none.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        ...


@runtime_checkable
class AgentMemoryRecording(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` record callables.

    Recorded items are kept until the turn is finished or discarded, a turn which
    ended otherwise is continued from them. ``AgentRequestRejected`` is kept with them, but it
    is never a part of a context: it decides what of the work is sent again, see
    ``AgentMemoryBeginning``.

    ``AgentRequestAccepted`` is never a part of a context either. It is about the last answer of
    the thread, so it outlives the work: it is kept when the turn is finished or its work closed,
    dropped or discarded, until the next final output, a ``ModelOutput`` without tool requests, is
    recorded. A turn does not know what the ones before it have recorded, so it can record it
    again for the same answer. That has to store nothing new.
    """

    async def __call__(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted,
    ) -> None:
        """Store items produced by the turn, or what the provider made of its request.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.
        *items : ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted
            Items to store in the order they were produced.

        Returns
        -------
        None
            Completes once the items have been stored.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        ...


@runtime_checkable
class AgentMemoryFinishing(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` finish callables.

    The turn ends only when no message is queued at the same moment. Otherwise it
    goes on with the queued messages, so none is left unnoticed.
    """

    async def __call__(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        """Replace the stored context and work of the turn, ending it if possible.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.
        context : ModelContext
            Full context of the finished turn.

        Returns
        -------
        Sequence[ModelInput]
            Messages to continue the turn with, empty when the turn has ended.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        ...


@runtime_checkable
class AgentMemoryEnqueuing(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` enqueue callables.

    It does not wait for the turn. A message which is already stored is not
    stored again.
    """

    async def __call__(
        self,
        thread: AgentThread,
        message: ModelInput,
    ) -> None:
        """Queue the message for the current or a later turn.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to queue the message for.
        message : ModelInput
            Message to be taken by a turn of the thread.

        Returns
        -------
        None
            Completes once the message has been stored.

        Raises
        ------
        AgentMailboxFull
            Raised when the limit of queued messages is reached.
        """
        ...


@runtime_checkable
class AgentMemoryDiscarding(Protocol):
    """Runtime contract implemented by ``AgentMemoryTurns`` discard callables.

    Work which was already answered joins the stored context first. Queued
    messages and an ``AgentRequestAccepted`` are kept.

    When the dropped work has an ``AgentRequestRejected``, a refused direct output of tools is
    replaced in the stored context by the rule of closing such work, see ``AgentMemoryBeginning``.
    Otherwise the refused content would stay there with nothing telling that it was refused.
    Without such output the stored context does not change. It is one step with dropping the work:
    when it fails, the work stays with its rejection, so it can be discarded again.
    """

    async def __call__(
        self,
        thread: AgentThread,
    ) -> None:
        """Drop the stored work which was not answered.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.

        Returns
        -------
        None
            Completes once the work has been dropped.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        ...


@final
class AgentMemoryTurns(State):
    """Turns of an ``AgentMemory``: exclusive use of a thread and its unfinished work.

    A turn is the time an execution owns a thread. Its work - messages, model
    outputs and tool responses - is stored as it happens, so a turn which did not
    finish can be continued or discarded. All operations are provided together,
    each except ``acquiring`` must be a single atomic step on the thread.

    Attributes
    ----------
    acquiring : AgentMemoryAcquiring
        Waits for the turn and takes it.
    releasing : AgentMemoryReleasing
        Ends the turn leaving its work stored.
    beginning : AgentMemoryBeginning
        Stores the message of the turn and resolves its context.
    receiving : AgentMemoryReceiving
        Takes queued messages into the turn.
    recording : AgentMemoryRecording
        Stores items produced by the turn.
    finishing : AgentMemoryFinishing
        Stores the context of the turn and ends it or hands over queued messages.
    enqueuing : AgentMemoryEnqueuing
        Queues a message without waiting for the turn.
    discarding : AgentMemoryDiscarding
        Drops the unfinished work.
    """

    acquiring: AgentMemoryAcquiring
    releasing: AgentMemoryReleasing
    beginning: AgentMemoryBeginning
    receiving: AgentMemoryReceiving
    recording: AgentMemoryRecording
    finishing: AgentMemoryFinishing
    enqueuing: AgentMemoryEnqueuing
    discarding: AgentMemoryDiscarding
