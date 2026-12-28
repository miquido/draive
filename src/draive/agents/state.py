from collections.abc import Awaitable, Callable, Collection, Sequence
from types import CoroutineType
from typing import Any, ClassVar, Self, final

from haiway import ContextMissing, ContextStateMissing, Disposable, Meta, MetaValues, State, ctx

from draive._constant import class_constant
from draive.agents._turns import DEFAULT_QUEUE_LIMIT, DEFAULT_TURN_TIMEOUT
from draive.agents._volatile import RecalledThreads, VolatileThreads
from draive.agents.types import (
    AgentException,
    AgentMemoryPreparing,
    AgentMemoryRecalling,
    AgentMemoryRemembering,
    AgentMemoryTurns,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
    AgentUnsupported,
)
from draive.models import ModelContext
from draive.models.types import ModelInput, ModelInstructions, ModelOutput, ModelToolResponse
from draive.steps.state import StepState
from draive.steps.step import Step, step
from draive.tools import Tool

__all__ = ("AgentMemory",)


def _disabled_memory() -> AgentMemory:
    return AgentMemory(
        preparing=_prepare,
        recalling=_recall,
        remembering=_remember,
    )


@final
class AgentMemory(State):
    """Pluggable prepare/recall/remember behavior for agent execution.

    An ``AgentMemory`` instance wraps async callables - one preparing the
    memory for a turn based on agent instructions (``prepare``), one
    resolving the complete model context to use for a new turn (``recall``),
    and one persisting the context produced after a turn completes
    (``remember``). All are scoped by ``AgentThread`` - the executing agent
    URI together with the conversation thread identifier - so a single memory
    instance can serve multiple agents and concurrent conversation threads,
    as long as the underlying implementation keys stored context by both.
    Built-in implementations do; custom callables ignoring the executing
    agent would mix contexts of different agents within a thread.

    A memory can additionally provide ``turns``: exclusive use of a thread, a
    queue of messages sent to it, and storing the work of a turn as it happens so
    it can be continued. ``Agent.generative`` and ``Agent.from_skill`` use them
    through ``begin``, ``receive``, ``record``, ``finish`` and ``release``. Without
    turns ``begin`` and ``finish`` fall back to ``recall`` and ``remember``, while
    continuing, queuing and discarding are not supported. Use a thread either
    through turns or through plain recall and remember - the latter neither wait
    for a turn nor touch its unfinished work.

    Attributes
    ----------
    meta : Meta
        Additional metadata attached to the memory instance.
    """

    disabled: ClassVar[AgentMemory] = class_constant(_disabled_memory)

    @classmethod
    def volatile(
        cls,
        initial: ModelContext = (),
        *,
        threads_limit: int | None = None,
        queue_limit: int | None = DEFAULT_QUEUE_LIMIT,
        turn_timeout: float | None = DEFAULT_TURN_TIMEOUT,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an in-process memory keyed by executing agent URI and thread.

        Context is stored as the latest snapshot per agent and thread: every
        remember replaces the entry's context with the provided one and
        recall reads it back whole. Agents may transform their context
        arbitrarily between recall and remember (compaction, summarization,
        replacement) - whatever is remembered becomes the next recalled
        context, exactly as provided. Concurrent remembers within the same
        agent and thread overwrite each other; the last writer wins.

        The memory provides turns: one execution at a time owns an agent-thread
        entry, others wait in order. Unfinished work and queued messages are kept
        until a later turn continues or closes them or ``discard`` drops the work.
        Use an instance within a single event loop.

        Parameters
        ----------
        initial: ModelContext, default=()
            Initial context for new agent-thread entries.
        threads_limit : int | None, default=None
            Maximum number of agent-thread entries retained at once. When
            exceeded, the least recently used entry is evicted together with
            its context. Preparing, remembering or finishing an entry and
            queuing its message refreshes its recency; recalling it does not.
            Entries with unfinished work, queued messages or an active turn are
            never evicted, the limit is exceeded when there are no others.
            ``None`` disables eviction - memory then grows unboundedly with the
            number of entries for the lifetime of the process.
        queue_limit : int | None, default=128
            Maximum number of messages queued in a single entry. ``None``
            disables the limit.
        turn_timeout : float | None, default=600.0
            Maximum time in seconds to wait for a turn. ``None`` disables the
            limit.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the resulting memory instance.

        Returns
        -------
        Self
            A memory instance accumulating context per executing agent URI
            and conversation thread in a plain in-memory mapping. State is lost
            when the process exits and is not shared across processes;
            intended for local development, tests, and single-process
            deployments.

        Raises
        ------
        ValueError
            Raised when any of the limits is not a positive finite number.
        """
        threads: VolatileThreads = VolatileThreads(
            initial,
            threads_limit=threads_limit,
            queue_limit=queue_limit,
            turn_timeout=turn_timeout,
        )
        return cls(
            preparing=threads.prepare,
            recalling=threads.recall,
            remembering=threads.remember,
            meta=Meta.of(meta),
            turns=threads.turns,
        )

    _preparing: AgentMemoryPreparing
    _recalling: AgentMemoryRecalling
    _remembering: AgentMemoryRemembering
    _turns: AgentMemoryTurns | None
    meta: Meta

    def __init__(
        self,
        recalling: AgentMemoryRecalling,
        remembering: AgentMemoryRemembering,
        preparing: AgentMemoryPreparing | None = None,
        meta: Meta = Meta.empty,
        *,
        turns: AgentMemoryTurns | None = None,
    ) -> None:
        super().__init__(
            _preparing=preparing or _prepare,
            _recalling=recalling,
            _remembering=remembering,
            _turns=turns,
            meta=meta,
        )

    def with_turns(
        self,
        *,
        queue_limit: int | None = DEFAULT_QUEUE_LIMIT,
        turn_timeout: float | None = DEFAULT_TURN_TIMEOUT,
    ) -> Self:
        """Add in-process turns to a memory which only recalls and remembers.

        The history stays in this memory. Unfinished work and queued messages are kept
        by the returned instance, within the process: they are lost when it exits, so
        create the instance once and reuse it within a single event loop. So is the record
        that a provider has accepted an answer made of direct output of tools: when the reply
        broke off and the process ended, a request rejected later can still get that answer
        replaced.

        ``recall`` gets the messages, model outputs and tool responses the turn starts
        with, those of unfinished work it continues included. The context it returns has
        to end with them unchanged, whatever it makes of the history before. An answered
        message is refused only as long as that history holds it with its ``identifier``.

        ``remember`` gets the whole context of a turn once, when the turn ends. When the
        next turn begins it is also called for work closed by another message, or
        answered but not remembered, with a context recalled for that work. It is not
        called for dropped messages.

        It also gets a history to replace when the provider rejected a request after an
        answer made of direct output of tools which no provider has accepted, and another
        message closes that request or ``discard`` drops it. That is the context recalled for
        the new message, without the message and with the refused output replaced by a note, so
        it holds nothing new. ``discard`` has no message, ``recall`` gets an empty context then
        and has to return the history alone. A ``remember`` which only appends what is new has
        to replace the changed elements as well, or the refused output is recalled and sent
        again. When any of them fails, the turn does not begin or the work is not discarded,
        and the next attempt repeats it. ``discard`` calls neither of them in any other case.

        Parameters
        ----------
        queue_limit : int | None, default=128
            Maximum number of messages queued in a single thread. ``None``
            disables the limit.
        turn_timeout : float | None, default=600.0
            Maximum time in seconds to wait for a turn. ``None`` disables the
            limit.

        Returns
        -------
        Self
            A memory with the same callables, its turns replace any it had.

        Raises
        ------
        ValueError
            Raised when any of the limits is not a positive finite number.
        """
        return self.__class__(
            preparing=self._preparing,
            recalling=self._recalling,
            remembering=self._remembering,
            meta=self.meta,
            turns=RecalledThreads(
                recalling=self._recalling,
                remembering=self._remembering,
                queue_limit=queue_limit,
                turn_timeout=turn_timeout,
            ).turns,
        )

    def with_ctx(
        self,
        *ctx_state: State,
        disposables: Collection[Disposable] = (),
    ) -> Self:
        """Bind additional scoped context state and disposables to memory operations.

        Parameters
        ----------
        *ctx_state : State
            State instances injected via ``ctx.updating`` for every memory
            operation, including when invoked through ``recall_step`` and
            ``remember_step``.
        disposables : Collection[Disposable], default=()
            Disposable resources entered for the duration of each memory
            operation except waiting for a turn and releasing it; any state
            instances they produce are also made available in context. The same
            instances are re-entered for every operation, so they must support
            repeated use - one-shot disposables would fail on the second memory
            operation. They must also support overlapping use: operations of
            different threads can overlap, and so can those of one thread, when
            a message is queued or another call prepares the memory during a turn,
            or one turn follows another.

        Returns
        -------
        Self
            A wrapped memory with additional scoped runtime context, or ``self``
            when no context state and disposables are provided.

        Notes
        -----
        Rationale: allows local dependency injection (e.g. a dedicated database
        session or model configuration) scoped to memory operations, without
        introducing global mutable state. Mirrors ``Step.with_ctx``.
        """
        if not ctx_state and not disposables:
            return self  # nothing to change...

        def bound[**Args, Result](
            operation: Callable[Args, Awaitable[Result]],
            /,
        ) -> Callable[Args, CoroutineType[Any, Any, Result]]:
            async def operation_with_ctx(
                *args: Args.args,
                **kwargs: Args.kwargs,
            ) -> Result:
                async with ctx.disposables(*disposables):
                    with ctx.updating(*ctx_state):
                        return await operation(*args, **kwargs)

            return operation_with_ctx

        def turns_bound(
            turns: AgentMemoryTurns,
            /,
        ) -> AgentMemoryTurns:
            # waiting for a turn must not hold any resource, ending it must not need one
            async def acquire_with_ctx(
                thread: AgentThread,
            ) -> None:
                with ctx.updating(*ctx_state):
                    await turns.acquiring(thread)

            def release_with_ctx(
                thread: AgentThread,
            ) -> None:
                with ctx.updating(*ctx_state):
                    turns.releasing(thread)

            return AgentMemoryTurns(
                acquiring=acquire_with_ctx,
                releasing=release_with_ctx,
                beginning=bound(turns.beginning),
                receiving=bound(turns.receiving),
                recording=bound(turns.recording),
                finishing=bound(turns.finishing),
                enqueuing=bound(turns.enqueuing),
                discarding=bound(turns.discarding),
            )

        return self.__class__(
            preparing=bound(self._preparing),
            recalling=bound(self._recalling),
            remembering=bound(self._remembering),
            meta=self.meta,
            turns=turns_bound(self._turns) if self._turns is not None else None,
        )

    @property
    def supports_turns(self) -> bool:
        """Whether the memory provides turns.

        Returns
        -------
        bool
            ``False`` when ``begin`` and ``finish`` only recall and remember the
            context, while continuing, queuing and discarding raise
            ``AgentUnsupported``.
        """
        return self._turns is not None

    async def prepare(
        self,
        thread: AgentThread,
        instructions: ModelInstructions,
        **extra: Any,
    ) -> Sequence[Tool] | None:
        """Prepare memory for a turn based on agent instructions.

        Called before each turn is granted, so it can run while another call
        owns the turn of the thread, and for a turn which is never granted.
        Implementations must be idempotent per agent and thread - only the
        memory implementation knows whether an agent-thread pair is already
        prepared.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the preparation is applied to.
        instructions : ModelInstructions
            Instructions of the agent utilizing the memory, resolved before the
            turn is granted.
        **extra : Any
            Additional implementation-specific arguments forwarded to the
            underlying prepare callable.

        Returns
        -------
        Sequence[Tool] | None
            Tools contributed by the memory for the prepared turn, merged into
            the agent toolbox for its duration. ``None`` or empty when the
            memory contributes no tools.
        """
        return await self._preparing(
            thread,
            instructions,
            **extra,
        )

    async def recall(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> ModelContext:
        """Resolve the complete model context to use for a new turn.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the recalled context belongs to.
        context : ModelContext
            Context accumulated so far for the current turn, not yet part of
            any stored context.
        **extra : Any
            Additional implementation-specific arguments forwarded to the
            underlying recall callable.

        Returns
        -------
        ModelContext
            Complete context to use for the upcoming completion, typically
            stored history followed by the provided turn context.
        """
        return await self._recalling(
            thread,
            context,
            **extra,
        )

    def recall_step(
        self,
        **extra: Any,
    ) -> Step:
        """Create a ``Step`` that replaces state context with recalled context.

        The current ``StepState.context`` - the context accumulated so far
        for the turn - is passed to ``recall`` and replaced with the result.
        Running recall twice within one pipeline duplicates stored history;
        that is a composition error.

        Parameters
        ----------
        **extra : Any
            Additional implementation-specific arguments forwarded to the
            underlying recall callable.

        Returns
        -------
        Step
            A step reading the active ``AgentThread`` from context and
            replacing ``StepState.context`` with the recalled context.

        Raises
        ------
        AgentException
            Raised when the step executes without an ``AgentThread`` bound in
            the current context.
        """

        @step
        async def recall(
            state: StepState,
        ) -> StepState:
            return state.replacing_context(
                await self._recalling(
                    current_thread(),
                    state.context,
                    **extra,
                )
            )

        return recall

    async def remember(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> None:
        """Persist context produced after a turn completes.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope the persisted context belongs to.
        context : ModelContext
            Full context accumulated for the turn, to be stored for future
            recall calls.
        **extra : Any
            Additional implementation-specific arguments forwarded to the
            underlying remember callable.

        Returns
        -------
        None
            Completes once the context has been persisted.
        """
        await self._remembering(
            thread,
            context,
            **extra,
        )

    def remember_step(
        self,
        **extra: Any,
    ) -> Step:
        """Create a ``Step`` that persists the current state context.

        Parameters
        ----------
        **extra : Any
            Additional implementation-specific arguments forwarded to the
            underlying remember callable.

        Returns
        -------
        Step
            A step reading the active ``AgentThread`` from context, passing
            the current ``StepState.context`` to ``remember``, and leaving
            state unchanged.

        Raises
        ------
        AgentException
            Raised when the step executes without an ``AgentThread`` bound in
            the current context.
        """

        @step
        async def remember(
            state: StepState,
        ) -> StepState:
            await self._remembering(
                current_thread(),
                state.context,
                **extra,
            )

            return state

        return remember

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        """Take the turn of the thread and resolve the context to work on.

        Waits for the turn, then stores the message and returns the stored context
        with all of the unfinished work. Work on another message is closed first, it
        stays in the context as a request which was not answered, without the messages
        and tool results the provider has rejected. An answer made of direct output of tools
        is replaced in the stored context when the request following it was rejected. The
        turn has to be ended by ``finish`` or ``release`` afterwards, it is already released
        when this method raises.
        Without turns it recalls the context for the message.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to take the turn of.
        message : ModelInput | None
            Message to answer, ``None`` to only continue the stored work.

        Returns
        -------
        ModelContext
            Complete context of the turn.

        Raises
        ------
        AgentThreadBusy
            Raised when the turn was not granted in time.
        AgentReentrant
            Raised when the current turn of the thread waits for the call.
        AgentMessageHandled
            Raised when the message has already been answered.
        AgentTurnLost
            Raised when the turn has ended before its context was resolved.
        AgentUnsupported
            Raised when there is no message and the memory has no turns.
        """
        if self._turns is None:
            if message is None:
                raise AgentUnsupported("Continuing a thread requires an agent memory with turns")

            return await self._recalling(
                thread,
                (message,),
            )

        await self._turns.acquiring(thread)
        try:
            return await self._turns.beginning(
                thread,
                message,
            )

        except BaseException:
            self._turns.releasing(thread)
            raise

    async def receive(
        self,
        thread: AgentThread,
    ) -> Sequence[ModelInput]:
        """Take all of the queued messages into the turn.

        Those are the messages queued since the turn began or last took them, and
        the ones ``begin`` left queued as its message was already a part of the
        unfinished work. Without turns there are never any.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.

        Returns
        -------
        Sequence[ModelInput]
            Messages which joined the turn, in the order they were queued.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        if self._turns is None:
            return ()

        return await self._turns.receiving(thread)

    async def record(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted,
    ) -> None:
        """Store items produced by the turn, or what the provider made of its request.

        They are kept as unfinished work until ``finish`` stores the context of the
        turn or ``discard`` drops them. ``AgentRequestAccepted`` is about the last answer
        instead: it is kept until the next answer is recorded, recording it again changes
        nothing. Without turns it has no effect.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.
        *items : ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted
            Items to store in the order they were produced. ``AgentRequestRejected`` tells
            that the provider refused the last request ahead of any output,
            ``AgentRequestAccepted`` that it began to reply to one with an answer made of
            direct output of tools, which it did not give itself.

        Returns
        -------
        None
            Completes once the items have been stored.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        if self._turns is None:
            return

        await self._turns.recording(
            thread,
            *items,
        )

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        """Store the context of the turn and end it unless there are queued messages.

        When it returns messages the turn goes on and has to be finished again.
        Without turns it remembers the context.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope owning the turn.
        context : ModelContext
            Full context accumulated for the turn.

        Returns
        -------
        Sequence[ModelInput]
            Messages to continue the turn with, empty when it has ended.

        Raises
        ------
        AgentTurnLost
            Raised when the calling execution does not own the turn.
        """
        if self._turns is None:
            await self._remembering(
                thread,
                context,
            )
            return ()

        return await self._turns.finishing(
            thread,
            context,
        )

    def release(
        self,
        thread: AgentThread,
    ) -> None:
        """End the turn leaving its unfinished work stored.

        It has no effect when the calling execution does not own the turn, so it is
        safe to call on every exit. Without turns it has no effect.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to end the turn of.

        Returns
        -------
        None
            Completes once the turn has ended.
        """
        if self._turns is not None:
            self._turns.releasing(thread)

    async def enqueue(
        self,
        thread: AgentThread,
        message: ModelInput,
    ) -> None:
        """Queue a message for the current or a later turn of the thread.

        It does not wait for the turn and does not start one. A message which is
        already stored in the thread is not stored again.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to queue the message for.
        message : ModelInput
            Message to queue.

        Returns
        -------
        None
            Completes once the message has been stored.

        Raises
        ------
        AgentMailboxFull
            Raised when the limit of queued messages is reached.
        AgentUnsupported
            Raised when the memory has no turns.
        """
        if self._turns is None:
            raise AgentUnsupported("Queuing a message requires an agent memory with turns")

        await self._turns.enqueuing(
            thread,
            message,
        )

    async def discard(
        self,
        thread: AgentThread,
    ) -> None:
        """Drop the unfinished work of the thread.

        Waits for the turn and always releases it. Messages the unfinished work had
        taken are dropped with it, while queued messages are kept. When the last request
        of that work was rejected, an answer made of direct output of tools which no
        provider has accepted is replaced in the stored context, as ``begin`` does with
        another message. The stored context is not changed otherwise. When it fails, the
        work stays as it was.

        Parameters
        ----------
        thread : AgentThread
            Executing agent thread scope to drop the unfinished work of.

        Returns
        -------
        None
            Completes once the work has been dropped.

        Raises
        ------
        AgentThreadBusy
            Raised when the turn was not granted in time.
        AgentReentrant
            Raised when the current turn of the thread waits for the call.
        AgentTurnLost
            Raised when the turn has ended before the work was dropped.
        AgentUnsupported
            Raised when the memory has no turns.
        """
        if self._turns is None:
            raise AgentUnsupported("Discarding unfinished work requires an agent memory with turns")

        await self._turns.acquiring(thread)
        try:
            await self._turns.discarding(thread)

        finally:
            self._turns.releasing(thread)


def current_thread() -> AgentThread:
    try:
        return ctx.state(AgentThread)

    except (ContextMissing, ContextStateMissing) as exc:
        raise AgentException(
            "AgentThread is not available in the current context - agent steps and memory"
            " operations require an active agent thread bound in scope, e.g. by running"
            " within an Agent."
        ) from exc


async def _prepare(
    thread: AgentThread,
    instructions: ModelInstructions,
    **extra: Any,
) -> None:
    pass


async def _recall(
    thread: AgentThread,
    context: ModelContext,
    **extra: Any,
) -> ModelContext:
    return context


async def _remember(
    thread: AgentThread,
    context: ModelContext,
    **extra: Any,
) -> None:
    pass
