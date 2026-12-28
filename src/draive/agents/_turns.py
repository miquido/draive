from asyncio import AbstractEventLoop, Future, TimerHandle, get_running_loop
from collections import OrderedDict
from collections.abc import Iterable, Mapping, MutableMapping, MutableSequence, MutableSet, Sequence
from itertools import chain
from math import isfinite
from typing import Final, Literal, NamedTuple, Self, final
from uuid import UUID

from haiway import BasicValue, State, ctx

from draive.agents.types import (
    AgentMailboxFull,
    AgentMessageHandled,
    AgentReentrant,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
)
from draive.models._context import (
    ContextAwaitingTools,
    ContextContinuation,
    ContextItem,
    context_continuation,
    context_merged,
    interruption_response,
    is_interruption,
    only_content_parts,
)
from draive.models.types import (
    ModelContext,
    ModelContextElement,
    ModelInput,
    ModelOutput,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, MultimodalContentPart

__all__ = (
    "DEFAULT_QUEUE_LIMIT",
    "DEFAULT_TURN_TIMEOUT",
    "AgentQueueLimit",
    "AgentTurnsGate",
    "BackgroundStart",
    "JournalItem",
    "StoredThread",
    "TurnBegun",
    "TurnNeedless",
    "TurnRefused",
    "WorkDiscarded",
    "answered_split",
    "direct_answer",
    "ensure_not_answered",
    "is_final_output",
    "is_stored",
    "log_begun",
    "log_discarded",
    "log_withheld",
    "message_handled",
    "message_identifier",
    "turn_beginning",
    "without_refused_answer",
    "work_discarding",
)

DEFAULT_QUEUE_LIMIT: Final[int] = 128
DEFAULT_TURN_TIMEOUT: Final[float] = 600.0

# What unfinished work is stored as. Contexts are made only of its context items.
type JournalItem = ContextItem | AgentRequestRejected


class StoredThread(NamedTuple):
    snapshot: ModelContext
    journal: Sequence[JournalItem] = ()  # belongs to the current turn once it began
    queue: Sequence[ModelInput] = ()
    message: ModelInput | None = None  # the one of the journal which was never queued
    accepted: bool = False  # AgentRequestAccepted was recorded and no answer since


# Texts are only for the model, closed work is recognized by the metadata. The output keeps
# the roles alternating and leaves nothing to answer.
_CLOSED_REQUEST: Final[ModelInput] = ModelInput.of(
    MultimodalContent.of("[Messages which are repeated below]"),
    meta={"closed": True},
)
_CLOSED_OUTPUT: Final[ModelOutput] = ModelOutput.of(
    MultimodalContent.of("[Stopped before this request was answered]"),
    meta={"closed": True},
)
_REFUSED_RESULT: Final[MultimodalContent] = MultimodalContent.of(
    "<error>The tool finished, but the model provider refused its result. The result is not"
    " available. Do not repeat the call to get it.</error>"
)
# Its content is not marked with a tool request, so it is not taken for direct output again.
_REFUSED_ANSWER: Final[ModelOutput] = ModelOutput.of(
    MultimodalContent.of(
        "[The content which answered this request was refused by the model provider]"
    ),
)


@final
class _Turn:
    __slots__ = ("owner", "waiters")

    def __init__(
        self,
        owner: UUID,
    ) -> None:
        self.owner: UUID = owner
        # calls waiting for the turn by their grant, in order
        self.waiters: OrderedDict[Future[None], AgentThread] = OrderedDict()

    def line(self) -> tuple[Sequence[UUID], Mapping[UUID, int]]:
        # the owner with the calls waiting behind it, and for each execution having calls
        # within it in the line, how many are ahead of the last of them
        line: MutableSequence[UUID] = [self.owner]
        within: MutableMapping[UUID, int] = {}
        for waiter, waiting in self.waiters.items():
            if not waiter.done():  # otherwise it is about to leave
                within.update(dict.fromkeys(waiting.enclosing, len(line)))
                line.append(waiting.execution)

        return (line, within)


@final
class AgentTurnsGate:
    """Owners and waiters of thread turns within a single event loop."""

    __slots__ = ("_timeout", "_turns")

    def __init__(
        self,
        *,
        timeout: float | None,
    ) -> None:
        if timeout is not None and not (isfinite(timeout) and timeout > 0):
            raise ValueError("turn_timeout must be a finite positive number")

        self._timeout: float | None = timeout
        # only threads with an owner have an entry
        self._turns: MutableMapping[tuple[str, UUID], _Turn] = {}

    async def acquire(
        self,
        thread: AgentThread,
        /,
    ) -> None:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        turn: _Turn | None = self._turns.get(key)
        if turn is None:
            self._turns[key] = _Turn(thread.execution)
            return

        if self._waits_for(thread, turn):
            raise AgentReentrant(
                f"Current turn of agent {thread.agent_uri} thread {thread.identifier}"
                " can't end before the call waiting for it"
            )

        loop: AbstractEventLoop = get_running_loop()
        # Completed exactly once: by a grant, the timeout or a cancellation.
        waiter: Future[None] = loop.create_future()
        turn.waiters[waiter] = thread
        timer: TimerHandle | None = (
            loop.call_later(self._timeout, _expire, waiter, thread, self._timeout)
            if self._timeout is not None
            else None
        )
        ctx.log_debug(
            f"Waiting for the turn of agent {thread.agent_uri} thread {thread.identifier}..."
        )
        try:
            await waiter

        except BaseException:
            if waiter.done() and not waiter.cancelled() and waiter.exception() is None:
                self.release(thread)  # granted, but the call has ended in the meantime

            else:
                turn.waiters.pop(waiter, None)

            raise

        finally:
            if timer is not None:
                timer.cancel()

    def release(
        self,
        thread: AgentThread,
        /,
    ) -> bool:
        """End the turn if the thread execution owns it, tells if it did."""
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        turn: _Turn | None = self._turns.get(key)
        if turn is None or turn.owner != thread.execution:
            return False

        # granted right here, a call arriving before the waiter runs has to queue behind it
        while turn.waiters:
            waiter, waiting = turn.waiters.popitem(last=False)
            if not waiter.done():  # otherwise it is about to leave
                turn.owner = waiting.execution
                waiter.set_result(None)
                return True

        del self._turns[key]
        return True

    def _waits_for(
        self,
        thread: AgentThread,
        turn: _Turn,
        /,
    ) -> bool:
        # Tells if the call would wait for itself. It gets the turn after the owner and everyone
        # ahead in line end, and a call ends after all calls made within it do. Looking only
        # before a wait is enough: a granted turn makes nobody wait for more than before.
        if not thread.enclosing:
            return turn.owner == thread.execution  # nothing else waits for the call

        # executions to end ahead of the calls waiting within an execution
        awaited: MutableMapping[UUID, MutableSequence[UUID]] = {}
        for other in self._turns.values():
            line, within = other.line()
            for execution, position in within.items():
                awaited.setdefault(execution, []).extend(line[:position])

        pending: MutableSequence[UUID] = [*turn.line()[0]]
        checked: MutableSet[UUID] = set()
        while pending:
            execution: UUID = pending.pop()
            if execution == thread.execution or execution in thread.enclosing:
                return True

            if execution not in checked:
                checked.add(execution)
                pending.extend(awaited.get(execution, ()))

        return False

    def ensure_owned(
        self,
        thread: AgentThread,
        /,
    ) -> None:
        turn: _Turn | None = self._turns.get((thread.agent_uri, thread.identifier))
        if turn is None or turn.owner != thread.execution:
            raise AgentTurnLost(
                f"Turn of agent {thread.agent_uri} thread {thread.identifier}"
                " is not owned by the calling execution"
            )

    def is_active(
        self,
        key: tuple[str, UUID],
        /,
    ) -> bool:
        return key in self._turns


def _expire(
    waiter: Future[None],
    thread: AgentThread,
    timeout: float,
) -> None:
    if waiter.done():
        return

    ctx.log_warning(
        f"Waiting for the turn of agent {thread.agent_uri} thread {thread.identifier}"
        f" timed out after {timeout} seconds"
    )
    waiter.set_exception(
        AgentThreadBusy(
            f"Turn of agent {thread.agent_uri} thread {thread.identifier}"
            f" was not granted within {timeout} seconds"
        )
    )


@final
class AgentQueueLimit:
    """Limit of messages queued in a single thread."""

    __slots__ = ("_limit",)

    def __init__(
        self,
        limit: int | None,
        /,
    ) -> None:
        if limit is not None and limit <= 0:
            raise ValueError("queue_limit must be a positive integer")

        self._limit: int | None = limit

    def ensure_free(
        self,
        thread: AgentThread,
        /,
        *,
        queued: int,
    ) -> None:
        if self._limit is not None and queued >= self._limit:
            raise AgentMailboxFull(
                f"Queue of agent {thread.agent_uri} thread {thread.identifier}"
                f" already holds {self._limit} messages"
            )


def message_handled(
    thread: AgentThread,
    identifier: str,
    /,
) -> AgentMessageHandled:
    return AgentMessageHandled(
        f"Message {identifier} of agent {thread.agent_uri} thread {thread.identifier}"
        " has already been answered"
    )


def log_begun(
    thread: AgentThread,
    begun: TurnBegun,
    /,
) -> None:
    if begun.journal:
        ctx.log_info(
            f"Continuing {len(begun.journal)} items of unfinished work"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )

    if begun.closed:
        ctx.log_info(
            f"Closed {begun.closed} items of unfinished work"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )

    if begun.dropped:
        ctx.log_info(
            f"Dropped {begun.dropped} rejected messages"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )

    if begun.refused == "withheld":
        log_withheld(thread)


def log_withheld(
    thread: AgentThread,
    /,
) -> None:
    ctx.log_info(
        "Withheld an answer made of refused tool output"
        f" of agent {thread.agent_uri} thread {thread.identifier}"
    )


def log_discarded(
    thread: AgentThread,
    discarded: WorkDiscarded,
    /,
) -> None:
    if discarded.dropped:
        ctx.log_info(
            f"Discarded {discarded.dropped} items of unfinished work"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )

    if discarded.refused == "withheld":
        log_withheld(thread)


def message_identifier(
    message: ModelInput,
    /,
) -> str | None:
    """Canonical text of the message UUID, ``None`` when it has no such identifier."""
    identifier: BasicValue = message.meta.get("identifier")
    if not isinstance(identifier, str):
        return None

    try:
        return str(UUID(identifier))

    except ValueError:
        return None


def is_stored(
    identifier: str,
    items: Iterable[JournalItem],
    /,
) -> bool:
    return any(_is_message(item, identifier) for item in items)


def is_answered(
    identifier: str,
    context: ModelContext,
    /,
) -> bool:
    stored: bool = False
    for element in context:
        if stored and is_final_output(element):
            return True

        stored = stored or _is_message(element, identifier)

    return False


def ensure_not_answered(
    message: ModelInput | None,
    context: ModelContext,
    /,
    *,
    thread: AgentThread,
) -> None:
    identifier: str | None = message_identifier(message) if message is not None else None
    if identifier is not None and is_answered(identifier, context):
        raise message_handled(thread, identifier)


@final
class BackgroundStart(State):
    """Bound around a turn which was started in the background by a message queued before.

    It is about that turn only. Whatever runs within it sees the same state, but calls agents and
    memories with executions of its own.
    """

    execution: UUID  # of the started turn
    message: UUID

    @classmethod
    def message_of(
        cls,
        thread: AgentThread,
        /,
    ) -> str | None:
        """Identifier of the message which started the turn, ``None`` for any other turn."""
        if not ctx.contains_state(cls):
            return None

        start: Self = ctx.state(cls)
        return str(start.message) if start.execution == thread.execution else None


# What a rejection tells about an answer made of tool output which no provider has accepted:
# it was the last one of the given history and is replaced there, or the given history is empty
# and it can only be the last one of the history kept elsewhere.
type RefusedAnswer = Literal["withheld", "unknown"]


class TurnRefused(NamedTuple):
    """The message is already answered. Snapshot and journal are to be stored, nothing else."""

    snapshot: ModelContext
    journal: Sequence[JournalItem]
    identifier: str


class TurnNeedless(NamedTuple):
    """Another turn has taken the message this one was started for. Nothing is to be stored.

    The context of such a turn is empty, which tells it to end without finishing.
    """


class TurnBegun(NamedTuple):
    snapshot: ModelContext
    journal: Sequence[ContextItem]  # work left by previous turns, empty when it was closed
    taken: Sequence[ModelInput]  # the whole queue or nothing, after those of the closed work
    message: ModelInput | None  # only when it is not stored yet, follows the taken queue
    closed: int = 0  # items of the closed work, now in the snapshot
    dropped: int = 0  # messages of a rejected request, now nowhere
    refused: RefusedAnswer | None = None

    @property
    def work(self) -> Sequence[ContextItem]:
        """The journal to go on with."""
        added: Sequence[ModelInput] = () if self.message is None else (self.message,)
        return (*self.journal, *self.taken, *added)

    def stored(
        self,
        previous: StoredThread,
        /,
    ) -> StoredThread:
        """What the thread is stored as once the turn began."""
        return StoredThread(
            snapshot=self.snapshot,
            journal=self.work,
            queue=() if self.taken else previous.queue,
            message=previous.message if self.message is None else self.message,
            accepted=previous.accepted,
        )


class WorkDiscarded(NamedTuple):
    snapshot: ModelContext
    dropped: int  # items of the work, now nowhere
    refused: RefusedAnswer | None


def turn_beginning(
    stored: StoredThread,
    message: ModelInput | None,
    /,
    *,
    thread: AgentThread,
) -> TurnBegun | TurnRefused | TurnNeedless:
    """Decide what beginning a turn changes, memories only store it.

    Items of the resulting work are the very same objects as given.
    """
    if message is None and (started_by := BackgroundStart.message_of(thread)) is not None:
        # answered as any given message, what makes it differ is only that it is already queued
        message = next((item for item in stored.queue if _is_message(item, started_by)), None)
        if message is None:
            return TurnNeedless()

    snapshot, journal = answered_split(stored.snapshot, stored.journal)
    # a rejection is only how the last attempt ended, the next one can end otherwise
    work: Sequence[ContextItem] = _without_rejection(journal)
    if message is None:
        return TurnBegun(snapshot, work, stored.queue, None)

    identifier: str | None = message_identifier(message)
    if identifier is not None:
        if is_answered(identifier, snapshot):
            return TurnRefused(snapshot, journal, identifier)

        if is_stored(identifier, journal):
            # a turn repeating its message can end without a completion working on the queue
            return TurnBegun(snapshot, work, (), None)

    dropped: int = 0
    refused: RefusedAnswer | None = None
    if len(work) < len(journal):
        # a message which is already in the history repeats the rejected request
        if identifier is None or not is_stored(identifier, snapshot):
            snapshot, refused = _refused_answer(snapshot, journal, accepted=stored.accepted)

        work, dropped = _without_rejected(work)

    # another message does not continue the work, messages which were only sent wait again
    sent: Sequence[ModelInput] = tuple(
        item for item in work if isinstance(item, ModelInput) and item is not stored.message
    )
    closed: Sequence[ContextItem] = tuple(
        item for item in work if not isinstance(item, ModelInput) or item is stored.message
    )
    snapshot = _closed(snapshot, closed)
    taken: Sequence[ModelInput] = (*sent, *stored.queue)
    if identifier is not None and is_stored(identifier, chain(snapshot, taken)):
        message = None

    return TurnBegun(
        snapshot,
        (),
        taken,
        message,
        closed=len(closed),
        dropped=dropped,
        refused=refused,
    )


def work_discarding(
    stored: StoredThread,
    /,
) -> WorkDiscarded:
    """Decide what discarding the work changes, memories only store it."""
    snapshot, journal = answered_split(stored.snapshot, stored.journal)
    snapshot, refused = _refused_answer(snapshot, journal, accepted=stored.accepted)
    return WorkDiscarded(snapshot, dropped=len(_without_rejection(journal)), refused=refused)


def _without_rejection(
    journal: Iterable[JournalItem],
    /,
) -> Sequence[ContextItem]:
    return tuple(item for item in journal if not isinstance(item, AgentRequestRejected))


def _refused_answer(
    snapshot: ModelContext,
    journal: Sequence[JournalItem],  # without its answered part
    /,
    *,
    accepted: bool,  # a provider has accepted the last answer
) -> tuple[ModelContext, RefusedAnswer | None]:
    # An output of the unfinished work requests tools, so it comes from a provider which has
    # accepted all that was before it.
    if (
        accepted
        or not any(isinstance(item, AgentRequestRejected) for item in journal)
        or any(isinstance(item, ModelOutput) for item in journal)
    ):
        return (snapshot, None)

    if not snapshot:
        return (snapshot, "unknown")

    history: ModelContext | None = without_refused_answer(snapshot)
    return (snapshot, None) if history is None else (history, "withheld")


def _without_rejected(
    work: Sequence[ContextItem],
    /,
) -> tuple[Sequence[ContextItem], int]:
    # Whatever the provider answered with an output was accepted. Direct output of tools, which it
    # has not seen, ends the work and is in the history instead: `without_refused_answer` is about
    # it. Nothing tells which of the items after the last output was the cause, so none of their
    # content is sent again: messages are dropped, responses have to stay as the output requested
    # them.
    accepted: int = len(work)
    while accepted > 0 and not isinstance(work[accepted - 1], ModelOutput):
        accepted -= 1

    withheld: Sequence[ContextItem] = tuple(
        _without_result(item) for item in work[accepted:] if isinstance(item, ModelToolResponse)
    )
    return ((*work[:accepted], *withheld), len(work) - accepted - len(withheld))


def without_refused_answer(
    history: ModelContext,
    /,
) -> ModelContext | None:
    """The history without direct output of tools its last answer is made of.

    Gives ``None`` when the last answer is any other. Only for a history followed by a rejected
    request when no provider has accepted that answer, and so no result of its round either.
    """
    answered: int | None = direct_answer(history)
    if answered is None:
        return None

    requested: int = answered  # results of the round are behind the output which requested them
    while requested > 0 and isinstance(history[requested - 1], ModelInput):
        requested -= 1

    return (
        *history[:requested],
        *(
            _without_results(element) if isinstance(element, ModelInput) else element
            for element in history[requested:answered]
        ),
        _REFUSED_ANSWER,
        *history[answered + 1 :],
    )


def direct_answer(
    history: ModelContext,
    /,
) -> int | None:
    """Position of the last answer when it is made of direct output of tools.

    Fixed outputs of closed work do not count, no provider had to accept anything for them.
    """
    for position in reversed(range(len(history))):
        element: ModelContextElement = history[position]
        if isinstance(element, ModelOutput) and "closed" not in element.meta:
            return position if _is_tool_output(element) else None

    return None


def _is_tool_output(
    output: ModelOutput,
    /,
) -> bool:
    # Only content of tools is stamped with a request. The one it names is not looked up, a memory
    # can recall the answer without the round it comes from.
    parts: Sequence[MultimodalContentPart] = only_content_parts(output)
    return bool(parts) and all("request" in part.meta for part in parts)


def _without_results(
    element: ModelInput,
    /,
) -> ModelInput:
    if not element.contains_tools:
        return element

    return element.updating(
        input=tuple(
            _without_result(block) if isinstance(block, ModelToolResponse) else block
            for block in element.input
        )
    )


def _without_result(
    response: ModelToolResponse,
    /,
) -> ModelToolResponse:
    if is_interruption(response):  # its text is fixed, and there was no result
        return response

    return ModelToolResponse.of(
        response.identifier,
        tool=response.tool,
        status="error",
        content=_REFUSED_RESULT,
    )


def _closed(
    snapshot: ModelContext,
    work: Sequence[ContextItem],
    /,
) -> ModelContext:
    # Work which nobody continues becomes a round of the history which ends with a fixed output.
    if not work:
        return snapshot

    if not isinstance(work[0], ModelInput):  # all of its messages are queued again
        work = (_CLOSED_REQUEST, *work)

    context: ModelContext = context_merged(snapshot, work)
    continuation: ContextContinuation = context_continuation(context)
    if isinstance(continuation, ContextAwaitingTools):
        context = context_merged(context, map(interruption_response, continuation.requests))

    answered: int = len(context)
    while answered > 0 and not is_final_output(context[answered - 1]):
        answered -= 1

    return (
        *context[:answered],
        *(_without_identifier(element) for element in context[answered:]),
        _CLOSED_OUTPUT,
    )


def _without_identifier(
    element: ModelContextElement,
    /,
) -> ModelContextElement:
    # a message is recognized by its identifier, a closed one can be asked again
    if not isinstance(element, ModelInput) or "identifier" not in element.meta:
        return element

    return element.updating(
        meta=element.meta.excluding("identifier").updating(
            closed_identifier=element.meta["identifier"]
        )
    )


def answered_split(
    snapshot: ModelContext,
    journal: Sequence[JournalItem],
    /,
) -> tuple[ModelContext, Sequence[JournalItem]]:
    """Move the answered part of the journal to the snapshot, keeping their merge equal.

    Items of the returned journal are the very same objects as given, so a caller can match
    them by identity.
    """
    # Merging keeps outputs in order, those of the journal after those of the snapshot,
    # so the answered part ends with the last final output of the journal, if any.
    end: int = len(journal)
    while end > 0 and not is_final_output(journal[end - 1]):
        end -= 1

    if end == 0:
        return (snapshot, journal)

    answered: ModelContext = context_merged(snapshot, _without_rejection(journal[:end]))
    behind: int = 0  # messages the merge has placed behind the final output
    while not isinstance(answered[-1 - behind], ModelOutput):
        behind += 1

    # The last of them come from the journal and stay there. Those which were already in the
    # snapshot stay in it, dropping the journal must not drop them.
    pending: MutableSequence[ContextItem] = []
    for item in reversed(journal[: end - 1]):
        if len(pending) == behind or isinstance(item, ModelOutput):
            break

        if isinstance(item, ModelInput):
            pending.append(item)

    pending.reverse()
    return (
        answered[: len(answered) - len(pending)],
        (*pending, *journal[end:]),
    )


def _is_message(
    item: JournalItem,
    identifier: str,
    /,
) -> bool:
    # callers can store any value as the identifier, it is compared as is
    return isinstance(item, ModelInput) and item.meta.get("identifier") == identifier


def is_final_output(
    item: JournalItem | AgentRequestAccepted,
    /,
) -> bool:
    return isinstance(item, ModelOutput) and not item.tool_requests
