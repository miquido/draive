from asyncio import AbstractEventLoop, Future, TimerHandle, get_running_loop
from collections import OrderedDict
from collections.abc import Iterable, MutableMapping, MutableSequence, MutableSet, Sequence
from itertools import chain
from math import isfinite
from typing import Final, NamedTuple, final
from uuid import UUID

from haiway import BasicValue, ctx

from draive.agents.types import (
    AgentMailboxFull,
    AgentMessageHandled,
    AgentReentrant,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
)
from draive.models._context import ContextItem, context_merged
from draive.models.types import ModelContext, ModelInput, ModelOutput

__all__ = (
    "DEFAULT_QUEUE_LIMIT",
    "DEFAULT_TURN_TIMEOUT",
    "AgentQueueLimit",
    "AgentTurnsGate",
    "TurnBegun",
    "TurnRefused",
    "answered_split",
    "is_answered",
    "is_stored",
    "log_continued",
    "log_discarded",
    "message_handled",
    "message_identifier",
    "turn_beginning",
)

DEFAULT_QUEUE_LIMIT: Final[int] = 128
DEFAULT_TURN_TIMEOUT: Final[float] = 600.0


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
        # Tells if the turn can't end before the call does. A turn ends after the calls made
        # within it, each of those waiting for a turn gets it after its current owner ends.
        # Only a new wait can close a circle, so it is enough to look before waiting: a call has
        # nothing within it until it is granted. Waiters ahead wait for the same owner.
        if not thread.enclosing:
            return turn.owner == thread.execution  # nothing else waits for the call

        owners: MutableSequence[UUID] = [turn.owner]
        checked: MutableSet[UUID] = set()
        while owners:
            owner: UUID = owners.pop()
            if owner == thread.execution or owner in thread.enclosing:
                return True

            if owner not in checked:
                checked.add(owner)
                owners.extend(
                    other.owner
                    for other in self._turns.values()
                    for waiter, waiting in other.waiters.items()
                    if owner in waiting.enclosing and not waiter.done()
                )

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


def log_continued(
    thread: AgentThread,
    begun: TurnBegun,
    /,
) -> None:
    if begun.journal:
        ctx.log_info(
            f"Continuing {len(begun.journal)} items of unfinished work"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )


def log_discarded(
    thread: AgentThread,
    items: Sequence[ContextItem],
    /,
) -> None:
    if items:
        ctx.log_info(
            f"Discarded {len(items)} items of unfinished work"
            f" of agent {thread.agent_uri} thread {thread.identifier}"
        )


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
    items: Iterable[ContextItem],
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
        if stored and _is_final_output(element):
            return True

        stored = stored or _is_message(element, identifier)

    return False


class TurnRefused(NamedTuple):
    """The message is already answered. Snapshot and journal are to be stored, nothing else."""

    snapshot: ModelContext
    journal: Sequence[ContextItem]
    identifier: str


class TurnBegun(NamedTuple):
    snapshot: ModelContext
    journal: Sequence[ContextItem]  # work left by previous turns
    taken: Sequence[ModelInput]  # the whole queue or nothing, follows the journal
    message: ModelInput | None  # only when it is not stored yet, follows the taken queue

    @property
    def work(self) -> Sequence[ContextItem]:
        """The journal to go on with."""
        added: Sequence[ModelInput] = () if self.message is None else (self.message,)
        return (*self.journal, *self.taken, *added)


def turn_beginning(
    snapshot: ModelContext,
    journal: Sequence[ContextItem],
    queue: Sequence[ModelInput],
    message: ModelInput | None,
    /,
) -> TurnBegun | TurnRefused:
    """Decide what beginning a turn changes, memories only store it."""
    snapshot, journal = answered_split(snapshot, journal)
    identifier: str | None = message_identifier(message) if message is not None else None
    if identifier is None:
        return TurnBegun(snapshot, journal, queue, message)

    if is_answered(identifier, snapshot):
        return TurnRefused(snapshot, journal, identifier)

    if is_stored(identifier, journal):
        # a turn repeating its message can end without a completion working on the queue
        return TurnBegun(snapshot, journal, (), None)

    if is_stored(identifier, chain(snapshot, queue)):
        return TurnBegun(snapshot, journal, queue, None)

    return TurnBegun(snapshot, journal, queue, message)


def answered_split(
    snapshot: ModelContext,
    journal: Sequence[ContextItem],
    /,
) -> tuple[ModelContext, Sequence[ContextItem]]:
    """Move the answered part of the journal to the snapshot, keeping their merge equal.

    Items of the returned journal are the very same objects as given, so a caller can match
    them by identity.
    """
    # Merging keeps outputs in order, those of the journal after those of the snapshot,
    # so the answered part ends with the last final output of the journal, if any.
    end: int = len(journal)
    while end > 0 and not _is_final_output(journal[end - 1]):
        end -= 1

    if end == 0:
        return (snapshot, journal)

    answered: ModelContext = context_merged(snapshot, journal[:end])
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
    item: ContextItem,
    identifier: str,
    /,
) -> bool:
    # callers can store any value as the identifier, it is compared as is
    return isinstance(item, ModelInput) and item.meta.get("identifier") == identifier


def _is_final_output(
    item: ContextItem,
    /,
) -> bool:
    return isinstance(item, ModelOutput) and not item.tool_requests
