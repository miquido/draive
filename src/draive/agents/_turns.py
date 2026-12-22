from asyncio import AbstractEventLoop, Future, TimerHandle, get_running_loop
from collections import OrderedDict
from collections.abc import Iterable, MutableMapping, MutableSequence, Sequence
from math import isfinite
from typing import final
from uuid import UUID

from haiway import BasicValue, ctx

from draive.agents.types import (
    AgentReentrant,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
)
from draive.models._context import ContextItem, context_merged
from draive.models.types import ModelContext, ModelInput, ModelOutput

__all__ = (
    "AgentTurnsGate",
    "answered_split",
    "is_answered",
    "is_stored",
    "message_identifier",
)


@final
class _Turn:
    __slots__ = ("owner", "waiters")

    def __init__(
        self,
        owner: UUID,
    ) -> None:
        self.owner: UUID = owner
        # executions waiting for the turn by their grant, in order
        self.waiters: OrderedDict[Future[None], UUID] = OrderedDict()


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

        if turn.owner == thread.execution or turn.owner in thread.enclosing:
            raise AgentReentrant(
                f"Agent {thread.agent_uri} reached its own thread {thread.identifier}"
                " from within its current turn"
            )

        loop: AbstractEventLoop = get_running_loop()
        # Completed exactly once: by a grant, the timeout or a cancellation.
        waiter: Future[None] = loop.create_future()
        turn.waiters[waiter] = thread.execution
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
            waiter, execution = turn.waiters.popitem(last=False)
            if not waiter.done():  # otherwise it is about to leave
                turn.owner = execution
                waiter.set_result(None)
                return True

        del self._turns[key]
        return True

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


def answered_split(
    snapshot: ModelContext,
    journal: Sequence[ContextItem],
    /,
) -> tuple[ModelContext, Sequence[ContextItem]]:
    """Move the answered part of the journal to the snapshot, keeping their merge equal."""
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
