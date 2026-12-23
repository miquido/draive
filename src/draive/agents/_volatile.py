from collections import OrderedDict
from collections.abc import Sequence
from itertools import chain, islice
from typing import Any, NamedTuple, final
from uuid import UUID

from draive.agents._turns import (
    AgentQueueLimit,
    AgentTurnsGate,
    TurnBegun,
    TurnRefused,
    answered_split,
    is_stored,
    log_begun,
    log_discarded,
    message_handled,
    message_identifier,
    turn_beginning,
)
from draive.agents.types import AgentThread
from draive.models._context import ContextItem, context_merged
from draive.models.types import (
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelToolResponse,
)

__all__ = ("VolatileThreads",)


class _VolatileThread(NamedTuple):
    # replaced as a whole, so each operation takes effect at once or not at all
    snapshot: ModelContext
    journal: Sequence[ContextItem] = ()  # belongs to the current turn once it began
    queue: Sequence[ModelInput] = ()
    message: ModelInput | None = None  # the one of the journal which was never queued


@final
class VolatileThreads:
    """Threads of a volatile ``AgentMemory``, its methods are the memory callables.

    Only ``acquire`` has a suspension point, every other operation is a single step.
    """

    __slots__ = (
        "_gate",
        "_initial",
        "_queue_limit",
        "_threads",
        "_threads_limit",
    )

    def __init__(
        self,
        initial: ModelContext,
        *,
        threads_limit: int | None,
        queue_limit: int | None,
        turn_timeout: float | None,
    ) -> None:
        if threads_limit is not None and threads_limit <= 0:
            raise ValueError("threads_limit must be a positive integer")

        self._gate: AgentTurnsGate = AgentTurnsGate(timeout=turn_timeout)
        self._initial: _VolatileThread = _VolatileThread(snapshot=tuple(initial))
        self._threads_limit: int | None = threads_limit
        self._queue_limit: AgentQueueLimit = AgentQueueLimit(queue_limit)
        # least recently used first
        self._threads: OrderedDict[tuple[str, UUID], _VolatileThread] = OrderedDict()

    async def prepare(
        self,
        thread: AgentThread,
        instructions: ModelInstructions,
        **extra: Any,
    ) -> None:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        self._threads.setdefault(key, self._initial)
        self._refresh(key)
        self._evict(key)

    async def recall(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> ModelContext:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        return (*self._threads.get(key, self._initial).snapshot, *context)

    async def remember(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> None:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        self._threads[key] = self._threads.get(key, self._initial)._replace(snapshot=tuple(context))
        self._refresh(key)
        self._evict(key)

    async def acquire(
        self,
        thread: AgentThread,
    ) -> None:
        await self._gate.acquire(thread)

    def release(
        self,
        thread: AgentThread,
    ) -> None:
        if self._gate.release(thread):
            self._evict((thread.agent_uri, thread.identifier))

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        match turn_beginning(
            stored.snapshot,
            stored.journal,
            stored.queue,
            message,
            own=stored.message,
        ):
            case TurnRefused() as refused:
                self._store(
                    key,
                    stored._replace(snapshot=refused.snapshot, journal=refused.journal),
                )
                raise message_handled(thread, refused.identifier)

            case TurnBegun() as begun:
                queue: Sequence[ModelInput] = () if begun.taken else stored.queue
                own: ModelInput | None = stored.message if begun.message is None else begun.message
                self._store(key, _VolatileThread(begun.snapshot, begun.work, queue, own))
                log_begun(thread, begun)
                return context_merged(begun.snapshot, begun.work)

    async def receive(
        self,
        thread: AgentThread,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        self._store(key, stored._replace(journal=(*stored.journal, *stored.queue), queue=()))
        return stored.queue

    async def record(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse,
    ) -> None:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        self._store(key, stored._replace(journal=(*stored.journal, *items)))

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        queue: Sequence[ModelInput] = self._threads.get(key, self._initial).queue
        self._store(key, _VolatileThread(snapshot=tuple(context), journal=queue))
        if not queue:
            self._gate.release(thread)

        self._refresh(key)
        self._evict(key)
        return queue

    async def enqueue(
        self,
        thread: AgentThread,
        message: ModelInput,
    ) -> None:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        identifier: str | None = message_identifier(message)
        if identifier is None or not is_stored(
            identifier,
            chain(stored.snapshot, stored.journal, stored.queue),
        ):
            self._queue_limit.ensure_free(thread, queued=len(stored.queue))
            # an object of its own, the same message can also be given to a turn
            queued: ModelInput = ModelInput.of(*message.input, meta=message.meta)
            self._store(key, stored._replace(queue=(*stored.queue, queued)))

        self._refresh(key)
        self._evict(key)

    async def discard(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        snapshot, dropped = answered_split(stored.snapshot, stored.journal)
        self._store(key, _VolatileThread(snapshot, (), stored.queue))
        self._evict(key)
        log_discarded(thread, dropped)

    def _store(
        self,
        key: tuple[str, UUID],
        stored: _VolatileThread,
    ) -> None:
        # an unknown thread stays unknown when there is nothing to store
        if stored != self._threads.get(key, self._initial):
            self._threads[key] = stored

    def _refresh(
        self,
        key: tuple[str, UUID],
    ) -> None:
        if key in self._threads:
            self._threads.move_to_end(key)

    def _evict(
        self,
        current: tuple[str, UUID],
    ) -> None:
        if self._threads_limit is None or len(self._threads) <= self._threads_limit:
            return

        evicted: Sequence[tuple[str, UUID]] = tuple(
            islice(
                (
                    key
                    for key, stored in self._threads.items()
                    if key != current
                    and not stored.journal
                    and not stored.queue
                    and not self._gate.is_active(key)
                ),
                len(self._threads) - self._threads_limit,
            )
        )
        for key in evicted:
            del self._threads[key]
