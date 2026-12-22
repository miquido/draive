from collections import OrderedDict
from collections.abc import Sequence
from itertools import chain, islice
from typing import Any, NamedTuple, final
from uuid import UUID

from haiway import ctx

from draive.agents._turns import (
    AgentTurnsGate,
    answered_split,
    is_answered,
    is_stored,
    message_identifier,
)
from draive.agents.types import AgentMailboxFull, AgentMessageHandled, AgentThread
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

        if queue_limit is not None and queue_limit <= 0:
            raise ValueError("queue_limit must be a positive integer")

        self._gate: AgentTurnsGate = AgentTurnsGate(timeout=turn_timeout)
        self._initial: _VolatileThread = _VolatileThread(snapshot=tuple(initial))
        self._threads_limit: int | None = threads_limit
        self._queue_limit: int | None = queue_limit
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
        **extra: Any,
    ) -> None:
        await self._gate.acquire(thread)

    def release(
        self,
        thread: AgentThread,
        **extra: Any,
    ) -> None:
        if self._gate.release(thread):
            self._evict((thread.agent_uri, thread.identifier))

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
        **extra: Any,
    ) -> ModelContext:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        snapshot, journal = answered_split(stored.snapshot, stored.journal)
        queue: Sequence[ModelInput] = stored.queue
        identifier: str | None = message_identifier(message) if message is not None else None
        if identifier is not None and is_answered(identifier, snapshot):
            self._store(key, _VolatileThread(snapshot, journal, queue))
            raise AgentMessageHandled(
                f"Message {identifier} of agent {thread.agent_uri} thread {thread.identifier}"
                " has already been answered"
            )

        # a turn repeating its message can end without a completion working on the queue
        if identifier is None or not is_stored(identifier, journal):
            journal = (*journal, *queue)
            queue = ()

        if message is not None and (
            identifier is None or not is_stored(identifier, chain(snapshot, journal))
        ):
            journal = (*journal, message)

        self._store(key, _VolatileThread(snapshot, journal, queue))
        return context_merged(snapshot, journal)

    async def receive(
        self,
        thread: AgentThread,
        **extra: Any,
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
        **extra: Any,
    ) -> None:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        self._store(key, stored._replace(journal=(*stored.journal, *items)))

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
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
        **extra: Any,
    ) -> None:
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        identifier: str | None = message_identifier(message)
        if identifier is None or not is_stored(
            identifier,
            chain(stored.snapshot, stored.journal, stored.queue),
        ):
            if self._queue_limit is not None and len(stored.queue) >= self._queue_limit:
                raise AgentMailboxFull(
                    f"Queue of agent {thread.agent_uri} thread {thread.identifier}"
                    f" already holds {self._queue_limit} messages"
                )

            self._store(key, stored._replace(queue=(*stored.queue, message)))

        self._refresh(key)
        self._evict(key)

    async def discard(
        self,
        thread: AgentThread,
        **extra: Any,
    ) -> None:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self._threads.get(key, self._initial)
        snapshot, dropped = answered_split(stored.snapshot, stored.journal)
        self._store(key, _VolatileThread(snapshot, (), stored.queue))
        self._evict(key)
        if dropped:
            ctx.log_info(
                f"Discarded {len(dropped)} items of unfinished work"
                f" of agent {thread.agent_uri} thread {thread.identifier}"
            )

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
