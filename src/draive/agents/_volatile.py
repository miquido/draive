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
    is_answered,
    is_stored,
    log_begun,
    log_discarded,
    message_handled,
    message_identifier,
    turn_beginning,
)
from draive.agents.types import (
    AgentMemoryRecalling,
    AgentMemoryRemembering,
    AgentMemoryTurns,
    AgentThread,
)
from draive.models._context import ContextItem, context_merged
from draive.models.types import (
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelToolResponse,
)

__all__ = (
    "RecalledThreads",
    "VolatileThreads",
)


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

    @property
    def turns(self) -> AgentMemoryTurns:
        return AgentMemoryTurns(
            acquiring=self.acquire,
            releasing=self.release,
            beginning=self.begin,
            receiving=self.receive,
            recording=self.record,
            finishing=self.finish,
            enqueuing=self.enqueue,
            discarding=self.discard,
        )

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
        stored: _VolatileThread = self.stored(thread)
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
        stored: _VolatileThread = self.stored(thread)
        self._store(key, stored._replace(journal=(*stored.journal, *stored.queue), queue=()))
        return stored.queue

    async def record(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse,
    ) -> None:
        self._gate.ensure_owned(thread)
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        stored: _VolatileThread = self.stored(thread)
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
        stored: _VolatileThread = self.stored(thread)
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
        stored: _VolatileThread = self.stored(thread)
        snapshot, dropped = answered_split(stored.snapshot, stored.journal)
        self._store(key, _VolatileThread(snapshot, (), stored.queue))
        self._evict(key)
        log_discarded(thread, dropped)

    def ensure_owned(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.ensure_owned(thread)

    def stored(
        self,
        thread: AgentThread,
    ) -> _VolatileThread:
        return self._threads.get((thread.agent_uri, thread.identifier), self._initial)

    def replace(
        self,
        thread: AgentThread,
        known: _VolatileThread,
        changed: _VolatileThread,
    ) -> _VolatileThread:
        """Replace what was known before a suspension, keeping messages queued since then."""
        added: Sequence[ModelInput] = tuple(
            message
            for message in self.stored(thread).queue[len(known.queue) :]
            # the turn could be beginning with the very same message
            if (identifier := message_identifier(message)) is None
            or not is_stored(identifier, changed.journal)
        )
        current: _VolatileThread = changed._replace(queue=(*changed.queue, *added))
        key: tuple[str, UUID] = (thread.agent_uri, thread.identifier)
        if current.snapshot or current.journal or current.queue:
            self._threads[key] = current

        else:
            self._threads.pop(key, None)

        return changed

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


@final
class RecalledThreads:
    """Turns of a memory which has only recall and remember, the history stays there.

    Everything else is kept by volatile threads. Their snapshot holds only what was answered or
    closed and is not remembered yet, so a thread with nothing pending takes no space.
    """

    __slots__ = ("_pending", "_recalling", "_remembering")

    def __init__(
        self,
        *,
        recalling: AgentMemoryRecalling,
        remembering: AgentMemoryRemembering,
        queue_limit: int | None,
        turn_timeout: float | None,
    ) -> None:
        self._recalling: AgentMemoryRecalling = recalling
        self._remembering: AgentMemoryRemembering = remembering
        self._pending: VolatileThreads = VolatileThreads(
            (),
            threads_limit=None,
            queue_limit=queue_limit,
            turn_timeout=turn_timeout,
        )

    @property
    def turns(self) -> AgentMemoryTurns:
        return self._pending.turns.updating(
            beginning=self.begin,
            finishing=self.finish,
        )

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        self._pending.ensure_owned(thread)
        stored: _VolatileThread = self._pending.stored(thread)
        beginning: TurnBegun | TurnRefused = turn_beginning(
            stored.snapshot,
            stored.journal,
            stored.queue,
            message,
            own=stored.message,
        )
        # the rule does not know the history, a message it takes for a new one is looked up there
        added: ModelInput | None = beginning.message if isinstance(beginning, TurnBegun) else None
        if beginning.snapshot:
            ended: ModelContext = await self._recalling(thread, beginning.snapshot)
            _ensure_not_answered(added, ended, thread=thread)
            await self._remembering(thread, ended)
            # messages the closed work had taken wait again, a failure below must not lose them
            waiting: Sequence[ModelInput] = (
                beginning.taken if isinstance(beginning, TurnBegun) else ()
            )
            stored = self._pending.replace(
                thread,
                stored,
                stored._replace(
                    snapshot=(),
                    journal=beginning.journal,
                    queue=waiting or stored.queue,
                ),
            )

        if isinstance(beginning, TurnRefused):
            raise message_handled(thread, beginning.identifier)

        if not beginning.work:
            return ()  # nothing to do, while a recalled context could look unfinished

        context: ModelContext = await self._recalling(
            thread,
            context_merged((), beginning.work),
        )
        _ensure_not_answered(added, context, thread=thread)
        self._pending.replace(
            thread,
            stored,
            _VolatileThread(
                snapshot=(),
                journal=beginning.work,
                queue=() if beginning.taken else stored.queue,
                message=stored.message if added is None else added,
            ),
        )
        log_begun(thread, beginning)
        return context

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        self._pending.ensure_owned(thread)
        stored: _VolatileThread = self._pending.stored(thread)
        if stored.journal and stored.queue:
            # remembered once the whole turn ends, remembering can add to what it did before
            return await self._pending.receive(thread)

        if stored.journal:
            await self._remembering(thread, context)
            # a message sent meanwhile waits for the next turn, this one has already ended
            self._pending.replace(thread, stored, _VolatileThread(snapshot=()))

        self._pending.release(thread)
        return ()


def _ensure_not_answered(
    message: ModelInput | None,
    context: ModelContext,
    /,
    *,
    thread: AgentThread,
) -> None:
    identifier: str | None = message_identifier(message) if message is not None else None
    if identifier is not None and is_answered(identifier, context):
        raise message_handled(thread, identifier)
