from collections import OrderedDict
from collections.abc import MutableSequence, Sequence
from itertools import chain, islice
from typing import Any, NamedTuple, final
from uuid import UUID

from draive.agents._turns import (
    AgentQueueLimit,
    AgentTurnsGate,
    JournalItem,
    TurnBegun,
    TurnNeedless,
    TurnRefused,
    WorkDiscarded,
    answered_split,
    ensure_not_answered,
    is_final_output,
    is_stored,
    log_begun,
    log_discarded,
    log_withheld,
    message_handled,
    message_identifier,
    turn_beginning,
    without_refused_answer,
    work_discarding,
)
from draive.agents.types import (
    AgentMemoryRecalling,
    AgentMemoryRemembering,
    AgentMemoryTurns,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
)
from draive.models._context import context_merged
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
    journal: Sequence[JournalItem] = ()  # belongs to the current turn once it began
    queue: Sequence[ModelInput] = ()
    message: ModelInput | None = None  # the one of the journal which was never queued
    accepted: bool = False  # AgentRequestAccepted was recorded and no answer since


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
        self._threads.setdefault(_key(thread), self._initial)
        self._used(thread)

    async def recall(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> ModelContext:
        return (*self.stored(thread).snapshot, *context)

    async def remember(
        self,
        thread: AgentThread,
        context: ModelContext,
        **extra: Any,
    ) -> None:
        self._threads[_key(thread)] = self.stored(thread)._replace(snapshot=tuple(context))
        self._used(thread)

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
            self._evict(thread)

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        self._gate.ensure_owned(thread)
        stored: _VolatileThread = self.stored(thread)
        match turn_beginning(
            stored.snapshot,
            stored.journal,
            stored.queue,
            message,
            thread=thread,
            own=stored.message,
            accepted=stored.accepted,
        ):
            case TurnNeedless():
                return ()

            case TurnRefused() as refused:
                self._store(
                    thread,
                    stored._replace(snapshot=refused.snapshot, journal=refused.journal),
                )
                raise message_handled(thread, refused.identifier)

            case TurnBegun() as begun:
                queue: Sequence[ModelInput] = () if begun.taken else stored.queue
                own: ModelInput | None = stored.message if begun.message is None else begun.message
                self._store(
                    thread,
                    _VolatileThread(begun.snapshot, begun.work, queue, own, stored.accepted),
                )
                log_begun(thread, begun)
                return context_merged(begun.snapshot, begun.work)

    async def receive(
        self,
        thread: AgentThread,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        stored: _VolatileThread = self.stored(thread)
        self._store(thread, stored._replace(journal=(*stored.journal, *stored.queue), queue=()))
        return stored.queue

    async def record(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted,
    ) -> None:
        self._gate.ensure_owned(thread)
        stored: _VolatileThread = self.stored(thread)
        added: MutableSequence[JournalItem] = []
        accepted: bool = stored.accepted
        for item in items:
            if isinstance(item, AgentRequestAccepted):
                accepted = True

            else:
                added.append(item)
                accepted = accepted and not is_final_output(item)

        self._store(
            thread,
            stored._replace(journal=(*stored.journal, *added), accepted=accepted),
        )

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        stored: _VolatileThread = self.stored(thread)
        queue: Sequence[ModelInput] = stored.queue
        self._store(
            thread,
            _VolatileThread(snapshot=tuple(context), journal=queue, accepted=stored.accepted),
        )
        if not queue:
            self._gate.release(thread)

        self._used(thread)
        return queue

    async def enqueue(
        self,
        thread: AgentThread,
        message: ModelInput,
    ) -> None:
        stored: _VolatileThread = self.stored(thread)
        identifier: str | None = message_identifier(message)
        if identifier is None or not is_stored(
            identifier,
            chain(stored.snapshot, stored.journal, stored.queue),
        ):
            self._queue_limit.ensure_free(thread, queued=len(stored.queue))
            # an object of its own, the same message can also be given to a turn
            queued: ModelInput = ModelInput.of(*message.input, meta=message.meta)
            self._store(thread, stored._replace(queue=(*stored.queue, queued)))

        self._used(thread)

    async def discard(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.ensure_owned(thread)
        stored: _VolatileThread = self.stored(thread)
        discarded: WorkDiscarded = work_discarding(
            stored.snapshot,
            stored.journal,
            accepted=stored.accepted,
        )
        self._store(
            thread,
            _VolatileThread(discarded.snapshot, queue=stored.queue, accepted=stored.accepted),
        )
        self._evict(thread)
        log_discarded(thread, discarded)

    def ensure_owned(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.ensure_owned(thread)

    def stored(
        self,
        thread: AgentThread,
    ) -> _VolatileThread:
        return self._threads.get(_key(thread), self._initial)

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
        if current.snapshot or current.journal or current.queue or current.accepted:
            self._threads[_key(thread)] = current

        else:
            self._threads.pop(_key(thread), None)

        return changed

    def _store(
        self,
        thread: AgentThread,
        stored: _VolatileThread,
    ) -> None:
        # a thread equal to an unknown one takes no space
        if stored == self._initial:
            self._threads.pop(_key(thread), None)

        else:
            self._threads[_key(thread)] = stored

    def _used(
        self,
        thread: AgentThread,
    ) -> None:
        key: tuple[str, UUID] = _key(thread)
        if key in self._threads:
            self._threads.move_to_end(key)

        self._evict(thread)

    def _evict(
        self,
        thread: AgentThread,
    ) -> None:
        if self._threads_limit is None or len(self._threads) <= self._threads_limit:
            return

        current: tuple[str, UUID] = _key(thread)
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


def _key(thread: AgentThread, /) -> tuple[str, UUID]:
    return (thread.agent_uri, thread.identifier)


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
            discarding=self.discard,
        )

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        self._pending.ensure_owned(thread)
        stored: _VolatileThread = self._pending.stored(thread)
        beginning: TurnBegun | TurnRefused | TurnNeedless = turn_beginning(
            stored.snapshot,
            stored.journal,
            stored.queue,
            message,
            thread=thread,
            own=stored.message,
            accepted=stored.accepted,
        )
        if isinstance(beginning, TurnNeedless):
            return ()

        # The rule does not know the history, a message it takes for a new one is looked up there.
        # After a rejection also a queued one, as refusing it must not edit the history.
        asked: ModelInput | None = None
        if isinstance(beginning, TurnBegun):
            asked = message if beginning.refused else beginning.message

        if beginning.snapshot:
            ended: ModelContext = await self._recalling(thread, beginning.snapshot)
            ensure_not_answered(asked, ended, thread=thread)
            await self._remembering(thread, ended)
            # messages the closed work had taken wait again, a failure below must not lose them
            waiting: Sequence[ModelInput] = (
                beginning.taken if isinstance(beginning, TurnBegun) else ()
            )
            # so does the work which goes on, with its rejection until the turn has begun
            _, unfinished = answered_split(stored.snapshot, stored.journal)
            stored = self._pending.replace(
                thread,
                stored,
                stored._replace(
                    snapshot=(),
                    journal=unfinished if beginning.journal else (),
                    queue=waiting or stored.queue,
                ),
            )

        if isinstance(beginning, TurnRefused):
            raise message_handled(thread, beginning.identifier)

        if beginning.snapshot:  # closing and dropping is already stored, whatever happens below
            log_begun(thread, beginning)

        if not beginning.work:
            return ()  # nothing to do, while a recalled context could look unfinished

        work: ModelContext = context_merged((), beginning.work)
        context: ModelContext = await self._recalling(thread, work)
        ensure_not_answered(asked, context, thread=thread)
        if beginning.refused == "unknown":
            # ahead of storing that the work was closed, a failure leaves its rejection
            history: ModelContext = await self._withheld(
                thread, context[: len(context) - len(work)]
            )
            context = (*history, *work)

        self._pending.replace(
            thread,
            stored,
            _VolatileThread(
                snapshot=(),
                journal=beginning.work,
                queue=() if beginning.taken else stored.queue,
                message=stored.message if beginning.message is None else beginning.message,
                accepted=stored.accepted,
            ),
        )
        if not beginning.snapshot:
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
            self._pending.replace(
                thread, stored, _VolatileThread(snapshot=(), accepted=stored.accepted)
            )

        self._pending.release(thread)
        return ()

    async def discard(
        self,
        thread: AgentThread,
    ) -> None:
        self._pending.ensure_owned(thread)
        stored: _VolatileThread = self._pending.stored(thread)
        discarded: WorkDiscarded = work_discarding(
            stored.snapshot,
            stored.journal,
            accepted=stored.accepted,
        )
        if discarded.refused == "unknown":
            # ahead of dropping the work, a failure leaves it with its rejection
            await self._withheld(thread, await self._recalling(thread, ()))

        await self._pending.discard(thread)

    async def _withheld(
        self,
        thread: AgentThread,
        history: ModelContext,
    ) -> ModelContext:
        edited: ModelContext | None = without_refused_answer(history)
        if edited is None:
            return history

        await self._remembering(thread, edited)
        log_withheld(thread)
        return edited
