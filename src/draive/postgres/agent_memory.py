import json
from collections.abc import AsyncGenerator, MutableSequence, Sequence, Set
from contextlib import asynccontextmanager
from hashlib import sha256
from typing import Any, NamedTuple, NoReturn, final
from uuid import UUID, uuid4

from haiway import Meta, MetaValues, ctx
from haiway.postgres import Postgres, PostgresConnection, PostgresException, PostgresRow

from draive.agents import (
    AgentMemory,
    AgentMemoryTurns,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
)
from draive.agents._turns import (
    DEFAULT_QUEUE_LIMIT,
    DEFAULT_TURN_TIMEOUT,
    AgentQueueLimit,
    AgentTurnsGate,
    JournalItem,
    TurnBegun,
    TurnNeedless,
    TurnRefused,
    WorkDiscarded,
    is_final_output,
    log_begun,
    log_discarded,
    message_handled,
    message_identifier,
    turn_beginning,
    work_discarding,
)
from draive.models import (
    ModelContext,
    ModelContextElement,
    ModelInput,
    ModelOutput,
    ModelToolResponse,
)
from draive.models._context import context_merged
from draive.postgres._transaction import postgres_transaction

__all__ = ("PostgresAgentMemory",)


@final
class PostgresAgentMemory:
    """PostgreSQL-backed agent memory.

    This utility exposes static helpers for schema migration and creating
    :class:`~draive.agents.state.AgentMemory` instances persisted in
    PostgreSQL, keyed by the executing agent URI and thread identifier
    carried on the ``AgentThread`` passed to each memory operation. A single
    instance can serve multiple agents.

    Context is stored as immutable snapshots: every remember inserts the full
    context as a new snapshot row and recall reads back the latest one whole.
    Agents may transform their context arbitrarily between recall and
    remember (compaction, summarization, replacement) - whatever is
    remembered becomes the next recalled context, exactly as provided.
    Previous snapshots are never modified or deleted and remain available
    for tracking and verification. Snapshot history grows without bound over
    the lifetime of a thread.

    Plain ``recall`` and ``remember`` are lock-free: ``remember`` only inserts,
    so concurrent remembers within the same thread each store their own
    snapshot and recall picks the latest one by creation timestamp - recorded
    at statement execution time with microsecond resolution, with the snapshot
    identifier as a stable tie-break.

    Turns additionally store the messages queued for a thread and the items of
    its unfinished turn in ``agent_memory_pending``. Each turn operation runs in
    a single ``read_committed`` transaction holding an advisory lock of the
    thread, so messages can be queued from any process. The turn itself is
    exclusive within a single memory instance only: use a thread from one
    process and one instance at a time. With two of them the snapshot stored
    last replaces the other one.

    Turn operations use the connection bound in scope, if there is any. Do not
    bind one which is in an open transaction: nothing is durable and the lock
    stays held until that transaction ends, and an isolation other than
    ``read_committed`` is rejected. The same applies to disposables of
    ``AgentMemory.with_ctx``: ``AgentMessageHandled`` passes through them as an
    error although its answered work was stored, so a disposable which opens a
    transaction would roll that back.

    Examples
    --------
    ```python
    from draive import ctx
    from haiway.postgres import Postgres
    from draive.postgres.agent_memory import PostgresAgentMemory

    async def bootstrap_memory() -> None:
        async with ctx.scope("agent-memory"):
            # `migrate()` calls `PostgresConnection.execute`, which reads the
            # active connection from context - it must run with a connection
            # acquired and bound via `ctx.updating`, not just a pool in scope.
            async with Postgres.acquire_connection() as connection:
                with ctx.updating(connection):
                    await PostgresAgentMemory.migrate()

            memory = PostgresAgentMemory.instance()
    ```
    """

    @staticmethod
    async def migrate() -> None:
        """Create database structures required by agent memory.

        This asynchronous method creates the `agent_memory` table with its
        supporting index and the `agent_memory_pending` table, holding queued
        messages and unfinished turns, when they do not already exist. Existing
        rows are kept, running it again changes nothing.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Completes when the schema migration statements finish.

        Raises
        ------
        Exception
            Raised when PostgreSQL command execution fails, for example due to
            connection or database-level errors.
        """
        await PostgresConnection.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_memory (
                agent_uri TEXT NOT NULL,
                thread_id UUID NOT NULL,
                identifier UUID NOT NULL,
                context JSONB NOT NULL,
                created TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (agent_uri, thread_id, identifier)
            );
            """
        )
        await PostgresConnection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                agent_memory_idx

            ON agent_memory (
                agent_uri,
                thread_id,
                created DESC,
                identifier DESC
            );
            """
        )
        # Rows without an execution are the queue, the others belong to the turn of theirs.
        # Sent ones came from the queue, they return to it when the work of the turn is closed.
        # The acceptance is about the last answer of the thread, whichever turn has recorded it.
        await PostgresConnection.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_memory_pending (
                agent_uri TEXT NOT NULL,
                thread_id UUID NOT NULL,
                identifier UUID NOT NULL,
                position BIGINT NOT NULL,
                execution UUID NULL,
                sent BOOLEAN NOT NULL,
                kind TEXT NOT NULL CHECK (
                    kind IN ('input', 'output', 'response', 'rejection', 'acceptance')
                ),
                item JSONB NOT NULL,
                created TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (agent_uri, thread_id, identifier),
                UNIQUE (agent_uri, thread_id, position),
                CHECK (execution IS NOT NULL OR sent),
                CHECK (NOT sent OR kind = 'input')
            );
            """
        )

    @staticmethod
    def instance(
        *,
        queue_limit: int | None = DEFAULT_QUEUE_LIMIT,
        turn_timeout: float | None = DEFAULT_TURN_TIMEOUT,
        meta: Meta | MetaValues | None = None,
    ) -> AgentMemory:
        """Create memory operations backed by PostgreSQL.

        The executing agent is resolved per operation from the provided
        ``AgentThread``, so a single memory instance can serve multiple
        agents - recalled and remembered context is isolated per agent URI
        and thread. Turns are exclusive within the returned instance only,
        use it within a single event loop.

        Parameters
        ----------
        queue_limit : int | None, default=128
            Maximum number of messages queued in a single thread. ``None``
            disables the limit.
        turn_timeout : float | None, default=600.0
            Maximum time in seconds to wait for a turn. ``None`` disables the
            limit.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the resulting memory instance.

        Returns
        -------
        AgentMemory
            A configured agent memory instance with recall, remember and turn
            handlers scoped by the executing agent context.

        Raises
        ------
        ValueError
            Raised when any of the limits is not a positive finite number.
        Exception
            Raised by memory operations when PostgreSQL interactions fail.
        """
        threads: _PostgresThreads = _PostgresThreads(
            queue_limit=queue_limit,
            turn_timeout=turn_timeout,
        )

        async def recall(
            thread: AgentThread,
            context: ModelContext,
            **extra: Any,
        ) -> ModelContext:
            return (
                *await _latest_snapshot(ctx.state(Postgres), thread),
                *context,
            )

        async def remember(
            thread: AgentThread,
            context: ModelContext,
            **extra: Any,
        ) -> None:
            await _store_snapshot(ctx.state(Postgres), thread, context)

            ctx.log_debug("...agent memory persisted.")

        return AgentMemory(
            recalling=recall,
            remembering=remember,
            meta=Meta.of(meta),
            turns=AgentMemoryTurns(
                acquiring=threads.acquire,
                releasing=threads.release,
                beginning=threads.begin,
                receiving=threads.receive,
                recording=threads.record,
                finishing=threads.finish,
                enqueuing=threads.enqueue,
                discarding=threads.discard,
            ),
        )

    __slots__ = ()

    def __init__(self) -> NoReturn:
        raise RuntimeError("PostgresAgentMemory instantiation is forbidden")


class _JournalRow(NamedTuple):
    identifier: UUID
    item: JournalItem
    sent: bool


@final
class _PostgresThreads:
    """Turns of a Postgres ``AgentMemory``, its methods are the memory callables."""

    __slots__ = ("_gate", "_queue_limit")

    def __init__(
        self,
        *,
        queue_limit: int | None,
        turn_timeout: float | None,
    ) -> None:
        self._gate: AgentTurnsGate = AgentTurnsGate(timeout=turn_timeout)
        self._queue_limit: AgentQueueLimit = AgentQueueLimit(queue_limit)

    async def acquire(
        self,
        thread: AgentThread,
    ) -> None:
        await self._gate.acquire(thread)

    def release(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.release(thread)

    async def begin(
        self,
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        self._gate.ensure_owned(thread)
        async with _locked_transaction(thread) as connection:
            stored: ModelContext = await _latest_snapshot(connection, thread)
            journal, queue, accepted = await _pending(connection, thread)
            beginning: TurnBegun | TurnRefused | TurnNeedless = turn_beginning(
                stored,
                tuple(row.item for row in journal),
                queue,
                message,
                thread=thread,
                own=next(
                    (
                        row.item
                        for row in journal
                        if isinstance(row.item, ModelInput) and not row.sent
                    ),
                    None,
                ),
                accepted=accepted,
            )
            if isinstance(beginning, TurnNeedless):
                return ()

            await _move_settled(
                connection,
                thread,
                journal,
                stored,
                beginning.snapshot,
                beginning.work if isinstance(beginning, TurnBegun) else beginning.journal,
            )
            if isinstance(beginning, TurnBegun):
                await _claim_journal(connection, thread)
                if beginning.taken:
                    await _take_queue(connection, thread)

                if beginning.message is not None:
                    await _append(connection, thread, beginning.message, execution=thread.execution)

        match beginning:
            case TurnRefused():  # raised only now, the moved answer has to be committed
                raise message_handled(thread, beginning.identifier)

            case TurnBegun():
                log_begun(thread, beginning)
                return context_merged(beginning.snapshot, beginning.work)

    async def receive(
        self,
        thread: AgentThread,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        async with _locked_transaction(thread) as connection:
            return await _take_queue(connection, thread)

    async def record(
        self,
        thread: AgentThread,
        *items: ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted,
    ) -> None:
        self._gate.ensure_owned(thread)
        async with _locked_transaction(thread) as connection:
            for item in items:
                if is_final_output(item):
                    await _delete_acceptance(connection, thread)

                await _append(connection, thread, item, execution=thread.execution)

    async def finish(
        self,
        thread: AgentThread,
        context: ModelContext,
    ) -> Sequence[ModelInput]:
        self._gate.ensure_owned(thread)
        async with _locked_transaction(thread) as connection:
            # Items of another execution stay, this context may not cover them. So does the
            # acceptance, an answer recorded since then has already deleted it.
            finished: Sequence[PostgresRow] = await connection.fetch(
                """
                DELETE FROM
                    agent_memory_pending

                WHERE
                    agent_uri = $1::TEXT
                AND
                    thread_id = $2::UUID
                AND
                    execution = $3::UUID
                AND
                    kind <> 'acceptance'

                RETURNING
                    identifier;
                """,
                thread.agent_uri,
                thread.identifier,
                thread.execution,
            )
            if finished or tuple(context) != await _latest_snapshot(connection, thread):
                await _store_snapshot(connection, thread, context)

            queue: Sequence[ModelInput] = await _take_queue(connection, thread)

        if not queue:  # only after the commit, until then the work still belongs to this turn
            self._gate.release(thread)

        return queue

    async def enqueue(
        self,
        thread: AgentThread,
        message: ModelInput,
    ) -> None:
        identifier: str | None = message_identifier(message)
        async with _locked_transaction(thread) as connection:
            # looked up by the server as the context can be long, no identifier matches nothing
            state: PostgresRow | None = await connection.fetch_one(
                """
                SELECT
                    EXISTS (
                        SELECT
                            1

                        FROM
                            agent_memory_pending

                        WHERE
                            agent_uri = $1::TEXT
                        AND
                            thread_id = $2::UUID
                        AND
                            item @> $3::JSONB
                    )
                    OR COALESCE(
                        (
                            SELECT
                                context @> jsonb_build_array($3::JSONB)

                            FROM
                                agent_memory

                            WHERE
                                agent_uri = $1::TEXT
                            AND
                                thread_id = $2::UUID

                            ORDER BY
                                created DESC,
                                identifier DESC

                            LIMIT 1
                        ),
                        FALSE
                    ) AS stored,
                    (
                        SELECT
                            COUNT(*)

                        FROM
                            agent_memory_pending

                        WHERE
                            agent_uri = $1::TEXT
                        AND
                            thread_id = $2::UUID
                        AND
                            execution IS NULL
                    ) AS queued;
                """,
                thread.agent_uri,
                thread.identifier,
                json.dumps({"kind": "input", "meta": {"identifier": identifier}})
                if identifier is not None
                else None,
            )
            if state is None:  # nothing tells if the message is stored
                raise PostgresException(
                    f"Looking up the queue of agent {thread.agent_uri}"
                    f" thread {thread.identifier} returned no row"
                )

            if state.get_bool("stored", required=True):
                return

            self._queue_limit.ensure_free(thread, queued=state.get_int("queued", required=True))
            await _append(connection, thread, message, execution=None)

    async def discard(
        self,
        thread: AgentThread,
    ) -> None:
        self._gate.ensure_owned(thread)
        async with _locked_transaction(thread) as connection:
            stored: ModelContext = await _latest_snapshot(connection, thread)
            journal, _, accepted = await _pending(connection, thread)
            discarded: WorkDiscarded = work_discarding(
                stored,
                tuple(row.item for row in journal),
                accepted=accepted,
            )
            await _move_settled(connection, thread, journal, stored, discarded.snapshot, ())

        log_discarded(thread, discarded)


@asynccontextmanager
async def _locked_transaction(
    thread: AgentThread,
    /,
) -> AsyncGenerator[PostgresConnection]:
    # The lock is a statement of its own and the isolation is explicit, so each statement after
    # it sees all that the former holder of the lock has committed, whatever the server default.
    async with postgres_transaction(isolation="read_committed") as connection:
        await connection.execute(
            "SELECT pg_advisory_xact_lock($1::BIGINT)",
            _lock_key(thread),
        )
        yield connection


def _lock_key(
    thread: AgentThread,
    /,
) -> int:
    digest: bytes = sha256(
        b"draive.agent_memory" + thread.identifier.bytes + thread.agent_uri.encode()
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


async def _move_settled(
    connection: PostgresConnection,
    thread: AgentThread,
    journal: Sequence[_JournalRow],
    stored: ModelContext,
    snapshot: ModelContext,
    unfinished: Sequence[JournalItem],
    /,
) -> None:
    """Delete what is not unfinished anymore, storing the snapshot when it took over any."""
    # what is unfinished stays the very same objects, equal items are told apart by their identity
    kept: Set[int] = {id(item) for item in unfinished}
    moved: Sequence[UUID] = tuple(row.identifier for row in journal if id(row.item) not in kept)
    if moved:
        if snapshot != stored:  # a dropped message leaves it as it was
            await _store_snapshot(connection, thread, snapshot)

        await connection.execute(
            """
            DELETE FROM
                agent_memory_pending

            WHERE
                agent_uri = $1::TEXT
            AND
                thread_id = $2::UUID
            AND
                identifier = ANY($3::UUID[]);
            """,
            thread.agent_uri,
            thread.identifier,
            moved,
        )


async def _pending(
    connection: PostgresConnection,
    thread: AgentThread,
    /,
) -> tuple[Sequence[_JournalRow], Sequence[ModelInput], bool]:
    """Unfinished work and the queue, in order, and whether the last answer was accepted."""
    rows: Sequence[PostgresRow] = await connection.fetch(
        """
        SELECT
            identifier,
            kind,
            item::TEXT,
            sent,
            execution IS NULL AS queued

        FROM
            agent_memory_pending

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID

        ORDER BY
            position ASC;
        """,
        thread.agent_uri,
        thread.identifier,
    )
    journal: MutableSequence[_JournalRow] = []
    queue: MutableSequence[ModelInput] = []
    accepted: bool = False
    for row in rows:
        content: str = row.get_str("item", required=True)
        item: JournalItem
        match row.get_str("kind", required=True):
            case "input":
                item = ModelInput.from_json(content)

            case "output":
                item = ModelOutput.from_json(content)

            case "response":
                item = ModelToolResponse.from_json(content)

            case "rejection":
                item = AgentRequestRejected()

            case "acceptance":
                accepted = True
                continue

            case other:
                raise ValueError(f"Unsupported agent memory pending item: {other}")

        if isinstance(item, ModelInput) and row.get_bool("queued", required=True):
            queue.append(item)
            continue

        journal.append(
            _JournalRow(
                row.get_uuid("identifier", required=True),
                item,
                sent=row.get_bool("sent", required=True),
            )
        )

    return (journal, queue, accepted)


async def _delete_acceptance(
    connection: PostgresConnection,
    thread: AgentThread,
    /,
) -> None:
    await connection.execute(
        """
        DELETE FROM
            agent_memory_pending

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID
        AND
            kind = 'acceptance';
        """,
        thread.agent_uri,
        thread.identifier,
    )


async def _claim_journal(
    connection: PostgresConnection,
    thread: AgentThread,
    /,
) -> None:
    await connection.execute(
        """
        UPDATE
            agent_memory_pending

        SET
            execution = $3::UUID

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID
        AND
            execution IS NOT NULL;
        """,
        thread.agent_uri,
        thread.identifier,
        thread.execution,
    )


async def _take_queue(
    connection: PostgresConnection,
    thread: AgentThread,
    /,
) -> Sequence[ModelInput]:
    """Move the queue to the end of the journal of the execution."""
    # new positions are above all of the present ones, so none collides while rows are updated
    rows: Sequence[PostgresRow] = await connection.fetch(
        """
        WITH queued AS (
            SELECT
                identifier,
                ROW_NUMBER() OVER (ORDER BY position ASC) AS number

            FROM
                agent_memory_pending

            WHERE
                agent_uri = $1::TEXT
            AND
                thread_id = $2::UUID
            AND
                execution IS NULL
        ),
        taken AS (
            UPDATE
                agent_memory_pending AS pending

            SET
                execution = $3::UUID,
                position = queued.number + (
                    SELECT
                        MAX(position)

                    FROM
                        agent_memory_pending

                    WHERE
                        agent_uri = $1::TEXT
                    AND
                        thread_id = $2::UUID
                )

            FROM
                queued

            WHERE
                pending.agent_uri = $1::TEXT
            AND
                pending.thread_id = $2::UUID
            AND
                pending.identifier = queued.identifier

            RETURNING
                pending.position,
                pending.item
        )

        SELECT
            item::TEXT

        FROM
            taken

        ORDER BY
            position ASC;
        """,
        thread.agent_uri,
        thread.identifier,
        thread.execution,
    )
    return tuple(ModelInput.from_json(row.get_str("item", required=True)) for row in rows)


async def _append(
    connection: PostgresConnection,
    thread: AgentThread,
    item: JournalItem | AgentRequestAccepted,
    /,
    *,
    execution: UUID | None,
) -> None:
    kind: str
    identifier: UUID = uuid4()
    match item:
        case ModelInput():
            kind = "input"
            # Only the canonical text is recognized when the message is repeated. Any other
            # identifier can be stored repeatedly, so it can't identify the row.
            text: str | None = message_identifier(item)
            if text is not None and item.meta.get("identifier") == text:
                identifier = UUID(text)

        case ModelOutput():
            kind = "output"

        case ModelToolResponse():
            kind = "response"

        case AgentRequestRejected():
            kind = "rejection"

        case AgentRequestAccepted():
            kind = "acceptance"

    await connection.execute(
        """
        INSERT INTO
            agent_memory_pending (
                agent_uri,
                thread_id,
                identifier,
                position,
                execution,
                sent,
                kind,
                item,
                created
            )

        SELECT
            $1::TEXT,
            $2::UUID,
            $3::UUID,
            COALESCE(MAX(position), 0) + 1,
            $4::UUID,
            $4::UUID IS NULL,
            $5::TEXT,
            $6::JSONB,
            clock_timestamp()

        FROM
            agent_memory_pending

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID

        HAVING
            $5::TEXT <> 'acceptance'
        OR
            COUNT(*) FILTER (WHERE kind = 'acceptance') = 0;
        """,
        thread.agent_uri,
        thread.identifier,
        identifier,
        execution,
        kind,
        item.to_json(),
    )


async def _store_snapshot(
    connection: Postgres | PostgresConnection,
    thread: AgentThread,
    context: ModelContext,
    /,
) -> None:
    # A new row each time, the previous ones stay for tracking and verification. Always the latest
    # one, also when the clock went back since the previous snapshot.
    await connection.execute(
        """
        INSERT INTO
            agent_memory (
                agent_uri,
                thread_id,
                identifier,
                context,
                created
            )

        SELECT
            $1::TEXT,
            $2::UUID,
            $3::UUID,
            $4::JSONB,
            GREATEST(clock_timestamp(), MAX(created) + INTERVAL '1 microsecond')

        FROM
            agent_memory

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID;
        """,
        thread.agent_uri,
        thread.identifier,
        uuid4(),
        _context_json(context),
    )


def _context_json(
    context: ModelContext,
    /,
) -> str:
    # elements carry their own `kind` discriminator - store their JSON directly
    return f"[{','.join(element.to_json() for element in context)}]"


def _element_from_value(
    value: Any,
    /,
) -> ModelContextElement:
    # elements serialize their own `kind` discriminator - dispatch on it directly
    match value:
        case {"kind": "input"}:
            return ModelInput.from_mapping(value)

        case {"kind": "output"}:
            return ModelOutput.from_mapping(value)

        case {"kind": kind}:  # the rest is content, errors are logged
            raise ValueError(f"Unsupported agent memory snapshot element: {kind}")

        case _:
            raise ValueError("Unsupported agent memory snapshot element without a kind")


async def _latest_snapshot(
    connection: Postgres | PostgresConnection,
    thread: AgentThread,
    /,
) -> ModelContext:
    snapshot: PostgresRow | None = await connection.fetch_one(
        """
        SELECT
            context::TEXT

        FROM
            agent_memory

        WHERE
            agent_uri = $1::TEXT
        AND
            thread_id = $2::UUID

        ORDER BY
            created DESC,
            identifier DESC

        LIMIT 1;
        """,  # nosec: B608
        thread.agent_uri,
        thread.identifier,
    )
    if snapshot is None:
        return ()

    return tuple(
        _element_from_value(value)
        for value in json.loads(snapshot.get_str("context", required=True))
    )
