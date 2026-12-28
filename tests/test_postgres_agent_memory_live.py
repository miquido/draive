import json
from asyncio import (
    CancelledError,
    Event,
    create_task,
    current_task,
    gather,
    sleep,
    timeout,
)
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    MutableMapping,
    MutableSequence,
    Sequence,
)
from itertools import count
from os import environ
from random import Random
from types import TracebackType
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
from haiway import ctx
from haiway.postgres import (
    Postgres,
    PostgresConnection,
    PostgresException,
    PostgresTransactionIsolation,
)

from draive.agents import (
    AgentException,
    AgentMailboxFull,
    AgentMemory,
    AgentMessageHandled,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
)
from draive.agents._turns import JournalItem
from draive.models import ModelContext, ModelInput, ModelOutput, ModelToolResponse
from draive.models._context import context_merged
from draive.multimodal import MultimodalContent
from draive.postgres import PostgresAgentMemory
from tests._agent_memory import (
    direct_output,
    message,
    output,
    requesting,
    response,
    thread_of,
)
from tests._agent_turns import REFUSED_ANSWER, refused
from tests._postgres_live import (
    Database,
    database_scope,
    migrate,
    observed,
    temporary_database,
    until_blocked,
    worker,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        environ.get("DRAIVE_POSTGRES_SMOKE") != "1" or not environ.get("DRAIVE_POSTGRES_DSN"),
        reason="requires DRAIVE_POSTGRES_SMOKE=1 and a server at DRAIVE_POSTGRES_DSN",
    ),
]

# snapshot, journal and queue
type _State = tuple[ModelContext, Sequence[JournalItem], Sequence[ModelInput]]


@pytest_asyncio.fixture
async def empty_database() -> AsyncGenerator[Database]:
    async with temporary_database(Database(environ["DRAIVE_POSTGRES_DSN"])) as database:
        yield database


@pytest_asyncio.fixture
async def database(empty_database: Database) -> Database:
    async with database_scope(empty_database):
        await migrate()

    return empty_database


@pytest_asyncio.fixture
async def connection(empty_database: Database) -> AsyncGenerator[asyncpg.Connection]:
    """A connection of its own, to look at the database from the outside."""
    connection = await asyncpg.connect(empty_database.dsn)
    try:
        yield connection

    finally:
        await connection.close(timeout=5)


async def _stored(
    connection: asyncpg.Connection,
    thread: AgentThread,
) -> _State:
    snapshot = await connection.fetchval(
        "SELECT context::TEXT FROM agent_memory WHERE agent_uri = $1 AND thread_id = $2"
        " ORDER BY created DESC, identifier DESC LIMIT 1",
        thread.agent_uri,
        thread.identifier,
    )
    rows = await connection.fetch(
        "SELECT kind, execution, item::TEXT FROM agent_memory_pending"
        " WHERE agent_uri = $1 AND thread_id = $2 AND kind <> 'acceptance' ORDER BY position",
        thread.agent_uri,
        thread.identifier,
    )
    types = {
        "input": ModelInput,
        "output": ModelOutput,
        "response": ModelToolResponse,
        "rejection": AgentRequestRejected,
    }
    return (
        tuple(
            types[value["kind"]].from_mapping(value)
            for value in json.loads(snapshot if snapshot is not None else "[]")
        ),
        tuple(types[row["kind"]].from_json(row["item"]) for row in rows if row["execution"]),
        tuple(ModelInput.from_json(row["item"]) for row in rows if not row["execution"]),
    )


async def _acceptances(
    connection: asyncpg.Connection,
    thread: AgentThread,
) -> Sequence[str]:
    rows = await connection.fetch(
        "SELECT item::TEXT FROM agent_memory_pending"
        " WHERE agent_uri = $1 AND thread_id = $2 AND kind = 'acceptance' AND NOT sent",
        thread.agent_uri,
        thread.identifier,
    )
    return [row["item"] for row in rows]


async def _snapshots(
    connection: asyncpg.Connection,
    thread: AgentThread,
) -> int:
    return await connection.fetchval(
        "SELECT COUNT(*) FROM agent_memory WHERE agent_uri = $1 AND thread_id = $2",
        thread.agent_uri,
        thread.identifier,
    )


async def _refuse_deletes(connection: asyncpg.Connection) -> None:
    await connection.execute(
        """
        CREATE FUNCTION refuse() RETURNS TRIGGER LANGUAGE plpgsql AS
        $$ BEGIN RAISE EXCEPTION 'refused'; END $$;
        CREATE TRIGGER refuse BEFORE DELETE ON agent_memory_pending
        FOR EACH ROW EXECUTE FUNCTION refuse();
        """
    )


async def _answered(
    memory: AgentMemory,
    thread: AgentThread,
    message: ModelInput | None,
) -> None:
    """A whole turn, answering handed over messages as well."""
    context: ModelContext = await memory.begin(thread, message)
    while True:
        answer = output(f"answer {uuid4()}")
        await memory.record(thread, answer)
        context = context_merged(context, (answer,))
        received = await memory.finish(thread, context)
        if not received:
            return

        context = (*context, *received)


# the serialized form as stored before turns were added, with identifiers of any kind
_OLD_SNAPSHOT = """[
    {"kind":"input","input":[{"type":"content","parts":[{"text":"text","meta":{}}]}],
        "meta":{"identifier":"order-17"}},
    {"kind":"input","input":[{"type":"content","parts":[{"text":"number","meta":{}}]}],
        "meta":{"identifier":17}},
    {"kind":"input","input":[{"type":"content","parts":[{"text":"none","meta":{}}]}],"meta":{}},
    {"kind":"input","input":[{"type":"content","parts":[{"text":"nested","meta":{}}]}],
        "meta":{"identifier":{"a":[1,null]}}},
    {"kind":"output","output":[{"type":"content","parts":[{"text":"answer","meta":{}}]}],"meta":{}}
]"""
_OLD_CONTEXT = (
    ModelInput.of(MultimodalContent.of("text"), meta={"identifier": "order-17"}),
    ModelInput.of(MultimodalContent.of("number"), meta={"identifier": 17}),
    ModelInput.of(MultimodalContent.of("none")),
    ModelInput.of(MultimodalContent.of("nested"), meta={"identifier": {"a": [1, None]}}),
    ModelOutput.of(MultimodalContent.of("answer")),
)


async def test_migration_keeps_rows_stored_before(
    empty_database: Database,
    connection: asyncpg.Connection,
) -> None:
    thread = thread_of()
    await connection.execute(
        """
        CREATE TABLE agent_memory (
            agent_uri TEXT NOT NULL,
            thread_id UUID NOT NULL,
            identifier UUID NOT NULL,
            context JSONB NOT NULL,
            created TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (agent_uri, thread_id, identifier)
        );
        CREATE INDEX agent_memory_idx ON agent_memory (
            agent_uri, thread_id, created DESC, identifier DESC
        );
        """
    )
    for context, age in (("[]", "2 days"), (_OLD_SNAPSHOT, "1 day")):
        await connection.execute(
            "INSERT INTO agent_memory VALUES"
            " ($1, $2, gen_random_uuid(), $3::JSONB, now() - $4::TEXT::INTERVAL)",
            thread.agent_uri,
            thread.identifier,
            context,
            age,
        )

    before = await connection.fetch("SELECT * FROM agent_memory ORDER BY created")
    async with database_scope(empty_database):
        await migrate()
        memory = PostgresAgentMemory.instance()
        sent, new = message("sent"), message("new")
        assert await memory.recall(thread, (new,)) == (*_OLD_CONTEXT, new)
        await memory.enqueue(thread, sent)
        assert await memory.begin(thread, new) == (*_OLD_CONTEXT, sent, new)
        memory.release(thread)
        pending = await connection.fetch("SELECT * FROM agent_memory_pending ORDER BY position")
        assert len(pending) == 2

        await migrate()
        assert await connection.fetch("SELECT * FROM agent_memory ORDER BY created") == before
        assert pending == await connection.fetch(
            "SELECT * FROM agent_memory_pending ORDER BY position"
        )

        assert await memory.begin(thread, None) == (*_OLD_CONTEXT, sent, new)
        await memory.record(thread, output("next"))
        await memory.finish(thread, (*_OLD_CONTEXT, sent, new, output("next")))
        await memory.discard(thread)
        assert await memory.recall(thread, ()) == (*_OLD_CONTEXT, sent, new, output("next"))


async def test_migration_of_an_empty_database(
    empty_database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(empty_database):
        await migrate()
        await migrate()

    columns = await connection.fetch(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns"
        " WHERE table_name = 'agent_memory_pending' ORDER BY ordinal_position"
    )
    assert [tuple(column) for column in columns] == [
        ("agent_uri", "text", "NO"),
        ("thread_id", "uuid", "NO"),
        ("identifier", "uuid", "NO"),
        ("position", "bigint", "NO"),
        ("execution", "uuid", "YES"),
        ("sent", "boolean", "NO"),
        ("kind", "text", "NO"),
        ("item", "jsonb", "NO"),
        ("created", "timestamp with time zone", "NO"),
    ]
    constraints = await connection.fetch(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint"
        " WHERE conrelid = 'agent_memory_pending'::REGCLASS AND contype IN ('p', 'u', 'c')"
    )
    assert {constraint[0] for constraint in constraints} == {
        "PRIMARY KEY (agent_uri, thread_id, identifier)",
        'UNIQUE (agent_uri, thread_id, "position")',
        "CHECK ((kind = ANY (ARRAY['input'::text, 'output'::text, 'response'::text,"
        " 'rejection'::text, 'acceptance'::text])))",
        "CHECK (((execution IS NOT NULL) OR sent))",
        "CHECK (((NOT sent) OR (kind = 'input'::text)))",
    }


# a turn seen by another connection
async def test_each_operation_is_visible_to_other_connections(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        sent, m, n = message("sent"), message("m"), message("n")
        await memory.enqueue(thread, sent)
        assert await _stored(connection, thread) == ((), (), (sent,))

        assert await memory.begin(thread, m) == (sent, m)
        assert await _stored(connection, thread) == ((), (sent, m), ())

        await memory.record(thread, requesting("a", "b"))
        assert await _stored(connection, thread) == ((), (sent, m, requesting("a", "b")), ())

        await memory.enqueue(thread, n)
        await memory.record(thread, response("b"), response("a"))
        assert await memory.receive(thread) == (n,)
        assert await memory.receive(thread) == ()
        journal = (sent, m, requesting("a", "b"), response("b"), response("a"), n)
        assert await _stored(connection, thread) == ((), journal, ())

        memory.release(thread)
        assert await _stored(connection, thread) == ((), journal, ())

        resumed = thread_of(thread)
        context = context_merged((), journal)
        assert await memory.begin(resumed, None) == context
        late = message("late")
        await memory.record(resumed, output("answer"))
        await memory.enqueue(resumed, late)
        context = (*context, output("answer"))
        assert await memory.finish(resumed, context) == (late,)
        assert await _stored(connection, thread) == (context, (late,), ())

        await memory.record(resumed, output("late answer"))
        context = (*context, late, output("late answer"))
        assert await memory.finish(resumed, context) == ()
        assert await _stored(connection, thread) == (context, (), ())
        assert await _snapshots(connection, thread) == 2

        # nothing pending - nothing stored
        await memory.begin(thread, None)
        assert await memory.finish(thread, context) == ()
        await memory.discard(thread)
        assert await _snapshots(connection, thread) == 2


async def test_message_sent_by_another_process(
    database: Database,
) -> None:
    thread = thread_of()
    async with worker(database, thread, "send", "from another process") as sender:
        assert await sender.wait() == 0

    async with worker(database, thread, "begin") as taking:
        printed, _ = await taking.communicate()
        assert json.loads(printed) == ["from another process"]
        assert taking.returncode == 0


async def test_message_is_stored_once(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance(queue_limit=2)
        thread = thread_of()
        m, n = message("m"), message("n")
        await memory.enqueue(thread, m)
        await memory.enqueue(thread, n)
        await memory.enqueue(thread, m)  # the queue is full
        assert await memory.begin(thread, m) == (m, n)
        await memory.enqueue(thread, m)  # in the journal
        memory.release(thread)
        assert await memory.begin(thread, m) == (m, n)

        history = (m, n, output("answer"))
        await memory.record(thread, output("answer"))
        assert await memory.finish(thread, history) == ()
        await memory.enqueue(thread, m)
        assert await _stored(connection, thread) == (history, (), ())

        # only the latest snapshot counts
        await memory.remember(thread, (output("summary"),))
        await memory.enqueue(thread, m)
        assert await memory.begin(thread, n) == (output("summary"), m, n)
        assert await _stored(connection, thread) == ((output("summary"),), (m, n), ())


async def test_queue_is_limited(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database, connections=8):
        memory = PostgresAgentMemory.instance(queue_limit=2)
        thread = thread_of()
        results = await gather(
            *(memory.enqueue(thread, message(str(index))) for index in range(10)),
            return_exceptions=True,
        )
        assert sum(isinstance(result, AgentMailboxFull) for result in results) == 8
        assert sum(result is None for result in results) == 2
        assert len(await memory.begin(thread, None)) == 2
        await memory.enqueue(thread, message("next"))

        default, unlimited = (
            PostgresAgentMemory.instance(),
            PostgresAgentMemory.instance(queue_limit=None),
        )
        other = thread_of()
        for index in range(128):
            await default.enqueue(other, message(str(index)))

        with pytest.raises(AgentMailboxFull):
            await default.enqueue(other, message("129"))

        assert len((await _stored(connection, other))[2]) == 128
        await unlimited.enqueue(other, message("129"))
        context = await default.begin(other, None)
        assert [element.content.to_str() for element in context] == [
            *(str(index) for index in range(128)),
            "129",
        ]


@pytest.mark.parametrize("isolation", ["read committed", "repeatable read"])
@pytest.mark.parametrize("committed", [True, False])
async def test_finish_waits_for_an_uncommitted_message(
    database: Database,
    connection: asyncpg.Connection,
    isolation: str,
    committed: bool,
) -> None:
    await _set_default(connection, "default_transaction_isolation", isolation)
    async with database_scope(database):
        assert (await _default_isolation()) == isolation
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        m, sent = message("m"), message("sent")
        context = (*await memory.begin(thread, m), output("answer"))
        await memory.record(thread, output("answer"))

        async with Postgres.acquire_connection() as sending:
            transaction = sending.transaction(isolation="read_committed")
            await transaction.__aenter__()
            with ctx.updating(sending):
                await memory.enqueue(thread, sent)

            finishing = create_task(memory.finish(thread, context))
            await until_blocked(connection)
            assert not finishing.done()
            if committed:
                await transaction.__aexit__(None, None, None)

            else:
                rollback = RuntimeError("rollback")
                await transaction.__aexit__(RuntimeError, rollback, None)

        assert await finishing == ((sent,) if committed else ())
        assert await _stored(connection, thread) == (context, (sent,) if committed else (), ())


async def test_message_waits_for_an_uncommitted_finish(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        m, sent = message("m"), message("sent")
        context = (*await memory.begin(thread, m), output("answer"))
        await memory.record(thread, output("answer"))

        async with Postgres.acquire_connection() as finishing:
            async with finishing.transaction(isolation="read_committed"):
                with ctx.updating(finishing):
                    assert await memory.finish(thread, context) == ()

                sending = create_task(memory.enqueue(thread, sent))
                await until_blocked(connection)
                assert not sending.done()

        await sending
        assert await _stored(connection, thread) == (context, (), (sent,))
        assert await memory.begin(thread_of(thread), None) == (*context, sent)


async def test_failing_delete_changes_nothing(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        history = (message("old"), output("old answer"))
        m = message("m")
        await memory.remember(thread, history)
        await memory.begin(thread, m)
        await memory.record(thread, output("answer"))
        stored = await _stored(connection, thread)
        assert stored == (history, (m, output("answer")), ())

        await _refuse_deletes(connection)
        with pytest.raises(PostgresException):
            await memory.finish(thread, (*history, m, output("answer")))

        assert await _stored(connection, thread) == stored
        await memory.record(thread)  # still owned
        memory.release(thread)

        with pytest.raises(PostgresException):
            await memory.begin(thread, m)

        with pytest.raises(PostgresException):
            await memory.discard(thread)

        assert await _stored(connection, thread) == stored
        assert await _snapshots(connection, thread) == 1

        await connection.execute("DROP TRIGGER refuse ON agent_memory_pending")
        with pytest.raises(AgentMessageHandled):
            await memory.begin(thread, m)

        assert await _stored(connection, thread) == ((*history, m, output("answer")), (), ())


async def test_finish_keeps_items_of_another_instance(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        first, second = PostgresAgentMemory.instance(), PostgresAgentMemory.instance()
        thread = thread_of()
        m, n = message("m"), message("n")
        await first.begin(thread, m)
        await second.enqueue(thread, n)
        assert await second.begin(thread_of(thread), None) == (m, n)
        await first.record(thread, output("answer"))
        assert await first.finish(thread, (m, output("answer"))) == ()
        assert await _stored(connection, thread) == ((m, output("answer")), (m, n), ())

        # the second one died
        context = await PostgresAgentMemory.instance().begin(thread_of(thread), None)
        assert context == (m, output("answer"), m, n)


async def test_records_on_a_single_connection(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database, connections=1):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        await memory.begin(thread, None)
        await memory.record(thread, requesting("a", "b"))
        await gather(
            memory.record(thread, response("a")),
            memory.record(thread, response("b")),
        )
        assert len((await _stored(connection, thread))[1]) == 3
        memory.release(thread)

        other = thread_of()
        async with Postgres.acquire_connection() as bound:
            with ctx.updating(bound):
                await memory.begin(other, None)
                await memory.record(other, requesting("a", "b"))
                await memory.record(other, response("a"))
                await memory.record(other, response("b"))
                assert await _stored(connection, other) == (
                    (),
                    (requesting("a", "b"), response("a"), response("b")),
                    (),
                )
                memory.release(other)


# limits of a bound connection
async def test_bound_connection_in_an_open_transaction(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        async with Postgres.acquire_connection() as bound:
            with ctx.updating(bound):
                with pytest.raises(RuntimeError):
                    async with bound.transaction():
                        await memory.enqueue(thread, message("m"))
                        raise RuntimeError("rollback")

                isolation: PostgresTransactionIsolation = "repeatable_read"
                async with bound.transaction(isolation=isolation):
                    with pytest.raises(PostgresException):
                        await memory.enqueue(thread, message("m"))

        assert await _stored(connection, thread) == ((), (), ())


class _TransactionDisposable:
    async def __aenter__(self) -> PostgresConnection:
        self._acquired = Postgres.acquire_connection()
        connection = await self._acquired.__aenter__()
        self._transaction = connection.transaction()
        await self._transaction.__aenter__()
        return connection

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self._transaction.__aexit__(exc_type, exc_val, exc_tb)
        await self._acquired.__aexit__(exc_type, exc_val, exc_tb)


# as documented, the error of an answered message rolls a surrounding transaction back
async def test_answered_message_within_a_transaction_of_a_disposable(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        m = message("m")
        await memory.begin(thread, m)
        await memory.record(thread, output("answer"))
        memory.release(thread)
        with pytest.raises(AgentMessageHandled):
            await memory.with_ctx(disposables=(_TransactionDisposable(),)).begin(thread, m)

        assert await _stored(connection, thread) == ((), (m, output("answer")), ())
        with pytest.raises(AgentMessageHandled):
            await memory.begin(thread, m)

        assert await _stored(connection, thread) == ((m, output("answer")), (), ())


async def test_waiting_holds_no_connection(
    database: Database,
) -> None:
    async with database_scope(database, connections=1):
        memory = PostgresAgentMemory.instance().with_ctx(
            disposables=(Postgres.acquire_connection(),)
        )
        owner = thread_of()
        await memory.begin(owner, None)
        waiters = [thread_of(owner) for _ in range(3)]
        waiting = [create_task(memory.begin(waiter, None)) for waiter in waiters]
        await sleep(0)
        async with timeout(10):
            await memory.record(owner, output("answer"))
            memory.release(owner)
            for waiter, begin in zip(waiters, waiting, strict=True):
                assert await begin == (output("answer"),)
                memory.release(waiter)


async def test_order_ignores_the_clock(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        first, second = message("first"), message("second")
        await memory.enqueue(thread, first)
        await memory.enqueue(thread, second)
        await connection.execute(
            "UPDATE agent_memory_pending AS row SET created = other.created"
            " FROM agent_memory_pending AS other WHERE row.identifier <> other.identifier"
        )
        assert await memory.begin(thread, None) == (first, second)
        await connection.execute(
            "UPDATE agent_memory_pending SET created = now() - position * INTERVAL '1 h'"
        )
        memory.release(thread)
        assert await memory.begin(thread, None) == (first, second)


async def test_lost_acknowledgement_of_finish(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        a, c = message("a"), message("c")
        await memory.begin(thread, a)
        await memory.record(thread, output("answer"))
        await memory.enqueue(thread, c)

        async def losing(step: str) -> None:
            if step == "committed":
                raise PostgresException("connection lost")

        history = (a, output("answer"))
        with ctx.updating(observed(ctx.state(Postgres), losing)):
            with pytest.raises(PostgresException):
                await memory.finish(thread, history)

        memory.release(thread)
        assert await _stored(connection, thread) == (history, (c,), ())
        with pytest.raises(AgentMessageHandled):
            await memory.begin(thread, a)

        await memory.enqueue(thread, a)
        assert await _stored(connection, thread) == (history, (c,), ())
        assert await memory.begin(thread, None) == (*history, c)


async def test_snapshot_of_a_turn_is_the_latest(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        await memory.remember(thread, (output("ahead"),))
        await connection.execute("UPDATE agent_memory SET created = now() + INTERVAL '1 hour'")
        m = message("m")
        history = (*await memory.begin(thread, m), output("answer"))
        await memory.record(thread, output("answer"))
        memory.release(thread)
        await memory.begin(thread, None)  # moves the answer
        assert await memory.recall(thread, ()) == history
        assert await memory.finish(thread, (output("compacted"),)) == ()
        assert await memory.recall(thread, ()) == (output("compacted"),)
        steps = await connection.fetch(
            "SELECT created - lag(created) OVER (ORDER BY created) FROM agent_memory"
        )
        assert [step[0].total_seconds() for step in steps[1:]] == [0.000001] * 2


async def test_remembered_snapshot_is_the_latest(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        await memory.remember(thread, (output("ahead"),))
        await connection.execute("UPDATE agent_memory SET created = now() + INTERVAL '1 hour'")
        await memory.remember(thread, (output("after"),))
        assert await memory.recall(thread, ()) == (output("after"),)


async def test_plain_use_takes_no_lock(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        pending, queued = message("pending"), message("queued")
        await memory.remember(thread, (output("before"),))
        await memory.begin(thread, pending)
        async with Postgres.acquire_connection() as bound:
            async with bound.transaction():
                with ctx.updating(bound):
                    await memory.enqueue(thread, queued)  # holds the lock

                async with timeout(5):
                    assert await memory.recall(thread, (queued,)) == (output("before"), queued)
                    await memory.remember(thread, (output("after"),))

        assert await _stored(connection, thread) == ((output("after"),), (pending,), (queued,))
        memory.release(thread)
        assert await memory.begin(thread, None) == (output("after"), pending, queued)


async def test_answered_work_joins_the_history(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        m, c, n = message("m"), message("c"), message("n")
        history = (m, output("answer"))
        await memory.begin(thread, m)
        await memory.record(thread, output("answer"))
        memory.release(thread)
        await memory.enqueue(thread, c)
        with pytest.raises(AgentMessageHandled):
            await memory.begin(thread, m)

        assert await _stored(connection, thread) == (history, (), (c,))
        await memory.discard(thread)
        assert await _stored(connection, thread) == (history, (), (c,))

        assert await memory.begin(thread, n) == (*history, c, n)
        memory.release(thread)
        await memory.discard(thread)
        assert await _stored(connection, thread) == (history, (), ())
        assert await _snapshots(connection, thread) == 1


# the rejection is read back by another instance, no snapshot equal to the previous is added
async def test_rejected_message_is_dropped(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        thread = thread_of()
        m, c, n = message("m"), message("c"), message("n")
        history = (message("old"), output("old"))
        memory = PostgresAgentMemory.instance()
        await memory.remember(thread, history)
        await memory.enqueue(thread, c)
        await memory.begin(thread, m)
        await memory.record(thread, AgentRequestRejected())
        assert await _stored(connection, thread) == (history, (c, m, AgentRequestRejected()), ())

        following = thread_of(thread)  # after a restart
        assert await PostgresAgentMemory.instance().begin(following, n) == (*history, n)
        assert await _stored(connection, thread) == (history, (n,), ())
        assert await _snapshots(connection, thread) == 1


# a new snapshot has it replaced, the previous one stays as it was
async def test_refused_direct_output_is_withheld_in_a_new_snapshot(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    rows = "SELECT identifier, context::TEXT, created FROM agent_memory ORDER BY created"
    async with database_scope(database):
        thread = thread_of()
        m, n = message("m"), message("n")
        kept = (message("old"), requesting("a"))
        memory = PostgresAgentMemory.instance()
        await memory.remember(thread, (*kept, ModelInput.of(response("a")), direct_output("a")))
        previous = await connection.fetch(rows)
        await memory.begin(thread, m)
        await memory.record(thread, AgentRequestRejected())

        # after a restart
        withheld = (*kept, ModelInput.of(refused(*kept[1].tool_requests)), REFUSED_ANSWER)
        following = thread_of(thread)
        assert await PostgresAgentMemory.instance().begin(following, n) == (*withheld, n)
        assert await _stored(connection, thread) == (withheld, (n,), ())
        first, _ = await connection.fetch(rows)
        assert [first] == previous


async def test_refused_direct_output_is_withheld_by_discarding(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database):
        thread = thread_of()
        kept = (message("old"), requesting("a"))
        memory = PostgresAgentMemory.instance()
        await memory.remember(thread, (*kept, ModelInput.of(response("a")), direct_output("a")))
        await memory.begin(thread, message("m"))
        await memory.record(thread, AgentRequestRejected())

        withheld = (*kept, ModelInput.of(refused(*kept[1].tool_requests)), REFUSED_ANSWER)
        await PostgresAgentMemory.instance().discard(thread_of(thread))  # after a restart
        assert await _stored(connection, thread) == (withheld, (), ())
        assert await _snapshots(connection, thread) == 2
        await PostgresAgentMemory.instance().discard(thread_of(thread))
        assert await _snapshots(connection, thread) == 2


# each step is made by another instance, as after a restart
async def test_acceptance_is_kept_until_the_next_answer(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async def begun(given: ModelInput | None) -> tuple[AgentMemory, AgentThread, ModelContext]:
        memory, execution = PostgresAgentMemory.instance(), thread_of(thread)
        return (memory, execution, await memory.begin(execution, given))

    async with database_scope(database):
        thread, m, n = thread_of(), message("m"), message("n")
        history = (requesting("a"), ModelInput.of(response("a")), direct_output("a"))
        await PostgresAgentMemory.instance().remember(thread, history)

        memory, execution, _ = await begun(m)
        await memory.record(execution, AgentRequestAccepted())
        await memory.record(execution, AgentRequestAccepted(), AgentRequestAccepted())
        assert await _acceptances(connection, thread) == ["{}"]
        assert await _stored(connection, thread) == (history, (m,), ())

        memory, execution, _ = await begun(None)
        await memory.record(execution, AgentRequestAccepted(), requesting("b"))
        assert await _acceptances(connection, thread) == ["{}"]
        await PostgresAgentMemory.instance().discard(thread_of(thread))
        assert await _stored(connection, thread) == (history, (), ())

        memory, execution, context = await begun(None)  # it is nothing to continue
        assert context == history
        assert await memory.finish(execution, context) == ()
        assert await _acceptances(connection, thread) == ["{}"]

        # so a rejection does not change the history, whatever ends the work
        memory, execution, _ = await begun(m)
        await memory.record(execution, AgentRequestRejected())
        await PostgresAgentMemory.instance().discard(thread_of(thread))
        memory, execution, _ = await begun(m)
        await memory.record(execution, AgentRequestRejected())
        memory, execution, context = await begun(n)
        assert context == (*history, n)
        assert await _acceptances(connection, thread) == ["{}"]
        assert await _snapshots(connection, thread) == 1

        await memory.record(execution, output("answer"))
        assert await _acceptances(connection, thread) == []
        await memory.finish(execution, (*context, output("answer")))
        assert await _stored(connection, thread) == ((*context, output("answer")), (), ())


@pytest.mark.parametrize("operation", ["begin", "discard"])
async def test_messages_behind_a_direct_output(
    database: Database,
    connection: asyncpg.Connection,
    operation: str,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        thread = thread_of()
        s, n = message("s"), message("n")
        await memory.remember(thread, (requesting("a"), s))
        await memory.begin(thread, None)
        # n is stored twice as equal items, its rows have to be told apart
        n = ModelInput.of(MultimodalContent.of("n"))
        await memory.enqueue(thread, n)
        await memory.enqueue(thread, n)
        await memory.receive(thread)
        await memory.record(thread, response("a"), response("unknown"), direct_output("a"))
        memory.release(thread)

        history = (requesting("a"), ModelInput.of(response("a")), direct_output("a"), s)
        if operation == "begin":
            assert await memory.begin(thread, None) == (*history, n, n)
            assert await _stored(connection, thread) == (history, (n, n), ())

        else:
            await memory.discard(thread)
            assert await _stored(connection, thread) == (history, (), ())


# the same as in the volatile memory
async def test_given_identifiers_which_are_not_canonical(
    database: Database,
) -> None:
    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        for identifier in (None, "order-17", 17, str(uuid4()).upper()):
            thread = thread_of()
            given = ModelInput.of(
                MultimodalContent.of("m"),
                meta={"identifier": identifier} if identifier is not None else {},
            )
            await memory.enqueue(thread, given)
            await memory.enqueue(thread, given)
            assert await memory.begin(thread, given) == (given, given, given)
            memory.release(thread)


@pytest.mark.parametrize("obstacle", ["connection", "lock", "delete"])
@pytest.mark.parametrize("cancelled", [True, False])
async def test_failing_or_cancelled_discard(
    database: Database,
    connection: asyncpg.Connection,
    obstacle: str,
    cancelled: bool,
) -> None:
    thread = thread_of()
    m = message("m")
    async with database_scope(database):
        memory = PostgresAgentMemory.instance(turn_timeout=5)
        await memory.begin(thread, m)
        await memory.record(thread, requesting("a"))
        memory.release(thread)

    if not cancelled:
        await _set_default(connection, "lock_timeout", "50ms")

    async with database_scope(database, connections=2, acquire_timeout=30 if cancelled else 1):
        stored = await _stored(connection, thread)
        acquiring = Event()

        async def observing(step: str) -> None:
            acquiring.set()

        async with (
            Postgres.acquire_connection() as blocking,
            Postgres.acquire_connection() as other,
        ):
            blocked = blocking.transaction()
            await blocked.__aenter__()
            if obstacle == "lock":
                with ctx.updating(blocking):
                    await memory.enqueue(thread, m)  # stores nothing, holds the lock

            elif obstacle == "delete":
                await blocking.fetch("SELECT 1 FROM agent_memory_pending FOR UPDATE")

            if obstacle == "connection":
                with ctx.updating(observed(ctx.state(Postgres), observing)):
                    discarding = create_task(memory.discard(thread))

                await acquiring.wait()
                await sleep(0)

            else:
                with ctx.updating(other):
                    discarding = create_task(memory.discard(thread))

                if cancelled:
                    await until_blocked(connection)

            if cancelled:
                assert not discarding.done()
                discarding.cancel()

            with pytest.raises(CancelledError if cancelled else PostgresException):
                await discarding

            await blocked.__aexit__(None, None, None)

        assert await _stored(connection, thread) == stored
        async with timeout(10):  # neither the turn nor the lock is left behind
            assert await memory.begin(thread_of(thread), None) == (m, requesting("a"))


_OPERATIONS: dict[str, Callable[[AgentMemory, AgentThread, ModelInput], Awaitable[object]]] = {
    "begin": lambda memory, thread, new: memory.begin(thread, new),
    "receive": lambda memory, thread, new: memory.receive(thread),
    "record": lambda memory, thread, new: memory.record(thread, response("a"), response("b")),
    "finish": lambda memory, thread, new: memory.finish(thread, (new,)),
    "enqueue": lambda memory, thread, new: memory.enqueue(thread, new),
    "discard": lambda memory, thread, new: memory.discard(thread),
}


# each step of each operation fails or is cancelled
@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("cancelled", [True, False])
async def test_interrupted_operation_takes_effect_at_once_or_not_at_all(
    database: Database,
    connection: asyncpg.Connection,
    operation: str,
    cancelled: bool,
) -> None:
    messages = [message(str(index)) for index in range(6)]

    async def prepared(memory: AgentMemory) -> AgentThread:
        thread = thread_of()
        await memory.remember(thread, (messages[0], output("old")))
        await memory.begin(thread, messages[1])
        await memory.record(thread, output("answer"))
        await memory.enqueue(thread, messages[2])
        await memory.receive(thread)
        await memory.record(thread, requesting("a", "b"))
        memory.release(thread)
        await memory.enqueue(thread, messages[3])
        if operation in ("receive", "record", "finish"):
            await memory.begin(thread, None)
            await memory.enqueue(thread, messages[4])

        return thread

    async with database_scope(database):
        memory = PostgresAgentMemory.instance(turn_timeout=5)
        thread = await prepared(memory)
        before = await _stored(connection, thread)
        await _OPERATIONS[operation](memory, thread, messages[5])
        after = await _stored(connection, thread)
        assert before != after

        def expected(step: str) -> Sequence[_State]:
            match step:
                case "committed":
                    return (after,)

                case "commit" if cancelled:
                    return (before, after)

                case _:
                    return (before,)

        for position in count():
            thread = await prepared(memory)
            interrupting = _Interrupting(position, cancelled=cancelled)
            with ctx.updating(observed(ctx.state(Postgres), interrupting)):
                task = create_task(_awaited(_OPERATIONS[operation](memory, thread, messages[5])))

            (result,) = await gather(task, return_exceptions=True)
            steps = interrupting.steps
            if len(steps) <= position:
                assert not isinstance(result, BaseException)
                break

            assert isinstance(result, CancelledError if cancelled else PostgresException)
            assert await _stored(connection, thread) in expected(steps[-1])
            memory.release(thread)
            async with timeout(10):
                await memory.begin(thread_of(thread), None)

        assert steps[:2] == ["acquire", "begin"]
        assert steps[2] == "SELECT pg_advisory_xact_lock($1::BIGINT)"
        assert steps[-2:] == ["commit", "committed"]


class _Interrupting:
    """Fails or cancels the operation at the step of the given position."""

    def __init__(
        self,
        position: int,
        *,
        cancelled: bool,
    ) -> None:
        self.steps: MutableSequence[str] = []
        self._position = position
        self._cancelled = cancelled

    async def __call__(self, step: str) -> None:
        self.steps.append(step)
        if len(self.steps) != self._position + 1:
            return

        if not self._cancelled:
            raise PostgresException("failed")

        task = current_task()
        assert task is not None
        task.cancel()  # delivered as soon as the step waits for the server


async def _awaited(awaitable: Awaitable[object]) -> object:
    return await awaitable


async def test_process_killed_while_a_tool_runs(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    thread = thread_of()
    async with worker(database, thread, "tool", "m") as process:
        assert process.stdout is not None
        assert await process.stdout.readline() == b"stopped\n"
        process.kill()
        assert await process.wait() == -9

    async with database_scope(database):
        memory = PostgresAgentMemory.instance()
        ((), (m, *_), ()) = await _stored(connection, thread)
        async with timeout(10):
            assert await memory.begin(thread, None) == (m, requesting("a"))
            await memory.record(thread, response("a"))
            context = (m, requesting("a"), ModelInput.of(response("a")))
            assert await memory.finish(thread, context) == ()


# the killed process has taken a sent message, another request leaves that one to be answered
async def test_work_of_a_killed_process_is_closed(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    thread, sent, following = thread_of(), message("sent"), message("following")
    async with database_scope(database):
        await PostgresAgentMemory.instance().enqueue(thread, sent)
        async with worker(database, thread, "tool", "m") as process:
            assert process.stdout is not None
            assert await process.stdout.readline() == b"stopped\n"
            process.kill()
            assert await process.wait() == -9

        memory = PostgresAgentMemory.instance()
        ((), (_, m, _), ()) = await _stored(connection, thread)
        async with timeout(10):
            context = await memory.begin(thread, following)

        assert await _stored(connection, thread) == (context[:-2], (sent, following), ())

    closed, *calls, note, _, _ = context
    assert closed.meta == {"closed_identifier": m.meta["identifier"]}
    assert calls[0] == requesting("a")
    assert [response.status for response in calls[1].tool_responses] == ["error"]
    assert note.meta == {"closed": True}
    assert context[-2:] == (sent, following)


# right after it got the lock, before and after the commit
@pytest.mark.parametrize("step", ["locked", "commit", "committed"])
async def test_process_killed_inside_finish(
    database: Database,
    connection: asyncpg.Connection,
    step: str,
) -> None:
    thread = thread_of()
    sent = message("sent")
    async with database_scope(database), worker(database, thread, "finish", step) as process:
        memory = PostgresAgentMemory.instance()
        assert process.stdout is not None
        assert await process.stdout.readline() == b"stopped\n"
        locks = await connection.fetchval(
            "SELECT COUNT(*) FROM pg_locks JOIN pg_database ON pg_database.oid = database"
            " WHERE datname = current_database() AND locktype = 'advisory' AND granted"
        )
        assert locks == (0 if step == "committed" else 1)
        sending = create_task(memory.enqueue(thread, sent))
        if locks:
            await until_blocked(connection)

        process.kill()
        assert await process.wait() == -9
        async with timeout(10):
            await sending  # got the lock without any manual action
            snapshot, journal, queue = await _stored(connection, thread)
            context = (*snapshot, *journal)
            assert [element.content.to_str() for element in context if element] == ["m", "answer"]
            assert len(journal) == (0 if step == "committed" else 2)
            assert queue == (sent,)
            assert await memory.begin(thread, None) == (*context, sent)

        assert await _stored(connection, thread) == (context, (sent,), ())


# threads don't affect each other
async def test_parallel_turns_of_many_threads(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database, connections=8):
        memory = PostgresAgentMemory.instance()
        threads = [thread_of(agent_uri=f"agent://agent-{index % 3}") for index in range(40)]
        sent: MutableMapping[UUID, MutableSequence[ModelInput]] = {}

        async def used(thread: AgentThread) -> None:
            messages = sent.setdefault(thread.identifier, [])
            for index in range(3):
                messages.extend((message(f"sent {index}"), message(f"asked {index}")))
                await memory.enqueue(thread, messages[-2])
                await _answered(memory, thread, messages[-1])

        await gather(*(used(thread) for thread in threads))
        for thread in threads:
            snapshot, journal, queue = await _stored(connection, thread)
            assert (journal, queue) == ((), ())
            assert [item for item in snapshot if isinstance(item, ModelInput)] == sent[
                thread.identifier
            ]


# no message is lost, repeated or left unnoticed
async def test_turns_and_senders_on_one_thread(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database, connections=8):
        memory, sending = PostgresAgentMemory.instance(), PostgresAgentMemory.instance()
        thread = thread_of()
        asked = [message(f"asked {index}") for index in range(20)]
        sent = [[message(f"sent {sender}.{index}") for index in range(10)] for sender in range(6)]

        async def send(messages: Sequence[ModelInput]) -> None:
            for current in messages:
                await gather(*(sending.enqueue(thread, current) for _ in range(2)))

        await gather(
            *(_answered(memory, thread_of(thread), current) for current in asked),
            *(send(messages) for messages in sent),
        )
        await _answered(memory, thread, None)
        snapshot, journal, queue = await _stored(connection, thread)
        assert (journal, queue) == ((), ())
        stored = [item for item in snapshot if isinstance(item, ModelInput)]
        assert len(stored) == 80
        assert [item for item in stored if item in asked] == asked
        for messages in sent:
            assert [item for item in stored if item in messages] == messages


# The volatile and the Postgres memory return the same for the same operations and store the same
async def test_same_behavior_as_the_volatile_memory(
    database: Database,
    connection: asyncpg.Connection,
) -> None:
    async with database_scope(database, connections=1):
        made: Counter[str] = Counter()
        for seed in range(25):
            made += await _Comparison(connection, seed).run(60)

    # each of the outcomes was reached
    assert made.keys() >= {
        *("begin", "record", "enqueue", "receive", "finish", "discard", "remember", "recall"),
        *("begin AgentMessageHandled", "begin AgentReentrant", "discard AgentReentrant"),
        *("enqueue AgentMailboxFull", "record AgentTurnLost", "finish AgentTurnLost"),
    }


class _Comparison:
    """Makes the same random operations on both memories, expecting the same of them."""

    def __init__(
        self,
        connection: asyncpg.Connection,
        seed: int,
    ) -> None:
        self._connection = connection
        self._random = Random(seed)
        self._volatile = AgentMemory.volatile(queue_limit=2)
        self._postgres = PostgresAgentMemory.instance(queue_limit=2)
        self._thread = thread_of()
        self._owner: AgentThread | None = None
        self._context: ModelContext = ()
        self._messages: MutableSequence[ModelInput] = [
            ModelInput.of(MultimodalContent.of("none")),
            ModelInput.of(MultimodalContent.of("number"), meta={"identifier": 17}),
            ModelInput.of(MultimodalContent.of("upper"), meta={"identifier": str(uuid4()).upper()}),
        ]
        self._history: MutableSequence[object] = [seed]  # tells how to repeat a failure

    async def run(
        self,
        length: int,
    ) -> Counter[str]:
        operations = (
            *(self._begin, self._begin, self._record, self._record, self._record),
            *(self._enqueue, self._receive, self._finish, self._finish, self._release),
            *(self._discard, self._remember, self._recall, self._stranger),
        )
        for _ in range(length):
            await self._random.choice(operations)()

        return Counter(str(entry) for entry in self._history)

    async def _both(
        self,
        operation: str,
        execution: AgentThread,
        *arguments: object,
    ) -> object:
        results: MutableSequence[object] = []
        for memory in (self._volatile, self._postgres):
            try:
                results.append(await getattr(memory, operation)(execution, *arguments))

            except AgentException as exc:
                results.append((type(exc), str(exc)))

        failed = _is_error(results[0])
        self._history.append(f"{operation} {results[0][0].__name__}" if failed else operation)
        assert results[1] == results[0], self._history
        assert self._volatile._turns is not None
        threads = self._volatile._turns.releasing.__self__
        assert await _stored(self._connection, self._thread) == tuple(
            threads._threads.get(
                (self._thread.agent_uri, self._thread.identifier), threads._initial
            )[:3]
        ), self._history
        assert len(await _acceptances(self._connection, self._thread)) == int(
            threads.stored(self._thread).accepted
        ), self._history
        return results[0]

    def _execution(self) -> AgentThread:
        return self._owner if self._owner is not None else thread_of(self._thread)

    def _message(self) -> ModelInput:
        if self._random.random() < 0.5:
            self._messages.append(message(f"m{len(self._messages)}"))
            return self._messages[-1]

        return self._random.choice((*self._messages[:3], *self._messages[-4:]))

    def _item(
        self,
    ) -> ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted:
        return self._random.choice(
            (
                output(f"o{len(self._history)}"),
                requesting("a", "b"),
                requesting("a", "b"),
                response("a"),
                response("b"),
                direct_output("a"),
                AgentRequestRejected(),
                AgentRequestAccepted(),
            )
        )

    def _final_context(self) -> ModelContext:
        return self._random.choice(
            (
                self._context,
                self._context,
                self._context[len(self._context) // 2 :],
                (output("summary"), self._message()),
            )
        )

    async def _begin(self) -> None:
        execution = self._execution()
        known = [element for element in self._context if isinstance(element, ModelInput)]
        given = self._random.choice(
            (None, self._message(), self._random.choice((*known, self._message())))
        )
        result = await self._both("begin", execution, given)
        if self._owner is None and not _is_error(result):
            self._owner, self._context = execution, result

    async def _record(self) -> None:
        items = [self._item() for _ in range(self._random.randrange(4))]
        if not _is_error(await self._both("record", self._execution(), *items)):
            self._context = context_merged(
                self._context,
                [item for item in items if isinstance(item, ModelOutput | ModelToolResponse)],
            )

    async def _enqueue(self) -> None:
        await self._both("enqueue", self._execution(), self._message())

    async def _receive(self) -> None:
        result = await self._both("receive", self._execution())
        if not _is_error(result):
            self._context = context_merged(self._context, result)

    async def _finish(self) -> None:
        context = self._final_context()
        result = await self._both("finish", self._execution(), context)
        if not _is_error(result):
            self._context = context_merged(context, result)
            self._owner = self._owner if result else None

    async def _release(self) -> None:
        execution = self._execution()
        self._volatile.release(execution)
        self._postgres.release(execution)
        self._owner = None

    async def _discard(self) -> None:
        await self._both("discard", self._execution())

    async def _remember(self) -> None:
        await self._both("remember", self._execution(), self._final_context())

    async def _recall(self) -> None:
        await self._both("recall", self._execution(), (self._message(),))

    async def _stranger(self) -> None:
        stranger = thread_of(self._thread)
        await self._both("record", stranger, output("lost"))
        await self._both("finish", stranger, ())


def _is_error(result: object) -> bool:
    return isinstance(result, tuple) and bool(result) and isinstance(result[0], type)


async def _set_default(
    connection: asyncpg.Connection,
    setting: str,
    value: str,
) -> None:
    name = await connection.fetchval("SELECT current_database()")
    await connection.execute(f"ALTER DATABASE {name} SET {setting} = '{value}'")


async def _default_isolation() -> object:
    row = await Postgres.fetch_one("SHOW default_transaction_isolation")
    assert row is not None
    return row["default_transaction_isolation"]
