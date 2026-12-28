import json
import logging
from asyncio import CancelledError, create_task, get_running_loop, sleep
from collections.abc import Awaitable, Callable, Mapping, MutableSequence, Sequence
from types import TracebackType
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import ctx
from haiway.postgres import (
    Postgres,
    PostgresConnection,
    PostgresException,
    PostgresRow,
    PostgresTransactionIsolation,
    PostgresValue,
)
from haiway.postgres.types import PostgresTransactionContext

from draive.agents import (
    AgentMailboxFull,
    AgentMemory,
    AgentMessageHandled,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
)
from draive.agents._turns import BackgroundStart, JournalItem
from draive.models import ModelContext, ModelInput, ModelOutput, ModelToolResponse
from draive.multimodal import MultimodalContent
from draive.postgres import PostgresAgentMemory
from draive.postgres._transaction import postgres_transaction
from draive.postgres.agent_memory import _element_from_value
from tests._agent_memory import direct_output as _direct_output
from tests._agent_memory import message as _message
from tests._agent_memory import output as _output
from tests._agent_memory import requesting as _requesting
from tests._agent_memory import response as _response
from tests._agent_turns import REFUSED_ANSWER, refused

# What only a server can prove is in tests/test_postgres_agent_memory_live.py

_LOCK = "SELECT pg_advisory_xact_lock($1::BIGINT)"


class _Server:
    """Notes what is sent, answers with prepared rows and fails or stops where it is told to."""

    def __init__(
        self,
        *,
        snapshot: ModelContext = (),
        journal: Sequence[JournalItem | AgentRequestAccepted] = (),
        queue: Sequence[ModelInput] = (),
        sent: Sequence[ModelInput] = (),
        finished: int = 0,
        stored: bool = False,
        queued: int = 0,
        looked_up: bool = True,
        failing_at: int | None = None,
        failure: BaseException | None = None,
    ) -> None:
        # "begin", "commit" and "rollback" or a normalized statement, with its arguments
        self.sent: MutableSequence[tuple[str, tuple[PostgresValue, ...]]] = []
        self.isolations: MutableSequence[PostgresTransactionIsolation | None] = []
        self._journal = [(uuid4(), item) for item in journal]
        self._sent = sent
        self._snapshot = snapshot
        self._queue = queue
        self._finished = finished
        self._state: Mapping[str, Any] | None = (
            {"stored": stored, "queued": queued} if looked_up else None
        )
        self._failing_at = failing_at
        self._failure = failure if failure is not None else PostgresException("failed")
        self.connection = PostgresConnection(
            statement_fetching=self._fetch,
            statement_executing=self._execute,
            transaction_preparing=self._transaction,
        )

    @property
    def steps(self) -> Sequence[str]:
        return [step for step, _ in self.sent]

    @property
    def journal_rows(self) -> Sequence[UUID]:
        return [identifier for identifier, _ in self._journal]

    def step(
        self,
        step: str,
        *arguments: PostgresValue,
    ) -> None:
        self.sent.append((step, arguments))
        if len(self.sent) - 1 == self._failing_at:
            raise self._failure

    def named(
        self,
        text: str,
    ) -> Sequence[tuple[PostgresValue, ...]]:
        """Arguments of the statements with the text."""
        return [arguments for step, arguments in self.sent if text in step]

    async def _execute(
        self,
        statement: str,
        /,
        *args: PostgresValue,
    ) -> str:
        self.step(" ".join(statement.split()), *args)
        return "OK"

    async def _fetch(
        self,
        statement: str,
        /,
        *args: PostgresValue,
    ) -> Sequence[PostgresRow]:
        step = " ".join(statement.split())
        self.step(step, *args)
        rows: Sequence[Mapping[str, Any]]
        if step.startswith("SELECT context::TEXT"):
            elements = ",".join(element.to_json() for element in self._snapshot)
            rows = [{"context": f"[{elements}]"}] if self._snapshot else []

        elif step.startswith("SELECT identifier, kind, item::TEXT"):
            kinds = {
                ModelInput: "input",
                ModelOutput: "output",
                ModelToolResponse: "response",
                AgentRequestRejected: "rejection",
                AgentRequestAccepted: "acceptance",
            }
            rows = [
                {
                    "identifier": identifier,
                    "kind": kinds[type(item)],
                    "item": item.to_json(),
                    "sent": queued or item in self._sent,
                    "queued": queued,
                }
                for items, queued in (
                    (self._journal, False),
                    ([(uuid4(), item) for item in self._queue], True),
                )
                for identifier, item in items
            ]

        elif step.startswith("WITH queued"):
            rows = [{"item": item.to_json()} for item in self._queue]

        elif step.startswith("DELETE"):
            rows = [{"identifier": uuid4()} for _ in range(self._finished)]

        elif step.startswith("SELECT EXISTS"):
            rows = [self._state] if self._state is not None else []

        else:
            pytest.fail(f"unexpected statement: {step}")

        return tuple(PostgresRow(row) for row in rows)

    def _transaction(
        self,
        *,
        isolation: PostgresTransactionIsolation | None = None,
        readonly: bool = False,
        deferrable: bool = False,
    ) -> PostgresTransactionContext:
        self.isolations.append(isolation)
        return _Transaction(self)


class _Transaction:
    def __init__(self, server: _Server) -> None:
        self._server = server

    async def __aenter__(self) -> None:
        self._server.step("begin")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._server.step("commit" if exc_val is None else "rollback")


def _thread() -> AgentThread:
    return AgentThread.of(uuid4(), agent_uri="agent://assistant")


async def _owned(
    memory: AgentMemory,
    thread: AgentThread,
) -> None:
    assert memory._turns is not None
    await memory._turns.acquiring(thread)


async def _assert_idle(
    memory: AgentMemory,
    thread: AgentThread,
) -> None:
    probe = AgentThread(identifier=thread.identifier, agent_uri=thread.agent_uri)
    taking = create_task(_owned(memory, probe))
    await sleep(0)
    assert taking.done()
    memory.release(probe)


type _Operation = Callable[[AgentMemory, AgentThread], Awaitable[object]]

_OWNED: Mapping[str, _Operation] = {
    "begin": lambda memory, thread: memory._turns.beginning(thread, _message("m")),
    "receive": lambda memory, thread: memory.receive(thread),
    "record": lambda memory, thread: memory.record(thread, _output("o")),
    "finish": lambda memory, thread: memory.finish(thread, (_output("o"),)),
    "discard": lambda memory, thread: memory._turns.discarding(thread),
}
_ALL: Mapping[str, _Operation] = {
    **_OWNED,
    "enqueue": lambda memory, thread: memory.enqueue(thread, _message("m")),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", _ALL)
async def test_operation_is_one_locked_transaction(operation: str) -> None:
    server = _Server(journal=(_message("j"),), queue=(_message("q"),))
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        await _owned(memory, thread)
        assert server.sent == []  # acquiring touches the gate only
        await _ALL[operation](memory, thread)
        assert server.steps[:2] == ["begin", _LOCK]
        assert server.steps[-1] == "commit"
        assert server.steps.count("begin") == server.steps.count(_LOCK) == 1
        assert server.isolations == ["read_committed"]
        assert all(
            arguments[:2] == (thread.agent_uri, thread.identifier)
            for step, arguments in server.sent
            if step not in ("begin", _LOCK, "commit")
        )

        sent = list(server.sent)
        memory.release(thread)
        assert server.sent == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identifier", "agent_uri", "key"),
    [
        ("00000000-0000-0000-0000-000000000001", "agent://a", -4328279185032463199),
        ("12345678-1234-5678-1234-567812345678", "agent://zażółć-🦆", -7029790361802792983),
    ],
)
async def test_lock_key(identifier: str, agent_uri: str, key: int) -> None:
    server = _Server()
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().enqueue(
            AgentThread.of(UUID(identifier), agent_uri=agent_uri),
            _message("m"),
        )

    assert server.named(_LOCK) == [(key,)]


# other users of a transaction keep the default of the server
@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [True, False])
@pytest.mark.parametrize("isolation", [None, "read_committed", "serializable"])
async def test_transaction_isolation(
    bound: bool,
    isolation: PostgresTransactionIsolation | None,
) -> None:
    server = _Server()

    class _Acquired:
        async def __aenter__(self) -> PostgresConnection:
            return server.connection

        async def __aexit__(self, *_: object) -> None:
            pass

    async with ctx.scope(
        "test",
        server.connection if bound else Postgres(connection_acquiring=_Acquired),
    ):
        async with postgres_transaction(isolation=isolation) as connection:
            assert connection is server.connection

        async with postgres_transaction():
            pass

    assert server.isolations == [isolation, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", _OWNED)
async def test_operations_require_owning_the_turn(operation: str) -> None:
    server = _Server()
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        with pytest.raises(AgentTurnLost):
            await _OWNED[operation](memory, thread)

        await _owned(memory, AgentThread(**{**thread.to_mapping(), "execution": uuid4()}))
        with pytest.raises(AgentTurnLost):
            await _OWNED[operation](memory, thread)

    assert server.sent == []


@pytest.mark.parametrize(
    "arguments",
    [
        *({"queue_limit": limit} for limit in (0, -1)),
        *({"turn_timeout": limit} for limit in (0, -1.0, float("inf"), float("nan"))),
    ],
)
def test_limits_are_validated(arguments: Mapping[str, Any]) -> None:
    with pytest.raises(ValueError):
        PostgresAgentMemory.instance(**arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "queued", "accepted"),
    [
        ({}, 127, True),
        ({}, 128, False),
        ({"queue_limit": 1}, 0, True),
        ({"queue_limit": 1}, 1, False),
        ({"queue_limit": None}, 100_000, True),
    ],
)
async def test_queue_limit(
    arguments: Mapping[str, Any],
    queued: int,
    accepted: bool,
) -> None:
    server = _Server(queued=queued)
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance(**arguments)
        if accepted:
            await memory.enqueue(_thread(), _message("m"))

        else:
            with pytest.raises(AgentMailboxFull):
                await memory.enqueue(_thread(), _message("m"))

    assert len(server.named("INSERT INTO agent_memory_pending")) == (1 if accepted else 0)
    assert server.steps[-1] == ("commit" if accepted else "rollback")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "delays"),
    [({}, [600.0]), ({"turn_timeout": 0.01}, [0.01]), ({"turn_timeout": None}, [])],
)
async def test_wait_for_a_turn_is_limited(
    monkeypatch: pytest.MonkeyPatch,
    arguments: Mapping[str, Any],
    delays: Sequence[float],
) -> None:
    loop = get_running_loop()
    scheduled: MutableSequence[float] = []

    def call_later(delay: float, callback: Callable[..., object], *args: Any) -> object:
        scheduled.append(delay)
        return loop.call_soon(callback, *args)  # expires at once

    memory = PostgresAgentMemory.instance(**arguments)
    thread = _thread()
    await _owned(memory, thread)
    other = AgentThread(identifier=thread.identifier, agent_uri=thread.agent_uri)
    with monkeypatch.context() as patched:
        patched.setattr(loop, "call_later", call_later)
        waiting = create_task(_owned(memory, other))
        for _ in range(4):
            await sleep(0)

    assert scheduled == delays
    if delays:
        with pytest.raises(AgentThreadBusy):
            await waiting

    else:
        assert not waiting.done()
        memory.release(thread)
        await waiting


# whatever fails, nothing is committed and the turn is released
@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["begin", "discard"])
@pytest.mark.parametrize("failure", [PostgresException("failed"), CancelledError()])
async def test_failing_operation_releases_the_turn(
    operation: str,
    failure: BaseException,
) -> None:
    m = _message("m")

    async def used(server: _Server) -> None:
        async with ctx.scope("test", server.connection):
            memory = PostgresAgentMemory.instance()
            thread = _thread()
            try:
                if operation == "begin":
                    await memory.begin(thread, _message("new"))

                else:
                    await memory.discard(thread)

            except BaseException:
                await _assert_idle(memory, thread)
                raise

            memory.release(thread)

    def server(failing_at: int | None) -> _Server:
        return _Server(
            journal=(m, _output("answer"), _message("n")),
            failing_at=failing_at,
            failure=failure,
        )

    complete = server(None)
    await used(complete)
    assert len(complete.sent) >= 7
    for position in range(len(complete.sent)):
        failing = server(position)
        with pytest.raises(type(failure)):
            await used(failing)

        assert failing.steps[: position + 1] == complete.steps[: position + 1]
        last = position in (0, len(complete.sent) - 1)  # beginning or ending the transaction
        assert failing.steps[position + 1 :] == ([] if last else ["rollback"])


# raised only after the transaction, which moves the answer, was committed
@pytest.mark.asyncio
async def test_answered_message_is_refused_after_the_commit() -> None:
    m, equal = _message("m"), ModelInput.of(MultimodalContent.of("equal"))
    server = _Server(
        snapshot=(_output("before"),),
        journal=(equal, m, _output("answer"), equal),  # only the first one was answered
        queue=(_message("q"),),
    )
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        with pytest.raises(AgentMessageHandled):
            await memory.begin(thread, m)

        await _assert_idle(memory, thread)

    assert server.steps[-1] == "commit"
    assert server.steps.count("rollback") == 0
    ((*_, snapshot),) = server.named("INSERT INTO agent_memory (")
    moved = (_output("before"), equal, m, _output("answer"))
    assert snapshot == f"[{','.join(element.to_json() for element in moved)}]"
    ((*_, deleted),) = server.named("DELETE")
    assert deleted == tuple(server.journal_rows[:3])
    assert server.named("WITH queued") == []  # the queue is left alone
    assert server.named("UPDATE") == []


# the order of the context, and what is stored for it
@pytest.mark.asyncio
async def test_begin_takes_the_queue_and_the_message() -> None:
    snapshot = (ModelInput.of(MultimodalContent.of("old")), _output("old"))
    journal, queued, new = _message("journal"), _message("queued"), _message("new")
    server = _Server(snapshot=snapshot, journal=(journal,), sent=(journal,), queue=(queued,))
    async with ctx.scope("test", server.connection):
        thread = _thread()
        context = await PostgresAgentMemory.instance().begin(thread, new)
        assert context == (*snapshot, journal, queued, new)

    ((*_, execution),) = server.named("UPDATE agent_memory_pending SET execution")
    assert execution == thread.execution
    ((*_, execution),) = server.named("WITH queued")
    assert execution == thread.execution
    ((_, _, identifier, execution, kind, item),) = server.named("INSERT INTO agent_memory_pending")
    assert (identifier, execution, kind) == (new.meta.identifier, thread.execution, "input")
    assert ModelInput.from_json(str(item)) == new
    assert server.named("INSERT INTO agent_memory (") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("continued", [True, False])
async def test_continuing_is_logged(continued: bool, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    server = _Server(journal=(_message("j"),), queue=(_message("q"),))
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().begin(
            _thread(), None if continued else _message("new")
        )

    (record,) = [r for r in caplog.records if "1 items of unfinished" in r.getMessage()]
    assert ("Continuing 1" if continued else "Closed 1") in record.getMessage()


# deleted with the rejection in the transaction of begin, the history did not change
@pytest.mark.asyncio
async def test_begin_drops_a_rejected_message(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    history = (_message("old"), _output("old"))
    sent, rejected, new = _message("sent"), _message("secret"), _message("new")
    server = _Server(
        snapshot=history,
        journal=(sent, rejected, AgentRequestRejected()),
        sent=(sent,),
    )
    async with ctx.scope("test", server.connection):
        assert await PostgresAgentMemory.instance().begin(_thread(), new) == (*history, new)

    assert server.named("INSERT INTO agent_memory (") == []
    ((*_, deleted),) = server.named("DELETE")
    assert deleted == tuple(server.journal_rows)
    assert (server.steps[0], server.steps[-1]) == ("begin", "commit")
    assert server.steps.count("begin") == 1
    assert [r for r in caplog.records if "Dropped 2 rejected" in r.getMessage()]
    assert not [r for r in caplog.records if "secret" in r.getMessage()]


# snapshots are append-only, the refused output stays in the previous one
@pytest.mark.asyncio
async def test_begin_withholds_a_refused_direct_output(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    requested = _requesting("a")
    kept = (_message("old"), _output("old"), _message("m"), requested)
    withheld = (*kept, ModelInput.of(refused(*requested.tool_requests)), REFUSED_ANSWER)
    rejected, new = _message("rejected"), _message("new")
    server = _Server(
        snapshot=(*kept, ModelInput.of(_response("a")), _direct_output("a")),
        journal=(rejected, AgentRequestRejected()),
    )
    async with ctx.scope("test", server.connection):
        assert await PostgresAgentMemory.instance().begin(_thread(), new) == (*withheld, new)

    ((*_, snapshot),) = server.named("INSERT INTO agent_memory (")
    assert snapshot == f"[{','.join(element.to_json() for element in withheld)}]"
    assert server.named("UPDATE agent_memory SET") == []
    ((*_, deleted),) = server.named("DELETE")
    assert deleted == tuple(server.journal_rows)
    assert (server.steps[0], server.steps[-1]) == ("begin", "commit")
    assert server.steps.count("begin") == 1
    assert len([r for r in caplog.records if "Withheld" in r.getMessage()]) == 1


# the same in the transaction of discard, and no snapshot when there is nothing to withhold
@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.asyncio
async def test_discard_withholds_a_refused_direct_output(
    accepted: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    requested = _requesting("a")
    kept = (_message("m"), requested)
    withheld = (*kept, ModelInput.of(refused(*requested.tool_requests)), REFUSED_ANSWER)
    server = _Server(
        snapshot=(*kept, ModelInput.of(_response("a")), _direct_output("a")),
        journal=(
            _message("rejected"),
            AgentRequestRejected(),
            *((AgentRequestAccepted(),) if accepted else ()),
        ),
        queue=(_message("queued"),),
    )
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().discard(_thread())

    assert [arguments[-1] for arguments in server.named("INSERT INTO agent_memory (")] == (
        [] if accepted else [f"[{','.join(element.to_json() for element in withheld)}]"]
    )
    ((*_, deleted),) = server.named("DELETE")
    assert deleted == tuple(server.journal_rows[:2])  # the acceptance stays
    assert (server.steps[0], server.steps[-1]) == ("begin", "commit")
    assert server.steps.count("begin") == 1
    assert len([r for r in caplog.records if "Discarded 1 items" in r.getMessage()]) == 1
    assert len([r for r in caplog.records if "Withheld" in r.getMessage()]) == int(not accepted)


# a lone acceptance is no work, there is nothing to store
@pytest.mark.asyncio
async def test_discard_of_an_acceptance_writes_nothing() -> None:
    server = _Server(snapshot=(_direct_output("a"),), journal=(AgentRequestAccepted(),))
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().discard(_thread())

    assert server.named("INSERT") == server.named("DELETE") == server.named("UPDATE") == []


# only another answer ends the acceptance
@pytest.mark.parametrize(
    ("item", "deleted"),
    [
        (_output("answer"), 1),
        (_direct_output("a"), 1),
        (_requesting("a"), 0),
        (_response("a"), 0),
        (AgentRequestAccepted(), 0),
    ],
    ids=["answer", "direct output", "requests", "response", "acceptance"],
)
@pytest.mark.asyncio
async def test_recorded_answer_deletes_the_acceptance(item: Any, deleted: int) -> None:
    server, thread = _Server(), _thread()
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        await _owned(memory, thread)
        await memory.record(thread, item)

    statements = [step for step in server.steps if step.startswith("DELETE")]
    assert len(statements) == deleted
    assert all(step.endswith("AND kind = 'acceptance';") for step in statements)


@pytest.mark.parametrize(
    ("item", "stored_as"),
    [(AgentRequestRejected(), "rejection"), (AgentRequestAccepted(), "acceptance")],
)
@pytest.mark.asyncio
async def test_request_is_recorded_as_its_own_kind(item: Any, stored_as: str) -> None:
    server, thread = _Server(), _thread()
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        await memory.begin(thread, None)
        await memory.record(thread, item)

    ((*_, execution, kind, content),) = server.named("INSERT INTO agent_memory_pending")
    assert (execution, kind, content) == (thread.execution, stored_as, "{}")


# answered or not, what other turns have left is not even moved
@pytest.mark.asyncio
async def test_background_begin_without_its_message_writes_nothing() -> None:
    taken = _message("taken")
    server = _Server(journal=(taken, _output("answer")), queue=(_message("queued"),))
    thread = _thread()
    start = BackgroundStart(execution=thread.execution, message=UUID(str(taken.meta.identifier)))
    async with ctx.scope("test", server.connection, start):
        assert await PostgresAgentMemory.instance().begin(thread, None) == ()

    for statement in ("INSERT", "DELETE", "UPDATE", "WITH queued"):
        assert server.named(statement) == []

    assert server.steps[-1] == "commit"


# a repeated message is not stored, one in the journal leaves the queue alone
@pytest.mark.asyncio
@pytest.mark.parametrize("place", ["snapshot", "journal", "queue"])
async def test_begin_with_a_stored_message(place: str) -> None:
    m, queued = _message("m"), _message("queued")
    server = _Server(
        snapshot=(m,) if place == "snapshot" else (),
        journal=(m,) if place == "journal" else (),
        queue=(m,) if place == "queue" else (queued,),
    )
    async with ctx.scope("test", server.connection):
        context = await PostgresAgentMemory.instance().begin(_thread(), m)

    assert context == ((m, queued) if place == "snapshot" else (m,))
    assert server.named("INSERT") == []
    assert len(server.named("WITH queued")) == (0 if place == "journal" else 1)


# known messages are not stored, also with a full queue
@pytest.mark.asyncio
async def test_enqueue_of_a_stored_message() -> None:
    m = _message("m")
    server = _Server(stored=True, queued=128)
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().enqueue(_thread(), m)

    assert server.named("INSERT") == []
    ((*_, looked_up),) = server.named("SELECT EXISTS")
    assert json.loads(str(looked_up)) == {
        "kind": "input",
        "meta": {"identifier": str(m.meta.identifier)},
    }


# nothing tells if the message is stored, it must not get lost silently
@pytest.mark.asyncio
async def test_enqueue_without_the_looked_up_state() -> None:
    server = _Server(looked_up=False)
    async with ctx.scope("test", server.connection):
        with pytest.raises(PostgresException):
            await PostgresAgentMemory.instance().enqueue(_thread(), _message("m"))

    assert server.steps[-1] == "rollback"


# only a canonical identifier is recognized, others can repeat and can't name a row
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identifier", "looked_up"),
    [
        ("0198a5de-7c5e-7f4a-9d5a-3b1f0c2d4e6f", True),
        ("0198A5DE-7C5E-7F4A-9D5A-3B1F0C2D4E6F", True),
        ("order-17", False),
        (17, False),
        (None, False),
    ],
)
async def test_identifiers_of_queued_rows(identifier: str | int | None, looked_up: bool) -> None:
    server = _Server()
    given = ModelInput.of(MultimodalContent.of("m"), meta={"identifier": identifier})
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        await memory.enqueue(_thread(), given)
        await memory.enqueue(_thread(), given)

    assert all((lookup is not None) == looked_up for *_, lookup in server.named("SELECT EXISTS"))
    rows = [row for _, _, row, *_ in server.named("INSERT INTO agent_memory_pending")]
    if identifier == "0198a5de-7c5e-7f4a-9d5a-3b1f0c2d4e6f":
        assert rows == [UUID(identifier)] * 2

    else:
        assert len(set(rows)) == 2


# the turn ends with an empty queue only, after the commit
@pytest.mark.asyncio
async def test_finish_ends_the_turn_with_an_empty_queue() -> None:
    queued, context = _message("queued"), (_message("m"), _output("answer"))
    async with ctx.scope("test"):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        await _owned(memory, thread)
        server = _Server(queue=(queued,), finished=2)
        with ctx.updating(server.connection):
            assert await memory.finish(thread, context) == (queued,)

        ((*_, execution),) = server.named("DELETE")
        assert execution == thread.execution
        ((*_, snapshot),) = server.named("INSERT INTO agent_memory (")
        assert snapshot == f"[{','.join(element.to_json() for element in context)}]"

        server = _Server(finished=1, failing_at=5)  # the commit
        with ctx.updating(server.connection):
            with pytest.raises(PostgresException):
                await memory.finish(thread, context)

        assert server.steps[-1] == "commit"
        with ctx.updating(_Server().connection):
            await memory.record(thread)  # still owned
            assert await memory.finish(thread, context) == ()

        await _assert_idle(memory, thread)


# no snapshot when nothing changed, else always the latest one
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finished", "changed", "stored"),
    [(0, False, False), (0, True, True), (1, False, True)],
)
async def test_snapshot_is_stored_when_something_changed(
    finished: int,
    changed: bool,
    stored: bool,
) -> None:
    history = (_message("m"), _output("answer"))
    server = _Server(snapshot=history, finished=finished)
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        await _owned(memory, thread)
        await memory.finish(thread, history[1:] if changed else history)

    inserted = [step for step in server.steps if "INSERT INTO agent_memory (" in step]
    assert len(inserted) == (1 if stored else 0)
    assert all(
        "GREATEST(clock_timestamp(), MAX(created) + INTERVAL '1 microsecond')" in step
        for step in inserted
    )


@pytest.mark.parametrize(
    ("element", "message"),
    [
        ({"kind": "other", "text": "secret"}, "Unsupported agent memory snapshot element: other"),
        ({"text": "secret"}, "Unsupported agent memory snapshot element without a kind"),
    ],
)
def test_unsupported_snapshot_element_is_not_quoted(
    element: Mapping[str, str],
    message: str,
) -> None:
    with pytest.raises(ValueError) as raised:
        _element_from_value(element)

    assert str(raised.value) == message


# items are stored in the given order as they are
@pytest.mark.asyncio
async def test_record_stores_items_in_order() -> None:
    server = _Server()
    response = ModelToolResponse.of("a", tool="tool", content="result")
    async with ctx.scope("test", server.connection):
        memory = PostgresAgentMemory.instance()
        thread = _thread()
        await _owned(memory, thread)
        await memory.record(thread, _output("o"), response)

    rows = server.named("INSERT INTO agent_memory_pending")
    assert [row[3:] for row in rows] == [
        (thread.execution, "output", _output("o").to_json()),
        (thread.execution, "response", response.to_json()),
    ]


# by position, never by the clock
@pytest.mark.asyncio
async def test_pending_rows_are_ordered_by_position() -> None:
    server = _Server(journal=(_message("j"),), queue=(_message("q"),))
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.instance().begin(_thread(), None)

    reading = [step for step in server.steps if "SELECT" in step and "_pending" in step]
    assert len(reading) == 2
    assert all(step.endswith("ORDER BY position ASC;") for step in reading)
    assert all("created" not in step for step in reading)


@pytest.mark.asyncio
async def test_migration_creates_the_pending_table() -> None:
    server = _Server()
    async with ctx.scope("test", server.connection):
        await PostgresAgentMemory.migrate()

    assert len(server.sent) == 3
    assert server.steps[-1] == (
        "CREATE TABLE IF NOT EXISTS agent_memory_pending ("
        " agent_uri TEXT NOT NULL,"
        " thread_id UUID NOT NULL,"
        " identifier UUID NOT NULL,"
        " position BIGINT NOT NULL,"
        " execution UUID NULL,"
        " sent BOOLEAN NOT NULL,"
        " kind TEXT NOT NULL CHECK ("
        " kind IN ('input', 'output', 'response', 'rejection', 'acceptance') ),"
        " item JSONB NOT NULL,"
        " created TIMESTAMPTZ NOT NULL,"
        " PRIMARY KEY (agent_uri, thread_id, identifier),"
        " UNIQUE (agent_uri, thread_id, position),"
        " CHECK (execution IS NOT NULL OR sent),"
        " CHECK (NOT sent OR kind = 'input') );"
    )


@pytest.mark.asyncio
async def test_discarding_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    thread = _thread()
    async with ctx.scope("test"):
        memory = PostgresAgentMemory.instance()
        for journal in ((), (_message("m"), _output("answer"), _message("secret"), _message("s"))):
            server = _Server(journal=journal, queue=(_message("q"),))
            with ctx.updating(server.connection):
                await memory.discard(thread)

            assert server.named("WITH queued") == []

    (record,) = (r for r in caplog.records if str(thread.identifier) in r.getMessage())
    assert record.levelno == logging.INFO
    assert "Discarded 2 items" in record.getMessage()
    assert thread.agent_uri in record.getMessage()
    assert all("secret" not in r.getMessage() for r in caplog.records)
