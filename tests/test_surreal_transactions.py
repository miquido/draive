from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from uuid import UUID, uuid4

import pytest
import surrealdb
from haiway import State, ctx
from surrealdb.request_message.methods import RequestMethod

from draive.surreal import SurrealClient, SurrealException
from draive.surreal import connection as surreal_connection
from draive.surreal.state import Surreal, SurrealSession
from draive.surreal.types import (
    SurrealObject,
    SurrealSessionContext,
    SurrealSessionPreparing,
    SurrealValue,
)


class _SurrealTransactionItem(State):
    value: int


@pytest.mark.asyncio
async def test_surreal_client_session_uses_stubbed_ws_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[RequestMethod, dict[str, object]]] = []

    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            _ = process, bypass
            method = message.method
            kwargs = message.kwargs
            calls.append((method, kwargs))
            if method is RequestMethod.QUERY:
                return {"result": [{"status": "OK", "result": [{"value": 7}]}]}

            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    async with SurrealClient(
        url="ws://example.test",
        namespace="default_ns",
        database="default_db",
        user="root",
        password="root",
    ) as client:
        async with client.prepare_session(namespace="custom_ns", database="custom_db") as session:
            rows: list[SurrealObject] = list(await session.execute("RETURN $value;", value=7))

    assert rows == [{"value": 7}]
    assert [method for method, _ in calls] == [
        RequestMethod.ATTACH,
        RequestMethod.USE,
        RequestMethod.SIGN_IN,
        RequestMethod.QUERY,
        RequestMethod.DETACH,
    ]
    assert calls[1][1]["namespace"] == "custom_ns"
    assert calls[1][1]["database"] == "custom_db"
    assert calls[2][1]["params"] == {"user": "root", "password": "root"}
    assert calls[3][1]["params"] == {"value": 7}


@pytest.mark.asyncio
async def test_surreal_client_transaction_uses_transaction_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_txn: object | None = None
    commit_txn: object | None = None
    transaction_id = uuid4()

    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            nonlocal query_txn, commit_txn
            _ = process, bypass
            method = message.method
            kwargs = message.kwargs

            if method is RequestMethod.BEGIN:
                return {"result": str(transaction_id)}

            if method is RequestMethod.QUERY:
                query_txn = kwargs.get("txn")
                return {"result": [{"status": "OK", "result": []}]}

            if method is RequestMethod.COMMIT:
                commit_txn = kwargs.get("txn")
                return {"result": None}

            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    async with SurrealClient(
        url="ws://example.test",
        namespace="ns",
        database="db",
    ) as client:
        async with client.prepare_session() as session:
            async with session.transaction() as transaction_session:
                await transaction_session.execute("RETURN [];")

    assert query_txn == transaction_id
    assert commit_txn == transaction_id


@pytest.mark.asyncio
async def test_surreal_session_transaction_is_unavailable_for_embedded_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeEmbeddedConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            _ = process, bypass, message
            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surrealdb, "AsyncEmbeddedSurrealConnection", _FakeEmbeddedConnection)

    async with SurrealClient(
        url="mem://",
        namespace="test_surreal_transactions",
        database="embedded_transaction_api",
    ) as client:
        async with client.prepare_session() as session:
            with pytest.raises(
                SurrealException,
                match="Embedded SurrealDB connections do not support client-side transactions",
            ):
                session.transaction()


@pytest.mark.asyncio
async def test_surreal_embedded_execute_supports_inline_sql_transactions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeEmbeddedConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            _ = process, bypass
            if message.method is RequestMethod.QUERY and "BEGIN TRANSACTION;" in str(
                message.kwargs.get("query", "")
            ):
                detail: str = "Transactions are not supported for embedded connection in this mode"
                return {
                    "result": [
                        {
                            "status": "ERR",
                            "detail": detail,
                        }
                    ]
                }
            return {"result": [{"status": "OK", "result": []}]}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surrealdb, "AsyncEmbeddedSurrealConnection", _FakeEmbeddedConnection)

    async with SurrealClient(
        url="mem://",
        namespace="test_surreal_transactions",
        database="embedded_inline_transactions",
    ) as client:
        async with client.prepare_session() as session:
            with pytest.raises(SurrealException):
                await session.execute(
                    "BEGIN TRANSACTION;"
                    " CREATE item:rolled_back CONTENT { value: 1 };"
                    " CANCEL TRANSACTION;"
                )


@pytest.mark.asyncio
async def test_surreal_session_create_and_delete_use_surreal_record_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[RequestMethod, dict[str, object]]] = []

    class _FakeEmbeddedConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            _ = process, bypass
            calls.append((message.method, message.kwargs))
            return {"result": [{"status": "OK", "result": []}]}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surrealdb, "AsyncEmbeddedSurrealConnection", _FakeEmbeddedConnection)

    async with SurrealClient(
        url="mem://",
        namespace="test_surreal_transactions",
        database="embedded_record_ids",
    ) as client:
        async with client.prepare_session() as session:
            assert await session.create(_SurrealTransactionItem(value=3), identifier="created") == (
                "created"
            )
            await session.delete(_SurrealTransactionItem, "created")

    query_calls: list[dict[str, object]] = [
        kwargs for method, kwargs in calls if method is RequestMethod.QUERY
    ]
    assert len(query_calls) == 2
    assert str(query_calls[0]["params"]["_record"]) == "_SurrealTransactionItem:created"
    assert str(query_calls[1]["params"]["_record"]) == "_SurrealTransactionItem:created"


@pytest.mark.parametrize(
    "response",
    (
        pytest.param(lambda identifier: {"result": str(identifier)}, id="string"),
        pytest.param(lambda identifier: {"result": identifier}, id="uuid"),
        pytest.param(lambda identifier: {"result": [str(identifier)]}, id="list"),
        pytest.param(lambda identifier: {"result": {"id": str(identifier)}}, id="id_field"),
        pytest.param(lambda identifier: {"result": {"txn": identifier}}, id="txn_field"),
    ),
)
@pytest.mark.asyncio
async def test_surreal_client_transaction_accepts_supported_identifier_shapes(
    monkeypatch: pytest.MonkeyPatch,
    response: Callable[[UUID], dict[str, object]],
) -> None:
    """Regression test: the server may report the transaction identifier as a bare
    value, wrapped within a single element list or keyed within an object - the SDK's
    own `begin()` accepts all of those shapes.
    """
    commit_txn: object | None = None
    transaction_id = uuid4()

    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            nonlocal commit_txn
            _ = process, bypass
            method = message.method

            if method is RequestMethod.BEGIN:
                return response(transaction_id)

            if method is RequestMethod.QUERY:
                return {"result": [{"status": "OK", "result": []}]}

            if method is RequestMethod.COMMIT:
                commit_txn = message.kwargs.get("txn")
                return {"result": None}

            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    async with SurrealClient(
        url="ws://example.test",
        namespace="ns",
        database="db",
    ) as client:
        async with client.prepare_session() as session:
            async with session.transaction() as transaction_session:
                await transaction_session.execute("RETURN [];")

    assert commit_txn == transaction_id


@pytest.mark.asyncio
async def test_surreal_transaction_cancel_failure_keeps_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[RequestMethod] = []

    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(
            self,
            message: object,
            process: str,
            bypass: bool = False,
        ) -> dict[str, object]:
            _ = process, bypass
            calls.append(message.method)
            if message.method is RequestMethod.BEGIN:
                return {"result": str(uuid4())}

            if message.method in (RequestMethod.CANCEL, RequestMethod.DETACH):
                raise RuntimeError("cleanup failed")

            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    class _BodyError(Exception):
        pass

    async with SurrealClient(url="ws://example.test", namespace="ns", database="db") as client:
        with pytest.raises(_BodyError):
            async with client.prepare_session() as session:
                async with session.transaction():
                    raise _BodyError()

    assert RequestMethod.CANCEL in calls
    assert RequestMethod.DETACH in calls


@pytest.mark.asyncio
async def test_surreal_recursive_session_acquiring_raises_surreal_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from haiway import ctx

    from draive.surreal.state import Surreal

    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(self, message: object, process: str, bypass: bool = False) -> object:
            _ = message, process, bypass
            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    async with SurrealClient(url="ws://example.test", namespace="ns", database="db") as surreal:
        async with ctx.scope("test", surreal):
            async with Surreal.prepare_session() as session:
                async with ctx.scope("bound", session):
                    with pytest.raises(SurrealException, match="Recursive"):
                        Surreal.prepare_session()


@pytest.mark.asyncio
async def test_surreal_undecodable_response_value_raises_surreal_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeConnection:
        def __init__(self, url: str) -> None:
            self.url = url

        async def connect(self, url: str | None = None) -> None:
            self.url = url or self.url

        async def _send(self, message: object, process: str, bypass: bool = False) -> object:
            _ = process, bypass
            if message.method is RequestMethod.QUERY:  # pyright: ignore[reportAttributeAccessIssue]
                # a bare scalar statement result cannot be turned into an object row
                return {"result": [{"status": "OK", "result": [object()]}]}

            return {"result": None}

        async def close(self) -> None:
            return None

    monkeypatch.setattr(surreal_connection, "AsyncWsSurrealConnection", _FakeConnection)

    async with SurrealClient(url="ws://example.test", namespace="ns", database="db") as client:
        async with client.prepare_session() as session:
            with pytest.raises(SurrealException):
                await session.execute("RETURN 1;")


class _TransactionBodyError(Exception):
    pass


def _recording_session_contexts(
    events: list[tuple[str, BaseException | None]],
    *,
    transaction_enter_error: BaseException | None = None,
) -> tuple[SurrealSession, SurrealSessionPreparing]:
    async def execute(
        statement: str,
        /,
        *,
        variables: Mapping[str, SurrealValue],
    ) -> Sequence[SurrealObject]:
        _ = statement, variables
        return ()

    class _TransactionContext:
        async def __aenter__(self) -> SurrealSession:
            if transaction_enter_error is not None:
                raise transaction_enter_error

            return SurrealSession(
                statement_executing=execute,
                transaction_preparing=lambda: pytest.fail("unexpected nested transaction"),
            )

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            _ = exc_type, exc_tb
            events.append(("transaction-exit", exc_val))

    session = SurrealSession(
        statement_executing=execute,
        transaction_preparing=_TransactionContext,
    )

    class _SessionContext:
        async def __aenter__(self) -> SurrealSession:
            return session

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            _ = exc_type, exc_tb
            events.append(("session-exit", exc_val))

    def session_preparing(
        namespace: str | None,
        database: str | None,
        user: str | None,
        password: str | None,
        access: str | None,
    ) -> SurrealSessionContext:
        _ = namespace, database, user, password, access
        return _SessionContext()

    return session, session_preparing


@pytest.mark.asyncio
@pytest.mark.parametrize("within_active_session", [False, True])
async def test_surreal_transaction_passes_block_error_to_transaction_and_session_exit(
    within_active_session: bool,
) -> None:
    events: list[tuple[str, BaseException | None]] = []
    session, session_preparing = _recording_session_contexts(events)
    error = _TransactionBodyError()

    async with ctx.scope("test", Surreal(session_preparing=session_preparing)):
        async with ctx.scope("bound", session if within_active_session else None):
            with pytest.raises(_TransactionBodyError) as raised:
                async with Surreal.transaction():
                    raise error

    assert raised.value is error
    if within_active_session:
        # the active session is owned by the outer scope and stays open
        assert events == [("transaction-exit", error)]

    else:
        assert events == [("transaction-exit", error), ("session-exit", error)]


@pytest.mark.asyncio
async def test_surreal_transaction_enter_failure_closes_prepared_session() -> None:
    events: list[tuple[str, BaseException | None]] = []
    error = SurrealException("begin failed")
    _, session_preparing = _recording_session_contexts(
        events,
        transaction_enter_error=error,
    )

    async with ctx.scope("test", Surreal(session_preparing=session_preparing)):
        with pytest.raises(SurrealException) as raised:
            async with Surreal.transaction():
                pytest.fail("the block must not run")

    assert raised.value is error
    assert events == [("session-exit", error)]


@pytest.mark.asyncio
@pytest.mark.parametrize("within_active_session", [False, True])
async def test_surreal_transaction_rolls_back_when_scope_exit_fails(
    within_active_session: bool,
) -> None:
    events: list[tuple[str, BaseException | None]] = []
    session, session_preparing = _recording_session_contexts(events)
    error = _TransactionBodyError()

    async def failing_task() -> None:
        raise error

    async with ctx.scope("test", Surreal(session_preparing=session_preparing)):
        async with ctx.scope("bound", session if within_active_session else None):
            with pytest.raises(_TransactionBodyError) as raised:
                async with Surreal.transaction():
                    # the block completes, the transaction scope exit fails on the task
                    ctx.spawn(failing_task)

    assert raised.value is error
    if within_active_session:
        assert events == [("transaction-exit", error)]

    else:
        assert events == [("transaction-exit", error), ("session-exit", error)]
