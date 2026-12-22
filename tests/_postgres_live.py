import sys
from asyncio import create_subprocess_exec, sleep, timeout
from asyncio.subprocess import PIPE, Process
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from os import environ
from types import TracebackType
from typing import final
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import asyncpg
from haiway import Meta, ctx
from haiway.postgres import (
    Postgres,
    PostgresConnection,
    PostgresConnectionPool,
    PostgresRow,
    PostgresTransactionIsolation,
    PostgresValue,
)
from haiway.postgres.types import PostgresConnectionContext, PostgresTransactionContext

from draive.agents import AgentThread
from draive.models import (
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, TextContent
from draive.postgres import PostgresAgentMemory

__all__ = (
    "Database",
    "database_scope",
    "direct_output",
    "message",
    "migrate",
    "observed",
    "output",
    "requesting",
    "response",
    "temporary_database",
    "thread_of",
    "until_blocked",
    "worker",
)

# told each step of an operation right before it: "acquire", "begin", the statement, "commit",
# and "committed" right after the commit
type StepObserving = Callable[[str], Awaitable[None]]


@final
@dataclass(frozen=True)
class Database:
    dsn: str = field(repr=False)  # holds a password, pytest prints arguments of failed tests


@asynccontextmanager
async def temporary_database(server: Database) -> AsyncGenerator[Database]:
    """Create an empty database on the server, dropped on exit."""
    name: str = f"draive_test_{uuid4().hex}"
    admin = await asyncpg.connect(server.dsn)
    try:
        await admin.execute(f"CREATE DATABASE {name}")
        try:
            yield Database(urlsplit(server.dsn)._replace(path=f"/{name}").geturl())

        finally:
            await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")

    finally:
        await admin.close()


def database_scope(
    database: Database,
    *,
    connections: int = 4,
    acquire_timeout: float = 30,
) -> AbstractAsyncContextManager[object]:
    return ctx.scope(
        "live",
        disposables=(
            PostgresConnectionPool.of(
                database.dsn,
                connection_limit=connections,
                acquire_timeout=acquire_timeout,
            ),
        ),
    )


async def migrate() -> None:
    async with Postgres.acquire_connection() as connection:
        with ctx.updating(connection):
            await PostgresAgentMemory.migrate()


@asynccontextmanager
async def worker(
    database: Database,
    thread: AgentThread,
    *arguments: str,
) -> AsyncGenerator[Process]:
    process = await create_subprocess_exec(
        sys.executable,
        "-m",
        "tests._postgres_agent_memory_worker",
        str(thread.identifier),
        *arguments,
        stdout=PIPE,
        env={**environ, "DRAIVE_POSTGRES_DSN": database.dsn},
    )
    try:
        async with timeout(60):
            yield process

    finally:
        if process.returncode is None:
            process.kill()

        await process.wait()


async def until_blocked(
    connection: asyncpg.Connection,
    count: int = 1,
) -> None:
    """Wait until the given number of sessions of the database waits for a lock."""
    async with timeout(10):
        while (
            await connection.fetchval(
                "SELECT COUNT(*) FROM pg_stat_activity"
                " WHERE datname = current_database() AND wait_event_type = 'Lock'"
            )
            != count
        ):
            await sleep(0.002)


def observed(
    postgres: Postgres,
    observing: StepObserving,
) -> Postgres:
    """The same database telling each step before it is made, or failing when observing fails."""

    def acquiring() -> PostgresConnectionContext:
        return _ObservedConnection(postgres.acquire_connection(), observing)

    return Postgres(connection_acquiring=acquiring)


@final
class _ObservedConnection:
    def __init__(
        self,
        context: PostgresConnectionContext,
        observing: StepObserving,
    ) -> None:
        self._context = context
        self._observing = observing

    async def __aenter__(self) -> PostgresConnection:
        await self._observing("acquire")
        connection: PostgresConnection = await self._context.__aenter__()

        async def fetch(
            statement: str,
            /,
            *args: PostgresValue,
        ) -> Sequence[PostgresRow]:
            await self._observing(statement)
            return await connection.fetch(statement, *args)

        async def execute(
            statement: str,
            /,
            *args: PostgresValue,
        ) -> str:
            await self._observing(statement)
            return await connection.execute(statement, *args)

        def transaction(
            *,
            isolation: PostgresTransactionIsolation | None = None,
            readonly: bool = False,
            deferrable: bool = False,
        ) -> PostgresTransactionContext:
            return _ObservedTransaction(
                connection.transaction(
                    isolation=isolation,
                    readonly=readonly,
                    deferrable=deferrable,
                ),
                self._observing,
            )

        return PostgresConnection(
            statement_fetching=fetch,
            statement_executing=execute,
            transaction_preparing=transaction,
        )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self._context.__aexit__(exc_type, exc_val, exc_tb)


@final
class _ObservedTransaction:
    def __init__(
        self,
        context: PostgresTransactionContext,
        observing: StepObserving,
    ) -> None:
        self._context = context
        self._observing = observing

    async def __aenter__(self) -> None:
        await self._observing("begin")
        await self._context.__aenter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_val is not None:
            await self._context.__aexit__(exc_type, exc_val, exc_tb)
            return

        try:
            await self._observing("commit")

        except BaseException as exc:
            await self._context.__aexit__(type(exc), exc, exc.__traceback__)
            raise

        await self._context.__aexit__(None, None, None)
        await self._observing("committed")


def thread_of(
    of: AgentThread | None = None,
    /,
    *,
    agent_uri: str = "agent://agent",
) -> AgentThread:
    """A new execution on the given thread or on a new one."""
    return AgentThread(
        identifier=of.identifier if of is not None else uuid4(),
        agent_uri=of.agent_uri if of is not None else agent_uri,
    )


def message(
    text: str,
    identifier: UUID | None = None,
) -> ModelInput:
    return ModelInput.of(
        MultimodalContent.of(text),
        meta=Meta.empty.with_identifier(identifier if identifier is not None else uuid4()),
    )


def output(text: str) -> ModelOutput:
    return ModelOutput.of(MultimodalContent.of(text))


def requesting(*identifiers: str) -> ModelOutput:
    return ModelOutput.of(
        *(ModelToolRequest.of(identifier, tool="tool") for identifier in identifiers)
    )


def response(identifier: str) -> ModelToolResponse:
    return ModelToolResponse.of(
        identifier,
        tool="tool",
        content=f"result of {identifier}",
    )


def direct_output(identifier: str) -> ModelOutput:
    return ModelOutput.of(
        MultimodalContent.of(
            TextContent.of(f"output of {identifier}", meta={"request": identifier}),
        )
    )
