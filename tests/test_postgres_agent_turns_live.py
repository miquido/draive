"""Agents using the Postgres memory on a live server, interrupted turns included."""

from asyncio import Barrier
from collections.abc import AsyncGenerator, MutableSequence, Sequence
from os import environ
from uuid import UUID

import asyncpg
import pytest
import pytest_asyncio
from haiway import ctx, retry
from haiway.postgres import Postgres, PostgresConnectionPool

from draive.agents import AgentIdentity, AgentMemory
from draive.models import ModelContext, ModelInput, ModelToolResponse
from draive.models._context import interruption_response
from draive.postgres import PostgresAgentMemory
from draive.tools import tool
from tests._agent_memory import requesting, thread_of
from tests._agent_turns import (
    MemoryFactory,
    ScriptedModel,
    agent_with,
    answer,
    assert_mutual_delegation_ends,
    collected,
    element,
    history,
    message,
    request,
    text,
)
from tests._postgres_live import (
    Database,
    database_scope,
    migrate,
    temporary_database,
    worker,
)
from tests.test_agent_interruptions import (
    no_corrections,
    test_acceptance_ends_with_the_next_answer,
    test_acceptance_is_recorded_ahead_of_the_reply,
    test_acceptance_is_recorded_once_and_only_when_needed,
    test_acceptance_which_is_not_recorded,
    test_accepted_direct_output_is_never_withheld,
    test_all_messages_of_a_rejected_request_are_dropped,
    test_another_message_closes_unfinished_work,
    test_background_messages_queued_together_take_one_turn,
    test_background_start_after_a_rejection,
    test_background_start_after_a_turn_ended_ahead_of_its_completion,
    test_background_start_doing_nothing_leaves_the_queue,
    test_background_start_waiting_for_the_turn_with_its_message,
    test_calls_within_a_background_turn_are_not_started_ones,
    test_cancelled_while_an_acceptance_is_recorded,
    test_closed_after_the_last_response,
    test_closed_while_a_tool_streams,
    test_closing_work_on_sent_messages_only,
    test_direct_output_accepted_in_its_turn_is_not_withheld,
    test_direct_output_is_not_withheld_after,
    test_direct_output_is_withheld_after_another_failure,
    test_interrupted_before_finish,
    test_interrupted_before_the_direct_output,
    test_interrupted_before_the_tools_start,
    test_interrupted_between_rounds,
    test_interrupted_call_is_not_reported_as_finished,
    test_interrupted_while_a_response_is_recorded,
    test_interrupted_while_the_model_streams,
    test_interrupted_while_tools_run,
    test_interrupted_while_waiting_for_the_turn,
    test_new_message_closes_other_work,
    test_queued_messages_stay_queued,
    test_random_turns_lose_and_repeat_nothing,
    test_refused_direct_output_is_retried_unchanged,
    test_refused_direct_output_is_withheld,
    test_refused_direct_output_is_withheld_by_discarding,
    test_rejected_message_failing_otherwise_is_not_dropped,
    test_rejected_message_is_dropped_by_another,
    test_rejected_message_is_retried,
    test_rejected_results_are_discarded,
    test_rejected_results_are_retried_unchanged,
    test_rejected_results_are_withheld,
    test_rejected_work_with_anything_done_is_closed,
    test_rejection_outlasts_a_refused_message,
    test_repeating_an_answered_message_withholds_nothing,
    test_resuming_after_a_background_turn_from_within_it,
    test_sent_message_rejected_after_an_answer,
    test_withheld_direct_output_is_not_edited_again,
)
from tests.test_agent_sending_tool import (
    test_agents_sending_to_each_other_in_parallel_end,
    test_busy_receiver_answers_in_its_running_turn,
    test_cancelled_outer_scope_ends_the_receiver,
    test_chain_of_started_turns_is_limited,
    test_failure_of_messages_sent_together_is_not_retried,
    test_failure_of_the_receiver_is_logged_only,
    test_idle_receiver_works_after_the_sender_has_ended,
    test_interrupted_call_is_reported_and_delivered_once,
    test_message_sent_while_the_receiver_ends,
    test_nested_sender_does_not_hold_its_caller,
    test_started_receiver_can_ask_the_sender,
    test_started_receiver_drops_a_rejected_message,
)

# these run here with the memories defined below
__all__ = (
    "no_corrections",
    "test_acceptance_ends_with_the_next_answer",
    "test_acceptance_is_recorded_ahead_of_the_reply",
    "test_acceptance_is_recorded_once_and_only_when_needed",
    "test_acceptance_which_is_not_recorded",
    "test_accepted_direct_output_is_never_withheld",
    "test_agents_sending_to_each_other_in_parallel_end",
    "test_all_messages_of_a_rejected_request_are_dropped",
    "test_another_message_closes_unfinished_work",
    "test_background_messages_queued_together_take_one_turn",
    "test_background_start_after_a_rejection",
    "test_background_start_after_a_turn_ended_ahead_of_its_completion",
    "test_background_start_doing_nothing_leaves_the_queue",
    "test_background_start_waiting_for_the_turn_with_its_message",
    "test_busy_receiver_answers_in_its_running_turn",
    "test_calls_within_a_background_turn_are_not_started_ones",
    "test_cancelled_outer_scope_ends_the_receiver",
    "test_cancelled_while_an_acceptance_is_recorded",
    "test_chain_of_started_turns_is_limited",
    "test_closed_after_the_last_response",
    "test_closed_while_a_tool_streams",
    "test_closing_work_on_sent_messages_only",
    "test_direct_output_accepted_in_its_turn_is_not_withheld",
    "test_direct_output_is_not_withheld_after",
    "test_direct_output_is_withheld_after_another_failure",
    "test_failure_of_messages_sent_together_is_not_retried",
    "test_failure_of_the_receiver_is_logged_only",
    "test_idle_receiver_works_after_the_sender_has_ended",
    "test_interrupted_before_finish",
    "test_interrupted_before_the_direct_output",
    "test_interrupted_before_the_tools_start",
    "test_interrupted_between_rounds",
    "test_interrupted_call_is_not_reported_as_finished",
    "test_interrupted_call_is_reported_and_delivered_once",
    "test_interrupted_while_a_response_is_recorded",
    "test_interrupted_while_the_model_streams",
    "test_interrupted_while_tools_run",
    "test_interrupted_while_waiting_for_the_turn",
    "test_message_sent_while_the_receiver_ends",
    "test_nested_sender_does_not_hold_its_caller",
    "test_new_message_closes_other_work",
    "test_queued_messages_stay_queued",
    "test_random_turns_lose_and_repeat_nothing",
    "test_refused_direct_output_is_retried_unchanged",
    "test_refused_direct_output_is_withheld",
    "test_refused_direct_output_is_withheld_by_discarding",
    "test_rejected_message_failing_otherwise_is_not_dropped",
    "test_rejected_message_is_dropped_by_another",
    "test_rejected_message_is_retried",
    "test_rejected_results_are_discarded",
    "test_rejected_results_are_retried_unchanged",
    "test_rejected_results_are_withheld",
    "test_rejected_work_with_anything_done_is_closed",
    "test_rejection_outlasts_a_refused_message",
    "test_repeating_an_answered_message_withholds_nothing",
    "test_resuming_after_a_background_turn_from_within_it",
    "test_sent_message_rejected_after_an_answer",
    "test_started_receiver_can_ask_the_sender",
    "test_started_receiver_drops_a_rejected_message",
    "test_withheld_direct_output_is_not_edited_again",
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        environ.get("DRAIVE_POSTGRES_SMOKE") != "1" or not environ.get("DRAIVE_POSTGRES_DSN"),
        reason="requires DRAIVE_POSTGRES_SMOKE=1 and a server at DRAIVE_POSTGRES_DSN",
    ),
]


@pytest_asyncio.fixture
async def database() -> AsyncGenerator[Database]:
    async with temporary_database(Database(environ["DRAIVE_POSTGRES_DSN"])) as database:
        async with database_scope(database):
            await migrate()

        yield database


@pytest_asyncio.fixture
async def connection(database: Database) -> AsyncGenerator[asyncpg.Connection]:
    """A connection of its own, to look at the database from the outside."""
    connection = await asyncpg.connect(database.dsn)
    try:
        yield connection

    finally:
        await connection.close(timeout=5)


@pytest_asyncio.fixture(params=["same", "restarted"])
async def memories(
    request: pytest.FixtureRequest,
    database: Database,
) -> AsyncGenerator[MemoryFactory]:
    """Memories of one database, "restarted" gives a new instance as another process has."""
    if (
        request.param == "restarted"
        and request.function is test_interrupted_while_waiting_for_the_turn
    ):
        pytest.skip("turns are exclusive within one memory instance")

    async with PostgresConnectionPool.of(database.dsn, connection_limit=4) as postgres:

        def instance() -> AgentMemory:
            return PostgresAgentMemory.instance(turn_timeout=60).with_ctx(postgres)

        memory: AgentMemory = instance()
        yield instance if request.param == "restarted" else lambda: memory


async def _pending(connection: asyncpg.Connection, thread: UUID) -> Sequence[str]:
    return [
        row["kind"]
        for row in await connection.fetch(
            "SELECT kind FROM agent_memory_pending WHERE thread_id = $1 ORDER BY position",
            thread,
        )
    ]


@pytest.mark.parametrize("bound", [False, True])
async def test_tools_ending_together_record_on_one_connection(
    database: Database,
    connection: asyncpg.Connection,
    bound: bool,
) -> None:
    question = message("question", thread_of().identifier)
    ending = Barrier(2)
    started: MutableSequence[Sequence[str]] = []

    @tool
    async def lookup(key: str) -> str:
        await ending.wait()  # both run before any is recorded
        if key == "a":
            started.append(await _pending(connection, question.thread))

        await ending.wait()
        return key

    async def check() -> None:  # the turn is still running
        assert await _pending(connection, question.thread) == [
            "input",
            "output",
            "response",
            "response",
        ]

    model = ScriptedModel(
        (request("a", "lookup", key="a"), request("b", "lookup", key="b")),
        (check, text("answer")),
    )
    async with database_scope(database, connections=1):
        agent = agent_with(PostgresAgentMemory.instance(), lookup)
        with ctx.updating(model.state):
            if bound:
                async with Postgres.acquire_connection() as acquired:
                    with ctx.updating(acquired):
                        assert await collected(agent.respond(question)) == "answer"

            else:
                assert await collected(agent.respond(question)) == "answer"

    assert started == [["input", "output"]]
    assert await _pending(connection, question.thread) == []


# an agent of this process continues the turn of a killed one
@pytest.mark.parametrize("rerun", [False, True])
async def test_agent_continues_a_turn_killed_while_its_tool_ran(
    database: Database,
    rerun: bool,
) -> None:
    calls: MutableSequence[str] = []

    async def repeated() -> str:
        calls.append("tool")
        return "done"

    continued = tool(name="tool")(retry(repeated) if rerun else repeated)

    thread = thread_of()
    async with worker(database, thread, "tool", "m") as process:
        assert process.stdout is not None
        assert await process.stdout.readline() == b"stopped\n"
        process.kill()
        assert await process.wait() == -9

    model = ScriptedModel((text("answer"),))
    async with database_scope(database):
        with ctx.updating(model.state):
            agent = agent_with(
                PostgresAgentMemory.instance(),
                continued,
                identity=AgentIdentity.of(uri=thread.agent_uri, name="agent"),
            )
            assert await collected(agent.resume(thread=thread.identifier)) == "answer"

    requested = requesting("a")
    (first, *rest) = model.contexts[0]
    assert first.content.to_str() == "m"
    assert calls == (["tool"] if rerun else [])
    assert rest == [
        requested,
        ModelInput.of(
            ModelToolResponse.of("a", tool="tool", content="done")
            if rerun
            else interruption_response(requested.tool_requests[0])
        ),
    ]


# killed right before and after the commit of finish
@pytest.mark.parametrize("step", ["commit", "committed"])
async def test_agent_continues_a_turn_killed_inside_finish(
    database: Database,
    connection: asyncpg.Connection,
    step: str,
) -> None:
    thread = thread_of()
    async with worker(database, thread, "finish", step) as process:
        assert process.stdout is not None
        assert await process.stdout.readline() == b"stopped\n"
        process.kill()
        assert await process.wait() == -9

    following = message("following", thread.identifier)
    model = ScriptedModel((text("next"),))
    async with database_scope(database):
        with ctx.updating(model.state):
            memory = PostgresAgentMemory.instance()
            agent = agent_with(
                memory,
                identity=AgentIdentity.of(uri=thread.agent_uri, name="agent"),
            )
            assert await collected(agent.resume(thread=thread.identifier)) == ""
            assert model.contexts == []
            assert await _pending(connection, thread.identifier) == []

            assert await collected(agent.respond(following)) == "next"
            final: ModelContext = await history(memory, thread.identifier, uri=thread.agent_uri)

    assert [part.content.to_str() for part in final] == ["m", "answer", "following", "next"]
    assert final[2:] == (element(following), answer("next"))


async def test_agents_delegating_to_each_other_end(database: Database) -> None:
    async with PostgresConnectionPool.of(database.dsn, connection_limit=4) as postgres:
        memory = PostgresAgentMemory.instance(turn_timeout=None).with_ctx(postgres)
        async with ctx.scope("test"):
            await assert_mutual_delegation_ends(memory)
