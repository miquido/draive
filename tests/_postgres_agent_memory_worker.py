import json
import sys
from asyncio import Event, run
from os import environ
from uuid import UUID

from haiway import ctx
from haiway.postgres import Postgres, PostgresConnectionPool

from draive.agents import AgentThread
from draive.postgres import PostgresAgentMemory
from tests._agent_memory import message, output, requesting
from tests._postgres_live import observed

# A separate process working on a thread, run as a module by the live tests:
#   send <text>      queues a message
#   begin            starts a turn without a message and prints the texts of its context
#   tool <text>      a turn answering the message, stopped while its tool runs
#   finish <step>    a turn answering "m", stopped inside finish before the given step
# A stopped one prints "stopped" and waits to be killed.


async def _stopped() -> None:
    print("stopped", flush=True)
    await Event().wait()


async def _main(
    identifier: str,
    action: str,
    *arguments: str,
) -> None:
    pool = PostgresConnectionPool.of(environ["DRAIVE_POSTGRES_DSN"], connection_limit=1)
    async with ctx.scope("worker", disposables=(pool,)):
        memory = PostgresAgentMemory.instance()
        thread = AgentThread(identifier=UUID(identifier), agent_uri="agent://agent")
        match action:
            case "send":
                await memory.enqueue(thread, message(arguments[0]))

            case "begin":
                context = await memory.begin(thread, None)
                print(json.dumps([element.content.to_str() for element in context]))

            case "tool":
                await memory.begin(thread, message(arguments[0]))
                await memory.record(thread, requesting("a"))
                await _stopped()

            case "finish":
                context = await memory.begin(thread, message("m"))
                await memory.record(thread, output("answer"))
                locked: bool = False

                async def observing(step: str) -> None:
                    nonlocal locked
                    if step == arguments[0] or (locked and arguments[0] == "locked"):
                        await _stopped()

                    locked = "pg_advisory_xact_lock" in step

                with ctx.updating(observed(ctx.state(Postgres), observing)):
                    await memory.finish(thread, (*context, output("answer")))

            case other:
                raise ValueError(f"Unknown action: {other}")


if __name__ == "__main__":
    run(_main(*sys.argv[1:]))
