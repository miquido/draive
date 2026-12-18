import asyncio
import contextvars
import hmac
import secrets
import socket
from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from typing import Any, Final, cast, final

import h11
from haiway import (
    InMemoryJobsStore,
    Job,
    Jobs,
    JobsMissing,
    JobSummary,
    Missing,
    Paginated,
    Pagination,
    State,
    ctx,
)
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from uvicorn import Config, Server
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.server import ServerState

from draive.claude.exceptions import ClaudeCodeUnavailable
from draive.claude.tools import TOOLS_SERVER_KEY
from draive.mcp.server import MCPServer
from draive.mcp.tasks.types import MCPServerTasks, MCPTasksJobs, MCPTaskToolsJobs
from draive.mcp.types import MCPServerAuthorization
from draive.skills import Skill
from draive.tools import Toolbox
from draive.utils._tasks import completed

__all__ = ("bridged",)

# loopback only, every local process can reach the port - the token is what guards it
_HOST: Final[str] = "127.0.0.1"
_PATH: Final[str] = "/mcp"
# seconds from the headers of a request to the end of its body, which Claude Code sends at once
# over loopback - a body left unfinished would hold its connection and memory, a tool call
# itself is not bounded by it
_BODY_DEADLINE: Final[float] = 10.0
# seconds a connection may wait for the headers of its next request, which Claude Code sends at
# once - uvicorn ends a kept-alive connection idle after 5 s, but not one sending nothing at all
# or headers a byte at a time, which would otherwise hold its connection open for good
_HEADER_DEADLINE: Final[float] = 10.0
# tasks of the run listed at once when it ends, a page of the jobs query
_TASKS_PAGE: Final[int] = 100


@final
class _ClaudeCodeBridgePrincipal(State):
    """The Claude Code of the run, the only client the token of its bridge admits."""


@asynccontextmanager
async def bridged(
    toolbox: Toolbox,
    skills: Sequence[Skill],
    token: str,
    /,
    *,
    grace: float,
) -> AsyncGenerator[str]:
    """Serve tools and skills over HTTP on loopback until the context exits, yielding the URL."""
    expected: bytes = token.encode()

    async def authorizing(candidate: str) -> State | None:
        # in constant time, the token is not to be guessed a character at a time
        if hmac.compare_digest(candidate.encode(), expected):
            return _ClaudeCodeBridgePrincipal()

        return None

    server: MCPServer = MCPServer(
        name=TOOLS_SERVER_KEY,
        tools=toolbox,
        skills=skills,
        # a new key per run, the task IDs of a run are refused by every other (TDS-003 D-28)
        tasks=MCPServerTasks(key=secrets.token_bytes(32)),
        authorization=MCPServerAuthorization(
            authorizing=authorizing,
            principal=_ClaudeCodeBridgePrincipal,
        ),
    )
    async with AsyncExitStack() as entered:
        serving: State
        try:
            # entered here and not in the host, whose start is not interrupted, so that
            # cancellation and the budget of the run reach the loaders of the skills
            serving = await entered.enter_async_context(server)

        except Exception as exc:
            raise ClaudeCodeUnavailable(
                "the draive tools server of Claude Code failed to prepare its skills"
            ) from exc

        listening: asyncio.Future[_BridgeServer] = asyncio.get_running_loop().create_future()
        # the host is built within a copy of the context entering the bridge, the one of the agent
        host: asyncio.Task[None] = asyncio.create_task(
            _hosted(server, serving, listening, grace=grace),
            context=contextvars.copy_context(),
        )
        listener: _BridgeServer = await _started(host, listening)
        try:
            yield f"http://{_HOST}:{listener.port}{_PATH}"

        finally:
            # uvicorn closes the listener, waits for the calls in flight and the task runs at most
            # the grace and cancels the calls left, then the jobs runtime is exited, cancelling
            # the task runs left, the server after it
            listener.should_exit = True
            await completed(host)


async def _started(
    host: asyncio.Task[None],
    listening: asyncio.Future[_BridgeServer],
    /,
) -> _BridgeServer:
    # the start is short and never interrupted midway - a startup of uvicorn cancelled after it
    # created its listener would leave the listener behind, a cancellation is raised once the
    # host stopped again
    cancelled: bool = False
    while not (listening.done() or host.done()):
        try:
            await asyncio.wait((host, listening), return_when=asyncio.FIRST_COMPLETED)

        except asyncio.CancelledError:
            cancelled = True

    if listening.done():
        listener: _BridgeServer = listening.result()
        if cancelled:
            listener.should_exit = True
            await completed(host)
            raise asyncio.CancelledError

        return listener

    failure: BaseException | None = None if host.cancelled() else host.exception()
    if cancelled:
        if failure is not None:  # the message can carry anything, the type only
            ctx.log_error(f"Claude Code tools server failed with {type(failure).__name__}")

        raise asyncio.CancelledError

    raise ClaudeCodeUnavailable("the draive tools server of Claude Code failed to start") from (
        failure
    )


async def _hosted(
    server: MCPServer,
    serving: State,
    listening: asyncio.Future[_BridgeServer],
    /,
    *,
    grace: float,
) -> None:
    try:
        with ctx.updating(serving):
            # the tools see the jobs runtime of the agent, the runtime of the bridge holds its
            # tasks: calls see none when the agent has none, while task runs then see the
            # bridge's, as haiway binds no absence of a runtime
            application: contextvars.Context = contextvars.copy_context()
            tools_jobs: MCPTaskToolsJobs | None
            try:
                tools_jobs = MCPTaskToolsJobs(binding=Jobs.binding())

            except JobsMissing:
                tools_jobs = None

            with ctx.updating(tools_jobs):  # in the context its task runs are copied from
                async with Jobs.scope(store=InMemoryJobsStore()):
                    # closed by the shutdown of uvicorn, here on every other exit
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
                        bound.bind((_HOST, 0))
                        await _BridgeServer(
                            _BridgeConfig(
                                _BridgeApplication(
                                    server.endpoint,
                                    application,
                                    MCPTasksJobs(binding=Jobs.binding()),
                                ),
                                http=_BridgeProtocol,
                                # an upgraded connection would leave the deadlines
                                ws="none",
                                log_config=None,
                                access_log=False,
                                lifespan="off",
                                # annotated as int, read only by asyncio.timeout - which
                                # takes the float (uvicorn/server.py:296, 0.56)
                                timeout_graceful_shutdown=cast(int, grace),
                            ),
                            listening=listening,
                            port=bound.getsockname()[1],
                        ).serve(sockets=[bound])

    # uvicorn exits the process on some failures of its startup, which is to end the run only -
    # out of a task asyncio would raise it out of the event loop
    except SystemExit as exc:
        raise RuntimeError(f"uvicorn exited with {exc.code}") from exc


@final
class _BridgeConfig(Config):
    """uvicorn configuration leaving the logging of the process to the application."""

    def configure_logging(self) -> None:
        pass  # uvicorn would name a level and change the `uvicorn.access` logger of the process


@final
class _BridgeProtocol(H11Protocol):
    """HTTP of uvicorn writing no access records, closing connections slow to send a request.

    uvicorn writes them whenever the `uvicorn.access` logger has handlers, its ancestors' among
    them, which only its own logging configuration turns off.
    """

    def __init__(
        self,
        config: Config,
        server_state: ServerState,
        app_state: dict[str, Any],
        _loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        super().__init__(config, server_state, app_state, _loop)
        self.access_log = False
        self._header_deadline: asyncio.TimerHandle | None = None

    def connection_made(
        self,
        transport: asyncio.Transport,
    ) -> None:
        super().connection_made(transport)
        self._awaiting_headers()

    def data_received(
        self,
        data: bytes,
    ) -> None:
        super().data_received(data)
        self._awaiting_headers()

    def on_response_complete(self) -> None:
        super().on_response_complete()  # which goes on with a request the client sent meanwhile
        self._awaiting_headers()

    def connection_lost(
        self,
        exc: Exception | None,
    ) -> None:
        super().connection_lost(exc)
        self._awaiting_headers()

    def _awaiting_headers(self) -> None:
        # the deadline runs from when the connection began waiting for the headers of a request,
        # data arriving meanwhile does not extend it
        if self.transport.is_closing() or self.conn.their_state is not h11.IDLE:
            if self._header_deadline is not None:
                self._header_deadline.cancel()
                self._header_deadline = None

        elif self._header_deadline is None:
            self._header_deadline = self.loop.call_later(_HEADER_DEADLINE, self.transport.close)


@final
class _BridgeServer(Server):
    """uvicorn server reporting when it listens, leaving the signals to the application."""

    def __init__(
        self,
        config: Config,
        /,
        *,
        listening: asyncio.Future[_BridgeServer],
        port: int,
    ) -> None:
        super().__init__(config)
        self.port: Final[int] = port
        self._listening: Final[asyncio.Future[_BridgeServer]] = listening

    @contextmanager
    def capture_signals(self) -> Generator[None]:
        yield  # the handlers of the process belong to the application

    async def startup(
        self,
        sockets: list[socket.socket] | None = None,
    ) -> None:
        await super().startup(sockets=sockets)
        self._listening.set_result(self)

    async def shutdown(
        self,
        sockets: list[socket.socket] | None = None,
    ) -> None:
        # the task runs get the grace of the calls in flight, alongside them - the jobs runtime
        # cancels the ones still running once it is exited
        settling: asyncio.Task[None] = asyncio.create_task(
            _task_runs_settled(self.config.timeout_graceful_shutdown)
        )
        try:
            await super().shutdown(sockets=sockets)

        finally:
            await completed(settling)


async def _task_runs_settled(
    grace: float | None,
    /,
) -> None:
    # within the jobs runtime of the bridge: the tasks still pending never start, nothing would
    # read their outcome, and the running ones are waited for until they settle or the grace ends
    try:
        async with asyncio.timeout(grace):
            running: list[Job[State]] = []
            pagination: Pagination = Pagination.of(limit=_TASKS_PAGE)
            while True:
                page: Paginated[JobSummary] = await Jobs.query(
                    statuses=("pending", "claimed"),
                    pagination=pagination,
                )
                for summary in page.items:
                    match summary.status:
                        case "pending":
                            await Jobs.cancel(summary.identifier)

                        case "claimed":
                            job: Job[State] | Missing = await Jobs.handle(summary.identifier)
                            if job is not Missing:  # gone once settled meanwhile
                                running.append(job)

                        case "finished" | "failed" | "cancelled":
                            pass  # excluded by the query, listed for exhaustiveness

                if page.token is None:
                    break

                pagination = page.pagination

            # whatever their outcome, read by nobody once the run ends
            await asyncio.gather(*(job.wait() for job in running), return_exceptions=True)

    except TimeoutError:
        pass  # the grace ended, the jobs runtime cancels them

    except Exception as exc:  # the message can carry anything, the type only
        ctx.log_error(
            f"Claude Code tools server failed settling its tasks with {type(exc).__name__}"
        )


@final
class _BridgeApplication:
    """Serves the endpoint at its path only, every call within a copy of the host context."""

    __slots__ = ("_context", "_endpoint", "_tasks_jobs")

    def __init__(
        self,
        endpoint: ASGIApp,
        context: contextvars.Context,
        tasks_jobs: MCPTasksJobs,
        /,
    ) -> None:
        self._endpoint: ASGIApp = endpoint
        self._context: contextvars.Context = context
        self._tasks_jobs: MCPTasksJobs = tasks_jobs

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            return  # no lifespan nor anything else is served

        # uvicorn runs its calls within a context of its own, tools see the one of the agent;
        # cancelling the call of uvicorn cancels this one, which it waits for
        await asyncio.create_task(
            self._served(scope, receive, send),
            context=self._context.copy(),
        )

    async def _served(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        deadline: float = asyncio.get_running_loop().time() + _BODY_DEADLINE
        receiving: bool = True  # until the last part of the body
        overdue: bool = False

        async def bounded() -> Message:
            nonlocal receiving, overdue
            if not receiving:  # waiting for the client to leave, for as long as the call runs
                return await receive()

            try:
                async with asyncio.timeout_at(deadline):
                    message: Message = await receive()

            except TimeoutError:
                overdue = True
                return {"type": "http.disconnect"}

            receiving = message["type"] == "http.request" and message.get("more_body", False)
            return message

        async def closing(message: Message) -> None:
            # a client may go on sending the body an answer left unread, which would keep its
            # connection open - uvicorn closes it after an answer asking so
            if message["type"] == "http.response.start" and receiving:
                message = {
                    **message,
                    "headers": [*message.get("headers", ()), (b"connection", b"close")],
                }

            await send(message)

        if scope["path"] != _PATH:  # a Mount would redirect /mcp/ instead
            await closing(
                {
                    "type": "http.response.start",
                    "status": 404,
                    "headers": [(b"content-length", b"0")],
                }
            )
            await closing({"type": "http.response.body", "body": b""})
            return

        with ctx.updating(self._tasks_jobs):
            await self._endpoint(scope, bounded, closing)

        if overdue:  # the endpoint answers nothing to a client gone before its body ended
            await closing(
                {
                    "type": "http.response.start",
                    "status": 408,
                    "headers": [(b"content-length", b"0")],
                }
            )
            await closing({"type": "http.response.body", "body": b""})
