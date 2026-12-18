import asyncio
from asyncio import CancelledError, Queue, QueueShutDown, Task, create_task, wait
from collections.abc import AsyncGenerator, AsyncIterator, Collection, Mapping
from contextlib import asynccontextmanager
from time import monotonic
from types import MappingProxyType
from typing import Any, Final, final

from haiway import BasicValue

from draive.mcp.extensions import RequestOutcome, record_request
from draive.mcp.http import MCPHTTPTransport
from draive.mcp.types import (
    MCPConnectionError,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPTimeout,
    WireRequest,
)

__all__ = ("MCPPeer",)

# The read timeout of a subscription in keep-alive intervals (FR-141)
_KEEP_ALIVE_INTERVALS: Final[int] = 3
NO_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})
"""No additional headers of a request, private to ``draive.mcp``."""


@final
class MCPPeer:
    """The request engine of one entering of an MCP client, private to ``draive.mcp``.

    Numbers the requests of the entering from 1 (FR-3), runs each request with its own
    response, independent of the others (NFR-5), bounds it by a total deadline (FR-20),
    releases its response when its caller is cancelled (FR-21) and records its metrics
    (FR-73). It is the single owner of the requests in flight, which ``close`` fails.

    Parameters
    ----------
    server
        Identifier of the client, naming it in metrics and exceptions.
    transport
        The transport the requests go through.
    request_timeout
        Default total timeout of a request, in seconds.
    keep_alive_interval
        Keep-alive interval of subscriptions, in seconds; a subscription stream silent for
        three of them ends (FR-141).
    """

    __slots__ = (
        "_in_flight",
        "_keep_alive_interval",
        "_last_id",
        "_request_timeout",
        "_server",
        "_transport",
    )

    def __init__(
        self,
        *,
        server: str,
        transport: MCPHTTPTransport,
        request_timeout: float,
        keep_alive_interval: float,
    ) -> None:
        self._server: str = server
        self._transport: MCPHTTPTransport = transport
        self._request_timeout: float = request_timeout
        self._keep_alive_interval: float = keep_alive_interval
        self._last_id: int = 0
        # the exchanges of the requests in flight; None once closed
        self._in_flight: set[Task[Mapping[str, BasicValue]]] | None = set()

    async def request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
        headers: Mapping[str, str] = NO_HEADERS,
    ) -> Mapping[str, BasicValue]:
        """Send a request and return the result object of its response.

        Parameters
        ----------
        method
            The method of the request.
        params
            The parameters of the request, sent as they are.
        timeout
            Total timeout of the request in seconds, ``None`` for the default of the peer.
        headers
            Additional headers of the request, encoded per FR-37.

        Returns
        -------
        Mapping[str, BasicValue]
            The result object, not classified by its ``resultType``.

        Raises
        ------
        MCPTimeout
            When the request has no response within ``timeout`` (FR-20).
        MCPConnectionError
            When the peer is closed, or closes while the request is in flight.
        MCPException
            Any other failure of ``MCPHTTPTransport.exchange``, with its ``ValueError`` and
            ``TypeError`` and the exceptions of the authentication hook.
        """
        started: float = monotonic()
        outcome: RequestOutcome = "failure"
        try:
            result: Mapping[str, BasicValue] = await self._requested(
                method,
                params,
                timeout=self._request_timeout if timeout is None else timeout,
                headers=headers,
            )
            outcome = "complete"
            return result

        except MCPProtocolError:
            outcome = "error"
            raise

        except MCPTimeout:
            outcome = "timeout"
            raise

        except CancelledError:
            outcome = "cancelled"
            raise

        finally:
            record_request(method, outcome, started, server=self._server)

    @asynccontextmanager
    async def listen(
        self,
        params: Mapping[str, BasicValue],
        /,
    ) -> AsyncGenerator[AsyncIterator[MCPNotificationMessage]]:
        """Send a ``subscriptions/listen`` request and iterate the notifications of its stream.

        The request has no total deadline; a stream on which no byte arrives for three
        keep-alive intervals ends (FR-141). Leaving the context closes the stream before it
        exits (NFR-6).

        Parameters
        ----------
        params
            The parameters of the request, sent as they are.

        Returns
        -------
        AsyncGenerator[AsyncIterator[MCPNotificationMessage]]
            The notifications in receiving order; the iteration ends when the result of the
            request arrives, which ends the subscription (FR-142).

        Raises
        ------
        MCPConnectionError
            When the peer is closed, from the iteration when the stream is silent past its
            read timeout, ends before its result or the peer closes.
        MCPException
            From the iteration, any other failure of ``MCPHTTPTransport.exchange``, with its
            ``ValueError`` and the exceptions of the authentication hook.
        """
        method: str = "subscriptions/listen"
        in_flight: set[Task[Mapping[str, BasicValue]]] = self._open()
        started: float = monotonic()
        notifications: Queue[MCPNotificationMessage] = Queue()

        async def notified(
            notification: MCPNotificationMessage,
        ) -> None:
            await notifications.put(notification)
            # one notification at a time: the stream is read on when the consumer takes it
            await notifications.join()

        exchange: Task[Mapping[str, BasicValue]] = create_task(
            self._transport.exchange(
                self._message(method, params),
                timeout=self._keep_alive_interval * _KEEP_ALIVE_INTERVALS,
                headers=NO_HEADERS,
                notified=notified,
            )
        )
        in_flight.add(exchange)
        # ends the iteration once the notifications delivered before are taken
        exchange.add_done_callback(lambda _: notifications.shutdown())
        try:
            yield _notifications(notifications, exchange, server=self._server)

        finally:
            ended: bool = exchange.done()  # before the cancellation below, which ends it
            exchange.cancel()
            try:
                await _finished((exchange,))  # the stream is closed before leaving (NFR-6)

            finally:
                if not ended and not exchange.cancelled():
                    exchange.exception()  # retrieved: the consumer left before the end

                in_flight.discard(exchange)
                record_request(
                    method,
                    _ended(exchange) if ended else "cancelled",
                    started,
                    server=self._server,
                )

    async def close(self) -> None:
        """Fail the requests in flight with ``MCPConnectionError`` and refuse new ones.

        Returns when the responses of the failed requests are released, also when cancelled
        meanwhile, which it raises then; closing again does nothing.
        """
        in_flight: set[Task[Mapping[str, BasicValue]]] | None = self._in_flight
        if in_flight is None:
            return  # closed before

        self._in_flight = None
        if not in_flight:
            return  # nothing to wait for

        for exchange in in_flight:
            exchange.cancel()

        await _finished(tuple(in_flight))

    async def _requested(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float,
        headers: Mapping[str, str],
    ) -> Mapping[str, BasicValue]:
        in_flight: set[Task[Mapping[str, BasicValue]]] = self._open()
        # a task of its own, which closing can fail whatever its caller awaits
        exchange: Task[Mapping[str, BasicValue]] = create_task(
            self._exchange(
                self._message(method, params),
                timeout=timeout,
                headers=headers,
            )
        )
        in_flight.add(exchange)
        try:
            await wait((exchange,))

        except CancelledError:
            exchange.cancel()
            try:
                # the response is closed before the cancellation propagates (FR-21)
                await _finished((exchange,))

            finally:
                if not exchange.cancelled():
                    exchange.exception()  # retrieved: the caller is gone

            raise

        finally:
            in_flight.discard(exchange)

        if exchange.cancelled():  # cancelled by closing only, the caller is not
            raise MCPConnectionError(
                f"MCP client closed with request {method} in flight",
                server=self._server,
            )

        return exchange.result()

    async def _exchange(
        self,
        request: WireRequest,
        /,
        *,
        timeout: float,
        headers: Mapping[str, str],
    ) -> Mapping[str, BasicValue]:
        # total, over every phase of every POST (FR-20); the transport bounds each phase
        deadline: asyncio.Timeout = asyncio.timeout(timeout)
        try:
            async with deadline:
                return await self._transport.exchange(
                    request,
                    timeout=timeout,
                    headers=headers,
                    notified=_dropped,
                )

        except TimeoutError as exc:
            if not deadline.expired():
                raise  # not the deadline's: from the authentication hook

            raise MCPTimeout(
                method=request.method,
                timeout=timeout,
                server=self._server,
            ) from exc

    def _open(self) -> set[Task[Mapping[str, BasicValue]]]:
        if self._in_flight is None:
            raise MCPConnectionError("MCP client is closed", server=self._server)

        return self._in_flight

    def _message(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
    ) -> WireRequest:
        self._last_id += 1
        return WireRequest(
            id=self._last_id,
            method=method,
            params=params,
        )


async def _notifications(
    notifications: Queue[MCPNotificationMessage],
    exchange: Task[Mapping[str, BasicValue]],
    /,
    *,
    server: str,
) -> AsyncGenerator[MCPNotificationMessage]:
    while True:
        try:
            notification: MCPNotificationMessage = await notifications.get()

        except QueueShutDown:
            break  # the exchange ended and every notification was taken

        notifications.task_done()
        yield notification

    if exchange.cancelled():
        raise MCPConnectionError("MCP client closed with a subscription open", server=server)

    match exchange.exception():
        case None:
            return  # the result ends the subscription (FR-142)

        case MCPTimeout() as exc:
            raise MCPConnectionError(
                "MCP subscription stream was silent past its read timeout",
                server=server,
            ) from exc

        case exc:
            raise exc


async def _dropped(
    notification: MCPNotificationMessage,
    /,
) -> None:
    pass  # a request asks for no notifications (FR-24)


async def _finished(
    tasks: Collection[Task[Any]],
    /,
) -> None:
    # waits until every task ended, also when cancelled meanwhile, any number of times; the
    # last cancellation is raised once they ended, so no response outlives its caller (FR-21)
    cancelled: CancelledError | None = None
    while pending := [task for task in tasks if not task.done()]:
        try:
            await wait(pending)

        except CancelledError as exc:
            cancelled = exc

    if cancelled is not None:
        raise cancelled


def _ended(
    exchange: Task[Mapping[str, BasicValue]],
    /,
) -> RequestOutcome:
    if exchange.cancelled():
        return "failure"  # closed with the request in flight

    match exchange.exception():
        case None:
            return "complete"

        case MCPProtocolError():
            return "error"

        case _:
            return "failure"
