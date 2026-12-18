import math
from asyncio import sleep
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Final, final

from haiway import BasicValue, Missing

from draive.mcp.client import MCPClient
from draive.mcp.extensions import (
    MCPClientExtension,
    MCPClientSession,
    MCPSentRequest,
    decoded,
    identified,
    loggable,
    overall_deadline,
)
from draive.mcp.tasks.types import (
    MCP_TASKS_EXTENSION,
    MCPCancelledTask,
    MCPCompletedTask,
    MCPFailedTask,
    MCPInputRequiredTask,
    MCPTask,
    MCPTaskCancelled,
    MCPTaskCreated,
    MCPWorkingTask,
)
from draive.mcp.types import INVALID_PARAMS, MCPInvalidMessage, MCPProtocolError, MCPResultMessage
from draive.multimodal import MultimodalContent
from draive.tools import Tool, ToolError, ToolsProvider, tool

__all__ = ("MCPTasksClient",)

# wait polls at this interval when the task suggests none above 0 (TDS-003 FR-39, D-32)
_DEFAULT_POLL_INTERVAL_MS: Final[int] = 1000
# the tools of MCPTasksClient.tools, named by the handle text as well
_STATUS_TOOL: Final[str] = "mcp_task_status"
_CANCEL_TOOL: Final[str] = "mcp_task_cancel"


async def _task_handle(
    session: MCPClientSession,
    sent: MCPSentRequest,
    result: Mapping[str, BasicValue],
    /,
) -> Mapping[str, BasicValue]:
    # the completion of resultType "task": the handle for the model, sending nothing
    # (TDS-003 FR-31, D-11)
    server: str = session.identifier
    tool: BasicValue = sent.params.get("name")
    if sent.method != "tools/call" or not isinstance(tool, str):
        raise MCPInvalidMessage(f"MCP server answered {sent.method} with a task", server=server)

    created: MCPTaskCreated = _created(result, server=server)
    task: str = created.task_id
    return {
        "resultType": "complete",
        "content": [
            {
                "type": "text",
                "text": f"Task {task} of tool {tool} on MCP server {server} is {created.status}."
                f' Call {_STATUS_TOOL} with server "{server}", tool "{tool}" and task_id'
                f' "{task}" to read its status and result, or {_CANCEL_TOOL} with server'
                f' "{server}" and task_id "{task}" to cancel it.',
            }
        ],
        "isError": False,
    }


@final
class MCPTasksClient:
    """The tasks of an MCP server, through the tasks extension.

    The extension (``io.modelcontextprotocol/tasks``) is opt-in: the wrapped client declares
    it only when built with ``extensions=(MCPTasksClient,)``. A remote tool the server runs as
    a task then returns a handle text naming the server, the tool and the task ID at once;
    the model reads and cancels the task with the tools of ``MCPTasksClient.tools``. The
    wrapper keeps no task state: a caller persists the server, the tool's name and the task
    ID, and resumes the task through any entered client of the same server built with the
    extension. Task IDs are bearer tokens: whoever holds one reads and cancels its task.

    Examples
    --------
    >>> client = MCPClient.streamable_http("jobs", url=url, extensions=(MCPTasksClient,))
    >>> tasks = MCPTasksClient(client)
    >>> async with ctx.scope("app", disposables=(client,)):
    ...     match await tasks.start("index", {"path": "docs"}):
    ...         case MCPTaskCreated() as created:
    ...             content = await tasks.wait(created.task_id, "index")
    ...
    ...         case content:
    ...             pass
    """

    __MCP_CLIENT_EXTENSION__: ClassVar[MCPClientExtension] = MCPClientExtension(
        identifier=MCP_TASKS_EXTENSION,
        settings={},
        unsupported="core",
        result_types={"task": _task_handle},
    )

    __slots__ = ("_client",)

    def __init__(
        self,
        client: MCPClient,
        /,
    ) -> None:
        """Wrap a client built with the extension; sends nothing.

        Parameters
        ----------
        client
            The client, owned by the caller, who enters and exits it.

        Raises
        ------
        ValueError
            When ``client`` was not built with ``MCPTasksClient`` in ``extensions``.
        """
        if not client.__mcp_carries__(MCPTasksClient):
            raise ValueError(
                "MCPTasksClient needs a client built with extensions=(MCPTasksClient,)"
            )

        self._client: MCPClient = client

    async def start(
        self,
        tool: str,
        /,
        arguments: Mapping[str, BasicValue],
    ) -> MCPTaskCreated | MultimodalContent:
        """Call a tool of the server with one ``tools/call``.

        The call sends the ``x-mcp-header`` headers of the tool's listed schema for
        ``arguments`` (FR-38), as a remote tool call does; the tool listing is reused while
        fresh, otherwise listed first as ``MCPClient.tools_fetch`` lists it. A tool not listed
        is called without them.

        Parameters
        ----------
        tool
            Name of the tool.
        arguments
            Arguments of the call, sent as they are; the server validates them.

        Returns
        -------
        MCPTaskCreated | MultimodalContent
            The created task when the server runs the call as a task, otherwise the tool's
            output, converted as a remote tool's.

        Raises
        ------
        ToolError
            When the server answers at once with a result with ``isError``.
        MCPInvalidMessage
            When the result, or the task it holds, is invalid, or its ``resultType`` is
            unrecognized.
        MCPException
            When the client is not entered, any failure of listing the tools as
            ``MCPClient.tools_fetch`` raises, or any other failure of ``MCPClient.request``.
        """
        server: str = self._client.identifier
        session: MCPClientSession = self._client.__mcp_session__()
        # read as received, so a task is returned instead of its handle text (TDS-003 FR-73)
        result: Mapping[str, BasicValue] = await session.raw_request(
            "tools/call",
            {"name": tool, "arguments": arguments},
            headers=await session.tool_headers(tool, arguments),
        )
        result_type: str
        try:
            result_type = MCPResultMessage.result_type(result)

        except ValueError as exc:
            raise MCPInvalidMessage(
                "MCP server sent a result with a malformed resultType",
                server=server,
            ) from exc

        match result_type:
            case "task":
                return _created(result, server=server)

            case "complete":
                return self._client.__mcp_tool_output__(tool, result)

            case _:
                raise MCPInvalidMessage(
                    "MCP server answered tools/call with an unrecognized resultType",
                    server=server,
                )

    async def get(
        self,
        task_id: str,
        /,
    ) -> MCPTask:
        """Read a task with one ``tasks/get``.

        Parameters
        ----------
        task_id
            ID of the task.

        Returns
        -------
        MCPTask
            The task, a completed one with its ``tools/call`` result as received.

        Raises
        ------
        MCPProtocolError
            For a JSON-RPC error, code ``-32602`` for a task unknown to the server.
        MCPInvalidMessage
            When the task is invalid or waits for input this client can not provide.
        MCPException
            When the client is not entered, or any other failure of ``MCPClient.request``.
        """
        task: MCPTask | MCPInputRequiredTask = await self.__mcp_task__(task_id)
        if isinstance(task, MCPInputRequiredTask):
            # the client declares no input kinds (TDS-003 FR-35)
            raise MCPInvalidMessage(
                "MCP server reported a task waiting for input the client did not declare",
                server=self._client.identifier,
            )

        return task

    async def wait(
        self,
        task_id: str,
        /,
        tool: str,
        *,
        timeout: float = 3600.0,
    ) -> MultimodalContent:
        """Poll a task with ``tasks/get`` until its status is terminal.

        The first read is sent at once, each next one after the task's last
        ``pollIntervalMs`` when it is above 0, otherwise after 1 second. The task is never
        cancelled by waiting, also not when the wait ends early.

        Parameters
        ----------
        task_id
            ID of the task.
        tool
            Name of the tool the task runs, which names the artifacts of its result.
        timeout
            Seconds to wait for a terminal status, finite and above 0.

        Returns
        -------
        MultimodalContent
            The output of the completed task, converted as a remote tool's.

        Raises
        ------
        ValueError
            When ``timeout`` is not finite or not above 0; nothing is sent.
        MCPTimeout
            When ``timeout`` passes without a terminal status.
        MCPProtocolError
            When the task failed, with its error, or a read is answered with a JSON-RPC
            error.
        MCPTaskCancelled
            When the task was cancelled.
        ToolError
            When the task's result has ``isError``.
        MCPInvalidMessage
            When the task or its result is invalid, or the task waits for input.
        MCPException
            When the client is not entered, or any other failure of a read, which ends the
            wait at once.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MCPTasksClient.wait needs a finite timeout above 0")

        server: str = self._client.identifier
        # one deadline over every read and sleep; the task is left running (TDS-003 FR-37)
        async with overall_deadline("tasks/get", limit=timeout, server=server):
            while True:
                # a failed read ends the wait as it is (TDS-003 FR-38)
                match await self.get(task_id):
                    case MCPWorkingTask(poll_interval_ms=poll_interval_ms):
                        interval_ms: int = (
                            poll_interval_ms
                            if poll_interval_ms is not Missing and poll_interval_ms > 0
                            else _DEFAULT_POLL_INTERVAL_MS
                        )
                        delay: float
                        try:
                            delay = interval_ms / 1000

                        except OverflowError:  # beyond any float, the deadline comes first
                            delay = timeout

                        await sleep(delay)  # (TDS-003 FR-39)

                    case MCPCompletedTask(result=result):
                        return self._client.__mcp_tool_output__(tool, result)

                    case MCPFailedTask(error=error):
                        raise MCPProtocolError(
                            error.code,
                            error.message,
                            None if error.data is Missing else error.data,
                            server=server,
                        )

                    case MCPCancelledTask():
                        raise MCPTaskCancelled("MCP task was cancelled", server=server)

    async def cancel(
        self,
        task_id: str,
        /,
    ) -> None:
        """Request the cancellation of a task with one ``tasks/cancel``.

        The server decides whether and when the task becomes ``cancelled``.

        Parameters
        ----------
        task_id
            ID of the task.

        Raises
        ------
        MCPProtocolError
            For a JSON-RPC error, code ``-32602`` for a task unknown to the server.
        MCPException
            When the client is not entered, or any other failure of ``MCPClient.request``.
        """
        await self._client.request("tasks/cancel", {"taskId": task_id})

    @staticmethod
    def tools(
        *clients: MCPTasksClient,
    ) -> ToolsProvider:
        """The tools the model reads and cancels tasks of the clients with.

        ``load()`` of the provider returns ``mcp_task_status``, taking ``server``, ``tool``
        and ``task_id`` as the handle text of a task names them, and ``mcp_task_cancel``,
        taking ``server`` and ``task_id``. Each tool sends its one request through the client
        whose identifier is ``server``. Failures the model can act on reach it as
        ``ToolError``, never naming the task ID.

        Parameters
        ----------
        *clients
            The wrapped clients, entered by their owners; at least one, with distinct
            identifiers.

        Returns
        -------
        ToolsProvider
            The provider of the tools.

        Raises
        ------
        ValueError
            When given no client, or two clients with one identifier.

        Examples
        --------
        >>> tasks = MCPTasksClient(client)
        >>> async with ctx.scope("app", disposables=(client,)):
        ...     tools = await MCPTasksClient.tools(tasks).load()
        """
        if not clients:
            raise ValueError("MCPTasksClient.tools needs at least one client")

        by_identifier: Mapping[str, MCPTasksClient] = identified(
            clients,
            identifier=lambda client: client._client.identifier,
        )
        tools: Sequence[Tool] = (_status_tool(by_identifier), _cancel_tool(by_identifier))

        async def load(**extra: Any) -> Sequence[Tool]:
            return tools

        return ToolsProvider(loading=load)

    # --- private to draive.mcp: used by the tasks tools ---

    async def __mcp_task__(
        self,
        task_id: str,
        /,
    ) -> MCPTask | MCPInputRequiredTask:
        server: str = self._client.identifier
        result: Mapping[str, BasicValue] = await self._client.request(
            "tasks/get",
            {"taskId": task_id},
        )
        # the variant by status, unknown fields ignored (TDS-003 Wire types, FR-35)
        variant: type[MCPTask | MCPInputRequiredTask]
        match result.get("status"):
            case "working":
                variant = MCPWorkingTask

            case "input_required":
                variant = MCPInputRequiredTask

            case "completed":
                variant = MCPCompletedTask

            case "failed":
                variant = MCPFailedTask

            case "cancelled":
                variant = MCPCancelledTask

            case _:
                raise MCPInvalidMessage(
                    "MCP server answered tasks/get with an unrecognized task status",
                    server=server,
                )

        return decoded(variant, result, method="tasks/get", server=server)

    def __mcp_output__(
        self,
        tool: str,
        result: Mapping[str, BasicValue],
        /,
    ) -> MultimodalContent:
        return self._client.__mcp_tool_output__(tool, result)


def _created(
    result: Mapping[str, BasicValue],
    /,
    *,
    server: str,
) -> MCPTaskCreated:
    return decoded(MCPTaskCreated, result, method="tools/call", server=server)


def _unknown_task(
    server: str,
    /,
) -> ToolError:
    # -32602 answers an unknown task, which an evicted one is (TDS-003 FR-47)
    return ToolError(f"Task is unknown or expired on MCP server {server}")


def _routed(
    clients: Mapping[str, MCPTasksClient],
    server: str,
    /,
) -> MCPTasksClient:
    client: MCPTasksClient | None = clients.get(server)
    if client is None:
        raise ToolError(f"Unknown MCP server: {loggable(server)}")

    return client


def _status_tool(
    clients: Mapping[str, MCPTasksClient],
    /,
) -> Tool:
    @tool(
        name=_STATUS_TOOL,
        description="Read the status of a task of a remote MCP tool, and its result once it"
        " completed, by the server, the tool and the task_id its handle names.",
        parameters={
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "Server of the task"},
                "tool": {"type": "string", "description": "Tool the task runs"},
                "task_id": {"type": "string", "description": "ID of the task"},
            },
            "required": ("server", "tool", "task_id"),
            "additionalProperties": False,
        },
    )
    async def mcp_task_status(
        server: str,
        tool: str,
        task_id: str,
    ) -> str | MultimodalContent:
        client: MCPTasksClient = _routed(clients, server)
        task: MCPTask | MCPInputRequiredTask
        try:
            task = await client.__mcp_task__(task_id)

        except MCPProtocolError as exc:
            if exc.code == INVALID_PARAMS:
                raise _unknown_task(server) from exc

            raise

        match task:
            case MCPWorkingTask(status_message=status_message, poll_interval_ms=poll_interval_ms):
                # each field only when the task has it (TDS-003 FR-42)
                return (
                    "Task is working"
                    + ("" if status_message is Missing else f" ({status_message})")
                    + "."
                    + (
                        ""
                        if poll_interval_ms is Missing
                        else f" Check again in {poll_interval_ms} ms."
                    )
                )

            case MCPInputRequiredTask():
                raise ToolError("Remote task is waiting for input this client cannot provide")

            case MCPCompletedTask(result=result):
                return client.__mcp_output__(tool, result)

            case MCPFailedTask(error=error):
                raise ToolError(f"Remote task failed with error {error.code}")

            case MCPCancelledTask():
                raise ToolError("Remote task was cancelled")

    return mcp_task_status


def _cancel_tool(
    clients: Mapping[str, MCPTasksClient],
    /,
) -> Tool:
    @tool(
        name=_CANCEL_TOOL,
        description="Request the cancellation of a task of a remote MCP tool, by the server"
        " and the task_id its handle names.",
        parameters={
            "type": "object",
            "properties": {
                "server": {"type": "string", "description": "Server of the task"},
                "task_id": {"type": "string", "description": "ID of the task"},
            },
            "required": ("server", "task_id"),
            "additionalProperties": False,
        },
    )
    async def mcp_task_cancel(
        server: str,
        task_id: str,
    ) -> str:
        client: MCPTasksClient = _routed(clients, server)
        try:
            await client.cancel(task_id)

        except MCPProtocolError as exc:
            if exc.code == INVALID_PARAMS:
                raise _unknown_task(server) from exc

            raise

        return "Cancellation requested."

    return mcp_task_cancel
