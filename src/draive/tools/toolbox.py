import asyncio
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    MutableSequence,
    MutableSet,
    Sequence,
)
from itertools import chain
from typing import Any, ClassVar, Literal, Self, final, overload

from haiway import (
    BasicValue,
    Meta,
    MetaTags,
    MetaValues,
    State,
    ctx,
    stream_concurrently,
)

from draive._constant import class_constant
from draive.models import (
    ModelToolHandling,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
    ModelToolSpecification,
    ModelToolsSelection,
)
from draive.models._context import interruption_response
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.tools.types import (
    Tool,
    ToolArgumentsException,
    ToolError,
    ToolException,
    ToolOutputChunk,
    ToolsSuggesting,
)
from draive.utils import ProcessingEvent

__all__ = (
    "ToolResponseRecording",
    "Toolbox",
    "handled_requests",
    "recorded_output",
    "request_handling",
    "reruns_interrupted",
    "resumed_requests",
)

# Stores the response of a tool as soon as the tool ended, returns the one to deliver.
type ToolResponseRecording = Callable[
    [ModelToolRequest, ModelToolResponse], Awaitable[ModelToolResponse]
]


def _empty_toolbox() -> Toolbox:
    return Toolbox(
        tools={},
        suggesting=_no_suggestion,
        meta=Meta.empty,
    )


@final
class Toolbox(State):
    """Immutable registry of tools with selection and execution helpers."""

    empty: ClassVar[Toolbox] = class_constant(_empty_toolbox)

    @overload
    @classmethod
    def of(
        cls,
        tool_or_tools: Self | Iterable[Tool] | None = None,
        /,
    ) -> Self: ...

    @overload
    @classmethod
    def of(
        cls,
        tool_or_tools: Self,
        /,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @overload
    @classmethod
    def of(
        cls,
        tool_or_tools: Iterable[Tool] | Tool | None,
        /,
        *tools: Tool,
        suggesting: ToolsSuggesting | Tool | int | bool | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @classmethod
    def of(
        cls,
        tool_or_tools: Self | Iterable[Tool] | Tool | None = None,
        /,
        *tools: Tool,
        suggesting: ToolsSuggesting | Tool | int | bool | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a toolbox from tools, an existing toolbox, or no tools.

        Parameters
        ----------
        tool_or_tools : Self | Iterable[Tool] | Tool | None
            Existing toolbox instance to reuse, a single tool, an iterable of tools,
            or ``None`` to create an empty toolbox.
        *tools : Tool
            Additional tools merged into the resulting toolbox. Tools are indexed by
            name and later duplicates replace previous ones.
        suggesting : ToolsSuggesting | Tool | int | bool | None
            Selection strategy used to suggest tools to a model.
            ``False``/``None`` disables suggestions, ``True`` enables generic
            suggestion for the first iteration, integer enables suggestion for given number
            of iterations, and a ``Tool`` suggests that specific
            tool for the first iteration when available.
        meta : Meta | MetaValues | None
            Optional metadata attached to the toolbox state. When ``tool_or_tools``
            is already a toolbox, provided values are merged into its metadata.

        Returns
        -------
        Self
            New toolbox instance, an updated copy when ``tool_or_tools`` is already
            a toolbox and metadata was provided, or the same instance otherwise.
        """
        if isinstance(tool_or_tools, Toolbox):
            if tools:
                raise ValueError("Additional tools cannot be combined with an existing Toolbox")

            if suggesting is not None:
                raise ValueError("Tools suggesting cannot be combined with an existing Toolbox")

            if meta is None:
                return tool_or_tools

            return tool_or_tools.updating(meta=tool_or_tools.meta.merged_with(meta))

        first: Iterable[Tool]
        if tool_or_tools is None:
            first = ()

        elif isinstance(tool_or_tools, Tool):
            first = (tool_or_tools,)

        else:
            first = tool_or_tools

        return cls(
            tools={tool.name: tool for tool in chain(first, tools)},
            suggesting=_resolve_suggestion(suggesting),
            meta=Meta.of(meta),
        )

    tools: Mapping[str, Tool]
    suggesting: ToolsSuggesting
    meta: Meta = Meta.empty

    def model_tools(
        self,
        *,
        iteration: int,
    ) -> ModelTools:
        """Build model-facing tool configuration for a specific iteration.

        Parameters
        ----------
        iteration : int
            Conversation iteration passed to each tool availability check and to the
            suggestion strategy.

        Returns
        -------
        ModelTools
            Tool specifications of currently available tools plus tool selection mode.
            Suggestion ``False`` maps to ``"auto"``, suggestion ``True`` maps to
            ``"required"``, and a suggested specification is forwarded directly.
        """
        if not self.tools:
            return ModelTools.none

        specification: Sequence[ModelToolSpecification] = tuple(
            tool.specification for tool in self.tools.values()
        )
        tool_suggestion: ModelToolSpecification | bool = self.suggesting(
            tools=specification,
            iteration=iteration,
        )
        tools_selection: ModelToolsSelection
        if tool_suggestion is False:
            tools_selection = "auto"

        elif tool_suggestion is True:
            tools_selection = "required"

        else:  # ModelToolSpecification
            assert isinstance(tool_suggestion, ModelToolSpecification)  # nosec: B101
            tools_selection = tool_suggestion

        return ModelTools(
            specification=specification,
            selection=tools_selection,
        )

    async def call(
        self,
        tool: str,
        arguments: Mapping[str, BasicValue] | None = None,
    ) -> MultimodalContent:
        """Execute a single tool and collect only its content output.

        Parameters
        ----------
        tool : str
            Name of the tool to execute.
        arguments : Mapping[str, BasicValue] | None, default=None
            Tool arguments passed to the selected tool.

        Returns
        -------
        MultimodalContent
            Aggregated non-event output produced by the tool.
        """
        async with ctx.scope(f"tool.{tool}"):
            requested_tool: Tool | None = self.tools.get(tool)
            if requested_tool is None:
                _record_invocation(tool, status="unknown")
                raise ToolException(
                    f"Requested unknown tool {tool}",
                    tool=tool,
                ) from None

            accumulator: MutableSequence[MultimodalContentPart] = []
            tool_stream: AsyncGenerator[ToolOutputChunk]
            try:
                tool_stream = requested_tool.call(**(arguments or {}))

            except Exception as exc:
                _record_invocation(tool, status="call_error")
                if isinstance(exc, ToolArgumentsException):
                    raise  # describes the invalid argument only

                raise _call_failure(exc, tool=tool) from None

            try:
                async for chunk in tool_stream:
                    if isinstance(chunk, ProcessingEvent):
                        continue  # skip events

                    accumulator.append(chunk)

            except Exception as exc:
                _record_invocation(tool, status="error")
                if isinstance(exc, ToolArgumentsException):
                    raise  # describes the invalid argument only

                raise _call_failure(exc, tool=tool) from None

            finally:
                await tool_stream.aclose()  # release the tool stream

            _record_invocation(tool, status="success")
            return MultimodalContent.of(*accumulator)

    def handle(
        self,
        requests: Collection[ModelToolRequest],
    ) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
        """Execute model tool requests and stream responses, events, and output.

        Requests are executed concurrently. Events are delivered as they come, while
        tool output is kept contiguous per request - the first request producing output
        streams it directly, the output of the others is accumulated and appended in
        arrival order once the streaming one ends. Responses are always delivered in the
        order of the requests, regardless of which tool finished first: a response which
        completes early is held back only until the responses of all preceding requests
        were delivered, execution and event delivery are never delayed by it.

        Parameters
        ----------
        requests : Collection[ModelToolRequest]
            Tool requests to execute. Each request is dispatched according to the
            matched tool handling mode.

        Yields
        ------
        ModelToolResponse | ProcessingEvent | MultimodalContentPart
            Tool events and output chunks emitted during execution, followed by tool
            responses describing final status and aggregated results.
        """
        return handled_requests(self, requests)

    def resume(
        self,
        requests: Collection[ModelToolRequest],
    ) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
        """Continue interrupted model tool requests and stream responses, events, and output.

        A request of a tool which is in the toolbox and has ``interruption`` ``"rerun"``
        is executed again, as by ``handle``. Any other request, including one of an unknown
        tool, is answered with an error response reporting the interruption, without running
        anything. Concurrency, merging of output and ordering are those of ``handle``.

        Parameters
        ----------
        requests : Collection[ModelToolRequest]
            Tool requests which were interrupted before their responses were recorded.

        Yields
        ------
        ModelToolResponse | ProcessingEvent | MultimodalContentPart
            Tool events and output chunks of the executed requests, and the responses of all
            requests in their order. Consumers stopping before the stream ends have to close
            it explicitly, releasing the running tools.
        """
        return resumed_requests(self, requests)

    async def response_stream(
        self,
        request: ModelToolRequest,
    ) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
        tool: Tool | None = self.tools.get(request.tool)
        if tool is None:
            ctx.log_error(f"Requested unknown tool `{request.tool}` [{request.identifier}]")
            _record_invocation(request.tool, status="unknown")
            yield ModelToolResponse(
                identifier=request.identifier,
                tool=request.tool,
                status="error",
                content=MultimodalContent.of(
                    f"<error>Requested unknown tool `{request.tool}`</error>"
                ),
            )
            return  # finished handling

        async with ctx.scope(f"tool.{request.tool}", request):
            tool_stream: AsyncGenerator[ToolOutputChunk]
            try:
                tool_stream = tool.call(**request.arguments)

            except Exception as exc:
                _log_failure(request, exc, stage="a call error")
                _record_invocation(request.tool, status="call_error")
                yield ModelToolResponse(
                    identifier=request.identifier,
                    tool=request.tool,
                    status="error",
                    content=MultimodalContent.of(_failure_content(exc)),
                )
                return  # finished handling

            handling: ModelToolHandling = request_handling(self, request)
            accumulator: MutableSequence[MultimodalContentPart] = []
            try:
                async for chunk in tool_stream:
                    if isinstance(chunk, ProcessingEvent):
                        ctx.record_info(event=chunk.event)
                        yield _stamped(chunk, request)

                    else:
                        accumulator.append(chunk)
                        if handling == "output":
                            yield _stamped(chunk, request)

                _record_invocation(request.tool, status="success")
                yield ModelToolResponse(
                    identifier=request.identifier,
                    tool=request.tool,
                    status="success",
                    content=MultimodalContent.of(*accumulator),
                )

            except asyncio.CancelledError as exc:
                current_task: asyncio.Task[Any] | None = asyncio.current_task()
                if current_task is not None and current_task.cancelling() > 0:
                    raise  # actual cancellation of the handling, propagate

                # the tool awaited something cancelled, the handling itself is still active
                ctx.log_error(
                    f"Tool `{request.tool}` request [{request.identifier}] was cancelled"
                    " from within",
                    exception=exc,
                )
                _record_invocation(request.tool, status="error")
                yield ModelToolResponse(
                    identifier=request.identifier,
                    tool=request.tool,
                    status="error",
                    content=MultimodalContent.of(
                        *accumulator,
                        "<error>Tool execution was cancelled</error>",
                    ),
                )

            except Exception as exc:
                _log_failure(request, exc, stage="an error")
                _record_invocation(request.tool, status="error")
                yield ModelToolResponse(
                    identifier=request.identifier,
                    tool=request.tool,
                    status="error",
                    content=MultimodalContent.of(
                        *accumulator,  # preserve output up to the error occurrence
                        _failure_content(exc),
                    ),
                )

            finally:
                await tool_stream.aclose()  # release the tool stream

    def with_tools(
        self,
        tool: Tool,
        /,
        *tools: Tool,
    ) -> Self:
        """Return a copy with additional or replaced tools.

        Parameters
        ----------
        tool : Tool
            First tool to add.
        *tools : Tool
            Additional tools to add. Existing tools with the same name are replaced.

        Returns
        -------
        Self
            Toolbox containing previous tools and provided additions.
        """
        return self.__class__(
            tools={
                **self.tools,
                tool.name: tool,
                **{tool.name: tool for tool in tools},
            },
            suggesting=self.suggesting,
            meta=self.meta,
        )

    def with_suggestion(
        self,
        suggesting: ToolsSuggesting | Tool | bool,
        /,
        *,
        iterations: int = 1,
    ) -> Self:
        """Return a copy with updated tool suggestion strategy.

        Parameters
        ----------
        suggesting : ToolsSuggesting | Tool | bool
            New suggestion strategy. ``True`` suggests any available tool for the
            configured number of iterations, ``False`` disables suggestions, and a
            ``Tool`` suggests that specific tool.
        iterations : int, default=1
            Maximum number of iterations where generated strategy can return
            a suggestion when ``suggesting`` is ``True`` or a ``Tool``.

        Returns
        -------
        Self
            Toolbox with unchanged tools and metadata but replaced suggestion logic.
        """
        return self.__class__(
            tools=self.tools,
            suggesting=_resolve_suggestion(suggesting, iterations=iterations),
            meta=self.meta,
        )

    @overload
    def filtered(
        self,
        *,
        tools: Collection[str],
    ) -> Self: ...

    @overload
    def filtered(
        self,
        *,
        tags: MetaTags,
    ) -> Self: ...

    def filtered(
        self,
        *,
        tools: Collection[str] | str | None = None,
        tags: MetaTags | None = None,
    ) -> Self:
        """Return a filtered view of the toolbox.

        Parameters
        ----------
        tools : Collection[str] | str | None, default=None
            Allowed tool names, a single string is treated as one exact name. When
            provided, only tools with matching names are kept.
        tags : MetaTags | None, default=None
            Required metadata tags. When provided, only tools whose specification
            metadata contains all tags are kept.

        Returns
        -------
        Self
            Filtered toolbox instance. When no filters are provided, returns ``self``.
        """
        if tools is not None and tags is not None:
            raise ValueError("Toolbox can be filtered by tools or tags, not both")

        if tools is not None:
            allowed: Collection[str] = (tools,) if isinstance(tools, str) else tools
            return self.__class__(
                tools={name: tool for name, tool in self.tools.items() if tool.name in allowed},
                suggesting=self.suggesting,
                meta=self.meta,
            )

        elif tags is not None:
            return self.__class__(
                tools={
                    name: tool
                    for name, tool in self.tools.items()
                    if tool.specification.meta.has_tags(tags)
                },
                suggesting=self.suggesting,
                meta=self.meta,
            )

        else:
            return self


def _resolve_suggestion(
    suggesting: ToolsSuggesting | Tool | int | bool | None,
    /,
    *,
    iterations: int = 1,
) -> ToolsSuggesting:
    if suggesting is None or suggesting is False:
        return _no_suggestion

    if suggesting is True:
        return _suggest_any(iterations=iterations)

    if isinstance(suggesting, int):
        return _suggest_any(iterations=suggesting)

    if isinstance(suggesting, Tool):
        return _suggest_tool(suggesting, iterations=iterations)

    return suggesting


def _suggest_tool(
    tool: Tool,
    /,
    *,
    iterations: int,
) -> ToolsSuggesting:
    suggested_tool: ModelToolSpecification = tool.specification

    def suggest_tool(
        tools: Sequence[ModelToolSpecification],
        iteration: int,
    ) -> ModelToolSpecification | bool:
        if iteration >= iterations:
            return False

        return next(
            (
                available_tool
                for available_tool in tools
                if available_tool.name == suggested_tool.name
            ),
            False,
        )

    return suggest_tool


def _suggest_any(
    *,
    iterations: int,
) -> ToolsSuggesting:
    def suggest_any(
        tools: Sequence[ModelToolSpecification],
        iteration: int,
    ) -> ModelToolSpecification | bool:
        return iteration < iterations and len(tools) > 0

    return suggest_any


def _no_suggestion(
    tools: Sequence[ModelToolSpecification],
    iteration: int,
) -> ModelToolSpecification | bool:
    return False


def handled_requests(
    toolbox: Toolbox,
    requests: Collection[ModelToolRequest],
    /,
    *,
    recording: ToolResponseRecording | None = None,
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    # Toolbox.handle with the responses recorded
    return _delivering(requests, stream=toolbox.response_stream, recording=recording)


def resumed_requests(
    toolbox: Toolbox,
    requests: Collection[ModelToolRequest],
    /,
    *,
    recording: ToolResponseRecording | None = None,
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    # Toolbox.resume with the responses recorded
    def resumed_stream(
        request: ModelToolRequest,
        /,
    ) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
        if reruns_interrupted(toolbox, request):
            return toolbox.response_stream(request)

        return _interrupted_stream(request)

    return _delivering(requests, stream=resumed_stream, recording=recording)


def reruns_interrupted(
    toolbox: Toolbox,
    request: ModelToolRequest,
    /,
) -> bool:
    tool: Tool | None = toolbox.tools.get(request.tool)
    # the option of a removed tool is unknown, repeating its call is not declared safe
    match "report" if tool is None else tool.interruption:
        case "rerun":
            return True

        case "report":
            return False


def recorded_output(
    toolbox: Toolbox,
    request: ModelToolRequest,
    response: ModelToolResponse,
    /,
) -> Sequence[MultimodalContentPart]:
    # The direct output of a finished call, as it was streamed while the tool was running.
    # An error response mixes partial output with the error, so it is left to the model.
    if response.status != "success":
        return ()

    if request_handling(toolbox, request) != "output":
        return ()

    return tuple(_stamped(part, request) for part in response.content.parts)


def request_handling(
    toolbox: Toolbox,
    request: ModelToolRequest,
    /,
) -> ModelToolHandling:
    if request.handling is not None:
        return request.handling

    tool: Tool | None = toolbox.tools.get(request.tool)
    return tool.handling if tool is not None else "response"


def _stamped[Chunk: ProcessingEvent | MultimodalContentPart](
    chunk: Chunk,
    request: ModelToolRequest,
    /,
) -> Chunk:
    return chunk.updating(
        meta=chunk.meta.updating(
            tool=request.tool,
            request=request.identifier,
        )
    )


def _delivering(
    requests: Collection[ModelToolRequest],
    /,
    *,
    stream: Callable[
        [ModelToolRequest],
        AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart],
    ],
    recording: ToolResponseRecording | None,
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    return _ordering_responses(
        _merging_output(
            stream_concurrently(
                *(
                    stream(request)
                    if recording is None
                    else _recorded_stream(stream(request), request=request, recording=recording)
                    for request in requests
                ),
                exhaustive=True,
            )
        ),
        order=tuple(request.identifier for request in requests),
    )


async def _recorded_stream(
    stream: AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart],
    /,
    *,
    request: ModelToolRequest,
    recording: ToolResponseRecording,
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    # Runs ahead of merging and ordering, so neither a slow consumer nor another tool delays
    # the recording. It is outside of the tool failure handling, a failure ends the round.
    try:
        async for chunk in stream:
            if isinstance(chunk, ModelToolResponse):
                yield await recording(request, chunk)

            else:
                yield chunk

    finally:
        await stream.aclose()


async def _interrupted_stream(
    request: ModelToolRequest,
    /,
) -> AsyncGenerator[ModelToolResponse]:
    yield interruption_response(request)


async def _merging_output(  # noqa: C901, PLR0912
    stream: AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart],
    /,
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    # request streaming its output directly - the first one which produced any
    streaming: str | None = None
    finished: MutableSet[str] = set()
    # output of the other requests waiting for their turn, keyed in arrival order
    pending: dict[str, MutableSequence[MultimodalContentPart]] = {}
    try:
        async for chunk in stream:
            if isinstance(chunk, ProcessingEvent):
                yield chunk  # events are delivered as they come

            elif isinstance(chunk, ModelToolResponse):
                yield chunk  # responses are delivered as they come
                finished.add(chunk.identifier)
                if chunk.identifier != streaming:
                    continue  # the streaming request goes on

                # the streaming request ended - deliver the waiting output in order,
                # the first request still running takes over the streaming
                streaming = None
                while pending and streaming is None:
                    request: str = next(iter(pending))
                    for part in pending.pop(request):
                        yield part

                    if request not in finished:
                        streaming = request

            else:
                request: str = chunk.meta.get_str("request", default="")
                if streaming is None:
                    streaming = request

                if streaming == request:
                    yield chunk  # stream directly

                else:
                    pending.setdefault(request, []).append(chunk)

    finally:
        await stream.aclose()  # release the merged stream

    # everything ended - deliver whatever output is still waiting
    for output in pending.values():
        for part in output:
            yield part


def _record_invocation(
    tool: str,
    /,
    *,
    status: Literal["unknown", "call_error", "error", "success"],
) -> None:
    ctx.record_info(
        metric="tool.invocations",
        value=1,
        unit="count",
        kind="counter",
        attributes={"tool.name": tool, "tool.status": status},
    )


def _is_reportable(exc: Exception, /) -> bool:
    # the messages of these exceptions are written to be shown to the model, anything
    # else may carry secrets
    return isinstance(exc, ToolArgumentsException | ToolError)


def _failure_content(exc: Exception, /) -> str:
    if _is_reportable(exc):
        return f"<error>{_truncated(str(exc))}</error>"

    return f"<error>Tool execution failed with {type(exc).__name__}</error>"


def _log_failure(
    request: ModelToolRequest,
    exc: Exception,
    /,
    *,
    stage: str,
) -> None:
    if isinstance(exc, ToolArgumentsException):
        ctx.log_error(
            f"Tool `{request.tool}` request [{request.identifier}] failed due to {stage}: {exc}",
            exception=exc,
        )

    elif isinstance(exc, ToolError):
        # the message is safe, but the traceback may chain the failure it was raised from
        ctx.log_error(
            f"Tool `{request.tool}` request [{request.identifier}] failed due to {stage}: {exc}",
        )

    else:  # message and traceback of arbitrary errors may contain secrets
        ctx.log_error(
            f"Tool `{request.tool}` request [{request.identifier}] failed"
            f" due to {stage}: {type(exc).__name__}",
        )


def _call_failure(exc: Exception, /, *, tool: str) -> ToolException:
    if isinstance(exc, ToolError):
        return ToolException(str(exc), tool=tool)

    # messages of arbitrary errors may contain secrets - only the type is kept
    return ToolException(f"Tool {tool} call failed with {type(exc).__name__}", tool=tool)


def _truncated(message: str, /, *, limit: int = 500) -> str:
    if len(message) <= limit:
        return message

    return f"{message[:limit]}..."


async def _ordering_responses(
    stream: AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart],
    /,
    *,
    order: Sequence[str],
) -> AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart]:
    # responses are released in the order of requests, early ones wait for the preceding
    # ones, everything else passes through untouched
    awaiting: deque[str] = deque(order)
    held: dict[str, deque[ModelToolResponse]] = {}
    try:
        async for chunk in stream:
            if not isinstance(chunk, ModelToolResponse) or chunk.identifier not in awaiting:
                yield chunk
                continue

            held.setdefault(chunk.identifier, deque()).append(chunk)
            while awaiting and held.get(awaiting[0]):
                yield held[awaiting[0]].popleft()
                awaiting.popleft()

    finally:
        await stream.aclose()  # release the merged stream

    # nothing else is coming - deliver whatever is still held, i.e. when a request
    # never produced its response
    for waiting in held.values():
        for response in waiting:
            yield response
