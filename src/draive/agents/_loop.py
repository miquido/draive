from asyncio import CancelledError, Lock
from collections.abc import AsyncGenerator, Awaitable, Callable, MutableSequence, Sequence
from typing import final

from haiway import ctx

from draive.agents._guardrails import checked_output, checked_response
from draive.agents._turns import is_answered, message_handled, message_identifier
from draive.agents.state import AgentMemory, current_thread
from draive.agents.types import (
    AgentException,
    AgentGuardrails,
    AgentIdentity,
    AgentThread,
)
from draive.models._context import (
    ContextAwaitingTools,
    ContextComplete,
    ContextContinuation,
    context_continuation,
    context_merged,
    interruption_response,
)
from draive.models.types import (
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelOutputChunk,
    ModelOutputSelection,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, MultimodalContentPart, TextContent
from draive.steps import StepOutputChunk
from draive.tools import Tool, Toolbox
from draive.tools._round import (
    ToolsRoundItem,
    model_round,
    recorded_direct_output,
    resumed_round,
    tools_round,
)
from draive.tools.toolbox import request_handling, reruns_interrupted
from draive.utils._tasks import cancellation_requested

__all__ = ("generative_turn",)


@final
class _Turn:
    """Turn of a thread, the only owner of its working context.

    The context changes only together with what the memory stores, so it always equals the
    merge of the stored snapshot and journal.
    """

    __slots__ = ("_guardrails", "_memory", "_recording", "_thread", "_toolbox", "context")

    def __init__(
        self,
        memory: AgentMemory,
        thread: AgentThread,
        context: ModelContext,
        *,
        toolbox: Toolbox,
        guardrails: AgentGuardrails,
    ) -> None:
        self._memory: AgentMemory = memory
        self._thread: AgentThread = thread
        self._toolbox: Toolbox = toolbox
        self._guardrails: AgentGuardrails = guardrails
        # tools of a round end concurrently, while resources of a memory can be exclusive
        self._recording: Lock = Lock()
        self.context: ModelContext = context

    async def receive(self) -> None:
        messages: Sequence[ModelInput] = await self._memory.receive(self._thread)
        self.context = context_merged(self.context, messages)

    async def record(
        self,
        item: ModelOutput | ModelToolResponse,
        /,
    ) -> None:
        async with self._recording:
            try:
                await self._memory.record(self._thread, item)

            except CancelledError as exc:
                if cancellation_requested():
                    raise  # actual cancellation of the turn, propagate

                # The memory awaited something cancelled. Merged streams take it for an end of
                # their source, the turn would go on without the item.
                raise AgentException(
                    f"Recording work of agent {self._thread.agent_uri}"
                    f" thread {self._thread.identifier} was cancelled from within"
                ) from exc

            self.context = context_merged(self.context, (item,))

    async def record_output(
        self,
        output: ModelOutput,
        /,
    ) -> None:
        if not output.tool_requests:  # only a final output is an answer
            output = await checked_output(self._guardrails, output)

        await self.record(output)

    async def record_response(
        self,
        request: ModelToolRequest,
        response: ModelToolResponse,
        /,
    ) -> ModelToolResponse:
        # checked ahead of recording, checks of parallel tools do not wait for each other
        if response != interruption_response(request):  # its text is fixed
            response = await checked_response(
                self._guardrails,
                request,
                response,
                handling=request_handling(self._toolbox, request),
            )

        await self.record(response)
        return response

    async def record_direct_output(
        self,
        streamed: ModelOutput,
        /,
        *,
        recorded: Sequence[MultimodalContentPart],
    ) -> None:
        if not self._guardrails.tools and not self._guardrails.output:
            return await self.record(streamed)

        # what was streamed is not checked, the responses recorded before are
        added: MutableSequence[MultimodalContentPart] = [
            *recorded_direct_output(self._toolbox, self.context)
        ]
        for part in recorded:  # it goes first, whatever the order of requests is
            added.remove(part)

        if recorded or added:  # otherwise the responses are left to the model
            await self.record(ModelOutput.of(MultimodalContent.of(*recorded, *added)))

    async def finish(self) -> bool:
        """Tells if the turn has ended, otherwise there are new messages to answer."""
        messages: Sequence[ModelInput] = await self._memory.finish(self._thread, self.context)
        self.context = context_merged(self.context, messages)
        return not messages


async def generative_turn(
    message: ModelInput | None,  # None when only continuing the stored work
    /,
    *,
    identity: AgentIdentity,
    instructions: Callable[[], Awaitable[ModelInstructions]],
    toolbox: Toolbox,
    memory: AgentMemory,
    output: ModelOutputSelection,
    max_iterations: int | None,
    guardrails: AgentGuardrails,
) -> AsyncGenerator[StepOutputChunk]:
    async with ctx.scope("agent.generative"):
        resolved_instructions: ModelInstructions = await instructions()
        thread: AgentThread = current_thread()
        memory_tools: Sequence[Tool] | None = await memory.prepare(
            thread=thread,
            instructions=resolved_instructions,
        )
        if memory_tools:  # skip empty to avoid pointless toolbox copy
            toolbox = toolbox.with_tools(*memory_tools)

        context: ModelContext = await memory.begin(thread, message)
        try:  # the turn is owned from now on, whatever happens it has to be released
            turn: _Turn = _Turn(
                memory,
                thread,
                context,
                toolbox=toolbox,
                guardrails=guardrails,
            )
            round_stream: AsyncGenerator[StepOutputChunk]
            # without turns there is no interrupted work, a completion always follows the message
            unfinished: bool = True
            if memory.supports_turns:
                round_stream = _continued_round(turn, message, thread=thread, toolbox=toolbox)
                try:
                    async for item in round_stream:
                        yield item

                finally:
                    await round_stream.aclose()

                unfinished = _is_unfinished(turn.context)

            iteration: int = 0
            while unfinished or not await turn.finish():
                if max_iterations is not None and iteration >= max_iterations:
                    raise AgentException(
                        f"Agent `{identity.name}` exceeded the limit of "
                        f"{max_iterations} completion iterations"
                    )

                async with ctx.scope(f"agent.generative.turn_{iteration}"):
                    await turn.receive()
                    round_stream = _completion_round(
                        turn,
                        instructions=resolved_instructions,
                        toolbox=toolbox,
                        output=output,
                        iteration=iteration,
                    )
                    try:
                        async for item in round_stream:
                            yield item

                    finally:
                        await round_stream.aclose()

                unfinished = _is_unfinished(turn.context)
                iteration += 1

        finally:
            memory.release(thread)


async def _continued_round(
    turn: _Turn,
    message: ModelInput | None,
    /,
    *,
    thread: AgentThread,
    toolbox: Toolbox,
) -> AsyncGenerator[StepOutputChunk]:
    # Completes the round the previous turn was interrupted in, if any.
    emitted: bool = False
    if _last_output(turn.context).tool_requests:
        recorded: Sequence[MultimodalContentPart] = recorded_direct_output(toolbox, turn.context)
        _log_interrupted_calls(turn.context, thread=thread, toolbox=toolbox)
        tools_stream: AsyncGenerator[StepOutputChunk] = _recorded_round(
            turn,
            resumed_round(toolbox, turn.context, recording=turn.record_response),
            recorded=recorded,
        )
        try:
            async for item in tools_stream:
                yield item

        finally:
            await tools_stream.aclose()

        # not what was streamed, guardrails could have withheld it
        emitted = _filled_parts(_last_output(turn.context).content) != _filled_parts(
            MultimodalContent.of(*recorded)
        )

    # The memory refuses a message with a stored answer. The answer could also be only due,
    # as the output of a tool recorded before the interruption, which is not emitted again.
    identifier: str | None = message_identifier(message) if message is not None else None
    if identifier is not None and not emitted and is_answered(identifier, turn.context):
        raise message_handled(thread, identifier)


async def _completion_round(
    turn: _Turn,
    /,
    *,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    output: ModelOutputSelection,
    iteration: int,
) -> AsyncGenerator[StepOutputChunk]:
    ctx.log_debug("Generating completion...")
    requests: Sequence[ModelToolRequest] = ()
    model_stream: AsyncGenerator[ModelOutputChunk | ModelOutput] = model_round(
        instructions=instructions,
        tools=toolbox.model_tools(iteration=iteration),
        context=turn.context,
        output=output,
        extra={},
    )
    try:
        async for item in model_stream:
            if isinstance(item, ModelOutput):
                # the only place where an output of the model, a final one included, joins the
                # turn - it is stored before any of its tools can start
                await turn.record_output(item)
                requests = item.tool_requests

            else:
                yield item

    finally:
        await model_stream.aclose()

    if not requests:
        return  # final output

    ctx.log_debug("...handling tool requests...")
    tools_stream: AsyncGenerator[StepOutputChunk] = _recorded_round(
        turn,
        tools_round(toolbox, requests, recording=turn.record_response),
        recorded=(),
    )
    try:
        async for item in tools_stream:
            yield item

    finally:
        await tools_stream.aclose()


async def _recorded_round(
    turn: _Turn,
    tools_stream: AsyncGenerator[ToolsRoundItem],
    /,
    *,
    recorded: Sequence[MultimodalContentPart],  # direct output from before the round
) -> AsyncGenerator[StepOutputChunk]:
    try:
        async for item in tools_stream:
            match item:
                case ModelOutput():
                    await turn.record_direct_output(item, recorded=recorded)

                case ModelInput():
                    pass  # each of its responses was recorded when its tool ended

                case _:
                    yield item

    finally:
        await tools_stream.aclose()


def _is_unfinished(context: ModelContext, /) -> bool:
    return not isinstance(context_continuation(context), ContextComplete)


def _last_output(context: ModelContext, /) -> ModelOutput:
    return next(
        (element for element in reversed(context) if isinstance(element, ModelOutput)),
        ModelOutput.of(),
    )


def _filled_parts(content: MultimodalContent, /) -> Sequence[MultimodalContentPart]:
    return tuple(part for part in content.parts if not isinstance(part, TextContent) or part.text)


def _log_interrupted_calls(
    context: ModelContext,
    /,
    *,
    thread: AgentThread,
    toolbox: Toolbox,
) -> None:
    continuation: ContextContinuation = context_continuation(context)
    interrupted: Sequence[ModelToolRequest] = (
        continuation.requests if isinstance(continuation, ContextAwaitingTools) else ()
    )
    if not interrupted:
        return  # all of them have ended, only what follows is missing

    rerun: int = sum(reruns_interrupted(toolbox, request) for request in interrupted)
    ctx.log_info(
        f"Interrupted tool calls of agent {thread.agent_uri} thread {thread.identifier}"
        f" - reported: {len(interrupted) - rerun}, rerun: {rerun}"
    )
