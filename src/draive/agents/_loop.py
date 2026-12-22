from asyncio import CancelledError, Lock, Task, current_task
from collections.abc import AsyncGenerator, Sequence
from typing import Any, final

from haiway import ctx

from draive.agents._guardrails import checked_output, checked_response
from draive.agents._turns import is_answered, message_identifier
from draive.agents.state import AgentMemory, has_turns
from draive.agents.types import (
    AgentException,
    AgentGuardrails,
    AgentIdentity,
    AgentMessageHandled,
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
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.steps import StepState, StepStream
from draive.tools import Toolbox
from draive.tools._round import (
    ToolsRoundItem,
    model_round,
    recorded_direct_output,
    resumed_round,
    tools_round,
)
from draive.tools.toolbox import request_handling, reruns_interrupted
from draive.utils import ProcessingEvent

__all__ = ("generative_turn",)

type _OutputItem = ModelOutputChunk | ModelToolResponse | ProcessingEvent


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
                task: Task[Any] | None = current_task()
                if task is not None and task.cancelling() > 0:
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
    ) -> None:
        if not self._guardrails.tools and not self._guardrails.output:
            return await self.record(streamed)

        # what was streamed is not checked, the responses recorded before are
        parts: Sequence[MultimodalContentPart] = recorded_direct_output(self._toolbox, self.context)
        if parts:  # otherwise the responses are left to the model
            await self.record(ModelOutput.of(MultimodalContent.of(*parts)))

    async def finish(self) -> bool:
        """Tells if the turn has ended, otherwise there are new messages to answer."""
        messages: Sequence[ModelInput] = await self._memory.finish(self._thread, self.context)
        self.context = context_merged(self.context, messages)
        return not messages


async def generative_turn(
    state: StepState,
    /,
    *,
    identity: AgentIdentity,
    thread: AgentThread,
    memory: AgentMemory,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    output: ModelOutputSelection,
    max_iterations: int | None,
    guardrails: AgentGuardrails,
) -> StepStream:
    # the state holds the message to answer, nothing when only continuing the stored work
    message: ModelInput | None = next(
        (element for element in state.context if isinstance(element, ModelInput)),
        None,
    )
    context: ModelContext = await memory.begin(thread, message)
    try:  # the turn is owned from now on, whatever happens it has to be released
        turn: _Turn = _Turn(
            memory,
            thread,
            context,
            toolbox=toolbox,
            guardrails=guardrails,
        )
        round_stream: AsyncGenerator[_OutputItem]
        # without turns there is no interrupted work, a completion always follows the message
        unfinished: bool = True
        if has_turns(memory):
            round_stream = _continued_round(turn, message, thread=thread, toolbox=toolbox)
            try:
                async for item in round_stream:
                    yield item

            finally:
                await round_stream.aclose()

            if turn.context is not context:  # replaced only when the round stored something
                yield state.replacing_context(turn.context)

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
                completion_stream: StepStream = _completion_round(
                    state,
                    turn,
                    instructions=instructions,
                    toolbox=toolbox,
                    output=output,
                    iteration=iteration,
                )
                try:
                    async for item in completion_stream:
                        yield item

                finally:
                    await completion_stream.aclose()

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
) -> AsyncGenerator[_OutputItem]:
    # Completes the round the previous turn was interrupted in, if any.
    emitted: bool = False
    if _last_requests(turn.context):
        _log_continuation(turn.context, thread=thread, toolbox=toolbox)
        tools_stream: AsyncGenerator[_OutputItem] = _recorded_round(
            turn,
            resumed_round(toolbox, turn.context, recording=turn.record_response),
        )
        try:
            async for item in tools_stream:
                emitted = emitted or isinstance(item, MultimodalContentPart)
                yield item

        finally:
            await tools_stream.aclose()

    # The memory refuses a message with a stored answer. The answer could also be only due,
    # as the output of a tool recorded before the interruption, which is not emitted again.
    identifier: str | None = message_identifier(message) if message is not None else None
    if identifier is not None and not emitted and is_answered(identifier, turn.context):
        raise AgentMessageHandled(
            f"Message {identifier} of agent {thread.agent_uri} thread {thread.identifier}"
            " has already been answered"
        )


async def _completion_round(
    state: StepState,
    turn: _Turn,
    /,
    *,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    output: ModelOutputSelection,
    iteration: int,
) -> StepStream:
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
                yield state.replacing_context(turn.context)

            else:
                yield item

    finally:
        await model_stream.aclose()

    if not requests:
        return  # final output

    ctx.log_debug("...handling tool requests...")
    tools_stream: AsyncGenerator[_OutputItem] = _recorded_round(
        turn,
        tools_round(toolbox, requests, recording=turn.record_response),
    )
    try:
        async for item in tools_stream:
            yield item

    finally:
        await tools_stream.aclose()

    yield state.replacing_context(turn.context)


async def _recorded_round(
    turn: _Turn,
    tools_stream: AsyncGenerator[ToolsRoundItem],
    /,
) -> AsyncGenerator[_OutputItem]:
    try:
        async for item in tools_stream:
            match item:
                case ModelOutput():
                    await turn.record_direct_output(item)

                case ModelInput():
                    pass  # each of its responses was recorded when its tool ended

                case _:
                    yield item

    finally:
        await tools_stream.aclose()


def _is_unfinished(context: ModelContext, /) -> bool:
    return not isinstance(context_continuation(context), ContextComplete)


def _last_requests(context: ModelContext, /) -> Sequence[ModelToolRequest]:
    for element in reversed(context):
        if isinstance(element, ModelOutput):
            return element.tool_requests

    return ()


def _log_continuation(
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
    rerun: int = sum(reruns_interrupted(toolbox, request) for request in interrupted)
    ctx.log_info(
        f"Continuing interrupted work of agent {thread.agent_uri} thread {thread.identifier}"
        f" - calls reported: {len(interrupted) - rerun}, rerun: {rerun}"
    )
