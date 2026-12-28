from asyncio import CancelledError, Lock
from collections.abc import AsyncGenerator, Awaitable, Callable, MutableSequence, Sequence
from typing import Final, final

from haiway import ctx

from draive.agents._guardrails import checked_output, checked_response
from draive.agents._turns import (
    BackgroundStart,
    direct_answer,
    ensure_not_answered,
    message_identifier,
)
from draive.agents.state import AgentMemory, current_thread
from draive.agents.types import (
    AgentException,
    AgentGuardrails,
    AgentIdentity,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
    AgentThreadBusy,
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
    ModelInputInvalid,
    ModelInstructions,
    ModelOutput,
    ModelOutputSelection,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, MultimodalContentPart, TextContent
from draive.steps import StepOutputChunk
from draive.tools import Tool, Toolbox
from draive.tools._round import (
    RoundItem,
    completion_round,
    recorded_direct_output,
    resumed_round,
)
from draive.tools.toolbox import request_handling, reruns_interrupted
from draive.utils import ProcessingEvent
from draive.utils._tasks import cancellation_requested

__all__ = (
    "ANSWER_EVENT",
    "generative_turn",
)

ANSWER_EVENT: Final[str] = "agent.answer"


@final
class _Turn:
    """Turn of a thread, the only owner of its working context.

    The context changes only together with what the memory stores, so it always equals the
    merge of the stored snapshot and journal.
    """

    __slots__ = (
        "_guardrails",
        "_memory",
        "_recording",
        "answered",
        "context",
        "thread",
        "toolbox",
    )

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
        self.thread: AgentThread = thread
        self.toolbox: Toolbox = toolbox
        self._guardrails: AgentGuardrails = guardrails
        # tools of a round end concurrently, while resources of a memory can be exclusive
        self._recording: Lock = Lock()
        self.context: ModelContext = context
        # whether an answer has ended behind it, the next one is another
        self.answered: bool = False

    async def receive(self) -> None:
        messages: Sequence[ModelInput] = await self._memory.receive(self.thread)
        self.context = context_merged(self.context, messages)

    async def record(
        self,
        item: ModelOutput | ModelToolResponse | AgentRequestRejected | AgentRequestAccepted,
        /,
    ) -> None:
        async with self._recording:
            try:
                await self._memory.record(self.thread, item)

            except CancelledError as exc:
                # merged streams take it for an end of their source, the turn would go on
                # without the item
                _ensure_requested(exc, thread=self.thread)
                raise

            if isinstance(item, ModelOutput | ModelToolResponse):
                self.context = context_merged(self.context, (item,))

    async def record_acceptance(self) -> None:
        # Tells that the provider has accepted an answer it did not give. Once is enough, the
        # context ends with another answer when the turn goes on.
        if direct_answer(self.context) is not None:
            await self._record_request(AgentRequestAccepted(), described="an accepted")

    async def record_rejection(self) -> None:
        await self._record_request(AgentRequestRejected(), described="a rejected")

    async def _record_request(
        self,
        item: AgentRequestRejected | AgentRequestAccepted,
        /,
        *,
        described: str,
    ) -> None:
        try:
            await self.record(item)

        except Exception as exc:  # the caller gets the reply or the rejection itself
            ctx.log_warning(
                f"Recording {described} request of agent {self.thread.agent_uri}"
                f" thread {self.thread.identifier} failed: {type(exc).__qualname__}"
            )

    def holds(
        self,
        *,
        completing: bool,  # otherwise it is about direct output of tools
    ) -> bool:
        if self._guardrails.output_streaming:
            return False

        return bool(self._guardrails.output) or (not completing and bool(self._guardrails.tools))

    async def checked_output(
        self,
        output: ModelOutput,
        /,
        *,
        held: Sequence[StepOutputChunk],
    ) -> tuple[ModelOutput, Sequence[StepOutputChunk]]:
        """The output to record and what is left to emit of it."""
        if output.tool_requests:  # only a final output is an answer
            return (output, held)

        checked: ModelOutput = await checked_output(self._guardrails, output)
        if checked is output or not held:
            return (checked, held)

        return (checked, checked.content.parts)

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
                handling=request_handling(self.toolbox, request),
            )

        await self.record(response)
        return response

    def checked_direct_output(
        self,
        produced: ModelOutput,
        /,
        *,
        recorded: Sequence[MultimodalContentPart],
    ) -> tuple[ModelOutput | None, Sequence[StepOutputChunk]]:
        """The output to record, if any, and what is left to emit of it."""
        if not self._guardrails.tools and not self._guardrails.output:
            return (produced, ())

        # what was produced is not checked, the responses recorded before are
        added: MutableSequence[MultimodalContentPart] = [
            *recorded_direct_output(self.toolbox, self.context)
        ]
        for part in recorded:  # it goes first, whatever the order of requests is
            added.remove(part)

        if not recorded and not added:
            return (None, ())  # the responses are left to the model

        output: ModelOutput = ModelOutput.of(MultimodalContent.of(*recorded, *added))
        return (output, output.content.parts if self.holds(completing=False) else ())

    def next_answer(self) -> ProcessingEvent:
        self.answered = False
        waiting: MutableSequence[str] = []
        for element in reversed(self.context):
            if isinstance(element, ModelOutput):
                break

            if (identifier := message_identifier(element)) is not None:
                waiting.append(identifier)

        return ProcessingEvent.of(ANSWER_EVENT, meta={"messages": (*reversed(waiting),)})

    async def finish(self) -> bool:
        """Tells if the turn has ended, otherwise there are new messages to answer."""
        messages: Sequence[ModelInput] = await self._memory.finish(self.thread, self.context)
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
        thread: AgentThread = current_thread()
        try:
            resolved_instructions: ModelInstructions = await instructions()
            memory_tools: Sequence[Tool] | None = await memory.prepare(
                thread=thread,
                instructions=resolved_instructions,
            )
            if memory_tools:  # skip empty to avoid pointless toolbox copy
                toolbox = toolbox.with_tools(*memory_tools)

            context: ModelContext | None = await _begun_context(memory, thread, message)
            if context is None:
                return  # finishing would take messages other turns are started for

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
                round_stream = _continued_round(turn, message)
                try:
                    async for item in round_stream:
                        yield item

                finally:
                    await round_stream.aclose()

                unfinished = _is_unfinished(turn.context)

            # Rounds of the request made before the interruption count as well for suggesting tools,
            # or a tool which has already run would be forced again.
            previous: int = _unfinished_rounds(turn.context)
            iteration: int = 0
            while unfinished or not await turn.finish():
                if max_iterations is not None and iteration >= max_iterations:
                    raise AgentException(
                        f"Agent `{identity.name}` exceeded the limit of "
                        f"{max_iterations} completion iterations"
                    )

                async with ctx.scope(f"agent.generative.turn_{iteration}"):
                    await turn.receive()
                    if turn.answered:
                        yield turn.next_answer()

                    round_stream = _recorded_round(
                        turn,
                        _requested_round(
                            turn,
                            completion_round(
                                instructions=resolved_instructions,
                                toolbox=toolbox,
                                context=turn.context,
                                output=output,
                                iteration=previous + iteration,
                                extra={},
                                recording=turn.record_response,
                            ),
                        ),
                        recorded=None,
                    )
                    try:
                        async for item in round_stream:
                            yield item

                    finally:
                        await round_stream.aclose()

                unfinished = _is_unfinished(turn.context)
                iteration += 1

        except CancelledError as exc:
            _ensure_requested(exc, thread=thread)
            raise

        finally:
            memory.release(thread)  # has no effect unless the turn is owned


async def _begun_context(
    memory: AgentMemory,
    thread: AgentThread,
    message: ModelInput | None,
    /,
) -> ModelContext | None:
    # Gives nothing when a turn started in the background is not needed.
    if BackgroundStart.message_of(thread) is None:
        return await memory.begin(thread, message)

    try:
        if context := await memory.begin(thread, message):
            return context

        ctx.log_debug(
            f"Nothing to start for agent {thread.agent_uri} thread {thread.identifier},"
            " another turn has taken the message"
        )

    except AgentThreadBusy:
        # nobody waits for this turn, the running one takes the message unless it fails
        ctx.log_info(  # the timeout itself was already warned about
            f"Background turn of agent {thread.agent_uri} thread {thread.identifier}"
            " did not start in time, the message is left to the running or the next turn"
        )

    return None


async def _continued_round(
    turn: _Turn,
    message: ModelInput | None,
    /,
) -> AsyncGenerator[StepOutputChunk]:
    # Completes the round the previous turn was interrupted in, if any.
    emitted: bool = False
    if _last_output(turn.context).tool_requests:
        recorded: Sequence[MultimodalContentPart] = recorded_direct_output(
            turn.toolbox, turn.context
        )
        continuation: ContextContinuation = context_continuation(turn.context)
        # none when all of them have ended, then only what follows them is missing
        interrupted: Sequence[ModelToolRequest] = (
            continuation.requests if isinstance(continuation, ContextAwaitingTools) else ()
        )
        if interrupted:
            rerun: int = sum(reruns_interrupted(turn.toolbox, request) for request in interrupted)
            ctx.log_info(
                f"Interrupted tool calls of agent {turn.thread.agent_uri}"
                f" thread {turn.thread.identifier}"
                f" - reported: {len(interrupted) - rerun}, rerun: {rerun}"
            )

        tools_stream: AsyncGenerator[StepOutputChunk] = _recorded_round(
            turn,
            resumed_round(
                turn.toolbox,
                interrupted,
                recorded=recorded,
                recording=turn.record_response,
            ),
            recorded=recorded,
        )
        try:
            async for item in tools_stream:
                yield item

        finally:
            await tools_stream.aclose()

        # Not what was streamed, guardrails could have withheld it. Held output is emitted whole,
        # what was recorded before the interruption included.
        emitted = turn.holds(completing=False) or (
            _filled_parts(_last_output(turn.context).content)
            != _filled_parts(MultimodalContent.of(*recorded))
        )

    # The memory refuses a message with a stored answer. The answer could also be only due,
    # as the output of a tool recorded before the interruption, which is not emitted again.
    if not emitted:
        ensure_not_answered(message, turn.context, thread=turn.thread)


async def _requested_round(
    turn: _Turn,
    round_stream: AsyncGenerator[RoundItem],
    /,
) -> AsyncGenerator[RoundItem]:
    # Stores that the request was rejected, or accepted when the first item comes, all of them come
    # from the provider. Later there is already output and the error can also come from a tool.
    received: bool = False
    try:
        async for item in round_stream:
            if not received:
                received = True
                if not isinstance(item, ModelOutput):  # recording it tells the same
                    await turn.record_acceptance()

            yield item

    except ModelInputInvalid:
        if not received:
            await turn.record_rejection()

        raise

    finally:
        await round_stream.aclose()


async def _recorded_round(
    turn: _Turn,
    round_stream: AsyncGenerator[RoundItem],
    /,
    *,
    recorded: Sequence[MultimodalContentPart] | None,  # None ahead of a completion
) -> AsyncGenerator[StepOutputChunk]:
    # The round does not advance until the next item is requested. That is what stores the output
    # of the model before any of its tools can start, keep recording it ahead of the next item.
    # Content is always passed on before it is stored as an answer, or an interruption between
    # them would lose it.
    completing: bool = recorded is None
    # an answer completed here counts even when empty, one only stored now was passed on by
    # the interrupted turn
    answering: bool = completing
    held: MutableSequence[StepOutputChunk] = []
    try:
        async for item in round_stream:
            match item:
                case ModelOutput():
                    output: ModelOutput | None
                    remaining: Sequence[StepOutputChunk]
                    if completing:
                        output, remaining = await turn.checked_output(item, held=held)

                    else:
                        output, remaining = turn.checked_direct_output(
                            item,
                            recorded=recorded or (),
                        )

                    completing = False
                    for chunk in remaining:
                        answering = True
                        yield chunk

                    if output is not None:
                        await turn.record(output)
                        turn.answered = answering and not output.tool_requests

                case ModelInput():
                    pass  # each response was recorded when its tool ended

                case ProcessingEvent() | ModelToolResponse():
                    yield item

                case _ if turn.holds(completing=completing):
                    held.append(item)  # direct output is emitted from the responses instead

                case _:
                    answering = True
                    yield item

    finally:
        await round_stream.aclose()


def _ensure_requested(
    cancellation: CancelledError,
    /,
    *,
    thread: AgentThread,
) -> None:
    # A memory or a model can await something cancelled while nobody cancelled the turn. The
    # caller would take it for its own cancellation and lose the failure.
    if not cancellation_requested():
        raise AgentException(
            f"Turn of agent {thread.agent_uri} thread {thread.identifier} was cancelled from within"
        ) from cancellation


def _is_unfinished(context: ModelContext, /) -> bool:
    return not isinstance(context_continuation(context), ContextComplete)


def _unfinished_rounds(context: ModelContext, /) -> int:
    # model outputs behind the last answer, each of them requested tools
    rounds: int = 0
    for element in reversed(context):
        if isinstance(element, ModelOutput):
            if not element.tool_requests:
                break

            rounds += 1

    return rounds


def _last_output(context: ModelContext, /) -> ModelOutput:
    return next(
        (element for element in reversed(context) if isinstance(element, ModelOutput)),
        ModelOutput.of(),
    )


def _filled_parts(content: MultimodalContent, /) -> Sequence[MultimodalContentPart]:
    return tuple(part for part in content.parts if not isinstance(part, TextContent) or part.text)
