from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextvars import Context, ContextVar, copy_context
from re import sub
from typing import Any, Final, NamedTuple, NoReturn, Self, final, overload
from uuid import UUID, uuid4

from haiway import ContextMissing, Meta, MetaValues, State, TypeSpecification, ctx

from draive.agents._guardrails import checked_content
from draive.agents._loop import ANSWER_EVENT, generative_turn
from draive.agents._turns import BackgroundStart
from draive.agents.state import AgentMemory, current_thread
from draive.agents.types import (
    AgentDiscarding,
    AgentExecuting,
    AgentGuardrail,
    AgentGuardrails,
    AgentIdentity,
    AgentMailboxFull,
    AgentMessage,
    AgentReentrant,
    AgentResuming,
    AgentSending,
    AgentThread,
    AgentThreadBusy,
    AgentUnsupported,
)
from draive.models import (
    ModelInstructions,
    ModelOutputSelection,
    ModelReasoningChunk,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.models.types import ModelInput, ModelToolHandling
from draive.multimodal import (
    Multimodal,
    MultimodalContent,
    MultimodalContentPart,
    Template,
    TemplatesRepository,
    TextContent,
)
from draive.skills import Skill
from draive.steps import Step, StepOutputChunk
from draive.tools import Tool, Toolbox, ToolError, tool
from draive.tools.types import ToolOutputChunk
from draive.utils import ProcessingEvent
from draive.utils.limits import DEFAULT_MAX_ITERATIONS, verify_max_iterations

__all__ = (
    "Agent",
    "agent_sending_tool",
)

# How many turns can follow each other when each is started in the background by a message sent
# from the previous one. Agents answering each other that way would never end otherwise.
_MAX_BACKGROUND_CHAIN: Final[int] = 8


class _Running(NamedTuple):
    # executions of respond and resume whose code is running, outermost first
    enclosing: Sequence[UUID] = ()
    # turns started in the background one by another up to here
    chain: int = 0
    # queued message the turn is started for, calls made within that turn never see it
    started_by: UUID | None = None


# AgentThread can't tell what is running: a scope entered by a generator stays visible to its
# consumer between the chunks, so a consumer starting another call there would look like the agent
# reaching itself. This variable is set only while a single step of the driven stream runs and never
# while its consumer does, tasks started by the step inherit it with their context.
_running: ContextVar[_Running] = ContextVar("AgentRunning", default=_Running())  # noqa: B039


@final
class _OuterScope(State):
    # Context the outermost of the open streams was started in, tasks spawned there outlive all of
    # them. Consumers of a stream see its scope between the chunks, so it is bound along with that
    # scope: a task spawned there by a consumer would hold the stream, which can hold the task.
    context: Context

    @classmethod
    def current(cls) -> Self:
        return ctx.state(cls) if ctx.contains_state(cls) else cls(context=copy_context())


@final
class Agent:
    """Immutable async worker exposing a scoped streaming execution interface.

    Parameters
    ----------
    identity : AgentIdentity
        Immutable metadata identifying the agent.
    executing : AgentExecuting
        Async executor handling incoming messages.
    sending : AgentSending | None, default=None
        Async callable queuing a message, ``None`` when not supported.
    resuming : AgentResuming | None, default=None
        Async generator continuing a thread, ``None`` when not supported.
    discarding : AgentDiscarding | None, default=None
        Async callable dropping unfinished work, ``None`` when not supported.

    Attributes
    ----------
    identity : AgentIdentity
        Immutable metadata identifying the agent.
    """

    @overload
    @classmethod
    def noop(
        cls,
        agent: AgentIdentity,
    ) -> Self: ...

    @overload
    @classmethod
    def noop(
        cls,
        agent: str,
        *,
        description: str = "",
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @classmethod
    def noop(
        cls,
        agent: AgentIdentity | str,
        *,
        description: str = "",
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a no operation agent.

        Parameters
        ----------
        agent : AgentIdentity | str
            Human-readable agent name or full identity.
        description : str, default=""
            Short description of the agent's purpose.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the agent identity.

        Returns
        -------
        Self
            Agent without operations.
        """

        async def noop(
            message: AgentMessage,
        ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
            return  # do not emit anything
            yield  # converts to AsyncGenerator

        identity: AgentIdentity = _identity(agent, description=description, meta=meta)

        return cls(
            identity=identity,
            executing=noop,
        )

    @overload
    @classmethod
    def generative(
        cls,
        agent: AgentIdentity,
        *,
        instructions: Template | ModelInstructions,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        guardrails: AgentGuardrails | None = None,
    ) -> Self: ...

    @overload
    @classmethod
    def generative(
        cls,
        agent: str,
        *,
        description: str = "",
        instructions: Template | ModelInstructions,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        guardrails: AgentGuardrails | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @classmethod
    def generative(
        cls,
        agent: AgentIdentity | str,
        *,
        description: str = "",
        instructions: Template | ModelInstructions,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        guardrails: AgentGuardrails | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a model-backed agent using the completion-and-tools loop.

        Parameters
        ----------
        agent : AgentIdentity | str
            Human-readable agent name or full identity.
        description : str, default=""
            Short description of the agent's purpose.
        instructions : Template | ModelInstructions
            Instructions passed to the configured generative model.
        tools : Toolbox | Iterable[Tool], default=Toolbox.empty
            Tools available to the model while handling requests.
        memory : AgentMemory, default=AgentMemory.disabled
            Memory providing the context of each turn and storing its work.
            Defaults to a no-op memory scoped to a single turn. With a memory
            providing turns, as the built-in ones do, turns of a thread run one
            at a time and each step is stored when it happens. A turn failing
            with an error or abandoned mid-stream keeps its finished steps.
            ``resume`` or ``respond`` with the same message continues them,
            another message closes them and ``discard`` drops them. What the
            provider rejected is not sent again after another message:
            messages are dropped and tool results replaced with an error, also
            those which were the last answer. With any other memory context is
            remembered only when the turn completes and its output stream is
            fully consumed. Tools returned by
            ``memory.prepare`` extend ``tools`` for the duration of the turn,
            replacing provided tools using the same names.
        output : ModelOutputSelection, default="auto"
            Output selection mode forwarded to model completion.
        max_iterations : int | None, default=32
            Maximum number of completion iterations within a single turn,
            including those answering messages sent while it was running.
            ``None`` removes the limit.
        guardrails : AgentGuardrails | None, default=None
            Guardrails run on messages, tool results and final answers. Without
            them nothing is checked, those bound in the scope are not used. An
            answer is held until it was checked, unless ``output_streaming`` is
            set.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the agent identity.

        Returns
        -------
        Self
            Agent instance running a completion-and-tools loop, supporting
            ``send``, ``resume`` and ``discard`` when its memory provides turns.

        Raises
        ------
        ValueError
            When ``max_iterations`` is lower than 1.
        AgentException
            When running the agent exceeds ``max_iterations`` completion iterations.
        """
        verify_max_iterations(max_iterations)
        identity: AgentIdentity = _identity(agent, description=description, meta=meta)

        async def resolve_instructions() -> ModelInstructions:
            return await TemplatesRepository.resolved_str(
                instructions,
                attribute="instructions.template",
            )

        return cls._generative(
            identity,
            instructions=resolve_instructions,
            toolbox=Toolbox.of(tools),
            memory=memory,
            output=output,
            max_iterations=max_iterations,
            guardrails=guardrails,
        )

    @overload
    @classmethod
    def from_skill(
        cls,
        skill: Skill,
        *,
        identity: AgentIdentity,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        guardrails: AgentGuardrails | None = None,
    ) -> Self: ...

    @overload
    @classmethod
    def from_skill(
        cls,
        skill: Skill,
        *,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        guardrails: AgentGuardrails | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @classmethod
    def from_skill(
        cls,
        skill: Skill,
        *,
        identity: AgentIdentity | None = None,
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: AgentMemory = AgentMemory.disabled,
        output: ModelOutputSelection = "auto",
        guardrails: AgentGuardrails | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a model-backed agent from an Agent Skill.

        Nothing is read from the skill here: its instructions are loaded with
        ``skill.instructions()`` at the start of every turn, and its files are
        read by the added resources tool when the model requests them.

        Parameters
        ----------
        skill : Skill
            Skill providing discovery metadata, instructions, and resources.
        identity : AgentIdentity | None, default=None
            Identity of the agent. When omitted, it is created from the name,
            description and metadata of the skill.
        tools : Toolbox | Iterable[Tool], default=Toolbox.empty
            Additional tools available while handling requests.
        memory : AgentMemory, default=AgentMemory.disabled
            Memory providing the context of each turn and storing its work.
            Defaults to a no-op memory scoped to a single turn. With a memory
            providing turns, as the built-in ones do, turns of a thread run one
            at a time and each step is stored when it happens. A turn failing
            with an error or abandoned mid-stream keeps its finished steps.
            ``resume`` or ``respond`` with the same message continues them,
            another message closes them and ``discard`` drops them. What the
            provider rejected is not sent again after another message:
            messages are dropped and tool results replaced with an error, also
            those which were the last answer. With any other memory context is
            remembered only when the turn completes and its output stream is
            fully consumed. Tools returned by
            ``memory.prepare`` extend ``tools`` for the duration of the turn,
            replacing provided tools using the same names.
        output : ModelOutputSelection, default="auto"
            Output selection mode forwarded to model completion.
        guardrails : AgentGuardrails | None, default=None
            Guardrails run on messages, tool results and final answers. Without
            them nothing is checked, those bound in the scope are not used. An
            answer is held until it was checked, unless ``output_streaming`` is
            set.
        meta : Meta | MetaValues | None, default=None
            Additional metadata merged with the skill metadata and attached to
            the created identity, not used with an explicit ``identity``.

        Returns
        -------
        Self
            Agent instance configured from skill metadata and instructions,
            supporting ``send``, ``resume`` and ``discard`` when its memory
            provides turns.

        Raises
        ------
        SkillException
            When running a turn fails to load the skill instructions.
        """

        if identity is None:
            identity = AgentIdentity.of(
                name=skill.name,
                description=skill.description,
                meta=skill.meta.merged_with(meta),
            )

        resolved_toolbox: Toolbox
        if isinstance(tools, Toolbox):
            resolved_toolbox = tools.with_tools(skill.resources_tool())

        else:
            resolved_toolbox = Toolbox.of(*tools, skill.resources_tool())

        return cls._generative(
            identity,
            # loaded at the start of every turn, the skill reads nothing until then
            instructions=skill.instructions,
            toolbox=resolved_toolbox,
            memory=memory,
            output=output,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            guardrails=guardrails,
        )

    @classmethod
    def _generative(
        cls,
        identity: AgentIdentity,
        /,
        *,
        instructions: Callable[[], Awaitable[ModelInstructions]],
        toolbox: Toolbox,
        memory: AgentMemory,
        output: ModelOutputSelection,
        max_iterations: int | None,
        guardrails: AgentGuardrails | None,
    ) -> Self:
        used_guardrails: AgentGuardrails = guardrails or AgentGuardrails()

        def turn(message: ModelInput | None, /) -> AsyncGenerator[StepOutputChunk]:
            return generative_turn(
                message,
                identity=identity,
                instructions=instructions,
                toolbox=toolbox,
                memory=memory,
                output=output,
                max_iterations=max_iterations,
                guardrails=used_guardrails,
            )

        async def send(message: AgentMessage) -> None:
            element: ModelInput = await _message_input(message, used_guardrails.input)
            await memory.enqueue(current_thread(), element)

        def resume() -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
            return _visible_output(turn(None))

        async def discard() -> None:
            await memory.discard(current_thread())

        return cls(
            identity=identity,
            executing=_message_executing(turn, used_guardrails.input),
            sending=send if memory.supports_turns else None,
            resuming=resume if memory.supports_turns else None,
            discarding=discard if memory.supports_turns else None,
        )

    @overload
    @classmethod
    def steps(
        cls,
        /,
        step: Step,
        *steps: Step,
        agent: AgentIdentity,
    ) -> Self: ...

    @overload
    @classmethod
    def steps(
        cls,
        /,
        step: Step,
        *steps: Step,
        agent: str,
        description: str = "",
        meta: Meta | MetaValues | None = None,
    ) -> Self: ...

    @classmethod
    def steps(
        cls,
        /,
        step: Step,
        *steps: Step,
        agent: AgentIdentity | str,
        description: str = "",
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an agent from one or more ``Step`` pipeline stages.

        Parameters
        ----------
        step : Step
            First step executed on the initial context holding the incoming
            message as input.
        *steps : Step
            Additional steps executed sequentially after ``step``.
        agent : AgentIdentity | str
            Human-readable agent name or full identity.
        description : str, default=""
            Short description of the agent's purpose.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the agent identity.

        Returns
        -------
        Self
            Agent instance exposing only visible content and processing events.

        Notes
        -----
        The wrapped execution seeds the pipeline context with the incoming
        message as ``ModelInput``, runs ``step`` and ``*steps``, and filters
        out reasoning and tool protocol chunks from the public output stream.
        Memory is not applied implicitly - compose ``AgentMemory`` steps
        (``recall_step``, ``remember_step``) into the pipeline where needed.
        There is no step equivalent of ``memory.prepare`` - a step cannot
        contribute the tools it produces to the toolbox of a subsequent
        completion step - so preparation and memory tools are available only
        in ``generative`` and ``from_skill``. Those also use turns of the
        memory, while memory steps neither wait for a turn nor store unfinished
        work. The agent does not know what its steps use, so ``send``, ``resume``
        and ``discard`` raise ``AgentUnsupported``.
        """

        identity: AgentIdentity = _identity(agent, description=description, meta=meta)

        pipeline: Step = Step.sequence(step, *steps)

        return cls(
            identity=identity,
            executing=_message_executing(lambda message: pipeline.stream((message,)), ()),
        )

    __slots__ = (
        "_discarding",
        "_executing",
        "_resuming",
        "_sending",
        "identity",
    )

    identity: AgentIdentity
    _executing: AgentExecuting
    _sending: AgentSending | None
    _resuming: AgentResuming | None
    _discarding: AgentDiscarding | None

    def __init__(
        self,
        identity: AgentIdentity,
        executing: AgentExecuting,
        *,
        sending: AgentSending | None = None,
        resuming: AgentResuming | None = None,
        discarding: AgentDiscarding | None = None,
    ) -> None:
        """Initialize an agent from explicit identity and executor.

        Parameters
        ----------
        identity : AgentIdentity
            Immutable metadata identifying the agent.
        executing : AgentExecuting
            Async executor handling incoming messages.
        sending : AgentSending | None, default=None
            Async callable queuing a message, ``None`` when not supported.
        resuming : AgentResuming | None, default=None
            Async generator continuing a thread, ``None`` when not supported.
        discarding : AgentDiscarding | None, default=None
            Async callable dropping unfinished work, ``None`` when not supported.
        """
        self.identity: AgentIdentity
        object.__setattr__(
            self,
            "identity",
            identity,
        )
        self._executing: AgentExecuting
        object.__setattr__(
            self,
            "_executing",
            executing,
        )
        self._sending: AgentSending | None
        object.__setattr__(
            self,
            "_sending",
            sending,
        )
        self._resuming: AgentResuming | None
        object.__setattr__(
            self,
            "_resuming",
            resuming,
        )
        self._discarding: AgentDiscarding | None
        object.__setattr__(
            self,
            "_discarding",
            discarding,
        )

    def call(
        self,
        *,
        thread: UUID | None = None,
        input: Multimodal,  # noqa: A002
        meta: Meta | MetaValues | None = None,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Call the agent with raw multimodal input.

        Each call creates a new message. To repeat one after a failure use ``respond``
        with the same ``AgentMessage`` or ``resume`` the thread, calling again with the
        same input closes or drops the unfinished work and starts it anew.

        Parameters
        ----------
        thread : UUID | None, default=None
            Conversation thread identifier. When omitted, the current
            ``AgentThread`` thread is reused or a new one is created.
        input : Multimodal
            Input payload converted into an ``AgentMessage``.
        meta : Meta | MetaValues | None, default=None
            Metadata merged into the active ``AgentThread``.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of output chunks emitted by the agent.
        """
        return self.respond(_message_within(thread, input=input, meta=meta))

    def respond(
        self,
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Execute the agent for an already prepared message.

        When the agent uses a memory with turns it waits for the running turn of the
        thread. Repeating a message which was not answered yet continues its unfinished
        work. Any other message closes that work: what was finished stays in the history
        as a stopped request, and only the message and those queued by ``send`` are answered.
        When the last attempt at that work failed with ``ModelInputInvalid`` ahead of any
        output, what the rejected request had after the last output of the model is not sent
        again. Its messages are dropped, those queued by ``send`` included, and do not stay in
        the history. Each tool result is replaced there with an error telling the model that
        it was refused. When the last answer in the history is direct output of tools, such as
        of a handover, and no provider has begun to reply to a request with it, its tool results
        are replaced as well, and the answer with a note that it was refused. The message it
        answered stays an answered one. Only repeating the message or ``resume`` sends all of it
        once more, unchanged.
        An ``agent.answer`` event precedes each answer of the stream after the first one.

        Guardrails of the agent check the message before anything is stored or waited for,
        and each answer before it is passed on, unless ``AgentGuardrails.output_streaming``
        is set. A blocked answer is not stored and its messages stay unfinished work.

        Parameters
        ----------
        message : AgentMessage
            Message to process.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of output chunks emitted while handling the message.

        Raises
        ------
        AgentMessageHandled
            Raised when the message was answered before, the answer is in the history.
        AgentThreadBusy
            Raised when the turn was not granted in time.
        AgentReentrant
            Raised when the current turn of the thread waits for the call.
        GuardrailsException
            Raised when guardrails block the message or the answer, as
            ``GuardrailsFailure`` when they fail to check it in any mode.
        """
        return self._stream(
            thread=message.thread,
            meta=message.meta,
            executing=lambda: self._executing(message),
            activity="responding to message",
        )

    async def send(
        self,
        message: AgentMessage,
    ) -> None:
        """Queue a message for the current or the next turn of its thread.

        It returns once the message is stored, without waiting for an answer. A
        running turn takes the message before its next completion and answers it in
        its own output stream. Without a running turn nothing is started for it, the message
        waits for the next turn of the thread. A message which is already stored in the thread
        is not stored again. Guardrails of the agent check the message here, before it is
        stored, and not again in the turn taking it.

        The turn taking the message runs with the ``AgentThread`` of the ``respond`` or
        ``resume`` call owning it. Metadata of the message is stored with it, but tools
        called to answer it get ``AgentThread.meta`` of that call, not of the sender. Mind
        it when tools authorize by that metadata.

        Parameters
        ----------
        message : AgentMessage
            Message to queue.

        Returns
        -------
        None
            Completes once the message has been stored.

        Raises
        ------
        AgentMailboxFull
            Raised when the limit of queued messages is reached.
        AgentUnsupported
            Raised when the agent can't queue messages or its memory has no turns.
        GuardrailsException
            Raised when guardrails block the message, as ``GuardrailsFailure`` when they
            fail to check it in any mode. The message is not stored then.
        """
        if self._sending is None:
            raise self._unsupported("send")

        async with ctx.scope(
            f"agent.{self.identity.name}",
            self._thread(message.thread, meta=message.meta),
        ):
            await self._sending(message)

    def resume(
        self,
        *,
        thread: UUID,
        meta: Meta | MetaValues | None = None,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Continue unfinished work and answer queued messages of a thread.

        It takes a turn as ``respond`` does, but without a new message. Interrupted
        calls of tools which use haiway's ``@retry`` are executed again, those of other
        tools are reported to the model. Output stored before is not emitted again, the
        stream is empty when there is nothing left to do. A request rejected by the provider
        is sent again as it was, with the original messages and tool results.

        Guardrails of the agent check what is produced here, not what was stored before.

        Parameters
        ----------
        thread : UUID
            Conversation thread identifier.
        meta : Meta | MetaValues | None, default=None
            Metadata of the active ``AgentThread``.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of output chunks emitted while continuing the thread.

        Raises
        ------
        AgentUnsupported
            Raised by the call, not by the stream, when the agent can't continue threads
            or its memory has no turns.
        AgentThreadBusy
            Raised when the turn was not granted in time.
        AgentReentrant
            Raised when the current turn of the thread waits for the call.
        GuardrailsException
            Raised when guardrails block an answer, as ``GuardrailsFailure`` when they
            fail to check it in any mode.
        """
        if self._resuming is None:
            raise self._unsupported("resume")

        return self._stream(
            thread=thread,
            meta=meta,
            executing=self._resuming,
            activity="resuming",
        )

    async def discard(
        self,
        *,
        thread: UUID,
    ) -> None:
        """Drop unfinished work of a thread.

        It waits for a running turn. Messages the unfinished work had taken are dropped
        with it, while the ones still queued and everything already answered are kept.
        Use it when the stored work should not stay in the history as a stopped request. It is
        not needed after a provider rejects a request, the next message leaves out on its own
        what could be the cause. Discarding such a request does the same: direct output of tools
        which was the last answer and which no provider has accepted is replaced in the history,
        as ``respond`` describes. Otherwise the history does not change. When it fails, the work
        stays as it was and can be discarded again.

        Parameters
        ----------
        thread : UUID
            Conversation thread identifier.

        Returns
        -------
        None
            Completes once the work has been dropped.

        Raises
        ------
        AgentUnsupported
            Raised when the agent can't discard work or its memory has no turns.
        AgentThreadBusy
            Raised when the turn was not granted in time.
        AgentReentrant
            Raised when the current turn of the thread waits for the call.
        """
        if self._discarding is None:
            raise self._unsupported("discard")

        async with ctx.scope(
            f"agent.{self.identity.name}",
            self._thread(thread, meta=None),
        ):
            await self._discarding()

    def _thread(
        self,
        identifier: UUID,
        /,
        *,
        meta: Meta | MetaValues | None,
    ) -> AgentThread:
        return AgentThread(
            identifier=identifier,
            agent_uri=self.identity.uri,
            meta=Meta.of(meta),
            enclosing=_running.get().enclosing,
        )

    def _unsupported(
        self,
        operation: str,
        /,
    ) -> AgentUnsupported:
        return AgentUnsupported(f"Agent `{self.identity.name}` does not support `{operation}`")

    async def _stream(
        self,
        *,
        thread: UUID,
        meta: Meta | MetaValues | None,
        executing: AgentResuming,
        activity: str,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        agent_thread: AgentThread = self._thread(thread, meta=meta)
        outer: _OuterScope = _OuterScope.current()  # before entering any scope of the agent
        started_by: UUID | None = _running.get().started_by
        start: Sequence[State] = (
            (BackgroundStart(execution=agent_thread.execution, message=started_by),)
            if started_by is not None
            else ()
        )
        async with ctx.scope(f"agent.{self.identity.name}", agent_thread, outer, *start):
            ctx.log_info(f"Agent {self.identity.name} {activity} within thread {thread}")
            execution_stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = executing()
            try:
                while True:
                    try:
                        chunk: MultimodalContentPart | ProcessingEvent = await _executed_within(
                            agent_thread.execution,
                            anext(execution_stream),
                        )

                    except StopAsyncIteration:
                        break

                    yield chunk

            finally:
                await _executed_within(
                    agent_thread.execution,
                    execution_stream.aclose(),
                )

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        handling: ModelToolHandling = "response",
        meta: Meta | MetaValues | None = None,
    ) -> Tool:
        """Expose the agent as a tool sending messages to it.

        With ``"response"`` handling the model decides by the ``answer`` argument of each
        call if it waits for the answer. When it does not, the call returns at once and
        the answer stays in the history of the agent: a running turn of the thread takes
        the message, otherwise a turn is started in the background. That turn answers the
        message as ``respond`` does, closing unfinished work of an earlier one, and belongs to
        the scope the outermost agent was called in, which waits for it on exit. Its failure
        is only logged and nothing repeats it: messages it took wait as unfinished work for
        the next message, ``respond`` or ``resume``. Agents without memory turns have no
        ``answer`` argument, the call always waits. It does so with ``"output"`` handling as
        well.

        Parameters
        ----------
        name : str | None, default=None
            Tool name. When omitted, a name is derived from the agent identity
            and requested handling mode.
        description : str | None, default=None
            Tool description. When omitted, a description is derived from the
            agent identity and requested handling mode.
        handling : ModelToolHandling, default="response"
            Tool handling mode used when registering the generated tool.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the generated tool definition.

        Returns
        -------
        Tool
            Tool forwarding its ``message`` input to the agent.
        """
        tool_name: str = sub(r"[^A-Za-z0-9_-]+", "_", self.identity.name).strip("_-")
        action: str
        match handling:
            case "response":
                tool_name = f"agent_{tool_name}_send"
                action = f"Send a message to the {self.identity.name} agent."

            case "output":
                tool_name = f"agent_{tool_name}_handover"
                action = f"Hand over your task to the {self.identity.name} agent."

        return agent_sending_tool(
            lambda _: self,
            name=name if name is not None else tool_name,
            description=(
                description
                if description is not None
                else f"{action}\n\n{self.identity.description}"
            ),
            selection={},
            answer_optional=self.supports_background,
            handling=handling,
            meta=meta,
        )

    @property
    def supports_background(self) -> bool:
        """Tells if the agent can take messages without a caller waiting for the answer."""
        return self._sending is not None and self._resuming is not None

    def __setattr__(
        self,
        name: str,
        value: Any,
    ) -> NoReturn:
        raise AttributeError(
            f"Can't modify immutable {self.__class__.__qualname__},"
            f" attribute - '{name}' cannot be modified"
        )

    def __delattr__(
        self,
        name: str,
    ) -> NoReturn:
        raise AttributeError(
            f"Can't modify immutable {self.__class__.__qualname__},"
            f" attribute - '{name}' cannot be deleted"
        )


def _identity(
    agent: AgentIdentity | str,
    /,
    *,
    description: str,
    meta: Meta | MetaValues | None,
) -> AgentIdentity:
    if isinstance(agent, AgentIdentity):
        return agent

    return AgentIdentity.of(
        name=agent,
        description=description,
        meta=meta,
    )


def agent_sending_tool(
    resolve: Callable[[str | None], Agent],
    /,
    *,
    name: str,
    description: str,
    selection: Mapping[str, TypeSpecification],  # of the agent, empty for a fixed one
    answer_optional: bool,
    handling: ModelToolHandling,
    meta: Meta | MetaValues | None,
) -> Tool:
    properties: dict[str, TypeSpecification] = {
        **selection,
        "message": {
            "type": "string",
            "description": (
                "Message to the agent, with everything it has to know"
                if handling == "response"
                else "Task to be handed over to the agent"
            ),
        },
    }
    if answer_optional and handling == "response":
        properties["answer"] = {
            "type": "boolean",
            "description": (
                "Whether to wait for an answer of the agent."
                " true - the call lasts until the agent has finished and returns its answer,"
                " use it when you need the answer to go on."
                " false - the message is only sent and the call returns at once, the agent works"
                " on it on its own and its answer never reaches you, use it to inform the agent"
                " or to have something done without knowing the result."
            ),
        }

    @tool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": tuple(properties),
            "additionalProperties": False,
        },
        handling=handling,
        meta=meta,
    )
    async def agent_send(
        message: str,
        answer: bool = True,
        agent: str | None = None,
    ) -> AsyncGenerator[ToolOutputChunk]:
        selected: Agent = resolve(agent)
        if not answer and "answer" in properties:  # models can pass what they were not offered
            yield TextContent.of(await _sent_message(selected, message))
            return

        agent_stream: AsyncGenerator[ToolOutputChunk] = selected.call(input=message)
        try:
            async for chunk in agent_stream:
                if isinstance(chunk, ProcessingEvent) and chunk.event == ANSWER_EVENT:
                    yield TextContent.of("\n\n")  # the answers become a single content

                else:
                    yield chunk

        except AgentThreadBusy as exc:
            raise ToolError(
                "The agent is busy with other work of this conversation and did not take the"
                " message in time. Try again later or go on without it."
            ) from exc

        except AgentReentrant as exc:
            raise ToolError(
                "The agent can't answer, its current work waits for you to finish."
                + (
                    " Send the message again with `answer` set to false or go on without it."
                    if "answer" in properties and selected.supports_background
                    else " Do not repeat the call, go on without it."
                )
            ) from exc

        finally:
            await agent_stream.aclose()

    return agent_send


async def _sent_message(
    agent: Agent,
    content: str,
    /,
) -> str:
    if not agent.supports_background:
        raise ToolError(
            "The agent can only be called with `answer` set to true, the message was not sent."
        )

    message: AgentMessage = _message_within(None, input=content, meta=None)
    try:
        await agent.send(message)

    except AgentMailboxFull as exc:
        raise ToolError(
            "The agent has too many waiting messages, this one was not sent."
            " Try again later or go on without it."
        ) from exc

    # Always, a running turn could have ended just before the message was stored. The started one
    # waits for it and does nothing when the message is not queued anymore.
    running: _Running = _running.get()
    if running.chain < _MAX_BACKGROUND_CHAIN:
        try:
            _OuterScope.current().context.run(
                ctx.spawn,
                _background_turn,
                agent,
                message,
                running.chain + 1,
            )
            return "The message was sent. The agent works on it, its answer will not reach you."

        except ContextMissing, RuntimeError:
            pass  # no scope was there or it has already ended, nothing could wait for the turn

    return (
        "The message was stored, but no work was started for it. The agent reads it in its"
        " current turn or when it is called the next time, its answer will not reach you."
    )


async def _background_turn(
    agent: Agent,
    message: AgentMessage,  # already queued
    chain: int,
    /,
) -> None:
    # visible in this task only
    _running.set(_Running(chain=chain, started_by=message.identifier))
    try:
        agent_stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = agent.resume(
            thread=message.thread,
            meta=message.meta,
        )
        try:
            async for _ in agent_stream:
                pass  # answers are in the history

        finally:
            await agent_stream.aclose()

    except Exception as exc:
        # raised it would fail the outer scope, its text could quote the content
        ctx.log_error(
            f"Background turn of agent {agent.identity.uri} thread {message.thread}"
            f" failed: {type(exc).__name__}"
        )


def _message_within(
    thread: UUID | None,
    /,
    *,
    input: Multimodal,  # noqa: A002
    meta: Meta | MetaValues | None,
) -> AgentMessage:
    # a message for the given or the current thread, or a new one without any
    current: AgentThread | None = (
        ctx.state(AgentThread) if ctx.contains_state(AgentThread) else None
    )
    if thread is None:
        thread = current.identifier if current is not None else uuid4()

    return AgentMessage(
        thread=thread,
        content=MultimodalContent.of(input),
        meta=current.meta.merged_with(meta) if current is not None else Meta.of(meta),
    )


async def _message_input(
    message: AgentMessage,
    guardrails: Sequence[AgentGuardrail],
    /,
) -> ModelInput:
    # the only place where a message becomes an input, always before any use of a memory
    return ModelInput.of(
        await checked_content(guardrails, message.content, moderation="input"),
        meta=message.meta.with_identifier(message.identifier),
    )


def _message_executing(
    streaming: Callable[[ModelInput], AsyncGenerator[StepOutputChunk]],
    guardrails: Sequence[AgentGuardrail],
    /,
) -> AgentExecuting:
    async def execute(
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        output_stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = _visible_output(
            streaming(await _message_input(message, guardrails)),
        )
        try:
            async for chunk in output_stream:
                yield chunk

        finally:
            await output_stream.aclose()

    return execute


async def _visible_output(
    output_stream: AsyncGenerator[StepOutputChunk],
    /,
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    try:
        async for chunk in output_stream:
            if isinstance(chunk, ModelReasoningChunk | ModelToolRequest | ModelToolResponse):
                continue  # only content and events are visible

            yield chunk

    finally:
        await output_stream.aclose()


async def _executed_within[Result](
    execution: UUID,
    operation: Awaitable[Result],
    /,
) -> Result:
    running: _Running = _running.get()
    _running.set(_Running((*running.enclosing, execution), running.chain))
    try:
        return await operation

    finally:
        # not by a token - a dropped stream can be closed within another context
        _running.set(running)
