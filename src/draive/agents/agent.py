from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from contextvars import ContextVar
from re import sub
from typing import Any, NoReturn, Self, final, overload
from uuid import UUID, uuid4

from haiway import Meta, MetaValues, ctx

from draive.agents._guardrails import checked_content
from draive.agents._loop import generative_turn
from draive.agents.state import AgentMemory, current_thread
from draive.agents.types import (
    AgentDiscarding,
    AgentExecuting,
    AgentGuardrail,
    AgentGuardrails,
    AgentIdentity,
    AgentMessage,
    AgentResuming,
    AgentSending,
    AgentThread,
    AgentUnsupported,
)
from draive.models import (
    ModelContext,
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
)
from draive.skills import Skill
from draive.steps import Step, StepOutputChunk, StepState, StepStream
from draive.tools import Tool, Toolbox, tool
from draive.tools.types import ToolOutputChunk
from draive.utils import ProcessingEvent
from draive.utils.limits import DEFAULT_MAX_ITERATIONS, verify_max_iterations

__all__ = ("Agent",)

# Executions of respond and resume whose code is running, outermost first. AgentThread can't tell
# that: a scope entered by a generator stays visible to its consumer between the chunks, so a
# consumer starting another call there would look like the agent reaching itself. This variable is
# set only while a single step of the driven stream runs and never while its consumer does,
# tasks started by the step inherit it with their context.
_enclosing_executions: ContextVar[Sequence[UUID]] = ContextVar(
    "AgentEnclosingExecutions",
    default=(),
)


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

        identity: AgentIdentity
        if isinstance(agent, str):
            identity = AgentIdentity.of(
                name=agent,
                description=description,
                meta=meta,
            )

        else:
            identity = agent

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
            with an error or abandoned mid-stream keeps its finished steps, the
            next ``respond`` or ``resume`` continues them and ``discard`` drops
            them. With any other memory context is remembered only when the turn
            completes and its output stream is fully consumed. Tools returned by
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
            answer is streamed while it is generated and checked at its end, so
            the caller can already have received text that is then blocked or
            redacted.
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
        identity: AgentIdentity
        if isinstance(agent, str):
            identity = AgentIdentity.of(
                name=agent,
                description=description,
                meta=meta,
            )

        else:
            identity = agent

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
            with an error or abandoned mid-stream keeps its finished steps, the
            next ``respond`` or ``resume`` continues them and ``discard`` drops
            them. With any other memory context is remembered only when the turn
            completes and its output stream is fully consumed. Tools returned by
            ``memory.prepare`` extend ``tools`` for the duration of the turn,
            replacing provided tools using the same names.
        output : ModelOutputSelection, default="auto"
            Output selection mode forwarded to model completion.
        guardrails : AgentGuardrails | None, default=None
            Guardrails run on messages, tool results and final answers. Without
            them nothing is checked, those bound in the scope are not used. An
            answer is streamed while it is generated and checked at its end, so
            the caller can already have received text that is then blocked or
            redacted.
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
        pipeline: Step = Step.sequence(
            _generative_step(
                identity=identity,
                instructions=instructions,
                toolbox=toolbox,
                memory=memory,
                output=output,
                max_iterations=max_iterations,
                guardrails=used_guardrails,
            )
        )

        async def send(message: AgentMessage) -> None:
            element: ModelInput = await _message_input(message, used_guardrails.input)
            await memory.enqueue(current_thread(), element)

        def resume() -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
            return _visible_output(pipeline, ())  # there is no message to answer

        async def discard() -> None:
            await memory.discard(current_thread())

        return cls(
            identity=identity,
            executing=_message_executing(pipeline, used_guardrails.input),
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

        identity: AgentIdentity
        if isinstance(agent, str):
            identity = AgentIdentity.of(
                name=agent,
                description=description,
                meta=meta,
            )

        else:
            identity = agent

        return cls(
            identity=identity,
            executing=_message_executing(Step.sequence(step, *steps), ()),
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
        same input adds another message to the unfinished work.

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
        current: AgentThread | None
        if ctx.contains_state(AgentThread):
            current = ctx.state(AgentThread)

        else:
            current = None

        identifier: UUID
        if thread is not None:
            identifier = thread

        elif current is not None:
            identifier = current.identifier

        else:
            identifier = uuid4()

        return self.respond(
            AgentMessage(
                thread=identifier,
                content=MultimodalContent.of(input),
                meta=current.meta.merged_with(meta) if current is not None else Meta.of(meta),
            ),
        )

    def respond(
        self,
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Execute the agent for an already prepared message.

        When the agent uses a memory with turns it waits for the running turn of the
        thread, then continues unfinished work of the thread, if any, together with the
        message. Repeating a message which was not answered yet does not add it again.

        Guardrails of the agent check the message before anything is stored or waited for,
        and each answer after it was streamed. The caller can already have received text
        that is then blocked or redacted. A blocked answer is not stored and its messages
        stay unfinished work.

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
            Raised when called from within the current turn of the thread.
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
        its own output stream. Without a running turn the message waits for the next
        ``respond`` or ``resume``, nothing is started for it. A message which is already
        stored in the thread is not stored again. Guardrails of the agent check the message
        here, before it is stored, and not again in the turn taking it.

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
        tool calls are reported to the model or executed again, depending on
        ``interruption`` of each tool. Output stored before is not emitted again, the
        stream is empty when there is nothing left to do.

        Guardrails of the agent check what is produced here, not what was stored before.
        The caller can already have received text that is then blocked or redacted.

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
            Raised when called from within the current turn of the thread.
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
        Use it when the stored work itself makes every next turn fail.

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
            Raised when called from within the current turn of the thread.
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
            enclosing=_enclosing_executions.get(),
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
        async with ctx.scope(f"agent.{self.identity.name}", agent_thread):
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
        """Expose the agent as a callable tool.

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
            Tool forwarding its ``task`` input to the agent.
        """
        if name is None:
            name = _agent_tool_name(
                self.identity.name,
                handling=handling,
            )

        if description is None:
            match handling:
                case "response":
                    description = (
                        f"Request the {self.identity.name} agent to perform a task for you.\n"
                        f"\n{self.identity.description}"
                    )

                case "output":
                    description = (
                        f"Hand over your task to the {self.identity.name} agent.\n"
                        f"\n{self.identity.description}"
                    )

        task_description: str
        match handling:
            case "response":
                task_description = "Task to be performed by the agent"

            case "output":
                task_description = "Task to be handed over to the agent"

        @tool(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": task_description,
                    },
                },
                "required": ("task",),
                "additionalProperties": False,
            },
            handling=handling,
            meta=meta,
        )
        async def agent_request(
            task: str,
        ) -> AsyncGenerator[ToolOutputChunk]:
            agent_stream = self.call(input=task)
            try:
                async for chunk in agent_stream:
                    yield chunk

            finally:
                await agent_stream.aclose()

        return agent_request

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


def _agent_tool_name(
    agent_name: str,
    *,
    handling: ModelToolHandling,
) -> str:
    match handling:
        case "response":
            return f"agent_{sub(r'[^A-Za-z0-9_-]+', '_', agent_name).strip('_-')}_request"

        case "output":
            return f"agent_{sub(r'[^A-Za-z0-9_-]+', '_', agent_name).strip('_-')}_handover"


def _generative_step(
    *,
    identity: AgentIdentity,
    instructions: Callable[[], Awaitable[ModelInstructions]],
    toolbox: Toolbox,
    memory: AgentMemory,
    output: ModelOutputSelection,
    max_iterations: int | None,
    guardrails: AgentGuardrails,
) -> Step:
    async def step(
        state: StepState,
    ) -> StepStream:
        async with ctx.scope("agent.generative"):
            resolved_instructions: ModelInstructions = await instructions()

            thread: AgentThread = current_thread()

            memory_tools: Sequence[Tool] | None = await memory.prepare(
                thread=thread,
                instructions=resolved_instructions,
            )
            agent_tools: Toolbox
            if memory_tools:  # skip empty to avoid pointless toolbox copy
                agent_tools = toolbox.with_tools(*memory_tools)

            else:
                agent_tools = toolbox

            turn_stream: StepStream = generative_turn(
                state,
                identity=identity,
                thread=thread,
                memory=memory,
                instructions=resolved_instructions,
                toolbox=agent_tools,
                output=output,
                max_iterations=max_iterations,
                guardrails=guardrails,
            )
            try:
                async for chunk in turn_stream:
                    yield chunk

            finally:
                await turn_stream.aclose()

    return Step(step)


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
    pipeline: Step,
    guardrails: Sequence[AgentGuardrail],
    /,
) -> AgentExecuting:
    async def execute(
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        output_stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = _visible_output(
            pipeline,
            (await _message_input(message, guardrails),),
        )
        try:
            async for chunk in output_stream:
                yield chunk

        finally:
            await output_stream.aclose()

    return execute


async def _visible_output(
    step: Step,
    context: ModelContext,
    /,
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    steps_stream: AsyncGenerator[StepOutputChunk] = step.stream(context)
    try:
        async for chunk in steps_stream:
            if isinstance(chunk, ModelReasoningChunk):
                continue  # skip reasoning

            elif isinstance(chunk, ProcessingEvent):
                yield chunk  # pass events

            elif isinstance(chunk, ModelToolRequest):
                continue  # skip tools within output

            elif isinstance(chunk, ModelToolResponse):
                continue  # skip tools within output

            else:
                yield chunk  # pass content

    finally:
        await steps_stream.aclose()


async def _executed_within[Result](
    execution: UUID,
    operation: Awaitable[Result],
    /,
) -> Result:
    enclosing: Sequence[UUID] = _enclosing_executions.get()
    _enclosing_executions.set((*enclosing, execution))
    try:
        return await operation

    finally:
        # not by a token - a dropped stream can be closed within another context
        _enclosing_executions.set(enclosing)
