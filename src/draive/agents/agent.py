from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from re import sub
from typing import Any, NoReturn, Self, final, overload
from uuid import UUID, uuid4

from haiway import Meta, MetaValues, ctx

from draive.agents.state import AgentMemory, current_thread
from draive.agents.types import (
    AgentException,
    AgentExecuting,
    AgentIdentity,
    AgentMessage,
    AgentThread,
)
from draive.models import (
    ModelInstructions,
    ModelOutput,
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
from draive.steps import Step, StepState, StepStream
from draive.tools import Tool, Toolbox, tool
from draive.tools._round import RoundItem, completion_round
from draive.tools.types import ToolOutputChunk
from draive.utils import ProcessingEvent
from draive.utils.limits import DEFAULT_MAX_ITERATIONS, verify_max_iterations

__all__ = ("Agent",)


@final
class Agent:
    """Immutable async worker exposing a scoped streaming execution interface.

    Parameters
    ----------
    identity : AgentIdentity
        Immutable metadata identifying the agent.
    executing : AgentExecuting
        Async executor handling incoming messages.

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
            Memory used to prepare and recall context before each turn and
            persist it afterwards. Defaults to a no-op memory scoped to a
            single turn. Context is remembered only when the turn completes
            and its output stream is fully consumed - turns abandoned
            mid-stream or failing with an error are not persisted. Tools
            returned by ``memory.prepare`` extend ``tools`` for the duration
            of the turn, replacing provided tools using the same names.
        output : ModelOutputSelection, default="auto"
            Output selection mode forwarded to model completion.
        max_iterations : int | None, default=32
            Maximum number of completion iterations within a single turn.
            ``None`` removes the limit.
        meta : Meta | MetaValues | None, default=None
            Additional metadata attached to the agent identity.

        Returns
        -------
        Self
            Agent instance running a completion-and-tools loop step, with
            memory applied around it.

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
            if isinstance(instructions, Template):
                ctx.record_info(attributes={"instructions.template": instructions.identifier})
                return await TemplatesRepository.resolve_str(instructions)

            return instructions

        return cls.steps(
            _generative_step(
                identity=identity,
                instructions=resolve_instructions,
                toolbox=Toolbox.of(tools),
                memory=memory,
                output=output,
                max_iterations=max_iterations,
            ),
            agent=identity,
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
        tools : Toolbox | Iterable[Tool], default=Toolbox.empty
            Additional tools available while handling requests.
        memory : AgentMemory, default=AgentMemory.disabled
            Memory used to prepare and recall context before each turn and
            persist it afterwards. Defaults to a no-op memory scoped to a
            single turn. Context is remembered only when the turn completes
            and its output stream is fully consumed - turns abandoned
            mid-stream or failing with an error are not persisted. Tools
            returned by ``memory.prepare`` extend ``tools`` for the duration
            of the turn, replacing provided tools using the same names.
        output : ModelOutputSelection, default="auto"
            Output selection mode forwarded to model completion.
        meta : Meta | MetaValues | None, default=None
            Additional metadata merged with the skill metadata and attached to
            the agent identity.

        Returns
        -------
        Self
            Agent instance configured from skill metadata and instructions.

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

        return cls.steps(
            _generative_step(
                identity=identity,
                # loaded at the start of every turn, the skill reads nothing until then
                instructions=skill.instructions,
                toolbox=resolved_toolbox,
                memory=memory,
                output=output,
                max_iterations=DEFAULT_MAX_ITERATIONS,
            ),
            agent=identity,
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
        in ``generative`` and ``from_skill``, which invoke ``memory.prepare``,
        ``memory.recall``, and ``memory.remember`` directly within their step
        bodies.
        """

        async def execute(
            message: AgentMessage,
        ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
            steps_stream = Step.sequence(
                step,
                *steps,
            ).stream(
                (
                    ModelInput.of(
                        message.content,
                        meta=message.meta,
                    ),
                )
            )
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
            executing=execute,
        )

    __slots__ = (
        "_executing",
        "identity",
    )

    identity: AgentIdentity
    _executing: AgentExecuting

    def __init__(
        self,
        identity: AgentIdentity,
        executing: AgentExecuting,
    ) -> None:
        """Initialize an agent from explicit identity and executor.

        Parameters
        ----------
        identity : AgentIdentity
            Immutable metadata identifying the agent.
        executing : AgentExecuting
            Async executor handling incoming messages.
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

    def call(
        self,
        *,
        thread: UUID | None = None,
        input: Multimodal,  # noqa: A002
        meta: Meta | MetaValues | None = None,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Call the agent with raw multimodal input.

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

    async def respond(
        self,
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Execute the agent for an already prepared message.

        Parameters
        ----------
        message : AgentMessage
            Message to process.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of output chunks emitted while handling the message.
        """
        async with ctx.scope(
            f"agent.{self.identity.name}",
            AgentThread.of(
                message.thread,
                agent_uri=self.identity.uri,
                meta=message.meta,
            ),
        ):
            ctx.log_info(
                f"Agent {self.identity.name} responding to message within thread {message.thread}"
            )
            execution_stream = self._executing(message)
            try:
                async for chunk in execution_stream:
                    yield chunk

            finally:
                await execution_stream.aclose()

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

            state = state.replacing_context(
                await memory.recall(
                    thread=thread,
                    context=state.context,
                )
            )

            iteration: int = 0
            while True:  # loop until the context ends with ModelOutput
                if max_iterations is not None and iteration >= max_iterations:
                    raise AgentException(
                        f"Agent `{identity.name}` exceeded the limit of "
                        f"{max_iterations} completion iterations"
                    )

                async with ctx.scope(f"agent.generative.turn_{iteration}"):
                    round_stream: AsyncGenerator[RoundItem] = completion_round(
                        instructions=resolved_instructions,
                        toolbox=agent_tools,
                        context=state.context,
                        output=output,
                        iteration=iteration,
                    )
                    try:
                        async for item in round_stream:
                            if isinstance(item, ModelOutput):
                                state = state.appending_context(item)
                                yield state

                            elif isinstance(item, ModelInput):
                                # tool responses, tools output may follow within the round
                                state = state.appending_context(item)

                            else:
                                yield item

                    finally:
                        await round_stream.aclose()

                    if isinstance(state.context[-1], ModelOutput):
                        break  # model output without tools or tools output, end of loop

                    yield state  # tool responses, continue next iteration

                iteration += 1

            await memory.remember(
                thread=thread,
                context=state.context,
            )

    return Step(step)
