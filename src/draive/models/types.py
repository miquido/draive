import json
from asyncio import sleep
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Collection,
    Iterable,
    Mapping,
    MutableSequence,
    Sequence,
)
from types import TracebackType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    NotRequired,
    Protocol,
    Required,
    Self,
    TypedDict,
    cast,
    final,
    runtime_checkable,
)

from haiway import (
    BasicValue,
    DefaultFactory,
    Meta,
    MetaValues,
    State,
    TypeSpecification,
    Verifier,
    ctx,
)

from draive._constant import class_constant
from draive.multimodal import Multimodal, MultimodalContent, TextContent
from draive.multimodal.content import MultimodalContentPart

__all__ = (
    "DecisionAnswer",
    "DecisionCheck",
    "DecisionCheckAnswer",
    "DecisionChoice",
    "DecisionChoiceAnswer",
    "DecisionGenerating",
    "DecisionOption",
    "DecisionQuestion",
    "DecisionRating",
    "DecisionRatingAnswer",
    "DecisionSelection",
    "DecisionSelectionAnswer",
    "ModelContext",
    "ModelContextElement",
    "ModelException",
    "ModelGenerating",
    "ModelInput",
    "ModelInputBlock",
    "ModelInputBlocks",
    "ModelInputChunk",
    "ModelInputInvalid",
    "ModelInstructions",
    "ModelOutput",
    "ModelOutputBlock",
    "ModelOutputBlocks",
    "ModelOutputChunk",
    "ModelOutputFailed",
    "ModelOutputInvalid",
    "ModelOutputLimit",
    "ModelOutputSelection",
    "ModelOutputStream",
    "ModelQuotaLimit",
    "ModelRateLimit",
    "ModelReasoning",
    "ModelReasoningChunk",
    "ModelSession",
    "ModelSessionClosing",
    "ModelSessionEvent",
    "ModelSessionInputChunk",
    "ModelSessionInputStream",
    "ModelSessionOpening",
    "ModelSessionOutputChunk",
    "ModelSessionOutputSelection",
    "ModelSessionOutputStream",
    "ModelSessionPreparing",
    "ModelSessionReading",
    "ModelSessionScope",
    "ModelSessionWriting",
    "ModelToolFunctionSpecification",
    "ModelToolHandling",
    "ModelToolParametersSpecification",
    "ModelToolRequest",
    "ModelToolResponse",
    "ModelToolSpecification",
    "ModelToolStatus",
    "ModelTools",
    "ModelToolsSelection",
)


class ModelException(Exception):
    """Base exception raised by model providers.

    Parameters
    ----------
    *args
        Exception message parts passed to ``Exception``.
    provider
        Provider identifier that produced the failure.
    model
        Provider model identifier related to the failure.
    """

    __slots__ = (
        "model",
        "provider",
    )

    def __init__(
        self,
        *args: Any,
        provider: str,
        model: str,
    ) -> None:
        super().__init__(*args)
        self.provider: str = provider
        self.model: str = model


@final
class ModelInputInvalid(ModelException):
    """Raised when a provider rejects request input as invalid.

    Parameters
    ----------
    provider
        Provider identifier that rejected the input.
    model
        Provider model identifier used for the request.
    reason
        Human-readable rejection reason, when the provider adapter knows it.
    """

    __slots__ = ("reason",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        reason: str | None = None,
    ) -> None:
        super().__init__(
            f"Invalid input for {model} by {provider}"
            if reason is None
            else f"Invalid input for {model} by {provider}, reason: {reason}",
            provider=provider,
            model=model,
        )
        self.reason: str | None = reason


@final
class ModelOutputInvalid(ModelException):
    """Raised when a provider returns malformed or unsupported output.

    Parameters
    ----------
    provider
        Provider identifier that produced invalid output.
    model
        Provider model identifier used for generation.
    reason
        Human-readable validation failure reason.
    """

    __slots__ = ("reason",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
    ) -> None:
        super().__init__(
            f"Invalid output from {model} by {provider}, reason: {reason}",
            provider=provider,
            model=model,
        )
        self.reason: str = reason


@final
class ModelQuotaLimit(ModelException):
    """Raised when model access or quota requires intervention before retrying.

    This exception is separate from ``ModelRateLimit`` so retry handlers do not
    repeatedly wait for capacity that the provider has not allocated.

    Parameters
    ----------
    provider
        Provider identifier that rejected the request.
    model
        Provider model identifier affected by the quota.
    reason
        Safe description of the explicit quota or entitlement signal.
    """

    __slots__ = ("reason",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
    ) -> None:
        super().__init__(
            f"Quota limit for {model} by {provider}: {reason}; "
            "check model access, billing, or quota before retrying",
            provider=provider,
            model=model,
        )
        self.reason: str = reason


@final
class ModelRateLimit(ModelException):
    """Raised when a provider applies retryable rate limiting.

    Parameters
    ----------
    provider
        Provider identifier that applied the limit.
    model
        Provider model identifier affected by the limit.
    retry_after
        Delay in seconds before retry should be attempted.
    """

    __slots__ = ("retry_after",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        retry_after: float,
    ) -> None:
        super().__init__(
            f"Rate limit for {model} by {provider}, retry after {retry_after:.2f}s",
            provider=provider,
            model=model,
        )
        self.retry_after: float = retry_after

    async def wait(self) -> None:
        """Sleep for the configured retry delay.

        Returns
        -------
        None
        """
        await sleep(self.retry_after)


@final
class ModelOutputFailed(ModelException):
    """Raised when provider output ends with a terminal failure state.

    Parameters
    ----------
    provider
        Provider identifier that failed to produce output.
    model
        Provider model identifier used for generation.
    reason
        Human-readable failure reason.
    """

    __slots__ = ("reason",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
    ) -> None:
        super().__init__(
            f"Output failed for {model} by {provider}, reason: {reason}",
            provider=provider,
            model=model,
        )
        self.reason: str = reason


ModelInstructions = str
"""Model-level instruction text consumed by a generation call."""


@final
class ModelToolParametersSpecification(TypedDict, total=False):
    """Schema description used to validate model tool call arguments.

    Keys
    ----
    type
        JSON Schema root type. Must be ``"object"``.
    properties
        Mapping of argument names to typed specifications.
    required
        Optional list of required argument names.
    additionalProperties
        Must be ``False`` to enforce strict argument validation.
    """

    type: Required[Literal["object"]]
    properties: Required[Mapping[str, TypeSpecification]]
    required: NotRequired[Sequence[str]]
    additionalProperties: Required[Literal[False]]


_EMPTY_TOOL_PARAMETERS: ModelToolParametersSpecification = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}


@final
class ModelToolFunctionSpecification(State, serializable=True):
    """Serializable tool declaration exposed to a provider.

    Attributes
    ----------
    name
        Stable tool name used in model tool requests.
    description
        Optional model-facing description of tool behavior.
    parameters
        Argument schema expected by the tool, an empty object schema when the tool
        takes no arguments.
    meta
        Additional metadata propagated with this declaration.
    """

    @classmethod
    def of(
        cls,
        *,
        name: str,
        description: str | None = None,
        parameters: ModelToolParametersSpecification = _EMPTY_TOOL_PARAMETERS,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a tool function specification with normalized metadata.

        Parameters
        ----------
        name
            Stable tool name used during dispatch.
        description
            Optional model-facing tool description.
        parameters
            Argument schema for tool invocation, an empty object schema by default.
        meta
            Optional metadata merged into the resulting state.

        Returns
        -------
        Self
            New tool specification instance.
        """
        return cls(
            name=name,
            description=description,
            parameters=parameters,
            meta=Meta.of(meta),
        )

    name: str
    description: str | None = None
    parameters: ModelToolParametersSpecification = DefaultFactory(lambda: _EMPTY_TOOL_PARAMETERS)
    meta: Meta = Meta.empty


ModelToolSpecification = ModelToolFunctionSpecification
"""Alias for provider tool specification state."""
ModelToolsSelection = Literal["auto", "required", "none"] | ModelToolSpecification
"""Strategy controlling whether and how a model may call tools."""


def _tools(
    specification: Sequence[ModelToolSpecification],
    selection: ModelToolsSelection,
) -> ModelTools:
    return ModelTools(specification=specification, selection=selection)


@final
class ModelTools(State, serializable=True):
    """Toolset and selection strategy passed to model generation.

    Attributes
    ----------
    specification
        Ordered collection of tool declarations available to the model.
    selection
        Provider-specific tool choice policy.
    """

    none: ClassVar[ModelTools] = class_constant(_tools, specification=(), selection="none")

    @classmethod
    def of(
        cls,
        *specification: ModelToolSpecification,
        selection: ModelToolsSelection = "auto",
    ) -> Self:
        """Create a toolset with the provided specifications.

        Parameters
        ----------
        *specification
            Tool specifications exposed to the model.
        selection
            Tool-choice strategy used by provider adapters.

        Returns
        -------
        Self
            Toolset state object.
        """
        return cls(
            specification=specification,
            selection=selection,
        )

    specification: Sequence[ModelToolSpecification]
    selection: ModelToolsSelection

    def __bool__(self) -> bool:
        return bool(self.specification)


ModelToolHandling = Literal["response", "output"]
"""Routing policy describing how tool results are handled.

``response`` delivers the tool content only to the model as the tool response, while
``output`` additionally streams it to the output as it is produced.
"""


@final
class ModelToolRequest(State, serializable=True):
    """Model-emitted request to execute a concrete tool.

    Attributes
    ----------
    identifier
        Provider-generated call identifier.
    tool
        Requested tool name.
    arguments
        Typed argument payload for the tool call.
    handling
        Routing policy describing how successful tool results are handled.
    meta
        Metadata attached by provider adapters.
    """

    @classmethod
    def of(
        cls,
        identifier: str,
        /,
        *,
        tool: str,
        arguments: Mapping[str, BasicValue] | None = None,
        handling: ModelToolHandling | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a tool request with normalized defaults.

        Parameters
        ----------
        identifier
            Provider-generated tool call identifier.
        tool
            Requested tool name.
        arguments
            Optional argument mapping. Defaults to an empty mapping.
        handling
            Optional routing policy describing how successful tool results are handled.
        meta
            Optional metadata attached to the request.

        Returns
        -------
        Self
            Tool request instance.

        Raises
        ------
        TypeError
            If ``meta`` cannot be normalized into :class:`Meta`.
        """
        return cls(
            identifier=identifier,
            tool=tool,
            arguments=arguments if arguments is not None else {},
            handling=handling,
            meta=Meta.of(meta),
        )

    @classmethod
    def decoded(
        cls,
        identifier: str,
        /,
        *,
        tool: str,
        arguments: str | Mapping[str, Any] | None,
        provider: str,
        model: str,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a tool request from arguments as received from a provider.

        Parameters
        ----------
        identifier
            Provider-generated tool call identifier.
        tool
            Requested tool name.
        arguments
            Arguments as a JSON object string or an already decoded mapping. ``None``,
            a blank string and an explicit JSON ``null`` stand for no arguments.
        provider
            Provider identifier used when reporting invalid arguments.
        model
            Provider model identifier used when reporting invalid arguments.
        meta
            Optional metadata attached to the request.

        Returns
        -------
        Self
            Tool request instance.

        Raises
        ------
        ModelOutputInvalid
            If the arguments are not valid JSON or do not decode into an object.
        """
        decoded: Any
        if isinstance(arguments, str):
            try:
                decoded = json.loads(arguments) if arguments.strip() else None

            # malformed JSON raises ValueError, a too deeply nested one RecursionError
            except (ValueError, RecursionError) as exc:
                raise ModelOutputInvalid(
                    provider=provider,
                    model=model,
                    reason=f"Tool arguments decoding error - {type(exc).__name__}: {exc}",
                ) from exc

        else:
            decoded = arguments

        if decoded is None:
            return cls.of(identifier, tool=tool, meta=meta)

        if not isinstance(decoded, Mapping):
            raise ModelOutputInvalid(
                provider=provider,
                model=model,
                reason=f"Tool arguments are not an object - {type(decoded).__name__}",
            )

        return cls.of(
            identifier,
            tool=tool,
            arguments=cast(Mapping[str, BasicValue], decoded),
            meta=meta,
        )

    identifier: str
    tool: str
    arguments: Mapping[str, BasicValue]
    handling: ModelToolHandling | None = None
    meta: Meta = Meta.empty


ModelToolStatus = Literal["success", "error"]
"""Outcome status describing whether tool execution succeeded."""


@final
class ModelToolResponse(State, serializable=True):
    """Application-produced tool execution result.

    Attributes
    ----------
    identifier
        Identifier matching the originating tool request.
    tool
        Tool name for the reported result.
    status
        Outcome status of the tool execution.
    content
        Multimodal content payload returned by the tool.
    meta
        Metadata attached to the response.
    """

    @classmethod
    def of(
        cls,
        identifier: str,
        /,
        *,
        tool: str,
        status: ModelToolStatus = "success",
        content: Multimodal,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a tool response with normalized content and metadata.

        Parameters
        ----------
        identifier
            Identifier of the related tool request.
        tool
            Tool name that produced the response.
        status
            Outcome status used by providers and orchestration.
        content
            Tool output content.
        meta
            Optional metadata attached to the response.

        Returns
        -------
        Self
            Tool response instance.

        Raises
        ------
        TypeError
            If ``content`` or ``meta`` cannot be normalized into the expected state objects.
        """
        return cls(
            identifier=identifier,
            tool=tool,
            status=status,
            content=MultimodalContent.of(content),
            meta=Meta.of(meta),
        )

    identifier: str
    tool: str
    status: ModelToolStatus = "success"
    content: MultimodalContent
    meta: Meta = Meta.empty


ModelInputBlock = MultimodalContent | ModelToolResponse
"""Single input block accepted by model generation."""
ModelInputBlocks = Sequence[ModelInputBlock]
"""Ordered model input blocks."""


@final
class ModelInput(State, serializable=True):
    """Input payload passed into model generation.

    Attributes
    ----------
    input
        Ordered sequence of content and tool response blocks.
    meta
        Metadata associated with this input payload.
    """

    @classmethod
    def of(
        cls,
        /,
        *blocks: ModelInputBlock,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an input payload from blocks.

        Parameters
        ----------
        *blocks
            Input blocks in delivery order.
        meta
            Optional metadata attached to the payload.

        Returns
        -------
        Self
            Input state object.
        """
        return cls(
            input=blocks,
            meta=Meta.of(meta),
        )

    kind: Literal["input"] = "input"
    input: ModelInputBlocks
    meta: Meta = Meta.empty

    @property
    def content(self) -> MultimodalContent:
        """Return only multimodal content blocks."""
        return MultimodalContent.of(
            *(block for block in self.input if isinstance(block, MultimodalContent))
        )

    @property
    def contains_tools(self) -> bool:
        return any(isinstance(block, ModelToolResponse) for block in self.input)

    @property
    def tool_responses(self) -> Sequence[ModelToolResponse]:
        """Return only tool response blocks."""
        return tuple(block for block in self.input if isinstance(block, ModelToolResponse))

    def without_tools(self) -> Self:
        """Return a copy that excludes all tool response blocks."""
        return self.__class__(
            input=tuple(block for block in self.input if not isinstance(block, ModelToolResponse)),
            meta=self.meta,
        )

    def __bool__(self) -> bool:
        return bool(self.input)


ModelOutputSelection = (
    Collection[Literal["text", "image", "audio", "video"]]
    | Literal["auto", "text", "json", "image", "audio", "video"]
    | type[State]
)
"""Requested output modality selection for model generation."""


@final
class ModelReasoningChunk(State, serializable=True):
    """Incremental reasoning fragment produced by providers.

    Attributes
    ----------
    reasoning_part
        Text fragment with model reasoning content.
    final
        Marks the last fragment of a provider reasoning block.
    meta
        Metadata associated with the fragment.
    """

    @classmethod
    def of(
        cls,
        /,
        reasoning_chunk: TextContent,
        *,
        final: bool = False,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a reasoning fragment.

        Parameters
        ----------
        reasoning_chunk
            Reasoning text fragment.
        final
            When true, no further fragment belongs to the same reasoning block.
            Providers set it on the fragment carrying the block identity, i.e. a
            signature or an encrypted payload, so that identity stays paired with
            the text it was produced for.
        meta
            Optional metadata attached to the fragment.

        Returns
        -------
        Self
            Reasoning fragment instance.
        """
        return cls(
            reasoning_chunk=reasoning_chunk,
            final=final,
            meta=Meta.of(meta),
        )

    reasoning_chunk: TextContent
    final: bool = False
    meta: Meta = Meta.empty


@final
class ModelReasoning(State, serializable=True):
    """Aggregated reasoning content emitted by a model.

    Attributes
    ----------
    reasoning
        Combined multimodal representation of reasoning parts.
    meta
        Metadata merged across reasoning fragments.
    """

    @classmethod
    def of(
        cls,
        reasoning: Iterable[ModelReasoningChunk] | Multimodal,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create aggregated reasoning from fragments or multimodal input.

        Parameters
        ----------
        reasoning
            Either reasoning parts or already-formed multimodal content.
        meta
            Optional metadata used when ``reasoning`` is multimodal.

        Returns
        -------
        Self
            Aggregated reasoning state.
        """
        if isinstance(reasoning, Multimodal):
            return cls(
                reasoning=MultimodalContent.of(reasoning),
                meta=Meta.of(meta),
            )

        else:
            content_parts: MutableSequence[MultimodalContentPart] = []
            combined_meta: Meta = Meta.empty

            for element in reasoning:
                content_parts.append(element.reasoning_chunk)
                combined_meta = combined_meta.merged_with(element.meta)

            return cls(
                reasoning=MultimodalContent.of(*content_parts),
                meta=combined_meta,
            )

    @classmethod
    def blocks(
        cls,
        reasoning: Iterable[ModelReasoningChunk],
        /,
    ) -> Sequence[Self]:
        """Split reasoning fragments into one block per provider reasoning block.

        Fragment metadata is merged within a block, which collapses the identity
        of distinct provider blocks - a signature or an encrypted payload would end
        up attached to text it was not produced for. Splitting on fragments marked
        ``final`` keeps each identity paired with its own text, so a context replay
        reproduces the provider blocks as they were received.

        Parameters
        ----------
        reasoning
            Reasoning fragments in stream order.

        Returns
        -------
        Sequence[Self]
            Aggregated reasoning blocks, empty when no fragments were provided.
        """
        blocks: MutableSequence[Self] = []
        pending: MutableSequence[ModelReasoningChunk] = []
        for element in reasoning:
            pending.append(element)
            if element.final:
                blocks.append(cls.of(pending))
                pending = []

        if pending:  # a block left unterminated by its provider
            blocks.append(cls.of(pending))

        return blocks

    reasoning: MultimodalContent
    meta: Meta = Meta.empty


ModelOutputBlock = MultimodalContent | ModelReasoning | ModelToolRequest
"""Single output block emitted by model generation."""
ModelOutputBlocks = Sequence[ModelOutputBlock]
"""Ordered collection of model output blocks."""


@final
class ModelOutputLimit(ModelException):
    """Raised when provider output exceeds a configured token budget.

    Parameters
    ----------
    provider
        Provider identifier producing the output.
    model
        Provider model identifier used for generation.
    max_output_tokens
        Maximum output token budget configured for the call, ``None`` when no limit
        was configured and the provider limit is not known.

    Notes
    -----
    The truncated output is not carried here - it reaches the consumer through the
    output stream before this is raised, so a caller iterating the stream already
    holds every chunk produced before the limit was hit.
    """

    __slots__ = ("max_output_tokens",)

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        max_output_tokens: int | None,
    ) -> None:
        super().__init__(
            "Exceeded output limit"
            + ("" if max_output_tokens is None else f" of {max_output_tokens} tokens")
            + f" for {model} model provided by {provider}",
            provider=provider,
            model=model,
        )
        self.max_output_tokens: int | None = max_output_tokens


@final
class ModelOutput(State, serializable=True):
    """Output payload produced by model generation.

    Attributes
    ----------
    output
        Ordered sequence of content, reasoning, and tool requests.
    meta
        Metadata associated with this output payload.
    """

    @classmethod
    def of(
        cls,
        /,
        *blocks: ModelOutputBlock,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an output payload from blocks.

        Parameters
        ----------
        *blocks
            Output blocks in stream order.
        meta
            Optional metadata attached to the payload.

        Returns
        -------
        Self
            Output state object.
        """
        return cls(
            output=blocks,
            meta=Meta.of(meta),
        )

    kind: Literal["output"] = "output"
    output: ModelOutputBlocks
    meta: Meta = Meta.empty

    @property
    def content(self) -> MultimodalContent:
        """Return only multimodal content blocks."""
        return MultimodalContent.of(
            *(block for block in self.output if isinstance(block, MultimodalContent))
        )

    @property
    def contains_tools(self) -> bool:
        return any(isinstance(block, ModelToolRequest) for block in self.output)

    @property
    def tool_requests(self) -> Sequence[ModelToolRequest]:
        """Return only tool request blocks."""
        return tuple(block for block in self.output if isinstance(block, ModelToolRequest))

    def without_tools(self) -> Self:
        """Return a copy that excludes all tool request blocks."""
        return self.__class__(
            output=tuple(block for block in self.output if not isinstance(block, ModelToolRequest)),
            meta=self.meta,
        )

    def without_reasoning(self) -> Self:
        return self.__class__(
            output=tuple(block for block in self.output if not isinstance(block, ModelReasoning)),
            meta=self.meta,
        )

    def __bool__(self) -> bool:
        return bool(self.output)


ModelContextElement = ModelInput | ModelOutput
"""Single element of generation context history."""
ModelContext = Sequence[ModelContextElement]
"""Ordered model conversation context."""


ModelInputChunk = MultimodalContentPart | ModelToolResponse
"""Single incremental input chunk for realtime sessions."""
ModelOutputChunk = MultimodalContentPart | ModelReasoningChunk | ModelToolRequest
"""Single incremental output chunk emitted by providers."""
ModelOutputStream = AsyncGenerator[ModelOutputChunk]
"""Asynchronous stream of model output chunks.

Provider implementations release the underlying request within their own
``try``/``finally``, so ending, closing or finalizing the stream releases it.
"""


@runtime_checkable
class ModelGenerating(Protocol):
    """Protocol for async model generation callables.

    Parameters
    ----------
    instructions
        Instruction text provided to the model.
    tools
        Tool configuration exposed during generation.
    context
        Conversation context supplied with the request.
    output
        Requested output modality selection.
    **extra
        Provider-specific generation options.

    Returns
    -------
    ModelOutputStream
        Asynchronous stream of model output chunks.
    """

    def __call__(
        self,
        *,
        instructions: ModelInstructions,
        tools: ModelTools,
        context: ModelContext,
        output: ModelOutputSelection,
        **extra: Any,
    ) -> ModelOutputStream: ...


@final
class ModelSessionEvent(State, serializable=True):
    """Typed control/event message used in realtime model sessions.

    Attributes
    ----------
    event
        Event type identifier.
    content
        Optional event content payload.
    meta
        Metadata attached to the event.
    """

    @classmethod
    def of(
        cls,
        event: str,
        *,
        content: State | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a session event with normalized metadata.

        Parameters
        ----------
        event
            Event type identifier.
        content
            Optional event payload.
        meta
            Optional metadata attached to the event.

        Returns
        -------
        Self
            Session event instance.
        """
        return cls(
            event=event,
            content=content,
            meta=Meta.of(meta),
        )

    @classmethod
    def turn_started(
        cls,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="turn_started",
            content=None,
            meta=Meta.of(meta),
        )

    @classmethod
    def turn_commited(
        cls,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="turn_commited",
            content=None,
            meta=Meta.of(meta),
        )

    @classmethod
    def turn_finished(
        cls,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="turn_finished",
            content=None,
            meta=Meta.of(meta),
        )

    @classmethod
    def turn_completed(
        cls,
        content: ModelInput | ModelOutput,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="turn_completed",
            content=content,
            meta=Meta.of(meta),
        )

    @classmethod
    def turn_interrupted(
        cls,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="turn_interrupted",
            content=None,
            meta=Meta.of(meta),
        )

    @classmethod
    def context_updated(
        cls,
        context: ModelContext,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        return cls(
            event="context_updated",
            content=context,
            meta=Meta.of(meta),
        )

    event: (
        Literal[
            "turn_started",
            "turn_commited",
            "turn_finished",
            "turn_completed",
            "turn_interrupted",
            "context_updated",
        ]
        | str
    )
    content: ModelInput | ModelOutput | ModelContext | State | None = None
    meta: Meta = Meta.empty


ModelSessionOutputSelection = (
    Collection[Literal["text", "audio"]] | Literal["auto", "text", "audio"]
)
"""Requested modality selection for realtime session output."""


ModelSessionInputChunk = ModelInputChunk | ModelSessionEvent
"""Single chunk accepted by realtime session write operations."""
ModelSessionInputStream = AsyncIterable[ModelSessionInputChunk]
"""Asynchronous input stream for realtime sessions."""
ModelSessionOutputChunk = ModelOutputChunk | ModelSessionEvent
"""Single chunk returned by realtime session read operations."""
ModelSessionOutputStream = AsyncIterable[ModelSessionOutputChunk]
"""Asynchronous output stream for realtime sessions."""


@runtime_checkable
class ModelSessionReading(Protocol):
    """Protocol describing a single realtime session read operation.

    Returns
    -------
    ModelSessionOutputChunk
        Next output chunk emitted by the active session.
    """

    async def __call__(self) -> ModelSessionOutputChunk: ...


@runtime_checkable
class ModelSessionWriting(Protocol):
    """Protocol describing a single realtime session write operation.

    Parameters
    ----------
    input
        Input chunk written into the active session.

    Returns
    -------
    None
    """

    async def __call__(
        self,
        input: ModelSessionInputChunk,  # noqa: A002
    ) -> None: ...


@final
class ModelSession(State):
    """Bound realtime model session with read/write callables.

    Parameters
    ----------
    reading
        Callable used to read a single output chunk.
    writing
        Callable used to write a single input chunk.
    """

    @classmethod
    async def read(cls) -> ModelSessionOutputChunk:
        """Read a single chunk from the active scoped session.

        Returns
        -------
        ModelSessionOutputChunk
            Next output chunk emitted by the scoped session.
        """
        return await ctx.state(cls)._reading()

    @classmethod
    async def stream_read(cls) -> ModelSessionOutputStream:
        """Continuously read chunks from the active scoped session.

        Returns
        -------
        ModelSessionOutputStream
            Asynchronous stream yielding output chunks until the session ends.
        """
        session: Self = ctx.state(cls)
        while True:  # breaks on exception
            yield await session._reading()

    @classmethod
    async def write(
        cls,
        input: ModelSessionInputChunk,  # noqa: A002
    ) -> None:
        """Write a single chunk to the active scoped session.

        Parameters
        ----------
        input
            Input chunk written into the scoped session.

        Returns
        -------
        None
        """
        await ctx.state(cls)._writing(input=input)

    @classmethod
    async def stream_write(
        cls,
        input: AsyncIterable[ModelSessionInputChunk],  # noqa: A002
    ) -> None:
        """Write all chunks from an async iterable to the active session.

        Parameters
        ----------
        input
            Asynchronous stream of input chunks to forward.

        Returns
        -------
        None
        """
        session: Self = ctx.state(cls)
        async for element in input:
            await session._writing(input=element)

    _reading: ModelSessionReading
    _writing: ModelSessionWriting

    def __init__(
        self,
        reading: ModelSessionReading,
        writing: ModelSessionWriting,
    ) -> None:
        super().__init__(
            _reading=reading,
            _writing=writing,
        )


@runtime_checkable
class ModelSessionOpening(Protocol):
    """Protocol for opening a realtime session resource.

    Returns
    -------
    ModelSession
        Newly opened realtime session.
    """

    async def __call__(self) -> ModelSession: ...


@runtime_checkable
class ModelSessionClosing(Protocol):
    """Protocol for closing a realtime session resource.

    Parameters
    ----------
    exc_type
        Exception type that ended the session, if any.
    exc_val
        Exception instance that ended the session, if any.
    exc_tb
        Traceback associated with the terminal exception, if any.

    Returns
    -------
    None
    """

    async def __call__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


@final
class ModelSessionScope(State):
    """Async context manager wrapping realtime session lifecycle hooks.

    Parameters
    ----------
    opening
        Callable used to create a session on enter.
    closing
        Callable used to finalize a session on exit.
    """

    _opening: ModelSessionOpening
    _closing: ModelSessionClosing

    def __init__(
        self,
        opening: ModelSessionOpening,
        closing: ModelSessionClosing,
    ) -> None:
        super().__init__(
            _opening=opening,
            _closing=closing,
        )

    async def __aenter__(self) -> ModelSession:
        """Open and return a realtime session.

        Returns
        -------
        ModelSession
            Opened realtime session bound to this scope.
        """
        return await self._opening()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the realtime session with an optional terminal exception.

        Parameters
        ----------
        exc_type
            Exception type that ended the scope, if any.
        exc_val
            Exception instance that ended the scope, if any.
        exc_tb
            Traceback associated with the terminal exception, if any.

        Returns
        -------
        None
        """
        await self._closing(exc_type, exc_val, exc_tb)


@runtime_checkable
class ModelSessionPreparing(Protocol):
    """Protocol for preparing scoped realtime model sessions.

    Parameters
    ----------
    instructions
        Instruction text provided to the model.
    tools
        Tool configuration exposed during the session.
    context
        Initial conversation context for the session.
    output
        Requested realtime output modalities.
    **extra
        Provider-specific session preparation options.

    Returns
    -------
    ModelSessionScope
        Scope managing session open and close operations.
    """

    def __call__(
        self,
        *,
        instructions: ModelInstructions,
        tools: ModelTools,
        context: ModelContext,
        output: ModelSessionOutputSelection,
        **extra: Any,
    ) -> ModelSessionScope: ...


def _verified_identifier(
    value: str,
) -> str:
    if not value or value != value.strip():
        raise ValueError(
            f"Decision identifier '{value}' can't be empty or surrounded by whitespace"
        )

    return value


def _verified_criteria(
    value: str,
) -> str:
    if not value.strip():
        raise ValueError("Decision criteria can't be empty")

    return value


@final
class DecisionCheck(State, serializable=True):
    """Binary (yes / no) decision question.

    Attributes
    ----------
    identifier : str
        Identifier of the question, its answer is reported under it.
    criteria : str
        Criteria evaluated against the decision input.
    """

    identifier: Annotated[str, Verifier(_verified_identifier)]
    criteria: Annotated[str, Verifier(_verified_criteria)]


@final
class DecisionOption(State, serializable=True):
    """Option of a ``DecisionChoice`` or a level of a ``DecisionRating`` question.

    Attributes
    ----------
    identifier : str
        Identifier of the option, unique within its question.
    description : str | None
        Optional description of when the option applies, omitted when the
        identifier is self-explanatory.
    meta : Meta
        Caller defined values associated with the option, merged into the
        meta of the answer deciding it. They are never sent to the deciding
        backend.
    """

    identifier: Annotated[str, Verifier(_verified_identifier)]
    description: str | None = None
    meta: Meta = Meta.empty


def _verified_options(
    value: Sequence[DecisionOption],
) -> Sequence[DecisionOption]:
    if len(value) < 2:  # noqa: PLR2004
        raise ValueError("Decision requires at least two options")

    if len({option.identifier for option in value}) != len(value):
        raise ValueError("Decision option identifiers have to be unique")

    return value


@final
class DecisionChoice(State, serializable=True):
    """Single-select decision question over mutually exclusive options.

    Attributes
    ----------
    identifier : str
        Identifier of the question, its answer is reported under it.
    criteria : str
        Criteria evaluated against the decision input.
    options : Sequence[DecisionOption]
        At least two options with unique identifiers.
    """

    identifier: Annotated[str, Verifier(_verified_identifier)]
    criteria: Annotated[str, Verifier(_verified_criteria)]
    options: Annotated[Sequence[DecisionOption], Verifier(_verified_options)]


@final
class DecisionRating(State, serializable=True):
    """Rating decision question over ordered levels.

    Attributes
    ----------
    identifier : str
        Identifier of the question, its answer is reported under it.
    criteria : str
        Criteria evaluated against the decision input.
    levels : Sequence[DecisionOption]
        At least two levels with unique identifiers, ordered from the lowest
        to the highest.
    """

    identifier: Annotated[str, Verifier(_verified_identifier)]
    criteria: Annotated[str, Verifier(_verified_criteria)]
    levels: Annotated[Sequence[DecisionOption], Verifier(_verified_options)]


def _verified_selection_options(
    value: Sequence[DecisionOption],
) -> Sequence[DecisionOption]:
    if not value:
        raise ValueError("Decision selection requires at least one option")

    if len({option.identifier for option in value}) != len(value):
        raise ValueError("Decision option identifiers have to be unique")

    return value


@final
class DecisionSelection(State, serializable=True):
    """Multi-select decision question over independent options.

    Attributes
    ----------
    identifier : str
        Identifier of the question, its answer is reported under it.
    criteria : str
        Criteria evaluated against the decision input.
    options : Sequence[DecisionOption]
        At least one option with a unique identifier, each of them is
        selected independently of the others.
    """

    identifier: Annotated[str, Verifier(_verified_identifier)]
    criteria: Annotated[str, Verifier(_verified_criteria)]
    options: Annotated[Sequence[DecisionOption], Verifier(_verified_selection_options)]


DecisionQuestion = DecisionCheck | DecisionChoice | DecisionSelection | DecisionRating
"""Any supported decision question."""


@final
class DecisionCheckAnswer(State, serializable=True):
    """Answer to a ``DecisionCheck`` question.

    Attributes
    ----------
    identifier : str
        Identifier of the answered question.
    value : bool
        Decided outcome.
    meta : Meta
        Backend specific values, i.e. calibrated probabilities.
    """

    identifier: str
    value: bool
    meta: Meta = Meta.empty


@final
class DecisionChoiceAnswer(State, serializable=True):
    """Answer to a ``DecisionChoice`` question.

    Attributes
    ----------
    identifier : str
        Identifier of the answered question.
    choice : DecisionOption
        Decided option.
    meta : Meta
        Meta of the decided option merged with backend specific values,
        i.e. calibrated probabilities.
    """

    identifier: str
    choice: DecisionOption
    meta: Meta = Meta.empty


@final
class DecisionRatingAnswer(State, serializable=True):
    """Answer to a ``DecisionRating`` question.

    Attributes
    ----------
    identifier : str
        Identifier of the answered question.
    level : DecisionOption
        Decided level.
    meta : Meta
        Meta of the decided level merged with backend specific values,
        i.e. calibrated probabilities.
    """

    identifier: str
    level: DecisionOption
    meta: Meta = Meta.empty


@final
class DecisionSelectionAnswer(State, serializable=True):
    """Answer to a ``DecisionSelection`` question.

    Attributes
    ----------
    identifier : str
        Identifier of the answered question.
    selected : Sequence[DecisionOption]
        Selected options in the order of the question options, empty when
        none of them applies. Each option carries its own meta.
    meta : Meta
        Backend specific values, i.e. calibrated probabilities.
    """

    identifier: str
    selected: Sequence[DecisionOption]
    meta: Meta = Meta.empty


DecisionAnswer = (
    DecisionCheckAnswer | DecisionChoiceAnswer | DecisionSelectionAnswer | DecisionRatingAnswer
)
"""Any supported decision answer."""


@runtime_checkable
class DecisionGenerating(Protocol):
    async def __call__(
        self,
        *,
        input: Multimodal,  # noqa: A002
        questions: Sequence[DecisionQuestion],
        **extra: Any,
    ) -> Sequence[DecisionAnswer]: ...
