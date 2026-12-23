from collections.abc import AsyncGenerator, Sequence
from typing import (
    Any,
    Literal,
    Protocol,
    runtime_checkable,
)

from haiway import BasicValue, Meta, MetaValues

from draive.models import (
    ModelToolHandling,
    ModelToolParametersSpecification,
    ModelToolSpecification,
)
from draive.multimodal import MultimodalContentPart
from draive.utils import ProcessingEvent

__all__ = (
    "Tool",
    "ToolArgumentsException",
    "ToolError",
    "ToolException",
    "ToolExecution",
    "ToolInterruption",
    "ToolOutputChunk",
    "ToolsLoading",
    "ToolsSuggesting",
)


type ToolExecution = Literal["inline", "task"]
type ToolInterruption = Literal["report", "rerun"]


class ToolException(Exception):
    """Base exception raised by tool execution helpers."""

    __slots__ = ("meta", "tool")

    def __init__(
        self,
        *args: object,
        tool: str,
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(*args)
        self.tool: str = tool
        self.meta: Meta = Meta.of(meta)


class ToolArgumentsException(ToolException):
    """Raised when tool arguments do not match the tool parameters.

    The message describes which argument is invalid and why, it never contains
    the whole arguments payload, so it is safe to be presented to the model.
    """

    __slots__ = ()


class ToolError(Exception):
    """Failure of a tool reported to the model.

    The message is presented to the model as is (truncated like argument errors) and logged,
    so it has to describe the failure in terms the model may see - never secrets or raw
    payloads. Any other exception raised by a tool is reported to the model by its type only.

    Parameters
    ----------
    message : str
        Description of the failure presented to the model.
    meta : Meta | MetaValues | None
        Optional metadata attached to the error.
    """

    __slots__ = ("message", "meta")

    def __init__(
        self,
        message: str,
        /,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.meta: Meta = Meta.of(meta)


ToolOutputChunk = MultimodalContentPart | ProcessingEvent


@runtime_checkable
class Tool(Protocol):
    """Runtime contract implemented by all tool adapters."""

    @property
    def name(self) -> str:
        """Tool identifier used by model requests and toolbox lookup."""
        ...

    @property
    def description(self) -> str | None:
        """Optional human-readable behavior description."""
        ...

    @property
    def parameters(self) -> ModelToolParametersSpecification:
        """Parameter schema accepted by this tool."""
        ...

    @property
    def specification(self) -> ModelToolSpecification:
        """Complete model-facing specification for this tool."""
        ...

    @property
    def handling(self) -> ModelToolHandling:
        """Handling mode defining how results are surfaced."""
        ...

    @property
    def execution(self) -> ToolExecution:
        """Execution kind.

        ``"inline"`` runs in the caller's request, ``"task"`` marks a task tool for an
        MCP server with tasks.
        """
        ...

    @property
    def interruption(self) -> ToolInterruption:
        """Handling of a call which was interrupted before its response was recorded.

        ``"report"`` reports it to the model as interrupted, ``"rerun"`` runs it again,
        which only the author of the tool can declare safe.
        """
        ...

    def call(
        self,
        **arguments: BasicValue,
    ) -> AsyncGenerator[ToolOutputChunk]:
        """Execute the tool with basic-value arguments.

        Parameters
        ----------
        **arguments : BasicValue
            Tool arguments matching the declared parameter schema.

        Returns
        -------
        AsyncGenerator[ToolOutputChunk]
            Stream of tool output parts and optional tool events. Consumers stopping
            before the stream ends have to close it explicitly, releasing any nested
            streams and scoped state held across its suspension points.
        """
        ...


@runtime_checkable
class ToolsSuggesting(Protocol):
    """Strategy selecting required tool usage for a model call."""

    def __call__(
        self,
        tools: Sequence[ModelToolSpecification],
        iteration: int,
    ) -> ModelToolSpecification | bool:
        """Suggest required tool usage for current iteration.

        Parameters
        ----------
        iteration : int
            Current execution or conversation iteration.
        tools : Sequence[ModelToolSpecification]
            Currently available tool specifications.

        Returns
        -------
        ModelToolSpecification | bool
            ``False`` to use automatic selection, ``True`` to require any tool,
            or a concrete specification to require a specific tool.
        """
        ...


@runtime_checkable
class ToolsLoading(Protocol):
    """Async provider returning tools for runtime context."""

    async def __call__(
        self,
        **extra: Any,
    ) -> Sequence[Tool]:
        """Load tool instances.

        Parameters
        ----------
        **extra : Any
            Loader-specific contextual arguments.

        Returns
        -------
        Sequence[Tool]
            Loaded tools available for execution.
        """
        ...
