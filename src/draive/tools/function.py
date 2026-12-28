from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    MutableMapping,
    MutableSequence,
)
from copy import copy
from enum import StrEnum
from inspect import formatannotation, isasyncgenfunction, iscoroutinefunction, unwrap
from types import UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    Protocol,
    Self,
    TypeAliasType,
    final,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from haiway import BasicValue, Function, Meta, MetaValues, TypeSpecification, ValidationError, retry

from draive.models import (
    ModelToolFunctionSpecification,
    ModelToolHandling,
    ModelToolParametersSpecification,
    ModelToolSpecification,
)
from draive.multimodal import Multimodal, MultimodalContent
from draive.tools.types import (
    Tool,
    ToolArgumentsException,
    ToolException,
    ToolExecution,
    ToolOutputChunk,
)

__all__ = (
    "CoroutineTool",
    "GeneratorTool",
    "is_repeatable",
    "tool",
)


class _ToolFunction[**Args, Output](Function[Args, Output]):
    __slots__ = (
        "_declared_parameters",
        "description",
        "execution",
        "handling",
        "name",
        "parameters",
        "specification",
    )

    def __init__(
        self,
        /,
        function: Callable[Args, Output],
        *,
        name: str,
        description: str | None,
        parameters: ModelToolParametersSpecification | None,
        handling: ModelToolHandling,
        meta: Meta,
        execution: ToolExecution = "inline",
    ) -> None:
        """Initialize a function-backed tool.

        Parameters
        ----------
        function : Callable[Args, Output]
            Callable executed when the tool is invoked.
        name : str
            Public tool name exposed to model tool selection.
        description : str | None
            Optional human-readable tool description.
        parameters : ModelToolParametersSpecification | None
            Explicit JSON schema for arguments. When omitted, the schema is inferred
            from the wrapped function signature.
        handling : ModelToolHandling
            Output handling mode used by the toolbox.
        meta : Meta
            Metadata attached to the generated tool specification.
        execution : ToolExecution, default="inline"
            Execution kind of the tool, ``"inline"`` or ``"task"``.

        Raises
        ------
        RuntimeError
            If argument schema inference encounters an unsupported function
            parameter without a type specification.
        """
        super().__init__(function)
        assert all(arg.name in self._keyword_arguments for arg in self._positional_arguments)  # nosec: B101
        assert self._variadic_positional_arguments is None  # nosec: B101

        self._configure(
            name=name,
            description=description,
            parameters=parameters,
            handling=handling,
            meta=meta,
            execution=execution,
        )

    def _configure(
        self,
        *,
        name: str,
        description: str | None,
        parameters: ModelToolParametersSpecification | None,
        handling: ModelToolHandling,
        meta: Meta,
        execution: ToolExecution,
    ) -> None:
        self.name: str = name
        self.description: str | None = description
        self._declared_parameters: ModelToolParametersSpecification | None = parameters
        self.parameters: ModelToolParametersSpecification = (
            parameters if parameters is not None else self._inferred_parameters()
        )
        self.specification: ModelToolSpecification = ModelToolFunctionSpecification(
            name=name,
            description=description,
            parameters=self.parameters,
            meta=meta,
        )
        self.handling: ModelToolHandling = handling
        self.execution: ToolExecution = execution

    def _inferred_parameters(self) -> ModelToolParametersSpecification:
        required: MutableSequence[str] = []
        specifications: MutableMapping[str, TypeSpecification] = {}
        for argument in self._keyword_arguments.values():
            specification: TypeSpecification | None = argument.specification
            if specification is None:
                raise RuntimeError(
                    f"Function argument {argument.name} does not provide a valid specification"
                )

            key: str = argument.alias or argument.name
            specifications[key] = specification
            if argument.required:
                required.append(key)

        return {
            "type": "object",
            "properties": specifications,
            "required": required,
            "additionalProperties": False,
        }

    def _invoke_tool(
        self,
        **arguments: BasicValue,
    ) -> Output:
        # only the argument validation and binding failures are reported as such, the
        # wrapped function body runs after them and its own failures stay untouched
        try:
            validated_args, validated_kwargs = self.validate_arguments(**arguments)  # pyright: ignore[reportCallIssue]
            return self._call(*validated_args, **validated_kwargs)  # pyright: ignore[reportCallIssue]

        except (ValidationError, TypeError) as exc:
            raise ToolArgumentsException(
                f"Invalid arguments of tool `{self.name}`: {exc}",
                tool=self.name,
            ) from exc

    @property
    def meta(self) -> Meta:
        """Metadata attached to the underlying model tool specification."""
        return self.specification.meta

    def updating(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        function: Callable[Args, Output] | None = None,
        parameters: ModelToolParametersSpecification | None = None,
        handling: ModelToolHandling | None = None,
        execution: ToolExecution | None = None,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Return a copy with selected attributes replaced.

        Parameters
        ----------
        name : str | None, default=None
            Replacement tool name.
        description : str | None, default=None
            Replacement description. Passing ``None`` keeps the current value.
        function : Callable[Args, Output] | None, default=None
            Replacement callable. When omitted, the current callable is reused. An
            interrupted call runs again only when the new callable uses ``@retry``.
        parameters : ModelToolParametersSpecification | None, default=None
            Replacement parameter schema. When omitted, an explicitly declared schema
            is reused, otherwise the schema is inferred again from the callable.
        handling : ModelToolHandling | None, default=None
            Replacement handling mode.
        execution : ToolExecution | None, default=None
            Replacement execution kind. Passing ``None`` keeps the current value.
        meta : Meta | MetaValues | None, default=None
            Replacement metadata for the tool specification.

        Returns
        -------
        Self
            Updated tool instance.
        """
        name = name or self.name
        description = description if description is not None else self.description
        parameters = parameters if parameters is not None else self._declared_parameters
        handling = handling if handling is not None else self.handling
        execution = execution if execution is not None else self.execution
        updated_meta: Meta = Meta.of(meta) if meta is not None else self.specification.meta
        if function is None or function is self._call:
            # the same function was already accepted, a copy keeps it instead of resolving
            # its signature and result again
            updated: Self = copy(self)
            updated._configure(
                name=name,
                description=description,
                parameters=parameters,
                handling=handling,
                meta=updated_meta,
                execution=execution,
            )
            return updated

        return self.__class__(
            function,
            name=name,
            description=description,
            parameters=parameters,
            handling=handling,
            execution=execution,
            meta=updated_meta,
        )


@final
class CoroutineTool[**Args, Result: Multimodal = MultimodalContent](
    _ToolFunction[Args, Coroutine[None, None, Result]]
):
    """Tool adapter wrapping an async function returning multimodal content.

    An interrupted call runs again when the function uses ``@retry``, see ``tool``.

    Raises
    ------
    TypeError
        When the wrapped function declares a return type of which no value is
        multimodal content, i.e. ``int``, ``None`` or ``list[str]`` - a union with a
        content type, i.e. ``str | None``, is accepted. Raised on construction, also
        when the function is replaced through ``updating``.
    """

    __slots__ = ()

    def __init__(
        self,
        /,
        function: Callable[Args, Coroutine[None, None, Result]],
        *,
        name: str,
        description: str | None,
        parameters: ModelToolParametersSpecification | None,
        handling: ModelToolHandling,
        meta: Meta,
        execution: ToolExecution = "inline",
    ) -> None:
        super().__init__(
            function,
            name=name,
            description=description,
            parameters=parameters,
            handling=handling,
            meta=meta,
            execution=execution,
        )
        # resolved again only after the function was resolved, so its errors stay first
        type_hints: dict[str, Any] = get_type_hints(function, include_extras=True)
        if "return" in type_hints and _excludes(type_hints["return"], _CONTENT_TYPES, frozenset()):
            raise TypeError(
                f"Unsupported result of tool `{name}`,"
                f" `{formatannotation(type_hints['return'])}` is never multimodal content,"
                " tools have to return one of"
                f" {', '.join(kind.__name__ for kind in _CONTENT_TYPES)}"
                " - convert other values i.e. to a string"
            )

    async def call(
        self,
        **arguments: BasicValue,
    ) -> AsyncGenerator[ToolOutputChunk]:
        """Execute the wrapped coroutine and stream its content parts.

        Parameters
        ----------
        **arguments : BasicValue
            Tool arguments passed to the wrapped callable.

        Yields
        ------
        ToolOutputChunk
            Content parts produced from the multimodal return value.
        """
        result: Multimodal = await self._invoke_tool(**arguments)
        content: MultimodalContent
        try:
            content = MultimodalContent.of(result)

        except TypeError as exc:
            raise ToolException(
                f"Tool `{self.name}` returned {type(result).__name__}, tools have to return"
                " multimodal content - text, resources or artifacts - convert other values"
                " i.e. to a string",
                tool=self.name,
            ) from exc

        for part in content.parts:
            yield part


@final
class GeneratorTool[**Args](_ToolFunction[Args, AsyncGenerator[ToolOutputChunk]]):
    """Tool adapter wrapping an async generator of tool output chunks.

    The wrapped function has to be an async generator. Only a generator can hold a
    ``try/finally`` spanning the whole stream, which is what allows scoped state and
    nested streams to be released deterministically when a consumer closes it early.

    An interrupted call runs again when the function uses ``@retry``, see ``tool``. It is
    the only effect of ``@retry`` on an async generator, a failing stream is not retried.
    """

    __slots__ = ()

    def call(
        self,
        **arguments: BasicValue,
    ) -> AsyncGenerator[ToolOutputChunk]:
        """Execute the wrapped async generator.

        Parameters
        ----------
        **arguments : BasicValue
            Tool arguments passed to the wrapped callable.

        Returns
        -------
        AsyncGenerator[ToolOutputChunk]
            Original stream emitted by the wrapped tool function. Consumers stopping
            before the stream ends have to close it explicitly.
        """
        return self._invoke_tool(**arguments)


class FunctionToolWrapper(Protocol):
    """Decorator signature for wrapping a function into a tool adapter."""

    @overload
    def __call__[**Args](
        self,
        function: Callable[Args, AsyncGenerator[ToolOutputChunk]],
    ) -> GeneratorTool[Args]: ...

    @overload
    def __call__[**Args, Result: Multimodal](
        self,
        function: Callable[Args, Coroutine[None, None, Result]],
    ) -> CoroutineTool[Args, Result]: ...

    def __call__[**Args, Result: Multimodal = MultimodalContent](
        self,
        function: Callable[Args, AsyncGenerator[ToolOutputChunk]]
        | Callable[Args, Coroutine[None, None, Result]],
    ) -> CoroutineTool[Args, Result] | GeneratorTool[Args]:
        """Wrap a single callable as a configured tool."""
        ...


@overload
def tool[**Args](
    function: Callable[Args, AsyncGenerator[ToolOutputChunk]],
    /,
) -> GeneratorTool[Args]:
    """Wrap a callable into a tool adapter with default settings.

    Parameters
    ----------
    function : Callable[Args, AsyncGenerator[ToolOutputChunk]]
        Callable to expose as a tool.

    Returns
    -------
    GeneratorTool[Args]
        Tool instance with inferred name and inferred parameter schema.
    """


@overload
def tool[**Args, Result: Multimodal](
    function: Callable[Args, Coroutine[None, None, Result]],
    /,
) -> CoroutineTool[Args, Result]:
    """Wrap a callable into a tool adapter with default settings.

    Parameters
    ----------
    function : Callable[Args, Coroutine[None, None, Multimodal]]
        Callable to expose as a tool.

    Returns
    -------
    CoroutineTool[Args] | GeneratorTool[Args]
        Tool instance with inferred name and inferred parameter schema.
    """


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    parameters: ModelToolParametersSpecification | None = None,
    handling: ModelToolHandling = "response",
    execution: ToolExecution = "inline",
    meta: Meta | MetaValues | None = None,
) -> FunctionToolWrapper: ...


def tool[**Args, Result: Multimodal = MultimodalContent](
    function: Callable[Args, AsyncGenerator[ToolOutputChunk]]
    | Callable[Args, Coroutine[None, None, Result]]
    | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parameters: ModelToolParametersSpecification | None = None,
    handling: ModelToolHandling = "response",
    execution: ToolExecution = "inline",
    meta: Meta | MetaValues | None = None,
) -> FunctionToolWrapper | CoroutineTool[Args, Result] | GeneratorTool[Args]:
    """Create or configure a decorator that turns an async callable into a tool.

    Parameters
    ----------
    function : Callable[Args, AsyncGenerator[ToolOutputChunk]]
        | Callable[Args, Coroutine[None, None, Multimodal]]
        | None, default=None
        Callable to wrap immediately. When omitted, a configured decorator is
        returned instead.
    name : str | None, default=None
        Explicit tool name. Defaults to the wrapped function name.
    description : str | None, default=None
        Optional human-readable tool description.
    parameters : ModelToolParametersSpecification | None, default=None
        Explicit JSON schema for arguments. When omitted, the schema is inferred
        from the wrapped callable signature.
    handling : ModelToolHandling, default="response"
        What happens to the result: ``"response"`` returns it to the model, ``"output"`` streams
        it to the caller as the final answer and ends the loop.
    execution : ToolExecution, default="inline"
        Execution kind of the tool. ``"inline"`` runs it in the caller's request, ``"task"``
        marks a task tool for an MCP server with tasks. ``Toolbox`` runs both kinds the same way.
    meta : Meta | MetaValues | None, default=None
        Metadata attached to the generated tool specification.

    Returns
    -------
    FunctionToolWrapper | CoroutineTool[Args] | GeneratorTool[Args]
        Configured decorator or wrapped tool instance, depending on whether
        ``function`` is provided.

    Raises
    ------
    TypeError
        If the provided callable is neither an async coroutine function nor an
        async generator function. Streaming tools have to be async generators -
        an arbitrary async iterable cannot release its resources deterministically
        when a consumer closes the stream early. Also raised, by ``CoroutineTool``,
        when an async function declares a return type of which no value is multimodal
        content, i.e. ``int``, ``None`` or ``list[str]`` - a union with a content type,
        i.e. ``str | None``, is accepted.

    Notes
    -----
    A call can be interrupted: its turn stops after the model requested it and before its
    response was stored. ``Toolbox.resume``, and agents continuing the turn, run it again when
    the function uses haiway's ``@retry``, with the same arguments and all attempts available.
    The arguments given to ``@retry`` make no difference. A call of any other tool is reported
    to the model as interrupted.

    A call can be interrupted also after its effect was complete, so a tool with side effects
    has to be idempotent to use ``@retry``, even with a narrow ``catching``.

    For an async generator running again after an interruption is the only effect of
    ``@retry``, a failing stream is not retried.

    Put ``@tool`` above ``@retry``. The reverse makes a plain function, which is not a tool.

    Examples
    --------
    >>> @tool
    ... @retry(limit=2, catching=ConnectionError)
    ... async def order_status(order: str) -> str:
    ...     return await orders.status(order)
    """

    @overload
    def wrap[**Arg](
        function: Callable[Arg, AsyncGenerator[ToolOutputChunk]],
    ) -> GeneratorTool[Arg]: ...

    @overload
    def wrap[**Arg, Res: Multimodal](
        function: Callable[Arg, Coroutine[None, None, Res]],
    ) -> CoroutineTool[Arg, Res]: ...

    def wrap[**Arg, Res: Multimodal = MultimodalContent](
        function: Callable[Arg, AsyncGenerator[ToolOutputChunk]]
        | Callable[Arg, Coroutine[None, None, Res]],
    ) -> CoroutineTool[Arg, Res] | GeneratorTool[Arg]:
        if iscoroutinefunction(unwrap(function)):
            return CoroutineTool[Arg, Res](
                function=function,  # pyright: ignore[reportArgumentType]
                name=name or function.__name__,
                description=description,
                parameters=parameters,
                handling=handling,
                execution=execution,
                meta=Meta.of(meta),
            )

        if isasyncgenfunction(unwrap(function)):
            return GeneratorTool[Arg](
                function=function,  # pyright: ignore[reportArgumentType]
                name=name or function.__name__,
                description=description,
                parameters=parameters,
                handling=handling,
                execution=execution,
                meta=Meta.of(meta),
            )

        raise TypeError(
            f"Unsupported tool function `{getattr(function, '__name__', function)}`,"
            " tool functions have to be async functions or async generators"
        )

    if function is None:
        return wrap

    else:
        return wrap(function=function)


def is_repeatable(
    tool: Tool,
    /,
) -> bool:
    # using `retry` declares that calling the function again is safe
    if not isinstance(tool, _ToolFunction):
        return False

    return _is_retrying(unwrap(tool, stop=_is_retrying))


def _is_retrying(function: Callable[..., Any], /) -> bool:
    # `retry` does not mark the functions it makes, but they are defined in its module, and
    # `wraps` does not replace the globals. Bound methods give the ones of their function.
    return getattr(function, "__globals__", None) is retry.__globals__


_CONTENT_TYPES: tuple[type[Any], ...] = get_args(Multimodal)


def _excludes(
    annotation: Any,
    kinds: tuple[type[Any], ...],
    visited: frozenset[TypeAliasType],
    /,
) -> bool:
    # true only when no value of the annotation can be an instance of kinds, anything
    # not classified with confidence is assumed to allow one - a false rejection of a
    # working tool is worse than a call failing later. visited are the aliases being
    # classified, one met again refers to itself and is not classifiable
    origin: Any = get_origin(annotation)
    # parameters of a generic alias are not substituted
    alias: Any = annotation if isinstance(annotation, TypeAliasType) else origin
    if isinstance(alias, TypeAliasType):
        if alias in visited:
            return False

        return _excludes(alias.__value__, kinds, visited | {alias})

    if isinstance(annotation, UnionType):
        return all(_excludes(member, kinds, visited) for member in get_args(annotation))

    if origin is Annotated:
        return _excludes(get_args(annotation)[0], kinds, visited)

    if origin is Literal:
        return not any(isinstance(value, kinds) for value in get_args(annotation))

    return _class_excludes(
        origin if origin is not None else annotation,
        get_args(annotation),
        kinds,
        visited,
    )


def _class_excludes(
    declared: Any,
    arguments: tuple[Any, ...],
    kinds: tuple[type[Any], ...],
    visited: frozenset[TypeAliasType],
    /,
) -> bool:
    if not isinstance(declared, type) or declared in (object, Any):
        return False  # type variables, special forms and anything else unknown

    if issubclass(declared, Awaitable):
        # a plain wrapper of a coroutine function may declare the coroutine it returns
        return bool(arguments) and _excludes(arguments[-1], kinds, visited)

    try:
        if issubclass(declared, kinds):
            return False

        # StrEnum members are str, so the enums it derives from can hold them
        wider: tuple[type[Any], ...] = tuple(
            kind for kind in (*kinds, StrEnum) if issubclass(kind, declared)
        )
        # str is the only kind which is a container too, of its own elements - a container
        # of elements of a class unrelated to str is never str
        foreign_elements: bool = any(
            isinstance(argument, type)
            and argument is not Any
            and not issubclass(argument, str)
            and not issubclass(str, argument)
            for argument in arguments
        )

    except TypeError:  # protocols without runtime checks can't be compared
        return False

    return all(issubclass(kind, str) and foreign_elements for kind in wider)
