import asyncio
import json
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Self, cast, final, overload
from uuid import uuid4

from haiway import File, Files, Meta, Paginated, Pagination, State, ctx, statemethod
from haiway.types import refuse_assignment, refuse_deletion, same_copy, same_deepcopy

from draive.multimodal.content import Multimodal, MultimodalContent
from draive.multimodal.templates.types import (
    Template,
    TemplateDeclaration,
    TemplateDefining,
    TemplateInvalid,
    TemplateListing,
    TemplateLoading,
    TemplateMissing,
)
from draive.multimodal.templates.variables import (
    parse_template_variables,
    resolve_multimodal_template,
    resolve_text_template,
)

__all__ = ("TemplatesRepository",)


async def _empty_listing(
    pagination: Pagination | None,
    **extra: Any,
) -> Paginated[TemplateDeclaration]:
    _ = extra
    return Paginated[TemplateDeclaration](
        (),
        pagination=Pagination.of(limit=0),
    )


async def _none_loading(
    identifier: str,
    meta: Meta,
    **extra: Any,
) -> str | None:
    return None


async def _noop_defining(
    identifier: str,
    description: str | None,
    content: str,
    variables: Mapping[str, str],
    meta: Meta,
    **extra: Any,
) -> None:
    pass


@final
class TemplatesRepository(State):
    """Template storage and resolution backend.

    A repository aggregates callables responsible for listing template metadata,
    loading template bodies, and persisting updates. Convenience constructors
    supply in-memory and file-backed implementations suitable for tests and
    lightweight deployments.
    """

    @classmethod
    def volatile(
        cls,
        **templates: str,
    ) -> Self:
        """Create an in-memory repository seeded with template contents.

        Parameters
        ----------
        **templates : str
            Template contents keyed by template identifier.

        Returns
        -------
        repository : Self
            Repository instance backed by process-local mutable storage.
        """
        volatile_storage: VolatileStorage = VolatileStorage(
            _declarations={
                identifier: TemplateDeclaration(
                    identifier=identifier,
                    variables={
                        variable: variable for variable in parse_template_variables(content)
                    },
                    description=None,
                    meta=Meta.empty,
                )
                for identifier, content in templates.items()
            },
            _contents=templates,
        )

        return cls(
            listing=volatile_storage.listing,
            loading=volatile_storage.loading,
            defining=volatile_storage.defining,
            meta=Meta({"source": "volatile"}),
        )

    @classmethod
    def file(
        cls,
        path: Path | str,
    ) -> Self:
        """Create a repository using a JSON file for persistence.

        Parameters
        ----------
        path : Path | str
            Filesystem path used to load and persist template declarations and
            their contents.

        Returns
        -------
        repository : Self
            Repository instance backed by the given file.
        """
        file_storage: FileStorage = FileStorage(path=path)

        return cls(
            listing=file_storage.listing,
            loading=file_storage.loading,
            defining=file_storage.defining,
            meta=Meta({"source": str(path)}),
        )

    @overload
    @classmethod
    async def templates(
        cls,
        pagination: Pagination | None = None,
        **extra: Any,
    ) -> Paginated[TemplateDeclaration]: ...

    @overload
    async def templates(
        self,
        pagination: Pagination | None = None,
        **extra: Any,
    ) -> Paginated[TemplateDeclaration]: ...

    @statemethod
    async def templates(
        self,
        pagination: Pagination | None = None,
        **extra: Any,
    ) -> Paginated[TemplateDeclaration]:
        """List available template declarations.

        Parameters
        ----------
        pagination : Pagination | None, optional
            Pagination settings controlling the declaration page to return. When
            omitted, the repository default is used.
        **extra : Any
            Extra arguments forwarded to the underlying listing callable.

        Returns
        -------
        declarations : Paginated[TemplateDeclaration]
            Collection of available template declarations.
        """
        return await self._listing(
            pagination=pagination,
            **extra,
        )

    @overload
    @classmethod
    async def resolve(
        cls,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> MultimodalContent: ...

    @overload
    async def resolve(
        self,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> MultimodalContent: ...

    @statemethod
    async def resolve(
        self,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> MultimodalContent:
        """Resolve a template into multimodal content.

        Parameters
        ----------
        content : Template | str
            Template reference to resolve or raw template source to render
            directly.
        default : str | None, optional
            Fallback template body used when the repository yields no content.
        arguments : Mapping[str, Template | Multimodal] | None, optional
            Additional template arguments merged with the template declaration
            arguments before rendering. Nested `Template` values are resolved
            recursively.
        **extra : Any
            Extra arguments forwarded to the underlying loading callable.

        Returns
        -------
        resolved : MultimodalContent
            Rendered multimodal content.

        Raises
        ------
        TemplateMissing
            If neither repository content nor ``default`` is available.
        TemplateInvalid
            If a required argument is missing or a template requires itself.
        """
        if isinstance(content, str):
            return resolve_multimodal_template(
                content,
                identifier="<inline>",
                arguments=await self._resolve_arguments(
                    arguments,
                    **extra,
                ),
            )

        loaded: str | None = await self._loading(
            content.identifier,
            meta=content.meta,
            **extra,
        )

        if loaded is not None:
            return resolve_multimodal_template(
                loaded,
                identifier=content.identifier,
                arguments=await self._resolve_arguments(
                    {**content.arguments, **arguments} if arguments else content.arguments,
                    **extra,
                ),
            )

        elif default is not None:
            return resolve_multimodal_template(
                default,
                identifier=content.identifier,
                arguments=await self._resolve_arguments(
                    {**content.arguments, **arguments} if arguments else content.arguments,
                    **extra,
                ),
            )

        else:
            raise TemplateMissing(identifier=content.identifier)

    @overload
    @classmethod
    async def resolve_str(
        cls,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> str: ...

    @overload
    async def resolve_str(
        self,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> str: ...

    @statemethod
    async def resolve_str(
        self,
        content: Template | str,
        /,
        *,
        default: str | None = None,
        arguments: Mapping[str, Template | Multimodal] | None = None,
        **extra: Any,
    ) -> str:
        """Resolve a template into a text string.

        Parameters
        ----------
        content : Template | str
            Template reference to resolve or raw template source to render
            directly.
        default : str | None, optional
            Fallback template body used when the repository yields no content.
        arguments : Mapping[str, Template | Multimodal] | None, optional
            Additional template arguments merged with the template declaration
            arguments before rendering. Nested `Template` values are resolved
            recursively.
        **extra : Any
            Extra arguments forwarded to the underlying loading callable.

        Returns
        -------
        resolved : str
            Rendered text content.

        Raises
        ------
        TemplateMissing
            If neither repository content nor ``default`` is available.
        TemplateInvalid
            If a required argument is missing or a template requires itself.
        """
        if isinstance(content, str):
            return resolve_text_template(
                content,
                identifier="<inline>",
                arguments=await self._resolve_arguments(
                    arguments,
                    **extra,
                ),
            )

        loaded: str | None = await self._loading(
            content.identifier,
            meta=content.meta,
            **extra,
        )

        if loaded is not None:
            return resolve_text_template(
                loaded,
                identifier=content.identifier,
                arguments=await self._resolve_arguments(
                    {**content.arguments, **arguments} if arguments else content.arguments,
                    **extra,
                ),
            )

        elif default is not None:
            return resolve_text_template(
                default,
                identifier=content.identifier,
                arguments=await self._resolve_arguments(
                    {**content.arguments, **arguments} if arguments else content.arguments,
                    **extra,
                ),
            )

        else:
            raise TemplateMissing(identifier=content.identifier)

    @overload
    @classmethod
    async def resolved(
        cls,
        content: Template | Multimodal,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> MultimodalContent: ...

    @overload
    async def resolved(
        self,
        content: Template | Multimodal,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> MultimodalContent: ...

    @statemethod
    async def resolved(
        self,
        content: Template | Multimodal,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> MultimodalContent:
        """Resolve a template or pass multimodal content through unrendered.

        Parameters
        ----------
        content : Template | Multimodal
            Template reference to resolve, or content used as is. Plain text is
            never rendered, so braces in it are kept unchanged.
        attribute : str
            Telemetry attribute name recording the template identifier when
            ``content`` is a template.
        **extra : Any
            Extra arguments forwarded to the underlying loading callable.

        Returns
        -------
        resolved : MultimodalContent
            Resolved template content or the given content as multimodal content.

        Raises
        ------
        TemplateMissing
            If a template has no repository content.
        TemplateInvalid
            If a required argument is missing or a template requires itself.
        """
        if isinstance(content, Template):
            ctx.record_info(attributes={attribute: content.identifier})
            return await self.resolve(content, **extra)

        return MultimodalContent.of(content)

    @overload
    @classmethod
    async def resolved_str(
        cls,
        content: Template | str,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> str: ...

    @overload
    async def resolved_str(
        self,
        content: Template | str,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> str: ...

    @statemethod
    async def resolved_str(
        self,
        content: Template | str,
        /,
        *,
        attribute: str,
        **extra: Any,
    ) -> str:
        """Resolve a template to text or pass a string through unrendered.

        Parameters
        ----------
        content : Template | str
            Template reference to resolve, or text used as is. Plain text is
            never rendered, so braces in it are kept unchanged.
        attribute : str
            Telemetry attribute name recording the template identifier when
            ``content`` is a template.
        **extra : Any
            Extra arguments forwarded to the underlying loading callable.

        Returns
        -------
        resolved : str
            Resolved template text or the given string.

        Raises
        ------
        TemplateMissing
            If a template has no repository content.
        TemplateInvalid
            If a required argument is missing or a template requires itself.
        """
        if isinstance(content, Template):
            ctx.record_info(attributes={attribute: content.identifier})
            return await self.resolve_str(content, **extra)

        return content

    @statemethod
    async def load(
        self,
        template: Template,
        /,
        **extra: Any,
    ) -> str:
        """Load raw template content without applying argument substitution.

        Parameters
        ----------
        template : Template
            Template reference to load.
        **extra : Any
            Extra arguments forwarded to the underlying loading callable.

        Returns
        -------
        content : str
            Raw template body retrieved from the repository.

        Raises
        ------
        TemplateMissing
            If the template content is not available.
        """
        loaded: str | None = await self._loading(
            template.identifier,
            meta=template.meta,
            **extra,
        )

        if loaded is None:
            raise TemplateMissing(identifier=template.identifier)

        return loaded

    @overload
    @classmethod
    async def define(
        cls,
        template: TemplateDeclaration,
        /,
        *,
        content: str,
        **extra: Any,
    ) -> None: ...

    @overload
    async def define(
        self,
        template: TemplateDeclaration,
        /,
        *,
        content: str,
        **extra: Any,
    ) -> None: ...

    @statemethod
    async def define(
        self,
        template: TemplateDeclaration,
        /,
        *,
        content: str,
        **extra: Any,
    ) -> None:
        """Persist or update a template declaration and its content.

        Parameters
        ----------
        template : TemplateDeclaration
            Declaration describing the template metadata to be stored.
        content : str
            Template body to associate with the declaration.
        **extra : Any
            Extra arguments forwarded to the underlying defining callable.

        Returns
        -------
        None
            Returns after the template declaration and content are persisted.

        Raises
        ------
        TemplateInvalid
            If the declared template variables do not match the variables
            parsed from `content`.
        """
        parsed_variables: tuple[str, ...] = tuple(dict.fromkeys(parse_template_variables(content)))
        declared_variables: tuple[str, ...] = tuple(template.variables.keys())
        if set(parsed_variables) != set(declared_variables):
            raise TemplateInvalid(
                identifier=template.identifier,
                description=(
                    "declared variables do not match template content "
                    f"(declared={declared_variables}, parsed={parsed_variables})"
                ),
            )

        await self._defining(
            identifier=template.identifier,
            description=template.description,
            variables=template.variables,
            content=content,
            meta=template.meta,
            **extra,
        )

    _listing: TemplateListing
    _loading: TemplateLoading
    _defining: TemplateDefining
    meta: Meta

    def __init__(
        self,
        listing: TemplateListing = _empty_listing,
        loading: TemplateLoading = _none_loading,
        defining: TemplateDefining = _noop_defining,
        meta: Meta = Meta.empty,
    ) -> None:
        super().__init__(
            _listing=listing,
            _loading=loading,
            _defining=defining,
            meta=meta,
        )

    async def _resolve_arguments(
        self,
        arguments: Mapping[str, Template | Multimodal] | None,
        **extra: Any,
    ) -> Mapping[str, Multimodal]:
        if arguments is None:
            return {}

        arguments = dict(arguments)
        for key, value in arguments.items():
            if isinstance(value, Template):
                # placeholder detecting a template requiring itself - nested resolution
                # inherits the arguments, the placeholder raises only when rendering
                # actually requires this very argument
                arguments[key] = TemplateInvalid(  # pyright: ignore[reportArgumentType]
                    identifier=value.identifier,
                    description="recursive resolution is not supported",
                )
                resolved: MultimodalContent = await self.resolve(
                    value,
                    # nested templates inherit the arguments except the ones
                    # they bind themselves - own declarations take precedence
                    arguments={
                        inherited_key: inherited
                        for inherited_key, inherited in arguments.items()
                        if inherited_key not in value.arguments
                    },
                    **extra,
                )
                arguments[key] = resolved

        return cast(Mapping[str, Multimodal], arguments)


def _paginate_declarations(
    declarations: Sequence[TemplateDeclaration],
    *,
    pagination: Pagination | None,
    source: str,
) -> Paginated[TemplateDeclaration]:
    pagination = pagination or Pagination.of(limit=32)

    if pagination.limit <= 0:
        return Paginated[TemplateDeclaration](
            (),
            pagination=pagination.with_token(None),
        )

    start: int
    if pagination.token is None:
        start = 0

    elif isinstance(pagination.token, str):
        if not pagination.token.startswith("templates:"):
            raise ValueError(f"Invalid {source} templates pagination token")

        try:
            start = max(int(pagination.token.split(":", 1)[1]), 0)

        except ValueError as exc:
            raise ValueError(f"Invalid {source} templates pagination token") from exc

    elif isinstance(pagination.token, int):
        start = max(pagination.token, 0)

    else:
        raise ValueError(f"Invalid {source} templates pagination token")

    end: int = start + pagination.limit
    next_token: str | None = None
    if end < len(declarations):
        next_token = f"templates:{end}"

    return Paginated[TemplateDeclaration](
        declarations[start:end],
        pagination=pagination.with_token(next_token),
    )


@final
class VolatileStorage:
    __slots__ = (
        "_contents",
        "_declarations",
    )

    __setattr__ = refuse_assignment
    __delattr__ = refuse_deletion
    __copy__ = same_copy
    __deepcopy__ = same_deepcopy

    _declarations: MutableMapping[str, TemplateDeclaration]
    _contents: MutableMapping[str, str]

    def __init__(
        self,
        _declarations: MutableMapping[str, TemplateDeclaration],
        _contents: MutableMapping[str, str],
    ) -> None:
        object.__setattr__(self, "_declarations", _declarations)
        object.__setattr__(self, "_contents", _contents)

    async def listing(
        self,
        pagination: Pagination | None,
        **extra: Any,
    ) -> Paginated[TemplateDeclaration]:
        _ = extra
        return _paginate_declarations(
            tuple(self._declarations.values()),
            pagination=pagination,
            source="volatile",
        )

    async def loading(
        self,
        identifier: str,
        meta: Meta,
        **extra: Any,
    ) -> str | None:
        return self._contents.get(identifier)

    async def defining(
        self,
        identifier: str,
        description: str | None,
        content: str,
        variables: Mapping[str, str],
        meta: Meta,
        **extra: Any,
    ) -> None:
        self._declarations[identifier] = TemplateDeclaration(
            identifier=identifier,
            description=description,
            variables=variables,
            meta=meta,
        )
        self._contents[identifier] = content


class _StoredTemplate(NamedTuple):
    # declaration and content live together, they can't go out of sync
    declaration: TemplateDeclaration
    content: str


@final
class _WritableTemplates:
    __slots__ = ("templates",)

    def __init__(self, templates: MutableMapping[str, _StoredTemplate]) -> None:
        self.templates: MutableMapping[str, _StoredTemplate] = templates


@final
class _ReadOnlyTemplates:
    # contents of a file which could not be fully read - there is no way to modify it
    __slots__ = ("templates",)

    def __init__(self, templates: Mapping[str, _StoredTemplate]) -> None:
        self.templates: Mapping[str, _StoredTemplate] = templates


def _write_atomically(
    path: Path,
    contents: bytes,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(contents)
        temporary.replace(path)

    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@final
class FileStorage:
    __slots__ = (
        "_lock",
        "_path",
        "_state",
    )

    __setattr__ = refuse_assignment
    __delattr__ = refuse_deletion
    __copy__ = same_copy
    __deepcopy__ = same_deepcopy

    _lock: asyncio.Lock
    _path: Path
    # single source of truth for everything read from the file - none until loaded
    _state: _WritableTemplates | _ReadOnlyTemplates | None

    def __init__(
        self,
        path: Path | str,
    ) -> None:
        object.__setattr__(
            self,
            "_path",
            Path(path) if isinstance(path, str) else path,
        )
        object.__setattr__(self, "_state", None)
        object.__setattr__(self, "_lock", asyncio.Lock())

    async def listing(
        self,
        pagination: Pagination | None,
        **extra: Any,
    ) -> Paginated[TemplateDeclaration]:
        _ = extra
        async with self._lock:
            loaded: _WritableTemplates | _ReadOnlyTemplates = await self._loaded()

        return _paginate_declarations(
            tuple(stored.declaration for stored in loaded.templates.values()),
            pagination=pagination,
            source="file",
        )

    async def loading(
        self,
        identifier: str,
        meta: Meta,
        **extra: Any,
    ) -> str | None:
        async with self._lock:
            loaded: _WritableTemplates | _ReadOnlyTemplates = await self._loaded()

        stored: _StoredTemplate | None = loaded.templates.get(identifier)
        return stored.content if stored is not None else None

    async def defining(
        self,
        identifier: str,
        description: str | None,
        content: str,
        variables: Mapping[str, str],
        meta: Meta,
        **extra: Any,
    ) -> None:
        async with self._lock:
            loaded: _WritableTemplates | _ReadOnlyTemplates = await self._loaded()
            match loaded:
                case _ReadOnlyTemplates():
                    # saving would destroy whatever could not be read
                    raise TemplateInvalid(
                        identifier=identifier,
                        description=(
                            f"Templates file storage {self._path} is invalid or "
                            "partially unreadable, refusing to overwrite it"
                        ),
                    )

                case _WritableTemplates() as writable:
                    # persist first, memory is updated only when the file was saved
                    updated: MutableMapping[str, _StoredTemplate] = {
                        **writable.templates,
                        identifier: _StoredTemplate(
                            declaration=TemplateDeclaration(
                                identifier=identifier,
                                description=description,
                                variables=variables,
                                meta=meta,
                            ),
                            content=content,
                        ),
                    }
                    await self._save_file(updated)
                    object.__setattr__(self, "_state", _WritableTemplates(updated))

    async def _loaded(self) -> _WritableTemplates | _ReadOnlyTemplates:
        state: _WritableTemplates | _ReadOnlyTemplates | None = self._state
        if state is None:
            state = await self._load_file()
            object.__setattr__(self, "_state", state)

        return state

    async def _load_file(self) -> _WritableTemplates | _ReadOnlyTemplates:
        file_contents: bytes
        async with ctx.disposables(Files.access(self._path, create=True)):
            file_contents = await File.read()

        if not file_contents.strip():
            file_contents = b"[]"

        templates: MutableMapping[str, _StoredTemplate] = {}
        complete: bool = True  # anything skipped makes the file unsafe to overwrite
        try:
            match json.loads(file_contents):
                case [*elements]:
                    for element in elements:
                        try:
                            match element:
                                case {
                                    "identifier": str() as identifier,
                                    "description": str() | None as description,
                                    "variables": {**variables},
                                    "content": str() as content,
                                    "meta": {**meta},
                                }:
                                    templates[identifier] = _StoredTemplate(
                                        declaration=TemplateDeclaration(
                                            identifier=identifier,
                                            variables=variables,
                                            description=description,
                                            meta=Meta.of(meta),
                                        ),
                                        content=content,
                                    )

                                case _:  # skip with warning
                                    complete = False
                                    ctx.log_warning(
                                        "Invalid templates file storage element, skipping..."
                                    )

                        except Exception as exc:
                            complete = False
                            ctx.log_warning(
                                "Invalid templates file storage element, skipping...",
                                exception=exc,
                            )

                case _:  # empty storage with error
                    complete = False
                    ctx.log_error("Invalid templates file storage, using empty...")

        except Exception as exc:
            complete = False
            ctx.log_error(
                "Invalid templates file storage, using empty...",
                exception=exc,
            )

        return _WritableTemplates(templates) if complete else _ReadOnlyTemplates(templates)

    async def _save_file(
        self,
        templates: Mapping[str, _StoredTemplate],
        /,
    ) -> None:
        file_contents: bytes = json.dumps(
            [
                {
                    "identifier": stored.declaration.identifier,
                    "description": stored.declaration.description,
                    "variables": stored.declaration.variables,
                    "content": stored.content,
                    "meta": stored.declaration.meta,
                }
                for stored in templates.values()
            ]
        ).encode()

        await asyncio.to_thread(_write_atomically, self._path, file_contents)
