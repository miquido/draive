import copy
import json
from asyncio import CancelledError
from base64 import b64decode
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from functools import partial
from logging import Logger
from time import monotonic
from types import TracebackType
from typing import Final, final
from uuid import UUID, uuid4

from haiway import (
    BasicValue,
    Disposable,
    JobsStore,
    Missing,
    Observability,
    State,
    ValidationError,
    ctx,
)
from haiway.starlette import ObservabilityPreparing, ServerContext, application
from starlette.routing import Route
from starlette.types import ASGIApp

from draive.mcp.extensions import (
    RESULT_CACHE_SCOPE,
    RESULT_TTL_MS,
    MCPRequest,
    MCPServerExtension,
    MCPServing,
    RequestOutcome,
    check_no_cursor,
    record_request,
)
from draive.mcp.http import MCPEndpoint, MCPEndpointEvent, MCPEndpointReply, media_type
from draive.mcp.skills.server import (
    SKILLS_EXTENSION,
    prepared_skills,
    skill_file_contents,
    skill_files,
)
from draive.mcp.tasks.server import tasks_extension
from draive.mcp.tasks.types import MCPServerTasks, check_tasks
from draive.mcp.types import (
    INVALID_PARAMS,
    MCP_DEFAULT_MESSAGE_LIMIT,
    MCP_META_SUBSCRIPTION_ID,
    MCP_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    MISSING_CAPABILITY,
    MCPAudioContent,
    MCPBlobResourceContents,
    MCPCallToolResult,
    MCPContentBlock,
    MCPEmbeddedResource,
    MCPImageContent,
    MCPImplementation,
    MCPListResourcesResult,
    MCPListResourceTemplatesResult,
    MCPListToolsResult,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPReadResourceResult,
    MCPResource,
    MCPResourceContents,
    MCPResourceLink,
    MCPResourceTemplate,
    MCPServerAuthorization,
    MCPServerCapabilities,
    MCPServerDescription,
    MCPSubscriptionFilter,
    MCPTextContent,
    MCPTextResourceContents,
    MCPTool,
)
from draive.models import ModelToolParametersSpecification
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import Resource, ResourceContent, ResourceReference, ResourceTemplate
from draive.skills import Skill
from draive.tools import Tool, Toolbox, ToolException

__all__ = ("MCPServer",)

# the input schema of a tool without parameters (FR-48)
_NO_PARAMETERS: Final[Mapping[str, BasicValue]] = {
    "type": "object",
    "additionalProperties": False,
}

type _Handler = Callable[[MCPRequest], Awaitable[Mapping[str, BasicValue]]]
type _CoreHandler = Callable[[MCPServer, MCPRequest], Awaitable[Mapping[str, BasicValue]]]


@final
class MCPServer:
    """An MCP server exposing draive tools and resources over the Streamable HTTP transport.

    The server is a haiway ``Disposable`` of its host: the host's ``ServerContext`` enters
    it and binds the serving state its ``endpoint`` serves with (FR-131, FR-114). One
    ``MCPServer`` serves per host context (D-76).

    Parameters
    ----------
    name
        Name of the server, sent in ``serverInfo`` and naming it in logs and metrics.
    version
        Version of the server, sent as ``""`` when ``None``.
    title
        Display title of the server, sent in ``serverInfo`` when given.
    instructions
        Instructions sent in the ``server/discover`` result when given.
    resources
        Resources and resource templates the server serves.
    tools
        Tools the server serves.
    skills
        Skills the server serves through the MCP Skills extension, which it declares exactly
        when given at least one skill. Entering the server reads every file of every skill
        once to prepare their entries; it raises what a skill's loader raises, and
        ``ValueError`` for a ``SKILL.md`` whose frontmatter is invalid or differs from its
        skill.
    tasks
        Tasks the server serves through the MCP Tasks extension, which it declares exactly
        when given: a declaring client's call of a tool whose ``execution`` is ``"task"``
        runs as a task on the host's jobs runtime, any other client's runs in the request.
        ``None`` serves no tasks.
    authorization
        Authorization of the requests (FR-111), ``None`` to serve without authorization.
    allowed_origins
        The ``Origin`` values accepted; a request without ``Origin`` is accepted.
    message_limit
        Largest accepted request body, in bytes, at least 1024.
    observability
        Observability the mounted endpoint records each request through (FR-174) and the
        ``ServerContext`` of ``asgi()`` uses (FR-133), ``None`` to record through the host.

    Raises
    ------
    ValueError
        When ``message_limit`` is below 1024, a ``challenge`` parameter of ``authorization``
        is invalid (FR-111), a ``Resource`` holds content other than ``ResourceContent``,
        two skills share a name, a skill description holds a control character other than
        whitespace, a skill file URI (``skill://<name>/<path>``) is the URI of a resource or
        holds a control, space or bidirectional character, a skill is dynamic, the
        ``tasks`` key holds fewer than 32 bytes, or the ``tasks`` poll interval is not
        finite or is below 0.001 seconds.

    Examples
    --------
    >>> server = MCPServer(name="example", tools=[search])
    >>> app = application(
    ...     ServerContext(disposables=(server,)),
    ...     routes=[Route("/mcp", endpoint=server.endpoint)],
    ... )
    """

    __slots__ = (
        "_allowed_origins",
        "_authorization",
        "_core",
        "_endpoint",
        "_extensions",
        "_identity",
        "_info",
        "_instructions",
        "_message_limit",
        "_observability",
        "_resources",
        "_resources_listing",
        "_skill_files",
        "_templates",
        "_templates_listing",
        "_toolbox",
        "_tools_listing",
    )

    def __init__(
        self,
        *,
        name: str,
        version: str | None = None,
        title: str | None = None,
        instructions: str | None = None,
        resources: Iterable[ResourceTemplate[...] | Resource] = (),
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        skills: Iterable[Skill] = (),
        tasks: MCPServerTasks | None = None,
        authorization: MCPServerAuthorization | None = None,
        allowed_origins: Collection[str] = (),
        message_limit: int = MCP_DEFAULT_MESSAGE_LIMIT,
        observability: Observability | Logger | ObservabilityPreparing | None = None,
    ) -> None:
        self._info: MCPImplementation = MCPImplementation(
            name=name,
            version=version if version is not None else "",
            title=title if title is not None else Missing,
        )
        self._instructions: str | Missing = instructions if instructions is not None else Missing
        self._toolbox: Toolbox = Toolbox.of(tools)
        self._tools_listing: Sequence[MCPTool] = tuple(
            MCPTool(
                name=tool.name,
                description=tool.description if tool.description is not None else Missing,
                input_schema=_input_schema(tool.parameters),
            )
            for tool in sorted(self._toolbox.tools.values(), key=lambda tool: tool.name)
        )
        # exact URIs: resources and templates without arguments, read before templates (FR-53)
        self._resources: Mapping[str, Resource | ResourceTemplate[...]]
        self._resources_listing: Sequence[MCPResource]
        self._templates: Sequence[ResourceTemplate[...]]
        self._templates_listing: Sequence[MCPResourceTemplate]
        (
            self._resources,
            self._resources_listing,
            self._templates,
            self._templates_listing,
        ) = _prepared_resources(resources)
        # skill files are exact URIs too, read before templates and never listed (FR-53)
        self._skill_files: Mapping[str, tuple[Skill, str]] = skill_files(
            skills,
            resource_uris=self._resources.keys(),
        )
        # core methods by name, only those of the configured features (FR-57); any other
        # method is an extension's or unknown
        self._core: Mapping[str, _CoreHandler] = {
            "server/discover": MCPServer._discover,
            **(
                {"tools/list": MCPServer._tools_list, "tools/call": MCPServer._tools_call}
                if self._toolbox.tools
                else {}
            ),
            **(
                {
                    "resources/list": MCPServer._resources_list,
                    "resources/templates/list": MCPServer._templates_list,
                    "resources/read": MCPServer._resources_read,
                }
                if self._resources or self._templates or self._skill_files
                else {}
            ),
        }
        if tasks is not None:
            check_tasks(tasks)  # TDS-003 FR-27, FR-63

        # the derived extensions (FR-153, FR-156, D-72)
        self._extensions: Sequence[MCPServerExtension] = (
            *((SKILLS_EXTENSION,) if self._skill_files else ()),
            *((tasks_extension(tasks),) if tasks is not None else ()),
        )
        self._authorization: MCPServerAuthorization | None = authorization
        self._allowed_origins: Collection[str] = tuple(allowed_origins)
        self._message_limit: int = message_limit
        self._observability: Observability | Logger | ObservabilityPreparing | None = observability
        self._identity: UUID = uuid4()
        # built here so that its configuration errors surface at construction
        self._endpoint: MCPEndpoint = self._prepared_endpoint(observability=observability)

    def _extended(
        self,
        *extensions: MCPServerExtension,
    ) -> MCPServer:
        # private seam: a server like this one which also registers `extensions`, as the
        # derived skills and tasks extensions will (D-72); the copy is a distinct server
        # with an identity and an endpoint of its own (FR-114), bound to the copy
        extended: MCPServer = copy.copy(self)
        extended._extensions = (*self._extensions, *extensions)
        extended._identity = uuid4()
        extended._endpoint = extended._prepared_endpoint(observability=self._observability)
        return extended

    async def __aenter__(self) -> State:
        """Enter the server as a haiway ``Disposable`` of its host (FR-131).

        Reads every file of every skill once to prepare the skill entries the serving
        state holds (TDS-002 FR-17).

        Returns
        -------
        State
            A new serving state of this server, which the host binds in its context.

        Raises
        ------
        ValueError
            When the ``SKILL.md`` of a skill has an invalid frontmatter or one differing
            from the skill.
        Exception
            What the loader of a skill raises.
        """
        return MCPServing(
            server=self._info.name,
            identity=self._identity,
            principal=self._authorization.principal if self._authorization is not None else None,
            skills=await prepared_skills(self._skill_files, server=self._info.name),
            tool=self._toolbox.tools.get,
            tools_call=self._tools_call,
        )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the server; nothing is released, the serving state goes with the host."""

    @property
    def endpoint(self) -> ASGIApp:
        """The ASGI endpoint of the server, answering every path and method (FR-134).

        It serves inside a host context holding the serving state of this server (FR-114),
        such as a request of ``haiway.starlette.application`` whose ``ServerContext`` lists
        the server among its disposables, mounted with an exact
        ``Route("/mcp", endpoint=server.endpoint)``.
        """
        return self._endpoint

    def asgi(
        self,
        *,
        disposables: Collection[Disposable] = (),
        jobs_store: JobsStore | None = None,
    ) -> ASGIApp:
        """Prepare an application serving the server at every path (FR-133).

        Its ``ServerContext`` enters ``disposables`` and the server, keeps its jobs on
        ``jobs_store`` and records through the server's ``observability``, haiway's default
        when it is ``None``. Mount ``endpoint`` instead to serve within another application.

        Parameters
        ----------
        disposables
            Disposables entered by the application together with the server.
        jobs_store
            Store of the application's jobs, haiway's ``InMemoryJobsStore`` when ``None``.

        Returns
        -------
        ASGIApp
            The application, running its own lifespan.
        """
        context: ServerContext = (
            ServerContext(disposables=(*disposables, self), jobs_store=jobs_store)
            if self._observability is None
            else ServerContext(
                disposables=(*disposables, self),
                observability=self._observability,
                jobs_store=jobs_store,
            )
        )
        # the request scope of the application records through the server's observability
        # already, so its endpoint enters no scope of its own (FR-133)
        return application(
            context,
            routes=[Route("/{path:path}", endpoint=self._prepared_endpoint(observability=None))],
            debug=False,
        )

    def _prepared_endpoint(
        self,
        *,
        observability: Observability | Logger | ObservabilityPreparing | None,
    ) -> MCPEndpoint:
        return MCPEndpoint(
            server_info=self._info,
            identity=self._identity,
            dispatch=self._dispatch,
            authorization=self._authorization,
            allowed_origins=self._allowed_origins,
            message_limit=self._message_limit,
            observability=observability,
        )

    async def _dispatch(
        self,
        request: MCPRequest,
        request_id: str | int,
        serving: MCPServing,
    ) -> MCPEndpointReply:
        started: float = monotonic()
        outcome: RequestOutcome = "failure"
        try:
            reply: MCPEndpointReply = await self._routed(request, request_id)
            outcome = "complete"
            return reply

        except MCPProtocolError as exc:
            outcome = "error"
            if not exc.server:  # raised in the short form by extension code
                exc.server = serving.server

            raise

        except CancelledError:
            outcome = "cancelled"
            raise

        finally:
            record_request(self._recorded(request.method), outcome, started, server=serving.server)

    def _recorded(
        self,
        method: str,
        /,
    ) -> str:
        # clients name any method they like, metrics label only those served (FR-73)
        if (
            method == "subscriptions/listen"
            or method in self._core
            or any(method in extension.methods for extension in self._extensions)
        ):
            return method

        ctx.log_info("MCP server %s received the unknown method %r", self._info.name, method[:64])
        return "unknown"

    async def _routed(
        self,
        request: MCPRequest,
        request_id: str | int,
    ) -> MCPEndpointReply:
        if request.method == "subscriptions/listen":
            return self._subscription(request, request_id)

        core: _CoreHandler | None = self._core.get(request.method)
        if core is None:
            return await self._extension_method(request)

        # wrappers of the extensions the request declares, the first registered outermost;
        # a request not declaring an extension runs without its wrapper (FR-70, FR-87)
        handling: Callable[[], Awaitable[Mapping[str, BasicValue]]] = partial(core, self, request)
        for extension in reversed(self._extensions):
            wrapping = extension.wrapping.get(request.method)
            if wrapping is not None and _declares(request, extension):
                handling = partial(wrapping, request, handling)

        return await handling()

    async def _extension_method(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        for extension in self._extensions:
            method: _Handler | None = extension.methods.get(request.method)
            if method is None:
                continue

            if _declares(request, extension):
                return await method(request)

            match extension.unsupported:
                case "reject":  # FR-14, FR-87
                    raise self._missing_capability(extension)

                case "core":  # answered as if no extension served it (FR-87)
                    break

        raise MCPProtocolError(METHOD_NOT_FOUND, "Method not found", server=self._info.name)

    def _missing_capability(
        self,
        extension: MCPServerExtension,
        /,
    ) -> MCPProtocolError:
        return MCPProtocolError(
            MISSING_CAPABILITY,
            "Missing required client capability",
            {"requiredCapabilities": {"extensions": {extension.identifier: {}}}},
            server=self._info.name,
        )

    async def _discover(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        return MCPServerDescription(
            supported_versions=(MCP_PROTOCOL_VERSION,),
            capabilities=MCPServerCapabilities(
                tools={} if "tools/call" in self._core else Missing,
                resources={} if "resources/read" in self._core else Missing,
                extensions={
                    extension.identifier: extension.settings for extension in self._extensions
                }
                if self._extensions
                else Missing,
            ),
            instructions=self._instructions,
            ttl_ms=RESULT_TTL_MS,
            cache_scope=RESULT_CACHE_SCOPE,
        ).to_basic_object()

    def _subscription(
        self,
        request: MCPRequest,
        request_id: str | int,
    ) -> AsyncGenerator[MCPEndpointEvent]:
        notifications: BasicValue = request.params.get("notifications")
        if not isinstance(notifications, Mapping):
            raise MCPProtocolError(INVALID_PARAMS, "Invalid params", server=self._info.name)

        try:
            MCPSubscriptionFilter.from_mapping(notifications, ignore_extra=True)

        except (TypeError, ValueError, ValidationError) as exc:
            raise MCPProtocolError(
                INVALID_PARAMS,
                "Invalid params",
                server=self._info.name,
            ) from exc

        # members an undeclared extension owns are refused when it rejects (FR-167)
        for extension in self._extensions:
            if (
                extension.unsupported == "reject"
                and not _declares(request, extension)
                and any(member in notifications for member in extension.subscription_members)
            ):
                raise self._missing_capability(extension)

        return _acknowledged_and_ended(request_id)

    async def _tools_list(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        check_no_cursor(request)
        return MCPListToolsResult(
            tools=self._tools_listing,
            ttl_ms=RESULT_TTL_MS,
            cache_scope=RESULT_CACHE_SCOPE,
        ).to_basic_object()

    async def _tools_call(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        name: BasicValue = request.params.get("name")
        arguments: BasicValue = request.params.get("arguments")
        if not isinstance(name, str) or not (arguments is None or isinstance(arguments, Mapping)):
            raise MCPProtocolError(INVALID_PARAMS, "Invalid params", server=self._info.name)

        # an unknown tool is a protocol error, not a failure of a tool (FR-50)
        if name not in self._toolbox.tools:
            raise MCPProtocolError(
                INVALID_PARAMS,
                f"Unknown tool: {name}",
                server=self._info.name,
            )

        result: MCPCallToolResult
        try:
            result = _tool_result(await self._toolbox.call(name, arguments))

        # the toolbox reduces every failure of the tool to a ToolException whose text is
        # meant for the model, with arbitrary failures named by their type only (FR-49, FR-51)
        except ToolException as exc:
            ctx.log_error(
                "MCP server %s tool %s call failed: %s",
                self._info.name,
                name,
                type(exc).__name__,
            )
            result = MCPCallToolResult(
                content=(MCPTextContent(type="text", text=str(exc)),),
                is_error=True,
            )

        return result.to_basic_object()

    async def _resources_list(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        check_no_cursor(request)
        return MCPListResourcesResult(
            resources=self._resources_listing,
            ttl_ms=RESULT_TTL_MS,
            cache_scope=RESULT_CACHE_SCOPE,
        ).to_basic_object()

    async def _templates_list(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        check_no_cursor(request)
        return MCPListResourceTemplatesResult(
            resource_templates=self._templates_listing,
            ttl_ms=RESULT_TTL_MS,
            cache_scope=RESULT_CACHE_SCOPE,
        ).to_basic_object()

    async def _resources_read(
        self,
        request: MCPRequest,
    ) -> Mapping[str, BasicValue]:
        uri: BasicValue = request.params.get("uri")
        if not isinstance(uri, str):
            raise MCPProtocolError(INVALID_PARAMS, "Invalid params", server=self._info.name)

        skill_file: MCPResourceContents | None = await skill_file_contents(
            self._skill_files,
            uri,
            server=self._info.name,
        )
        if skill_file is not None:
            return MCPReadResourceResult(
                contents=(skill_file,),
                ttl_ms=RESULT_TTL_MS,
                cache_scope=RESULT_CACHE_SCOPE,
            ).to_basic_object()

        resource: Resource
        match self._resources.get(uri):
            case Resource() as exact:
                resource = exact

            case ResourceTemplate() as template:
                resource = await template.resolve_from_uri(uri)

            case None:
                for template in self._templates:
                    if template.matches_uri(uri):
                        resource = await template.resolve_from_uri(uri)
                        break

                else:  # not -32002, retired (FR-15)
                    raise MCPProtocolError(
                        INVALID_PARAMS,
                        "Resource not found",
                        {"uri": uri},
                        server=self._info.name,
                    )

        return MCPReadResourceResult(
            contents=(_resource_contents(resource, uri=uri),),
            ttl_ms=RESULT_TTL_MS,
            cache_scope=RESULT_CACHE_SCOPE,
        ).to_basic_object()


def _declares(
    request: MCPRequest,
    extension: MCPServerExtension,
    /,
) -> bool:
    declared: Mapping[str, Mapping[str, BasicValue]] | Missing = (
        request.client_capabilities.extensions
    )
    return declared is not Missing and extension.identifier in declared


async def _acknowledged_and_ended(
    request_id: str | int,
    /,
) -> AsyncGenerator[MCPEndpointEvent]:
    # a draive server emits no notification on a subscription, so it acknowledges none and
    # ends it at once, each message tagged with the subscription (FR-25, FR-26, D-71)
    tag: Mapping[str, BasicValue] = {MCP_META_SUBSCRIPTION_ID: request_id}
    yield MCPNotificationMessage(
        method="notifications/subscriptions/acknowledged",
        params={"notifications": {}, "_meta": tag},
    )
    yield {"_meta": tag}
    yield MCPNotificationMessage(
        method="notifications/cancelled",
        params={"requestId": request_id, "_meta": tag},
    )


def _prepared_resources(
    resources: Iterable[ResourceTemplate[...] | Resource],
    /,
) -> tuple[
    Mapping[str, Resource | ResourceTemplate[...]],
    Sequence[MCPResource],
    Sequence[ResourceTemplate[...]],
    Sequence[MCPResourceTemplate],
]:
    exact: dict[str, Resource | ResourceTemplate[...]] = {}
    listing: list[MCPResource] = []
    templates: list[ResourceTemplate[...]] = []
    templates_listing: list[MCPResourceTemplate] = []
    for element in resources:
        match element:
            case Resource(resource=ResourceContent() as content):
                exact[element.uri] = element
                listing.append(
                    MCPResource(
                        uri=element.uri,
                        name=content.meta.name or element.uri,
                        description=_or_missing(content.meta.description),
                        mime_type=content.mime_type,
                    )
                )

            case Resource():  # kept from the SDK-based server.py:259-262
                raise ValueError(f"Resource {element.uri} has to hold a ResourceContent")

            case ResourceTemplate():
                declaration = element.declaration
                uri: str = str(declaration.template_uri)
                name: str = declaration.meta.name or uri
                description: str | Missing = _or_missing(declaration.meta.description)
                if element.has_args:
                    templates.append(element)
                    templates_listing.append(
                        MCPResourceTemplate(
                            uri_template=uri,
                            name=name,
                            description=description,
                            mime_type=declaration.mime_type,
                        )
                    )

                else:  # a template without arguments is a resource at its URI
                    exact[uri] = element
                    listing.append(
                        MCPResource(
                            uri=uri,
                            name=name,
                            description=description,
                            mime_type=declaration.mime_type,
                        )
                    )

    return (exact, tuple(listing), tuple(templates), tuple(templates_listing))


def _or_missing(
    value: str | None,
    /,
) -> str | Missing:
    return value if value is not None else Missing


def _input_schema(
    parameters: ModelToolParametersSpecification | None,
    /,
) -> Mapping[str, BasicValue]:
    # a tool without parameters is listed in the recommended form (FR-48), also when its
    # specification spells the empty object out
    if not parameters or (
        not parameters.get("properties") and parameters.get("additionalProperties") is False
    ):
        return _NO_PARAMETERS

    # specifications hold haiway collections (tuples, Map), sent as plain JSON objects
    # and arrays; JSON encodes both as such
    return json.loads(json.dumps(parameters))


def _tool_result(
    content: MultimodalContent,
    /,
) -> MCPCallToolResult:
    artifacts: Sequence[ArtifactContent] = tuple(
        part for part in content.parts if isinstance(part, ArtifactContent)
    )
    return MCPCallToolResult(
        content=tuple(_content_block(part) for part in content.parts),
        # only a single artifact is structured content (FR-52, D-31)
        structured_content=artifacts[0].artifact if len(artifacts) == 1 else Missing,
        is_error=False,
    )


def _content_block(
    part: TextContent | ResourceContent | ResourceReference | ArtifactContent,
    /,
) -> MCPContentBlock:
    match part:
        case TextContent():
            return MCPTextContent(type="text", text=part.text)

        case ArtifactContent():  # its compact JSON, never a blob (FR-52)
            return MCPTextContent(
                type="text",
                text=json.dumps(part.artifact, separators=(",", ":"), ensure_ascii=False),
            )

        case ResourceReference():  # the client decides whether to read it
            return MCPResourceLink(
                type="resource_link",
                uri=part.uri,
                name=part.meta.name or part.uri,
                description=_or_missing(part.meta.description),
                mime_type=part.mime_type,
            )

        case ResourceContent():
            return _resource_block(part)


def _resource_block(
    content: ResourceContent,
    /,
) -> MCPContentBlock:
    if content.mime_type.startswith("image"):
        return MCPImageContent(type="image", data=content.data, mime_type=content.mime_type)

    if content.mime_type.startswith("audio"):
        return MCPAudioContent(type="audio", data=content.data, mime_type=content.mime_type)

    if media_type(content.mime_type).startswith("text/"):
        text: str | None = _decoded_text(content.data, mime_type=content.mime_type)
        if text is not None:
            return MCPTextContent(type="text", text=text)

    # a data URI stands in for the required uri
    return MCPEmbeddedResource(
        type="resource",
        resource=MCPBlobResourceContents(
            uri=f"data:{content.mime_type};base64,{content.data}",
            mime_type=content.mime_type,
            blob=content.data,
        ),
    )


def _resource_contents(
    resource: Resource,
    /,
    *,
    uri: str,
) -> MCPResourceContents:
    match resource.resource:
        case ResourceContent() as content:
            text: str | None = (
                _decoded_text(content.data, mime_type=content.mime_type)
                if _is_text_mime_type(content.mime_type)
                else None
            )
            if text is not None:
                return MCPTextResourceContents(uri=uri, mime_type=content.mime_type, text=text)

            # blob carries the base64 payload, which is what the content holds (FR-54)
            return MCPBlobResourceContents(uri=uri, mime_type=content.mime_type, blob=content.data)

        case _:  # a template resolving to references, kept from the SDK-based server.py
            raise NotImplementedError("Multi-content resources are not supported yet")


def _is_text_mime_type(
    mime_type: str,
    /,
) -> bool:
    media: str = media_type(mime_type)
    return media.startswith("text/") or media == "application/json" or media.endswith("+json")


def _decoded_text(
    data: str,
    /,
    *,
    mime_type: str,
) -> str | None:
    charset: str = "utf-8"
    for parameter in mime_type.split(";")[1:]:
        key, _, value = parameter.partition("=")
        if key.strip().lower() == "charset" and value.strip():
            charset = value.strip().strip('"')

    payload: bytes = b64decode(data)
    try:
        return payload.decode(charset)

    except LookupError:
        pass  # an unknown charset, decoded with the default one below

    except UnicodeDecodeError:
        return None  # not a text in its charset, served as a blob

    try:
        return payload.decode()

    except UnicodeDecodeError:
        return None
