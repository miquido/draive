# Basic MCP

Use MCP servers to expose external tools/resources to Draive through `MCPClient`, and serve Draive
tools/resources to other MCP clients through `MCPServer`.

This pattern is useful when you want models to call capabilities provided by external MCP servers
without writing custom integration code.

`draive.mcp` implements the protocol itself, without the MCP SDK, and needs the `mcp` extra
(`pip install 'draive[mcp]'`). It speaks MCP version `2026-07-28` (`MCP_PROTOCOL_VERSION`) over
Streamable HTTP, which is its only transport: servers started as local processes talking over stdio
are not supported, and a legacy server which does not speak that version fails entering the client
with `MCPIncompatiblePeer`. Put such a server behind an HTTP endpoint to use it.

## Example: Remote MCP Server

```python
from draive import Conversation, ToolsProvider, ctx, load_env, setup_logging
from draive.mcp import MCPClient
from draive.openai import OpenAI, OpenAIResponsesConfig

load_env()
setup_logging("mcp")

async with ctx.scope(
    "mcp",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(
        OpenAI(),
        # Open the HTTP transport and register tool/resource states in context.
        MCPClient.streamable_http(
            "docs",
            url="https://example.com/mcp",
            headers={"X-Team": "platform"},
        ),
    ),
):
    # Build toolbox from currently available MCP tools.
    toolbox = await ToolsProvider.toolbox(suggesting=True)

    stream = Conversation.completion(
        instructions="You can search the documentation using available tools.",
        message="How do I rotate an API key?",
        tools=toolbox,
    )

    async for chunk in stream:
        print(chunk)
```

`MCPClient` contributes `ToolsProvider`/`ResourcesRepository` states inside `ctx.scope(...)`, so you
can load MCP tools dynamically and keep all dependencies lifecycle-managed by context. A client is
entered once: entering it again fails with `MCPException`, build a new client instead. To use
several servers at once, wrap their clients in `MCPClients(first, *others)`, a single disposable
which aggregates their tools and resources.

A request fails with `MCPTimeout` after `request_timeout` seconds (60 by default), and a response
larger than `message_limit` bytes (16 MiB by default) with `MCPConnectionError`; lower
`message_limit` of `MCPClient.streamable_http` when you connect to a server you do not trust.
Redirects are never followed, a 3xx answer fails with `MCPHTTPError`: pass the final URL of the
endpoint.

### Client Authentication

A fixed `headers` mapping suits static keys. For credentials which change, give the client an
`MCPClientAuthentication`: `authorizing` returns the headers of every request, and `rejected`
decides whether a request the server answered with 401 or 403 is sent again.

```python
from collections.abc import Mapping

from draive import ctx
from draive.mcp import (
    MCPAuthenticationChallenge,
    MCPAuthenticationRequest,
    MCPClient,
    MCPClientAuthentication,
)


async def authorizing(request: MCPAuthenticationRequest) -> Mapping[str, str]:
    # called before every POST, resends included
    return {"Authorization": f"Bearer {await tokens.current()}"}


async def rejected(challenge: MCPAuthenticationChallenge) -> bool:
    # challenge.status is 401 or 403, challenge.challenges holds the WWW-Authenticate values
    await tokens.refresh()
    return True  # send the request again, at most `authentication_retry_limit` times


client = MCPClient.streamable_http(
    "private",
    url="https://example.com/mcp",
    authentication=MCPClientAuthentication(authorizing=authorizing, rejected=rejected),
)

async with ctx.scope("mcp", disposables=(client,)):
    ...
```

Both functions may run concurrently for concurrent requests. A header returned by `authorizing` must
not also be set in `headers`, nor be one the transport sets itself. The values are secrets and are
never logged. A rejection which is not retried raises `MCPAuthenticationError`; without a hook a 401
or 403 raises `MCPHTTPError`.

## Tool Argument Schemas

The input schema of an MCP tool is translated into the typed `ModelToolParametersSpecification`
every Draive tool declares, so all providers receive the same well-formed schema:

- References to `$defs` and `definitions` are inlined, a recursive definition is anchored and
    referenced as `#Name`, the way a recursive `State` is.
- A reference with sibling keywords and the branches of `allOf` are combined into one schema,
    `oneOf` becomes `anyOf` and `const` a single value `enum`.
- Arguments declared by root `anyOf`/`oneOf` branches become arguments of the tool: required are
    only the ones every branch requires, and a property declared differently by the branches keeps
    each declaration as an `anyOf`.
- Objects with properties are closed for undeclared keys. Keywords which only constrain values
    further (`default`, `minimum`, `pattern`, `title`...) are dropped, the server still validates
    them when the tool is called.

A tool whose schema cannot be translated without changing what it accepts, for example one with an
unresolvable `$ref` or an argument of any type (`{}`), is skipped with a warning naming the tool and
the reason; the other tools of the server stay available.

Arguments which the schema of a tool marks with `x-mcp-header` are also sent as HTTP headers of its
call.

## Example: Serving Tools and Resources

`MCPServer` serves Draive tools and resources over Streamable HTTP. It is a haiway `Disposable` of
the application hosting it, and its `endpoint` is an ASGI endpoint which you mount in a haiway
Starlette application:

```python
import uvicorn
from draive import tool
from draive.mcp import MCPServer
from haiway.starlette import ServerContext, application
from starlette.routing import Route


@tool(description="Look up the status of an order.")
async def order_status(order: str) -> str:
    return await orders.status(order)


server = MCPServer(name="orders", version="1.0.0", tools=[order_status])

app = application(
    # the host enters the server, which binds the state its endpoint serves with
    ServerContext(disposables=(server,)),
    routes=[Route("/mcp", endpoint=server.endpoint)],
)

uvicorn.run(app, port=8000)
```

Mount `endpoint` with an exact `Route`, as above. A Starlette `Mount` answers `POST /mcp` with a 307
redirect to `/mcp/`, which the client does not follow. The endpoint answers every path and method it
is given: only `POST` is served, any other method gets 405.

Rules of hosting a server:

- The server serves inside the context of its host: the `ServerContext` has to list it among its
    `disposables`. A request reaching an endpoint whose server is not entered there is answered with
    503\. Tools reach the states of the host's other disposables through `ctx`.
- A haiway application hosts one `MCPServer`: one server per host context.
- The endpoint handles each request in a scope named `draive.mcp.request`, holding the `MCPRequest`
    and the principal of the request. A `ContextPresets` preset of the host with that name applies
    to the scope, so the host can add states to it.
- A failing tool is reported as an error result, see [Tool Errors](#tool-errors).

Without an application of your own, `server.asgi(...)` prepares one serving the server at every
path:

```python
app = server.asgi(
    disposables=(OpenAI(),),  # entered together with the server
    jobs_store=my_jobs_store,  # InMemoryJobsStore when omitted, matters for tasks
)
```

### Server Authorization

Without `authorization` the server ignores the `Authorization` header. With it, each `POST` has to
carry a bearer token which `authorizing` accepts by returning the principal of the request, a
`State` of the class declared as `principal`, or `None` to answer 401. The principal is bound in the
scope of the request, so tools read it with `ctx.state(...)`:

```python
from draive import State, ctx, tool
from draive.mcp import MCPServer, MCPServerAuthorization


class Caller(State):
    user: str


async def authorizing(token: str) -> Caller | None:
    return await sessions.caller(token)  # None rejects the token


@tool(description="List the orders of the caller.")
async def my_orders() -> str:
    return await orders.listing(ctx.state(Caller).user)


server = MCPServer(
    name="orders",
    tools=[my_orders],
    authorization=MCPServerAuthorization(
        authorizing=authorizing,
        principal=Caller,
        challenge={"realm": "orders"},  # parameters of the WWW-Authenticate challenge of a 401
    ),
    allowed_hosts=("orders.example.com",),  # loopback only by default
    allowed_origins=("https://app.example.com",),  # a request without Origin is accepted
)
```

With the default `allowed_origins=()` the endpoint answers every request carrying an `Origin` header
with 403, so browser-based clients need their origins listed.

`allowed_hosts` lists the `Host` header values the endpoint answers, against DNS rebinding: a page
whose hostname an attacker re-points at a private address reaches the server under that hostname,
which is not listed. The default accepts loopback only, `localhost`, `127.0.0.1` and `[::1]`, so a
server reached under a real hostname, or behind a proxy forwarding the public `Host`, has to list
that hostname. A request whose `Host` is missing, repeated or not listed is answered with 421 before
any other check. The check sees the `Host` a proxy forwards: a proxy which rewrites it to its
upstream address passes the loopback default for every request, so such a proxy has to filter `Host`
itself or forward the original. An entry is a host with an optional port: without a port it accepts
the host on any port, with one that port only. Clients leave out the default port of the scheme
(`Host: mcp.example.com` for 443), so list a host served on its default port without a port.
Hostnames compare without regard to case, IPv6 addresses are written in brackets (`[::1]`,
`[::1]:8000`) and compare by address, and nothing else is normalized: `localhost.` is not
`localhost`. There are no wildcards; an entry which is not a host with an optional port, such as
`*.example.com` or `https://example.com`, raises `ValueError` when the server is built.

`authorizing` runs once per request, inside the host context, before the body of the request is
read: a client without an accepted token makes the endpoint read nothing. An exception of
`authorizing`, or a principal of another class than `principal` (a subclass included), is answered
with 500 and logged by its type only.

### Message Limit

The endpoint holds the body of a request in memory up to `message_limit` bytes, 16 MiB by default,
and handling a message of that size costs work linear in its size on the event loop. A client with
an accepted token can send such bodies freely, so lower `message_limit` of `MCPServer` (at least
1024 bytes) in deployments exposed to untrusted clients, to the size of the largest message you
serve.

### Observability

Without `observability` the endpoint records through the observability of its host, the
`ServerContext` of the application. With `MCPServer(observability=...)` - an `Observability`, a
`Logger` or an `ObservabilityPreparing` callable - the two ways of serving differ:

- A mounted `endpoint` handles each request in a scope named `draive.mcp.endpoint` (kind `"server"`)
    nested in the request scope of the host, and enters it with the server's observability. A
    request is therefore recorded in two places when the server's observability differs from the
    host's, and the trace the caller sent in `traceparent` is not continued there, as the scope is
    not a root scope. A preset of the host named `draive.mcp.endpoint` applies to it.
- `server.asgi()` gives the observability of the server to the `ServerContext` of the application,
    whose request scope records through it. When your ASGI server runs outside any haiway scope that
    scope is a root scope, and it continues the trace of the caller.

### Tool Errors

A failing tool is reported as an error result. `ToolArgumentsException` (invalid arguments) and
`ToolError` keep their own messages; any other failure is reported as
`Tool <name> call failed with <ExceptionType>`, never with the message of its exception, which can
carry secrets. Only the type of the exception is logged. A call of an unknown tool is no error
result but a protocol error, `-32602` with `Unknown tool: <name>`, and an unexpected failure of the
server is answered with `-32603` `Internal error`.

### Connecting Other Clients

`MCPServer` speaks only the MCP revision `2026-07-28` over Streamable HTTP. A client which does not
use that revision by default has to opt into it - as of the versions checked in December 2026:

- Claude Code 2.1.352: set `MCP_PROTOCOL_NEGOTIATION=auto` (and `MCP_SDK_GENERATION=v2`) in its
    environment, which draive does for its Claude Code runs with MCP servers.
- Codex 0.177.x: enable the feature `mcp_2026_07_28`, with `mcp_2026_07_28 = true` under
    `[features]` of its `config.toml` or `-c features.mcp_2026_07_28=true`.
- MCP Inspector 2.19: run it with `--protocol-era modern` (or `auto`).
- The official TypeScript SDK v2 client: set `versionNegotiation` of its `ClientOptions` to
    `{ mode: 'auto' }` or `{ pin: '2026-07-28' }`.

A client which speaks an earlier revision is refused cleanly, with HTTP 400 and the JSON-RPC error
`-32022`.

## Extensions: Skills and Tasks

`MCPServer(skills=...)` serves [Agent Skills](../guides/Skills.md#skills-over-mcp) and
`MCPServer(tasks=...)` runs tool calls as [tasks](../guides/MCPTasks.md). The client side is a
wrapper class for each: pass the classes as `extensions` when you build the client, and wrap the
client with them:

```python
from draive.mcp import MCPClient, MCPSkillsClient, MCPTasksClient

client = MCPClient.streamable_http(
    "docs",
    url="https://example.com/mcp",
    extensions=(MCPSkillsClient, MCPTasksClient),
)
skills = MCPSkillsClient(client)
tasks = MCPTasksClient(client)
```

The client stays owned by you, who enters it once, for example with
`ctx.scope(..., disposables=(client,))`.

## Migrating from the SDK-Based API

Earlier versions of `draive.mcp` were built on the `mcp` SDK. The rewrite removed the SDK and these
names:

- `MCPClient.stdio(...)` is removed: stdio servers are not supported, `draive.mcp` speaks HTTP only.
    Connect to the HTTP endpoint of the server with `MCPClient.streamable_http(url=...)`.
- `MCPClient.sse(...)` is removed with the SSE transport, which the protocol deprecated. Use
    `MCPClient.streamable_http(url=...)`.
- `MCPServer.run_stdio()` is removed. Serve over HTTP: list the server in the `disposables` of a
    haiway `ServerContext` and mount `MCPServer.endpoint`, or use `MCPServer.asgi()`.
- `MCPServer.prepare_asgi()` and `MCPServer.prepare_streamable_http_asgi(...)` are removed. Mount
    `MCPServer.endpoint` with an exact `Route` as shown above, or use `MCPServer.asgi(...)`. The
    `disposables` of the `MCPServer` constructor moved to `MCPServer.asgi(disposables=...)` or to
    the `ServerContext` of your application, and `path` and `stateless` have no replacement: the
    endpoint is stateless and answers the path it is mounted at.
- `MCPServer.run(read_stream, write_stream, ...)` is removed. It served generic SDK streams, which
    `draive.mcp` no longer has.
- The `_mcp_relay` of `draive.claude`, a stdio relay process through which Claude Code reached the
    tools of an agent, is removed. The tools of a run are served over HTTP on loopback by an
    `MCPServer`, see [draive tools](../guides/ClaudeCode.md#draive-tools).

Other changes you may meet: `MCPClient.streamable_http` has no `timeout`, `sse_read_timeout` and
`terminate_on_close`, `request_timeout` is the total timeout of a request, 60 seconds by default,
and `headers` is a `Mapping[str, str]`, not a `Mapping[str, Any] | None`; a client is entered once
and fails when entered again; and the extensions of a client are wrapper classes, as above.
