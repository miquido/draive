# MCP Tasks

A tool call which takes long does not have to hold its request open. An `MCPServer` with tasks
answers the call of such a tool at once with a task, runs the tool as a background job and lets the
client read its status and result later. `draive.mcp` serves and consumes tasks through the MCP
Tasks extension (`io.modelcontextprotocol/tasks`), which is opt-in on both sides: a server declares
it exactly when given `tasks`, and a client declares it only when built with
`extensions=(MCPTasksClient,)`. The setup of servers and clients is described in
[Basic MCP](../cookbooks/BasicMCP.md).

## Serving tasks

Mark the tools which run as tasks with `execution="task"` and give the server an `MCPServerTasks`:

```python
from draive import ctx, getenv_base64, tool
from draive.mcp import MCPServer, MCPServerTasks
from haiway.starlette import ServerContext, application
from starlette.routing import Route


@tool(description="Build the search index of a directory.", execution="task")
async def build_index(path: str) -> str:
    for part in await parts_of(path):
        # a cancelled task is not stopped by itself, see below
        if await MCPServerTasks.cancel_requested():
            return "Cancelled"

        await index(part)

    return "Done"


server = MCPServer(
    name="indexer",
    tools=[build_index],
    tasks=MCPServerTasks(
        key=getenv_base64("MCP_TASKS_KEY", decoder=bytes, required=True),
        poll_interval=2.0,
    ),
)

app = application(
    ServerContext(disposables=(server,), jobs_store=jobs_store),
    routes=[Route("/mcp", endpoint=server.endpoint)],
)
```

`MCPServerTasks.key` seals the task IDs and has to hold at least 32 bytes (the example reads it from
the base64 text of `MCP_TASKS_KEY`); `poll_interval` is the interval in seconds the server suggests
to clients, 1 second by default. `MCPServer` raises `ValueError` for a shorter key or a
`poll_interval` which is not finite or below 0.001.

A client which declared the extension and calls a tool with `execution="task"` gets a task with its
ID, `working`, and polls it with `tasks/get`. Any other client, and any call of a tool with the
default `execution="inline"`, runs in the request as a plain tool call, and the task methods answer
a client which did not declare the extension with an error. A task ends as:

- `completed` with the result of the tool, as a plain call returns it; a tool failing the way a
    plain call reports it, as an error result, completes its task with that error result,
- `failed` with a fixed error, `Internal error`, for any other failure of the run, only the type of
    an exception is logged; a tool the host does not know, or invalid parameters of the call, fail
    it with their own error,
- `cancelled` after the client cancelled it.

A task never waits for input, never reports `input_required` and has no expiry of its own: it lives
as long as the jobs store keeps it. A task unknown to the server - a malformed ID, one sealed by
another key or server, or a job the store dropped - is answered with the error `-32602`.

### Where tasks run

Tasks run as haiway jobs, so the server has to run in a host with a jobs runtime:

- The task runs on the jobs runtime of the host, with the host's jobs store, its concurrency limit
    and its observability. `ServerContext(jobs_store=...)` and `MCPServer.asgi(jobs_store=...)` set
    the store, and `jobs_concurrency_limit` of `ServerContext` the number of jobs run at once, 2 by
    default. A `ServerContext` host records each run through the observability it was given, also
    when its ASGI server runs inside a `ctx.scope`. The
    [Claude Code bridge](../guides/ClaudeCode.md#draive-tools) serves tasks on a runtime of its own
    and records them through the observability of the agent.
- Each run enters a scope named `draive.mcp.task` holding the `MCPRequest` of the call which created
    the task and the principal it was created with. A preset of the host with that name applies to
    that scope. The scope has no observability of its own.
- A run is not retried after it failed. Each try is limited to one hour, haiway's default for jobs:
    a try past it fails the task, and the client reads the status `failed` with `Internal error`.
- One `MCPServer` serves per host context, and every MCP server needs a jobs store of its own: the
    job of a task holds the name of its server, and a host of another server fails the tasks it
    claims.
- A host which only runs the tasks of a server lists the server among its disposables, as the host
    serving its endpoint does. To serve in one process and run in another, use one store for both
    and no concurrency in the serving process:

```python
# the serving process spawns tasks, the worker processes run them
serving = ServerContext(disposables=(server,), jobs_store=jobs_store, jobs_concurrency_limit=0)
worker = ServerContext(disposables=(server,), jobs_store=jobs_store)
app = application(worker)  # no routes, runs the tasks of the store
```

- Do not run a jobs runtime on a store an MCP host uses in a process which does not host the MCP
    server: `Jobs.scope(...)` with a `concurrency_limit` above 0 there claims jobs of the store, and
    every process importing `draive.mcp` registers the job `draive.mcp.tasks`, so it claims the
    tasks of the MCP host and fails them. Use a store of its own for other jobs, or a
    `concurrency_limit` of 0.
- There is no admission limit. Each client can queue any number of tasks, and only the
    `concurrency_limit` of the runtime bounds how many run at once. Bound what clients may start in
    front of the server if that matters to you.
- `InMemoryJobsStore`, which a host uses when none is given, suits only servers with a single
    client, the Claude Code bridge among them: it keeps the 256 latest settled jobs and removes the
    oldest beyond them, so the tasks of one client can remove the results other clients did not read
    yet. It also loses every task when the process ends. A persistent store, such as
    `PostgresJobStore` (see [Postgres](./Postgres.md#job-store)), keeps them, and never deletes rows
    by itself.

### Cancellation and interruption

- A client cancels a task with `tasks/cancel`. That records the cancellation, it does not stop the
    tool: the tool keeps running unless it checks `await MCPServerTasks.cancel_requested()`, which
    is `True` once its task was cancelled, is no longer held by the store or the runtime running it
    closed, and returns `False` outside a task run. Check it between the steps of a long tool and
    return.
- Task tools have to check it. A cancelled task reports `cancelled` at once, but a tool which never
    checks keeps its place in the jobs runtime until it ends, up to the time limit of a task (one
    hour by default). The runtime runs only so many tasks at once, so such tools hold places later
    tasks wait for - on the Claude Code bridge, which runs two tasks at once, two of them block the
    tasks of the run.
- A try interrupted by a runtime stop is given back to the store and runs again, from the start, on
    this or another runtime: write task tools to be safe to run twice.
- A tool which ignores cancellation delays the exit of `Jobs.scope`, the runtime of the host, until
    it returns: stopping the host waits for it.

### Security

- Task IDs are bearer tokens. Whoever holds the ID of a task reads its result and cancels it, with
    no check of which principal asks beyond the authorization of the endpoint; treat IDs as secrets
    and do not log them.
- The ID seals the job with a key. Rotating `MCPServerTasks.key`, or renaming the server, makes
    every open task unknown: clients get `-32602` for them and their results are lost to them.
- The job store holds the principal and the arguments of each task call in clear text, in the job
    argument, for as long as the store keeps the job. Choose and secure the store accordingly.
- A task keeps the principal captured when it was created, and acts with it. Revoking the token of
    that principal stops its new requests, not the tasks it already started: they still run with the
    principal, and a client with an accepted token and their IDs still reads them.
- The principal has to come back unchanged from its JSON, as the task run decodes it: a task call
    whose principal decodes to another value - such as a field of a union of `State` types, decoded
    as the first type it fits - is refused with `-32603` `Internal error` and no task is created;
    tag union members so that each decodes as itself.
- `mcp_task_status` and `mcp_task_cancel` take the server name and the task ID from the model, so a
    malicious server can make the model send it the task ID of another server. Using that ID still
    requires passing the authorization of that server, if it has any.
- Never serialize `MCPServerTasks`, nor a configuration holding it: `to_json` and `to_mapping` emit
    its key in clear, as haiway's `Sensitive` hides a value only in `repr`.

## Consuming tasks

`MCPTasksClient` wraps an `MCPClient` built with the extension. The wrapper sends nothing when
created and keeps no task state; the client stays owned by the caller, who enters it:

```python
from draive import ctx
from draive.mcp import MCPClient, MCPTaskCreated, MCPTasksClient

client = MCPClient.streamable_http(
    "indexer",
    url="https://example.com/mcp",
    extensions=(MCPTasksClient,),
)
tasks = MCPTasksClient(client)

async with ctx.scope("tasks.client", disposables=(client,)):
    match await tasks.start("build_index", {"path": "docs"}):
        case MCPTaskCreated() as created:
            output = await tasks.wait(created.task_id, "build_index", timeout=600)

        case output:  # the server ran the tool in the request
            pass

    print(output.to_str())
```

- `start(tool, arguments)` sends one `tools/call`. It returns `MCPTaskCreated` when the server runs
    the call as a task, or the output of the tool when it ran in the request. The arguments are sent
    as they are and the server validates them. It sends the headers which the schema of the tool
    marks with `x-mcp-header`, taken from the tool listing, which it reuses while it is fresh and
    lists first otherwise. A tool which is not listed is called without headers - also one which
    draive cannot translate into tool parameters, which the client skips with a warning. It raises
    `ToolError` when the server answers at once with an error result.
- `get(task_id)` reads the task once. `wait(task_id, tool, timeout=3600.0)` polls until the status
    is terminal, the first read at once and the next ones after the `pollIntervalMs` of the task,
    otherwise after 1 second, and returns the output of the tool. It raises `MCPTimeout` when
    `timeout` passes, which does not cancel the task, `MCPTaskCancelled` for a cancelled task,
    `MCPProtocolError` for a failed one and `ToolError` when the result is an error result.
- `cancel(task_id)` requests the cancellation, the server decides whether and when the task becomes
    `cancelled`.

A task survives its client: persist the server, the name of the tool and the task ID, and resume it
with `get` or `wait` through any entered client of the same server built with the extension.

### Tasks for models

A remote tool which the server runs as a task does not return its output to a model. It returns a
handle: a text naming the MCP server, the tool and the task ID, which tells the model how to read
the task. The model reads and cancels tasks with the tools of `MCPTasksClient.tools(...)`, which you
add to its toolbox:

```python
from draive import Conversation, ToolsProvider, ctx

async with ctx.scope("tasks.model", disposables=(client,)):
    toolbox = await ToolsProvider.toolbox(*await MCPTasksClient.tools(tasks).load())

    stream = Conversation.completion(
        instructions="Build the index of docs, then report when it is done.",
        message="Index the docs directory.",
        tools=toolbox,
    )

    async for chunk in stream:
        print(chunk)
```

`mcp_task_status` takes `server`, `tool` and `task_id`, as the handle names them, and returns the
status or, once the task completed, its output. `mcp_task_cancel` takes `server` and `task_id`.
Failures the model can act on reach it as `ToolError` without the task ID. The identifier of the
client is the `server` of the handle, so give clients of different servers different identifiers.

## Claude Code

The tools bridge of `claude_code_agent(tools=...)` serves tasks as well: tools with
`execution="task"` run as tasks of the bridge, which keeps them in an in-memory store and seals
their IDs with a key of each run. Claude Code 2.1.349 declares the extension when it connects but
not on its tool calls, so it runs these tools synchronously, within the call, and the task path is
not used yet. See [Claude Code agents](./ClaudeCode.md#draive-tools).
