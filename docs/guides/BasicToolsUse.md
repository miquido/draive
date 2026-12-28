# Basic Tools Use

Tools are async Python callables wrapped with `@tool` and exposed to models through `TextGeneration`
or `ModelGeneration`.

## 1. Define A Tool

```python
from draive import tool


@tool(description="Return local time for a city")
async def current_time(location: str) -> str:
    # In real usage call an external API or internal service.
    return f"Time in {location} is 09:53:22"
```

You can call a tool directly like a regular async function. A context scope is required only when
the tool itself uses context state, logging or observability.

```python
from draive import ctx


async with ctx.scope("tools"):
    print(await current_time(location="London"))
```

## 2. Expose Tools To Generation

When `tools=[...]` is passed, Draive handles request/response tool turns automatically.

```python
from draive import TextGeneration, ctx, load_env
from draive.openai import OpenAI, OpenAIResponsesConfig

load_env()

async with ctx.scope(
    "tools",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    result: str = await TextGeneration.generate(
        instructions="You are a helpful assistant.",
        input="What is the time in New York?",
        tools=[current_time],
    )
    print(result)
```

## 3. Customize Metadata And Argument Schema

`Alias` and `Description` annotations shape the model-facing tool specification.

```python
from typing import Annotated

from draive import Alias, Description, tool


@tool(name="fun_fact", description="Find a fun fact for a topic")
async def customized(
    topic: Annotated[str, Alias("topic"), Description("Topic of a fact to find")],
) -> str:
    return f"{topic} is fun."


# Useful for debugging what model sees.
print(customized.specification)
```

## 4. Use `Toolbox` For Selection Strategy

`Toolbox` lets you compose tools and provide suggestion strategy for the first model turn.

```python
from draive import TextGeneration, Toolbox


toolbox = Toolbox.of([current_time, customized], suggesting=customized)

result = await TextGeneration.generate(
    instructions="Be helpful and use tools when needed.",
    input="Share one fun fact about LLMs.",
    tools=toolbox,
)
```

A suggestion forces the tool call where the provider supports it. Claude Fable 5.2, Opus 5.5 and
Sonnet 5.5 reject a forced tool choice, so the Anthropic adapter falls back to automatic selection
for every Claude model, logs a warning, and leaves the call to the model. Name the tool in the
instructions when the call matters.

## 5. Advanced Tool Behavior

`@tool(...)` supports:

- `name=...` and `description=...` to override the model facing tool identity
- `parameters=...` to provide an explicit arguments JSON schema instead of the inferred one
- `handling="response" | "output"` to control whether the tool result only goes back to the model or
    is also streamed to the output as it is produced
- `execution="inline" | "task"` to mark a tool as a task tool for an MCP server with tasks,
    `Toolbox` runs both kinds the same way; `updating(execution=...)` replaces it
- `meta=...` to attach metadata to the tool specification
- `meta={"strict_parameters": True}` to have the provider enforce the argument schema, which makes
    the model always pass every argument rather than relying on its default. A tool taking a mapping
    argument keeps its arguments unenforced, since enforcement would drop the mapping

Use haiway's `@retry` below `@tool` for a tool which is safe to call again:

```python
from draive import retry, tool


@tool
@retry(limit=2, catching=ConnectionError)
async def order_status(order: str) -> str:
    """Read the status of an order."""
    return f"Order {order} is on its way"
```

It retries a failing call, and it also decides what `Toolbox.resume(...)`, and an agent continuing
its work, does with a call which was interrupted before its response was stored: a tool using
`@retry` runs again, a call of any other tool is reported to the model as interrupted. A call can be
interrupted also after its effect was complete, so a tool with side effects has to be idempotent to
use `@retry`, even with a narrow `catching`. See
[Interrupted Tool Calls](Agents.md#interrupted-tool-calls).

A tool function can also be an async generator yielding content parts and `ProcessingEvent` values,
which allows streaming partial results while the tool is still running. Streaming tools have to be
async generators - not arbitrary async iterables - so that a `try/finally` can span the whole stream
and release scoped state deterministically when a consumer stops early. `Toolbox.handle(...)` closes
the tool stream it consumed; when consuming `tool.call(...)` directly and stopping before the end,
close it explicitly instead of leaving it to garbage collection. `@retry` does not retry a failing
generator, its only effect there is running an interrupted call again.

## 6. Reporting Failures To The Model

A tool failure is shown to the model so it can correct itself, but the message of an arbitrary
exception can hold secrets - URLs with keys, payloads - so it is hidden: the model sees only the
type of the exception, i.e. `Tool execution failed with KeyError`. To report a failure the model may
see, raise `ToolError`. Its message is presented to the model as it is (truncated to 500 characters)
and logged, so describe the failure in terms the model may see - never secrets or raw payloads.
`ToolArgumentsException`, raised for invalid arguments, is presented the same way.

```python
from draive import ToolError, Toolbox, ctx, tool

PROJECTS = {"Atlas": "2026-01-01"}


@tool
async def project_statistics(project: str) -> str:
    """Return statistics of a project."""
    if project not in PROJECTS:
        raise ToolError(f"Unknown project '{project}', known projects: {', '.join(PROJECTS)}")

    return f"Statistics of {project} begin on {PROJECTS[project]}"


async with ctx.scope("tools"):
    content = await Toolbox.of(project_statistics).call(
        "project_statistics", {"project": "Nope"}
    )
```

Within a generation the model receives the error as the result of the call and may retry with
corrected arguments; the output the tool produced before raising is kept. `Toolbox.call(...)`, used
by the MCP server and by the Claude Code and Codex bridges, raises `ToolException` carrying exactly
the message of the `ToolError`. A remote MCP tool which answers with an error result is reported the
same way - its content is meant for the model.
