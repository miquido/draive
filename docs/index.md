# Draive

[![PyPI](https://img.shields.io/pypi/v/draive)](https://pypi.org/project/draive/)
![Python Version](https://img.shields.io/badge/Python-3.15+-blue)
[![License](https://img.shields.io/github/license/miquido/draive)](https://github.com/miquido/draive/blob/main/LICENSE)

Draive is a typed Python framework for building GenAI applications with strict state modeling,
scoped context management, and composable async workflows.

It is designed for teams that want predictable, testable AI systems instead of prompt scripts with
hidden global state.

## Why Draive

- Explicitly typed API surface built on `State`, with runtime validation and JSON schema support.
- Unified generation interfaces: `TextGeneration`, `ModelGeneration`, `ImageGeneration`, and
    `AudioGeneration`.
- Typed decisions with `DecisionGeneration` - yes / no checks, choices, multi-select selections and
    ratings about content, answered by dedicated decision models with calibrated probabilities or by
    explicitly bound completion based decisions.
- Built-in tool orchestration through `@tool` and `Toolbox` with model-managed tool turns.
- Shared multimodal model for text, resources, and artifacts across generation and retrieval flows.
- First-class evaluation and guardrails integrated in the same context/state model.
- Provider adapters for OpenAI, Anthropic, Gemini, Mistral, Cohere, Bedrock, Ollama, and vLLM, plus
    System One API decision servers (TypeSafe Jev, Ollama, gateways, OpenJev).
- A Claude Code agent (`draive.claude`) running the `claude` executable as a fully managed, isolated
    process, authenticated by your key or token only.
- A [Codex agent](guides/Codex.md) (`draive.codex`) with managed app-server processes, native
    threads, Draive tools and explicit sandbox settings.
- Storage and infrastructure integrations for Postgres, Qdrant, SurrealDB, MCP, AWS, RabbitMQ, and
    OpenTelemetry.

## Architecture At A Glance

- `ctx.scope(...)` defines an execution boundary and binds state/disposables.
- `draive.generation` provides high-level typed generation facades.
- `draive.steps` provides composable pipeline execution (`Step`, `StepState`).
- `draive.multimodal` standardizes text/resources/artifacts/tagged content.
- `draive.embedding` and `VectorIndex` power retrieval workloads.
- `draive.evaluation` and `draive.evaluators` power quality verification.

## Quick Start

### Installation

```bash
pip install "draive[openai]"
```

Create `.env` and provide your provider key:

```env
OPENAI_API_KEY=your-api-key
```

### Minimal Text Generation

The snippet below shows the core execution pattern used throughout Draive:

- load environment variables once,
- open a scoped context with provider config and client disposable,
- call generation API from inside that scope.

```python
import asyncio

from draive import TextGeneration, ctx, load_env
from draive.openai import OpenAI, OpenAIResponsesConfig

load_env()


async def main() -> None:
    async with ctx.scope(
        "quickstart",
        OpenAIResponsesConfig(model="gpt-5.5"),
        disposables=(OpenAI(),),
    ):
        result: str = await TextGeneration.generate(
            instructions="You are a helpful assistant",
            input="Give me three taglines for an AI travel app.",
        )
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
```

How this works:

- `ctx.scope("quickstart", ...)` opens an execution scope used for tracing, state lookup, and
    dependency lifetime.
- `OpenAIResponsesConfig(...)` selects model and generation defaults for this scope.
- `disposables=(OpenAI(),)` registers the provider client and closes it automatically.
- `TextGeneration.generate(...)` resolves active provider + model from context and returns `str`.

### Typed Structured Generation

`ModelGeneration` turns model output into a typed `State`. This is useful when downstream code needs
strong contracts instead of plain text.

```python
from collections.abc import Sequence

from draive import ModelGeneration, State, ctx
from draive.openai import OpenAI, OpenAIResponsesConfig


class PersonInfo(State, serializable=True):
    name: str
    role: str
    skills: Sequence[str]


async with ctx.scope(
    "typed-extraction",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    person: PersonInfo = await ModelGeneration.generate(
        PersonInfo,
        instructions=(
            "Extract person details from the sentence."
            " Respond using the following schema:\n{model_schema}"
        ),
        input="Ava is a backend engineer experienced in Python and Postgres.",
        schema_injection="simplified",
    )
```

Notes:

- The generated type has to be serializable - declaring it with `serializable=True` makes that a
    checked requirement at class definition time.
- `schema_injection` substitutes the `{model_schema}` placeholder in your instructions - `"full"`
    with the complete JSON schema, `"simplified"` with a compact description, `"skip"` leaves the
    instructions untouched.
- Returned value is a validated `PersonInfo`, not raw JSON.

### Tool Use In One Scope

Tools are regular async functions decorated with `@tool`. They can be passed to generation calls and
invoked by the model when appropriate.

```python
from datetime import datetime, timezone

from draive import TextGeneration, ctx, tool
from draive.openai import OpenAI, OpenAIResponsesConfig


@tool(description="Returns current UTC timestamp in ISO-8601 format")
async def current_utc_time() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


async with ctx.scope(
    "tools-demo",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    reply: str = await TextGeneration.generate(
        instructions="Use available tools when they improve accuracy.",
        input="What is the current UTC time?",
        tools=[current_utc_time],
    )
```

This lets you keep model reasoning and side-effectful capabilities separated and typed.

### Step Pipelines

Multi-stage flows are built from `Step` and `StepState` (from `draive.steps`). Use them when
single-call generation is no longer enough.

Common patterns include:

- sequential orchestration (`Step.sequence(...)`),
- guarded loops (`Step.loop(...)`, limited by `max_iterations`),
- model driven branching (`Step.route(...)`, steps described with `with_meta(...)`),
- resilience wrappers (`with_retry`, `with_fallback`, `with_timeout`),
- typed output decoding into artifacts (`Step.decoding_artifact(...)`),
- explicit state preservation/restoration across phases.

For complete walkthroughs, see the dedicated step guides.

## Where Next

- [Getting started](./getting-started/index.md)
- [Guides](./guides/BasicUsage.md)
- [Cookbooks](./cookbooks/BasicRAG.md)
