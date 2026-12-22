# Basic Conversation

Use `Conversation.completion(...)` for chat-style flows with optional tool support.

Compared with one-shot text generation, conversation mode is better when you want streaming chunks,
tool events, and conversation-oriented orchestration.

## Prerequisites

- `pip install "draive[openai]"`
- `.env` with `OPENAI_API_KEY`

```python
from draive import load_env

load_env()
```

## Define An Optional Tool

```python
from datetime import UTC, datetime

from draive import tool


@tool(description="Return UTC date and time")
async def utc_datetime() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
```

## Run Conversation Streaming

`Conversation.completion(...)` returns an async stream. Consume it chunk-by-chunk for UI/realtime
usage.

```python
from draive import Conversation, ctx
from draive.tools import Toolbox
from draive.openai import OpenAI, OpenAIResponsesConfig


async with ctx.scope(
    "conversation",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    stream = Conversation.completion(
        instructions="You are a helpful assistant.",
        message="Hi! What time is it now?",
        tools=Toolbox.of([utc_datetime]),
    )

    async for chunk in stream:
        # Chunk type may be content, reasoning, or tool event.
        print(chunk)
```

## Limit Tool Rounds

Every model call, the first one included, counts as one round. `max_iterations` caps the rounds (32
by default, `None` removes the limit); a conversation that keeps requesting tools past it fails with
a `ConversationException`. A value below 1 raises `ValueError` once the stream is consumed.

```python
stream = Conversation.completion(
    instructions="You are a helpful assistant.",
    message="Hi! What time is it now?",
    tools=Toolbox.of([utc_datetime]),
    max_iterations=4,
)
```

## When To Use This API

Use `Conversation` when you need:

- incremental output consumption,
- explicit tool request/response events,
- conversation-specific orchestration semantics.

Use `TextGeneration.generate(...)` for simpler one-shot text output.
