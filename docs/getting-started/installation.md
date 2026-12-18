# Installation

Install Draive into a dedicated Python 3.15+ environment so your project dependencies remain
isolated. We recommend [uv](https://github.com/astral-sh/uv) for deterministic installs, but
standard `pip` works as well.

## Using pip

```bash
python -m pip install --upgrade pip
pip install "draive"
```

Add provider extras to pull in the SDKs you need:

```bash
pip install "draive[openai]"
pip install "draive[anthropic]"
pip install "draive[gemini]"
```

Combine extras for multi-provider projects:

```bash
pip install "draive[openai,anthropic,gemini]"
```

## Using uv

```bash
uv venv
uv pip install "draive[openai,anthropic,gemini]"
```

To sync an existing project with the pinned dependencies from `pyproject.toml`:

```bash
uv sync --all-groups --all-extras --frozen
```

## Optional extras

- `draive[openai]`, `draive[openai_realtime]` for OpenAI Responses/Realtime.
- `draive[anthropic]`, `draive[anthropic_bedrock]` for Claude models (direct or via Bedrock).
- `draive[mistral]`, `draive[gemini]`, `draive[cohere]`, `draive[cohere_bedrock]` for other hosted
    LLMs.
- `draive[bedrock]`, `draive[aws]` for AWS model/runtime integrations.
- `draive[ollama]`, `draive[vllm]` for local or self-hosted deployments.
- `draive.claude` runs the Claude Code executable as an agent, it needs no extra.
- `draive.codex` runs the Codex app-server executable as an agent, it needs no extra. See
    [Codex agents](../guides/Codex.md) for authentication and sandbox configuration.
- `draive[systemone]` for System One API decision models (`/v1/systemone`) - hosted TypeSafe Jev,
    local Ollama, gateways such as OpenRouter, or self-hosted OpenJev. Gemini and Ollama decisions
    come with their own extras.
- `draive[qdrant]`, `draive[postgres]`, `draive[surrealdb]` (plus `draive[surrealdb_embedded]` for
    in-process `mem://`/`file://` connections) for vector/storage backends; the Postgres index
    requires the `pgvector` server extension, while a remote SurrealDB connection requires a
    SurrealDB 3.x or newer server (verified with 4.0) with its namespace and database already
    defined. SurrealDB tables have to be defined upfront as well - each feature provides a static
    `migrate()` (`SurrealConversationMemory`, `SurrealTemplatesRepository`, `SurrealVectorIndex`),
    while custom models are defined with `Surreal.define_table`.
- `draive[rabbitmq]` for message-queue integrations.
- `draive[starlette]`, `draive[fastapi]` for serving draive applications over HTTP.
- `draive[httpx]`, `draive[mcp]`, `draive[opentelemetry]` for HTTP utilities, MCP, and tracing. The
    `mcp` extra installs `haiway[httpx]`, `haiway[starlette]`, `starlette` and `uvicorn`, not the
    MCP SDK: `draive.mcp` speaks MCP over HTTP only.

## Verify your environment

```bash
python -c "from importlib.metadata import version; print(version('draive'))"
```

You are ready to jump into the [quickstart](./quickstart.md) once the version prints without errors.
