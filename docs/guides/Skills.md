# Skills

Draive supports [Agent Skills](https://agentskills.io/specification) as a file-based way to package
reusable instructions and bundled resources for agents.

In Draive, skill support is centered around:

- `Skill.from_directory(...)` to load a skill directory from disk,
- `Skill.of(...)` to define a skill in memory,
- `Skill` for validated metadata with lazily read instructions and resources,
- `Agent.from_skill(...)` to create a model-backed agent from a skill.

A `Skill` is lazy: it holds its name, description, metadata and the list of its files, and reads the
content of a file, `SKILL.md` included, only when it is requested. A skill holds the loader reading
its files, so it is not serializable, and two skills built separately are not equal even when built
from the same directory.

## Skill Directory Format

A skill is loaded from a directory containing `SKILL.md` plus optional files.

```text
my-skill/
├── SKILL.md
├── scripts/
├── references/
└── assets/
```

`Skill.from_directory(...)` reads `SKILL.md` and lists all regular files under the root directory
(including `SKILL.md`), registering them as `SkillResource` entries (a relative POSIX path and
metadata) in `skill.resources`, keyed by their paths. No other file is read while loading: each
request reads the file again, so changes made after loading are visible, while files added after
loading are not listed and can't be read. Symbolic links are skipped, so a link pointing outside the
skill root can't be loaded as a resource.

## SKILL.md Frontmatter

`SKILL.md` must begin with YAML frontmatter and then Markdown instructions:

```md
---
name: retrieval-assistant
description: Handles retrieval workflows and explains when to fetch references.
metadata:
  author: example-team
  version: "1.0"
---

# Retrieval Assistant

Use this skill when ...
```

Current Draive parsing behavior:

- `name` is required and must match `^[a-z0-9]+(?:-[a-z0-9]+)*$` with length `1..64`.
- `description` is required.
- `description` must contain `1..1024` characters.
- `metadata` is optional, must map string keys to string values, and is merged into `skill.meta`.
- `license`, `compatibility`, and `allowed-tools` are accepted and exposed through `skill.meta`
    under their original field names. `compatibility`, when provided, must contain `1..500`
    characters.
- Unknown top-level frontmatter keys are ignored.

The frontmatter of a skill that is served or received over MCP (see
[Skills Over MCP](#skills-over-mcp)) is held to stricter limits, since it is converted to JSON
values: YAML anchors and aliases are refused, the frontmatter text between the `---` lines may not
exceed 64 KiB (65,536 bytes) and may not nest more than 8 levels (the root mapping counts as the
first). A frontmatter breaking them is invalid with `ValueError`: for a skill given to `MCPServer`
it fails entering the server, and on the client it fails the verification of `SKILL.md` with
`SkillVerificationFailed` and `reason="frontmatter"`. `Skill.from_directory(...)` does not apply
these limits.

## Spec Compatibility Notes

Draive validates the standard `name`, `description`, `compatibility`, and `metadata` constraints.
The frontmatter `name` has to match the parent directory name. Optional `license`, `compatibility`,
and experimental `allowed-tools` fields are retained as metadata; Draive does not otherwise
interpret them.

## Loading Skills

Loading reads files through the scoped filesystem access, so it has to run within a context scope.

```python
from pathlib import Path

from draive import Skill, ctx


async with ctx.scope("skills.load"):
    skill: Skill = await Skill.from_directory(Path("skills/retrieval-assistant"))

print(skill.name)
print(skill.description)
print(skill.meta["skill_source"])  # path the skill was loaded from
```

`Skill.from_directory(...)` validates:

- the provided path is a directory,
- `SKILL.md` exists,
- frontmatter structure and required fields are valid,
- the frontmatter name matches the skill directory name,
- resource paths stay within the skill root.

Besides the frontmatter `metadata` and supported optional entries, `skill.meta` carries
`skill_source` - the directory the skill was loaded from. Filesystem access failures, when loading
or later when reading a file, raise `SkillLoadingFailed`, with the skill identifier and the source
directory attached.

## Reading Instructions and Resources

Files are read through the scoped filesystem access as well, so reading has to run within a context
scope.

```python
from draive import ResourceContent, SkillResourceMissing, ctx


async with ctx.scope("skills.read"):
    instructions: str = await skill.instructions()
    try:
        reference: ResourceContent = await skill.resource("references/REFERENCE.md")
        text = reference.to_bytes().decode("utf-8", errors="replace")
    except SkillResourceMissing:
        text = "Missing reference"
```

`await skill.instructions()` reads `SKILL.md`, checks that its frontmatter still holds the skill's
`name` and `description`, and returns the Markdown body following the frontmatter. When the file was
edited so that they differ, or its frontmatter is no longer valid, it raises
`SkillVerificationFailed` with `reason="frontmatter"`.

`await skill.resource(path)` returns the content of one file as `ResourceContent`. Resource lookup
uses normalized relative POSIX paths and rejects invalid paths (absolute paths, `~`, or `..`
traversal) with `ValueError`. A path the skill does not list raises `SkillResourceMissing` without
reading anything. Use `skill.has_resource(path)` to check whether a path is listed; it reads
nothing.

## In-Memory Skills

`Skill.of(...)` defines a skill without a directory. It renders `SKILL.md` from the given `name`,
`description` and `instructions`, quoting the frontmatter values so that they are read back exactly,
and serves the given files from memory:

```python
from draive import ResourceContent, Skill


skill: Skill = Skill.of(
    "csv-analysis",
    description="Use when the user asks to analyze spreadsheets.",
    instructions="Analyze CSV files using references/guide.md.",
    files={
        "references/guide.md": ResourceContent.of(b"# Guide", mime_type="text/markdown"),
    },
)
```

The `name` and `description` follow the same rules as the frontmatter of a skill directory, and the
file paths the same rules as resource lookup; `files` can't hold `SKILL.md`. Invalid values raise
`ValueError`.

## Creating Agents From Skills

```python
from draive import Agent, MultimodalContentPart, ProcessingEvent, ctx
from collections.abc import AsyncGenerator
from draive.openai import OpenAI, OpenAIResponsesConfig


assistant: Agent = Agent.from_skill(skill)

async with ctx.scope(
    "skills.agent",
    OpenAIResponsesConfig(model="gpt-5.5"),
    disposables=(OpenAI(),),
):
    stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = assistant.call(
        input="Use local references to answer this question."
    )
    async for chunk in stream:
        print(chunk)
```

`Agent.from_skill(...)` reads nothing from the skill when the agent is created. At the start of
every turn it loads the agent instructions with `await skill.instructions()`, so a turn fails with
the raised exception when the instructions can't be loaded or verified. It derives the agent
identity from the skill `name`, `description` and `meta`, and automatically adds a
`read_resource(path)` tool that lets the model read bundled files by relative path during execution.
UTF-8 text resources are returned as text; binary resources are returned as typed `ResourceContent`
so their original bytes and media type are preserved. A failed read is reported to the model as a
tool error naming the path and the failure - an invalid path, a missing resource, a loading failure
or a verification failure - without any file content.

It also accepts the remaining `Agent.generative(...)` configuration:

- `tools=` with additional tools, merged with the generated resources tool,
- `memory=` to persist context across turns (see
    [Agents](./Agents.md#persist-context-across-turns-with-agentmemory)),
- `output=` to select the model output mode,
- `identity=` to override the derived `AgentIdentity`, or `meta=` to extend the skill metadata.

The resources tool can also be obtained on its own with `skill.resources_tool()` - useful when
building the agent by hand or exposing skill files to an existing toolbox.

Remote skills whose files are not listed have `skill.resources` set to `"dynamic"`. A 16 MiB cap
applies to each tool returned by `skill.resources_tool()` over such a skill, for the tool's
lifetime: the tool counts the bytes it reads, and once the count exceeds 16 MiB, that call and every
later call of the same tool fails with a size verification failure. An agent created with
`Agent.from_skill(...)` keeps one such tool for as long as it exists, so the resource reads of a
long-lived agent fail permanently once 16 MiB is reached; the instructions it loads each turn are
not counted. Calling `skill.resource(path)` directly is not capped.

## Skills Over MCP

`MCPServer(skills=...)` serves skills to other MCP clients, and `MCPSkillsClient` reads the skills
of a remote MCP server. Both use the MCP Skills extension (`io.modelcontextprotocol/skills`), which
is **Beta** and opt-in on both sides: a server declares it exactly when given at least one skill,
and a client declares it only when built with `extensions=(MCPSkillsClient,)`. A server that does
not declare the extension has no skills for the client.

### Serving Skills

```python
from draive import Skill
from draive.mcp import MCPServer
from haiway.starlette import ServerContext, application
from starlette.routing import Route

skill: Skill = Skill.of(
    "csv-analysis",
    description="Use when the user asks to analyze spreadsheets.",
    instructions="Analyze CSV files using references/guide.md.",
)
server = MCPServer(name="skills-server", skills=[skill])
app = application(
    ServerContext(disposables=(server,)),
    routes=[Route("/mcp", endpoint=server.endpoint)],
)
```

Entering the server reads every file of every skill once to prepare what it serves: the entry of
each skill (name, description, frontmatter) and its files with their sizes and SHA-256 digests. Each
file is served at `skill://<name>/<path>`. Building the `MCPServer` raises `ValueError` for:

- two skills with one name,
- a skill description holding a control character other than whitespace,
- a skill file whose URI is the URI of a resource, or holds a control character, a space or
    separator, or a bidirectional control character,
- a dynamic skill (a server serves skills with listed files only).

Entering the server raises `ValueError` for a `SKILL.md` whose frontmatter is invalid or differs
from the skill.

### Consuming Skills

`MCPSkillsClient` wraps an `MCPClient` built with the extension. The wrapper sends nothing when
created, and the client stays owned by the caller, who enters it:

```python
from draive import Skill, ctx
from draive.mcp import MCPClient, MCPSkillsClient

client = MCPClient.streamable_http(
    "docs",
    url="https://example.com/mcp",
    extensions=(MCPSkillsClient,),
)
skills = MCPSkillsClient(client)

async with ctx.scope("skills.remote", disposables=(client,)):
    for skill in await skills.skills():  # lazy skills, no file is read
        print(skill.name, skill.description)

    remote: Skill = await skills.skill("skill://csv-analysis/SKILL.md")  # by the URI of SKILL.md
```

`skills()` lists the skills of the server and `skill(uri)` gets one by the URI of its `SKILL.md`.
Both return the lazy `Skill` described above, usable with `Agent.from_skill(...)`. Every file of a
skill with listed files is verified against the entry it was listed in - its size, its SHA-256
digest and, for `SKILL.md`, its frontmatter - and a failure raises `SkillVerificationFailed` and
drops what the client kept of that skill, so the next use refreshes it. A dynamic skill lists no
files: only the frontmatter of its `SKILL.md` is checked, and its other files are read unverified.
Each read of a remote `SKILL.md` parses its frontmatter again, twice for `instructions()`: a normal
file costs well under a millisecond, while a worst-case one at the 64 KiB frontmatter limit can cost
about 1 to 1.5 s per read. The client keeps the listing for the `ttlMs` the server sets. A server
that does not declare the extension gives an empty list from `skills()` and `SkillUnavailable` with
`reason="unsupported"` from `skill(uri)`.

The client skips an entry that does not pass the same name and description rules as a local skill
(see [SKILL.md Frontmatter](#skillmd-frontmatter)), whose description holds a control character
other than whitespace, or whose URI, or the URI of one of its files, holds a control character, a
space or separator, or a bidirectional control character. It logs a warning, and `skill(uri)` for
such an entry raises `SkillUnavailable` with `reason="invalid"`.

### Skills Tools

`MCPSkillsClient.tools(...)` turns the skills of one or more clients into tools a model can use:

```python
from draive import Agent, ctx

async with ctx.scope("skills.tools", disposables=(client,)):
    tools = await MCPSkillsClient.tools(skills).load()
    assistant: Agent = Agent.generative(
        "assistant",
        instructions="Use the available skills when they fit the task.",
        tools=tools,
    )
```

The provider loads these tools:

- `read_skill(server, uri)` returns the instructions of a skill; its description lists the first
    `skills_limit` skills (100 by default) by server and URI,
- `read_skill_resource(server, uri)` reads a file or lists a directory of a skill, only for skills
    read with `read_skill` through the same provider,
- `search_skills(query)` finds skills by words of their name or description, returned only when more
    skills exist than the description lists.

A client whose skills can't be listed is left out with a warning, and failures reach the model as
tool errors naming the server and the URI. Pass several clients with distinct identifiers to offer
the skills of several servers; a skill name two servers share is prefixed with the server name.

A provider from `MCPSkillsClient.tools(...)` is meant for one agent or conversation: it keeps the
skills a model activated and, for dynamic skills, the number of bytes read, so callers sharing one
provider share its activations and its read counts. Create one provider per agent or conversation.

The `skills` field of `ClaudeCodeConfig` offers skills to Claude Code runs, see the
[Claude Code guide](./ClaudeCode.md).
