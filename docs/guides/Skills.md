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
- Unknown top-level frontmatter fields are ignored.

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
