import asyncio
import inspect
import logging
import tracemalloc
from collections.abc import Mapping, MutableSequence
from pathlib import Path
from typing import Literal

import pytest
from haiway import Meta, ValidationError, ctx

import draive
from draive import (
    ModelToolRequest,
    ModelToolResponse,
    Skill,
    SkillException,
    SkillLoadingFailed,
    SkillResource,
    SkillResourceMissing,
    SkillUnavailable,
    SkillVerificationFailed,
    Toolbox,
    ToolException,
)
from draive.resources import ResourceContent
from draive.skills.types import ParsedSkillFile

_LIMIT = 16_777_216
_SKILL_MD = b"---\nname: demo\ndescription: Demo skill.\n---\nBody."


class _Loader:
    def __init__(self, files: Mapping[str, bytes]) -> None:
        self.files = files
        self.calls: MutableSequence[str] = []

    async def __call__(self, path: str, /) -> ResourceContent:
        self.calls.append(path)
        return ResourceContent.of(
            self.files[path],
            mime_type="text/markdown" if path.endswith(".md") else "application/octet-stream",
        )


def _missing(skill: str, /, *, source: str, path: str) -> SkillResourceMissing:
    return SkillResourceMissing(skill, path=path)


def _unlisted(skill: str, /, *, source: str, path: str) -> SkillVerificationFailed:
    return SkillVerificationFailed(skill, source=source, reason="unlisted")


def _listed(*paths: str) -> Mapping[str, SkillResource]:
    return {path: SkillResource.of(path) for path in ("SKILL.md", *paths)}


def _skill(
    loader: object,
    *,
    resources: Mapping[str, SkillResource] | Literal["dynamic"],
    unlisted: object = _missing,
) -> Skill:
    # the private construction path remote skills of draive.mcp are built through
    return Skill(
        name="demo",
        description="Demo skill.",
        resources=resources,
        meta=Meta.empty,
        _loading=loader,
        _source="test",
        _unlisted=unlisted,
    )


def _skill_file(root: Path, name: str, description: str) -> None:
    (root / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nBody of {name}.\n",
        encoding="utf-8",
    )


async def _read(tool_name: str, toolbox: Toolbox, path: str) -> ModelToolResponse:
    responses = [
        chunk
        async for chunk in toolbox.handle(
            [ModelToolRequest.of("read", tool=tool_name, arguments={"path": path})]
        )
        if isinstance(chunk, ModelToolResponse)
    ]
    assert len(responses) == 1
    return responses[0]


# FR-37


@pytest.mark.asyncio
async def test_skill_resource_calls_loader_with_normalized_path_on_every_call() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "a.md": b"a"})
    skill = _skill(loader, resources=_listed("a.md"))

    await skill.resource("./a.md")
    await skill.resource("./a.md")

    assert loader.calls == ["a.md", "a.md"]


@pytest.mark.parametrize(
    "resources",
    [{}, {"a.md": SkillResource.of("a.md")}, {"SKILL.md": SkillResource.of("other.md")}],
    ids=["empty", "without-skill-md", "key-not-path"],
)
def test_skill_construction_requires_skill_md_keyed_by_path(
    resources: Mapping[str, SkillResource],
) -> None:
    with pytest.raises(ValueError, match=r"SKILL\.md|different path"):
        _skill(_Loader({}), resources=resources)


def test_skill_updating_keeps_resources_invariant() -> None:
    skill = Skill.of("demo", description="Demo skill.", instructions="Body.")

    with pytest.raises(ValidationError):
        skill.updating(resources={})


def test_skill_resource_requires_normalized_path() -> None:
    with pytest.raises(ValidationError):
        SkillResource(path="./a.md")


@pytest.mark.asyncio
async def test_skill_resource_of_unlisted_local_path_skips_loader() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD})
    skill = _skill(loader, resources=_listed())

    with pytest.raises(SkillResourceMissing) as exc_info:
        await skill.resource("missing.md")

    assert exc_info.value.path == "missing.md"
    assert loader.calls == []


@pytest.mark.asyncio
async def test_skill_resource_of_unlisted_path_raises_missing_for_in_memory_and_local(
    tmp_path: Path,
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    _skill_file(root, "demo", "Demo skill.")

    async with ctx.scope("test"):
        local = await Skill.from_directory(root)
        in_memory = Skill.of("demo", description="Demo skill.", instructions="Body.")
        for skill in (local, in_memory):
            with pytest.raises(SkillResourceMissing):
                await skill.resource("missing.md")


@pytest.mark.asyncio
async def test_remote_listed_skill_resource_of_unlisted_path_fails_verification() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "b.md": b"b"})
    skill = _skill(loader, resources=_listed("b.md"), unlisted=_unlisted)

    with pytest.raises(SkillVerificationFailed) as exc_info:
        await skill.resource("c.md")

    assert exc_info.value.reason == "unlisted"
    assert exc_info.value.source == "test"
    assert loader.calls == []


@pytest.mark.asyncio
async def test_dynamic_skill_reads_any_valid_path_and_lists_none() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "x/y.md": b"y"})
    skill = _skill(loader, resources="dynamic")

    content = await skill.resource("x/y.md")

    assert content.to_bytes() == b"y"
    assert loader.calls == ["x/y.md"]
    assert not skill.has_resource("x/y.md")
    with pytest.raises(ValueError):
        await skill.resource("../x.md")


@pytest.mark.asyncio
async def test_skill_resource_rejects_invalid_path_without_loading() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD})
    skill = _skill(loader, resources=_listed())

    with pytest.raises(ValueError):
        await skill.resource("/etc/passwd")

    with pytest.raises(ValueError):
        skill.has_resource("../x")

    assert loader.calls == []


def test_skills_built_separately_are_not_equal() -> None:
    first = Skill.of("demo", description="Demo skill.", instructions="Body.")
    second = Skill.of("demo", description="Demo skill.", instructions="Body.")

    assert first == first  # noqa: PLR0124
    assert first != second
    assert not Skill.__SERIALIZABLE__


# FR-48


@pytest.mark.asyncio
async def test_skill_from_directory_reads_only_skill_md_and_listing(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    _skill_file(root, "demo", "Demo skill.")
    big = root / "big.bin"
    big.write_bytes(b"old")
    big.chmod(0)  # opening it fails, so loading must not open it
    try:
        async with ctx.scope("test"):
            skill = await Skill.from_directory(root)

            assert skill.has_resource("big.bin")
            with pytest.raises(SkillLoadingFailed) as exc_info:
                await skill.resource("big.bin")

            assert exc_info.value.skill == "demo"
            assert exc_info.value.source == str(root)

            big.chmod(0o600)
            big.write_bytes(b"new bytes")
            content = await skill.resource("big.bin")

    finally:
        big.chmod(0o600)

    assert content.to_bytes() == b"new bytes"
    assert content.mime_type == "application/octet-stream"


@pytest.mark.asyncio
async def test_skill_from_directory_reads_files_at_call_time(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    (root / "references").mkdir(parents=True)
    _skill_file(root, "demo", "Demo skill.")
    guide = root / "references" / "guide.md"
    guide.write_text("first", encoding="utf-8")

    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)
        guide.write_text("second", encoding="utf-8")
        content = await skill.resource("references/guide.md")
        (root / "later.md").write_text("added later", encoding="utf-8")
        with pytest.raises(SkillResourceMissing):
            await skill.resource("later.md")

        guide.unlink()
        with pytest.raises(SkillLoadingFailed):
            await skill.resource("references/guide.md")

    assert content.to_bytes() == b"second"
    assert content.mime_type == "text/markdown"


# FR-49


@pytest.mark.asyncio
async def test_skill_instructions_fail_after_frontmatter_edit(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    root = tmp_path / "demo"
    root.mkdir()
    _skill_file(root, "demo", "Demo skill.")

    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)
        assert await skill.instructions() == "Body of demo."

        _skill_file(root, "demo", "Edited secret description.")
        with pytest.raises(SkillVerificationFailed) as exc_info:
            await skill.instructions()

    assert exc_info.value.reason == "frontmatter"
    assert exc_info.value.skill == "demo"
    assert exc_info.value.source == str(root)
    assert "Edited secret description." not in str(exc_info.value)
    assert "Skill `demo`" in caplog.text
    assert "frontmatter verification" in caplog.text
    assert "Edited secret description." not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skill_md",
    [b"plain body", b"---\nname: [\n---\nBody.", b"\xff\xfe"],
    ids=["no-frontmatter", "malformed", "not-utf8"],
)
async def test_skill_instructions_fail_frontmatter_verification_for_invalid_file(
    skill_md: bytes,
) -> None:
    skill = _skill(_Loader({"SKILL.md": skill_md}), resources=_listed())

    with pytest.raises(SkillVerificationFailed) as exc_info:
        await skill.instructions()

    assert exc_info.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_skill_instructions_propagate_loader_failure() -> None:
    async def failing(path: str, /) -> ResourceContent:
        raise SkillVerificationFailed("demo", source="test", reason="digest")

    skill = _skill(failing, resources=_listed())

    with pytest.raises(SkillVerificationFailed) as exc_info:
        await skill.instructions()

    assert exc_info.value.reason == "digest"


# FR-50


@pytest.mark.asyncio
async def test_skill_of_renders_skill_md() -> None:
    skill = Skill.of("a", description="A", instructions="Do it.")

    skill_md = await skill.resource("SKILL.md")

    assert await skill.instructions() == "Do it."
    assert skill_md.to_bytes().startswith(b"---")
    assert skill_md.mime_type == "text/markdown"
    assert skill.meta == Meta.empty


@pytest.mark.parametrize(
    ("name", "files"),
    [
        ("A_B", {}),
        ("a", {"SKILL.md": ResourceContent.of(b"x")}),
        ("a", {"./SKILL.md": ResourceContent.of(b"x")}),
        ("a", {"../x.md": ResourceContent.of(b"x")}),
        ("a", {"x.md": ResourceContent.of(b"x"), "./x.md": ResourceContent.of(b"y")}),
    ],
    ids=["invalid-name", "skill-md", "normalized-skill-md", "invalid-path", "duplicate-path"],
)
def test_skill_of_rejects_invalid_input(name: str, files: Mapping[str, ResourceContent]) -> None:
    with pytest.raises(ValueError):
        Skill.of(name, description="A", instructions="Do it.", files=files)


@pytest.mark.parametrize("description", ["", "x" * 1025])
def test_skill_of_rejects_invalid_description(description: str) -> None:
    with pytest.raises(ValueError, match="description"):
        Skill.of("a", description=description, instructions="Do it.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "description",
    [
        "*Use: when needed",
        "- item",
        "#comment",
        "a #b",
        "'single'",
        '"double"',
        "yes",
        "null",
        "1.0",
        "~",
        "@at",
        "%percent",
        "|",
        " leading and trailing ",
        "multi\nline\n---\nend",
        "unicode é 😀 \u2028 \x85",
        "x " * 512,
    ],
)
async def test_skill_of_quotes_frontmatter(description: str) -> None:
    skill = Skill.of("a", description=description, instructions="Do it.")

    assert await skill.instructions() == "Do it."
    parsed = ParsedSkillFile.from_file((await skill.resource("SKILL.md")).to_bytes().decode())
    assert parsed.frontmatter.name == "a"
    assert parsed.frontmatter.description == description


@pytest.mark.asyncio
async def test_skill_of_returns_given_files() -> None:
    content = ResourceContent.of(b"data", mime_type="text/csv")
    skill = Skill.of("a", description="A", instructions="Do it.", files={"./d/f.csv": content})

    assert await skill.resource("d/f.csv") == content
    assert skill.has_resource("SKILL.md")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instructions",
    [
        "",
        "abc",
        "abc\n",
        "x\n\n",
        "\nleading",
    ],
)
async def test_skill_of_returns_its_instructions_verbatim(instructions: str) -> None:
    skill = Skill.of("a", description="A", instructions=instructions)

    assert await skill.instructions() == instructions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instructions", "normalized"),
    [
        ("a\r\nb", "a\nb"),
        ("a\rb\r\n", "a\nb\n"),
        (f"line{chr(0x2028)}separator\n", "line\nseparator\n"),
    ],
)
async def test_skill_of_returns_its_instructions_with_newline_breaks(
    instructions: str,
    normalized: str,
) -> None:
    skill = Skill.of("a", description="A", instructions=instructions)

    assert await skill.instructions() == normalized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "instructions"),
    [
        ("Body.\n", "Body."),
        ("Body.", "Body."),
        ("Body.\n\n", "Body.\n"),
        ("Body.\r\n", "Body."),
        ("a\r\nb\r\n", "a\nb"),
        ("a\r\n\r\nb\rc\r\n\r\n", "a\n\nb\nc\n"),
        ("", ""),
    ],
)
async def test_skill_from_directory_normalizes_breaks_and_drops_the_last_one(
    tmp_path: Path,
    body: str,
    instructions: str,
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "SKILL.md").write_bytes(
        f"---\nname: demo\ndescription: Demo skill.\n---\n{body}".encode()
    )

    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)
        assert await skill.instructions() == instructions


def test_skill_file_of_tiny_lines_is_parsed_in_bounded_memory() -> None:
    # 16 MiB of two-byte lines took about 0.5 GB split into lines before its frontmatter was
    # sized; now about three times the file
    skill_file: bytes = b"---\nname: a\ndescription: A.\n---\n" + b"a\n" * 8_388_608
    tracemalloc.start()
    try:
        _, parsed = ParsedSkillFile.with_values(skill_file)
        _, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    assert peak < 4 * len(skill_file)
    assert parsed.instructions == "a\n" * 8_388_607 + "a"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/etc/passwd", "//etc/passwd", "///etc/passwd"])
async def test_absolute_paths_are_refused(path: str) -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD})
    skill = _skill(loader, resources="dynamic")

    with pytest.raises(ValueError, match="Invalid resource path"):
        await skill.resource(path)

    with pytest.raises(ValueError, match="Invalid resource path"):
        Skill.of(
            "a", description="A", instructions="Do it.", files={path: ResourceContent.of(b"x")}
        )

    assert loader.calls == []


# FR-51 and FR-36


@pytest.mark.asyncio
async def test_resources_tool_reports_missing_resource_to_model() -> None:
    skill = Skill.of("a", description="A", instructions="Do it.")
    tool = skill.resources_tool()

    async with ctx.scope("test"):
        response = await _read(tool.name, Toolbox.of(tool), "x.md")

    assert response.status == "error"
    assert "`x.md`" in response.content.to_str()
    assert "missing" in response.content.to_str()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            SkillVerificationFailed("demo", source="s", reason="digest"),
            "digest verification failed",
        ),
        (SkillLoadingFailed("demo", source="s"), "loading failed"),
        (SkillUnavailable("demo", source="s", reason="not_served"), "unavailable (not_served)"),
        (SkillException(skill="demo"), "SkillException"),
    ],
    ids=["verification", "loading", "unavailable", "base"],
)
async def test_resources_tool_reports_skill_failures(
    failure: SkillException,
    expected: str,
) -> None:
    async def failing(path: str, /) -> ResourceContent:
        raise failure

    tool = _skill(failing, resources=_listed("a.md")).resources_tool()

    async with ctx.scope("test"):
        with pytest.raises(ToolException) as exc_info:
            await Toolbox.of(tool).call(tool.name, {"path": "./a.md"})

    assert "`a.md`" in str(exc_info.value)
    assert expected in str(exc_info.value)


@pytest.mark.asyncio
async def test_resources_tool_reports_unlisted_and_invalid_paths() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD})
    tool = _skill(loader, resources=_listed(), unlisted=_unlisted).resources_tool()
    toolbox = Toolbox.of(tool)

    async with ctx.scope("test"):
        unlisted = await _read(tool.name, toolbox, "c.md")
        invalid = await _read(tool.name, toolbox, "../c.md")

    assert "unlisted verification failed" in unlisted.content.to_str()
    assert "Invalid skill resource path `../c.md`" in invalid.content.to_str()
    assert loader.calls == []


@pytest.mark.asyncio
async def test_resources_tool_returns_text_and_keeps_its_schema() -> None:
    skill = Skill.of(
        "a",
        description="A",
        instructions="Do it.",
        files={
            "g.md": ResourceContent.of(b"guide", mime_type="text/markdown"),
            "bad.txt": ResourceContent.of(b"\xff", mime_type="text/plain"),
        },
    )
    tool = skill.resources_tool()

    async with ctx.scope("test"):
        text = [chunk async for chunk in tool.call(path="g.md")]
        undecodable = [chunk async for chunk in tool.call(path="bad.txt")]

    assert tool.name == "read_resource"
    assert tool.parameters is not None
    assert tool.parameters["required"] == ("path",)
    assert [chunk.to_str() for chunk in text] == ["guide"]
    assert undecodable == [ResourceContent.of(b"\xff", mime_type="text/plain")]


# FR-68


@pytest.mark.asyncio
async def test_resources_tool_caps_dynamic_reads_for_its_lifetime() -> None:
    loader = _Loader(
        {
            "SKILL.md": _SKILL_MD,
            "a.bin": bytes(16_000_000),
            "b.bin": bytes(777_216),
            "c.bin": b"\x01",
            "small.bin": bytes(1_000),
        }
    )
    skill = _skill(loader, resources="dynamic")
    tool = skill.resources_tool()
    toolbox = Toolbox.of(tool)

    async with ctx.scope("test"):
        first = await _read(tool.name, toolbox, "a.bin")
        second = await _read(tool.name, toolbox, "b.bin")
        third = await _read(tool.name, toolbox, "c.bin")
        later = await _read(tool.name, toolbox, "small.bin")
        fresh_tool = skill.resources_tool()
        fresh = await _read(fresh_tool.name, Toolbox.of(fresh_tool), "small.bin")

    assert first.status == second.status == "success"
    assert third.status == later.status == "error"
    assert "`c.bin`" in third.content.to_str()
    assert "size verification failed" in third.content.to_str()
    assert "AQ==" not in third.content.to_str()  # base64 of the content
    assert fresh.status == "success"


@pytest.mark.asyncio
async def test_skill_resource_of_dynamic_skill_is_not_capped() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "a.bin": bytes(_LIMIT), "b.bin": b"\x01"})
    skill = _skill(loader, resources="dynamic")

    first = await skill.resource("a.bin")
    second = await skill.resource("b.bin")

    assert len(first.to_bytes()) + len(second.to_bytes()) == _LIMIT + 1


@pytest.mark.asyncio
async def test_resources_tool_counts_concurrent_dynamic_reads_together() -> None:
    both_started = asyncio.Event()
    started: MutableSequence[str] = []

    async def gated(path: str, /) -> ResourceContent:
        if path == "base.bin":
            return ResourceContent.of(bytes(16_000_000))

        started.append(path)
        if len(started) == 2:
            both_started.set()

        await both_started.wait()  # both reads are in flight before either completes
        return ResourceContent.of(bytes(500_000))

    tool = _skill(gated, resources="dynamic").resources_tool()
    toolbox = Toolbox.of(tool)

    async with ctx.scope("test"):
        await toolbox.call(tool.name, {"path": "base.bin"})
        results = await asyncio.gather(
            toolbox.call(tool.name, {"path": "x.bin"}),
            toolbox.call(tool.name, {"path": "y.bin"}),
            return_exceptions=True,
        )

    failures = [result for result in results if isinstance(result, BaseException)]
    assert len(failures) == 1
    assert "size verification failed" in str(failures[0])


@pytest.mark.asyncio
async def test_resources_tool_does_not_count_listed_skill_reads() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "a.bin": bytes(_LIMIT), "b.bin": b"\x01"})
    tool = _skill(loader, resources=_listed("a.bin", "b.bin"), unlisted=_unlisted).resources_tool()

    async with ctx.scope("test"):
        first = [chunk async for chunk in tool.call(path="a.bin")]
        second = [chunk async for chunk in tool.call(path="b.bin")]

    assert len(first) == len(second) == 1


@pytest.mark.asyncio
async def test_resources_tool_counts_nothing_for_failed_reads() -> None:
    loader = _Loader({"SKILL.md": _SKILL_MD, "a.bin": bytes(_LIMIT)})
    tool = _skill(loader, resources="dynamic").resources_tool()
    toolbox = Toolbox.of(tool)

    async with ctx.scope("test"):
        with pytest.raises(ToolException, match="KeyError"):
            await toolbox.call(tool.name, {"path": "missing.bin"})  # the loader fails

        content = await toolbox.call(tool.name, {"path": "a.bin"})

    assert content


# FR-42


def test_skill_names_are_exported_from_draive() -> None:
    names = {
        "Skill",
        "SkillResource",
        "SkillLoading",
        "SkillException",
        "SkillLoadingFailed",
        "SkillResourceMissing",
        "SkillVerificationFailed",
        "SkillUnavailable",
    }

    assert names <= set(draive.__all__)
    assert inspect.isclass(draive.SkillLoading)
