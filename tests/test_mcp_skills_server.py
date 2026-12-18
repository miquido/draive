import logging
import sys
import unicodedata
from base64 import b64decode
from collections.abc import AsyncIterator, Mapping, MutableSequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from haiway import BasicValue, FileException, Meta, ctx

import draive.mcp
from draive.mcp.extensions import MCPServing
from draive.mcp.server import MCPServer
from draive.mcp.skills import types as skills_types
from draive.mcp.skills.types import (
    _NOT_IN_SKILL_URI,  # pyright: ignore[reportPrivateUsage]
    MCPDynamicSkillManifest,
    MCPSkillManifest,
    skill_entry,
)
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSION,
)
from draive.resources import Resource, ResourceContent
from draive.skills import Skill, SkillResource, SkillResourceMissing
from draive.skills.types import (
    _FRONTMATTER_DEPTH,  # pyright: ignore[reportPrivateUsage]
    _FRONTMATTER_LIMIT,  # pyright: ignore[reportPrivateUsage]
    ParsedSkillFile,
    _UnaliasedLoader,  # pyright: ignore[reportPrivateUsage]
)
from tests._mcp_http import HTTPResult, request, serve

_SKILLS = "io.modelcontextprotocol/skills"
_SECRET = "secret-loader-failure-0123"
_DIGEST = "sha256:" + "0" * 64


# --- helpers ---


def _skill(
    name: str,
    *,
    files: Mapping[str, bytes] = {},
    mime_type: str = "text/markdown",
) -> Skill:
    return Skill.of(
        name,
        description=f"The {name} skill.",
        instructions=f"Use {name}.",
        files={path: ResourceContent.of(data, mime_type=mime_type) for path, data in files.items()},
    )


class _Loader:
    """A loader of fixed files, counting its calls, failing once told to."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        self.files = files
        self.calls: MutableSequence[str] = []
        self.failing: bool = False

    async def __call__(self, path: str, /) -> ResourceContent:
        self.calls.append(path)
        if self.failing:
            raise RuntimeError(_SECRET)

        return ResourceContent.of(self.files[path], mime_type="text/plain")


def _missing(skill: str, /, *, source: str, path: str) -> SkillResourceMissing:
    return SkillResourceMissing(skill, path=path)


def _loaded(name: str, loader: object, *, paths: tuple[str, ...]) -> Skill:
    # the private construction path, with a loader of the test's own
    return Skill(
        name=name,
        description=f"The {name} skill.",
        resources={path: SkillResource.of(path) for path in ("SKILL.md", *paths)},
        meta=Meta.empty,
        _loading=loader,
        _source="test",
        _unlisted=_missing,
    )


def _skill_file(name: str, *extra: str) -> bytes:
    lines: str = "".join(f"{line}\n" for line in extra)
    return f"---\nname: {name}\ndescription: The {name} skill.\n{lines}---\nBody.\n".encode()


@asynccontextmanager
async def _served(server: MCPServer) -> AsyncIterator[str]:
    async with serve(server.asgi(), lifespan="on") as url:
        yield f"{url}/mcp"


async def _post(
    url: str,
    method: str,
    params: Mapping[str, BasicValue] | None = None,
    *,
    declaring: bool = True,
) -> HTTPResult:
    arguments: Mapping[str, BasicValue] = params or {}
    headers: list[tuple[str, str]] = [
        ("Content-Type", "application/json"),
        ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
        ("Mcp-Method", method),
    ]
    uri: BasicValue = arguments.get("uri")
    if method == "resources/read" and isinstance(uri, str):
        headers.append(("Mcp-Name", uri))

    return await request(
        "POST",
        url,
        headers=headers,
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {
                **arguments,
                "_meta": {
                    MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
                    MCP_META_CLIENT_CAPABILITIES: {"extensions": {_SKILLS: {}}}
                    if declaring
                    else {},
                },
            },
        },
    )


def _result(response: HTTPResult) -> Mapping[str, Any]:
    assert response.status == 200
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    assert "error" not in message
    result: Mapping[str, Any] = message["result"]
    return result


def _error(response: HTTPResult, *, status: int) -> Mapping[str, Any]:
    assert response.status == status
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    error: Mapping[str, Any] = message["error"]
    return error


async def _discovered(server: MCPServer) -> Mapping[str, Any]:
    async with _served(server) as url:
        return _result(await _post(url, "server/discover"))["capabilities"]


async def _entry(skill: Skill) -> Mapping[str, Any]:
    uri: str = f"skill://{skill.name}/SKILL.md"
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        return _result(await _post(url, "skills/get", {"uri": uri}))["skill"]


# --- FR-1, FR-2, FR-12 (3): declaration ---


@pytest.mark.asyncio
async def test_server_with_skills_declares_the_extension_and_resources() -> None:
    capabilities = await _discovered(MCPServer(name="s", skills=[_skill("a-skill")]))

    assert capabilities["extensions"] == {_SKILLS: {"directoryRead": True}}
    assert capabilities["resources"] == {}
    assert "tools" not in capabilities


@pytest.mark.asyncio
async def test_server_without_skills_declares_no_extension() -> None:
    capabilities = await _discovered(MCPServer(name="s"))

    assert "extensions" not in capabilities
    assert "resources" not in capabilities


# --- FR-3, FR-6, FR-14: URIs and manifests ---


@pytest.mark.asyncio
async def test_skill_files_are_served_at_skill_uris() -> None:
    entry = await _entry(_skill("pdf-processing", files={"references/FORMS.md": b"forms"}))

    assert entry["uri"] == "skill://pdf-processing/SKILL.md"
    assert [file["uri"] for file in entry["resources"]] == [
        "skill://pdf-processing/SKILL.md",
        "skill://pdf-processing/references/FORMS.md",
    ]


@pytest.mark.asyncio
async def test_manifest_lists_every_file_by_code_point_order_of_paths() -> None:
    entry = await _entry(_skill("n", files={"b.md": b"b", "a/c.md": b"c"}))

    assert isinstance(entry["resources"], list)
    assert [file["uri"] for file in entry["resources"]] == [
        "skill://n/SKILL.md",
        "skill://n/a/c.md",
        "skill://n/b.md",
    ]


def test_dynamic_skill_is_refused_by_the_constructor() -> None:
    dynamic = Skill(
        name="d",
        description="The d skill.",
        resources="dynamic",
        meta=Meta.empty,
        _loading=_Loader({}),
        _source="test",
        _unlisted=_missing,
    )

    with pytest.raises(ValueError, match="dynamic"):
        MCPServer(name="s", skills=[dynamic])


# --- FR-7: digests and sizes ---


@pytest.mark.asyncio
async def test_file_entry_carries_size_and_sha256_digest_of_its_bytes() -> None:
    entry = await _entry(_skill("n", files={"hello.txt": b"hello"}))

    [file] = [file for file in entry["resources"] if file["uri"] == "skill://n/hello.txt"]
    assert file == {
        "uri": "skill://n/hello.txt",
        "size": 5,
        "digest": "sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
    }


# --- FR-4, FR-8: skills/list ---


@pytest.mark.asyncio
async def test_skills_list_is_sorted_by_name_in_one_cacheable_page() -> None:
    server = MCPServer(name="s", skills=[_skill("b-skill"), _skill("a-skill")])
    async with _served(server) as url:
        result = _result(await _post(url, "skills/list"))

    assert [entry["uri"] for entry in result["skills"]] == [
        "skill://a-skill/SKILL.md",
        "skill://b-skill/SKILL.md",
    ]
    assert "nextCursor" not in result
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 0
    assert result["cacheScope"] == "private"


@pytest.mark.asyncio
async def test_skills_list_refuses_a_cursor() -> None:
    async with _served(MCPServer(name="s", skills=[_skill("a-skill")])) as url:
        error = _error(await _post(url, "skills/list", {"cursor": "x"}), status=400)

    assert error["code"] == -32602


# --- FR-5, FR-8: skills/get ---


@pytest.mark.asyncio
async def test_skills_get_answers_the_entry_of_a_served_skill() -> None:
    server = MCPServer(name="s", skills=[_skill("a-skill")])
    async with _served(server) as url:
        listed = _result(await _post(url, "skills/list"))
        result = _result(await _post(url, "skills/get", {"uri": "skill://a-skill/SKILL.md"}))

    assert result["skill"]["uri"] == "skill://a-skill/SKILL.md"
    assert result["skill"] == listed["skills"][0]
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 0
    assert result["cacheScope"] == "private"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"uri": "skill://a-skill/references/x.md"},
        {"uri": "skill://other/SKILL.md"},
        {},
        {"uri": 5},
    ],
)
async def test_skills_get_refuses_other_uris(params: Mapping[str, BasicValue]) -> None:
    skill = _skill("a-skill", files={"references/x.md": b"x"})
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        error = _error(await _post(url, "skills/get", params), status=400)

    assert error["code"] == -32602


# --- FR-9: skill files through resources/read ---


@pytest.mark.asyncio
async def test_client_not_declaring_the_extension_reads_skill_files() -> None:
    skill = _skill("n", files={"references/a.md": b"# A"})
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        result = _result(
            await _post(
                url,
                "resources/read",
                {"uri": "skill://n/references/a.md"},
                declaring=False,
            )
        )

    assert result["contents"] == [
        {"uri": "skill://n/references/a.md", "mimeType": "text/markdown", "text": "# A"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", ["application/octet-stream", "text/plain"])
async def test_skill_file_not_decoding_as_utf8_is_a_blob_of_its_bytes(mime_type: str) -> None:
    skill = _skill("n", files={"latin.txt": b"\xe9"}, mime_type=mime_type)
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        result = _result(await _post(url, "resources/read", {"uri": "skill://n/latin.txt"}))

    [contents] = result["contents"]
    assert "text" not in contents
    assert b64decode(contents["blob"]) == b"\xe9"
    assert contents["mimeType"] == mime_type


@pytest.mark.asyncio
@pytest.mark.parametrize("declaring", [True, False])
async def test_skill_md_is_read_as_markdown(declaring: bool) -> None:
    loader = _Loader({"SKILL.md": _skill_file("n")})  # the loader answers text/plain
    async with _served(MCPServer(name="s", skills=[_loaded("n", loader, paths=())])) as url:
        result = _result(
            await _post(url, "resources/read", {"uri": "skill://n/SKILL.md"}, declaring=declaring)
        )

    [contents] = result["contents"]
    assert contents["mimeType"] == "text/markdown"
    assert contents["text"] == _skill_file("n").decode()


@pytest.mark.asyncio
async def test_skill_files_are_not_listed_as_resources() -> None:
    resource = Resource.of(b"r", uri="https://example.com/r", mime_type="text/plain")
    server = MCPServer(name="s", resources=[resource], skills=[_skill("n", files={"a.md": b"a"})])
    only_skills = MCPServer(name="s", skills=[_skill("n")])
    async with _served(server) as url:
        listed = _result(await _post(url, "resources/list"))
        templates = _result(await _post(url, "resources/templates/list"))

    async with _served(only_skills) as url:
        only_listed = _result(await _post(url, "resources/list"))

    assert [element["uri"] for element in listed["resources"]] == ["https://example.com/r"]
    assert templates["resourceTemplates"] == []
    assert only_listed["resources"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ["skill://n/missing.md", "skill://n/./a.md", "skill://n"])
async def test_reading_no_skill_file_is_invalid_params(uri: str) -> None:
    async with _served(MCPServer(name="s", skills=[_skill("n", files={"a.md": b"a"})])) as url:
        error = _error(await _post(url, "resources/read", {"uri": uri}), status=400)

    assert error["code"] == -32602


@pytest.mark.asyncio
async def test_skill_files_are_read_through_the_loader_per_request() -> None:
    loader = _Loader({"SKILL.md": _skill_file("n"), "a.md": b"one"})
    async with _served(MCPServer(name="s", skills=[_loaded("n", loader, paths=("a.md",))])) as url:
        first = _result(await _post(url, "resources/read", {"uri": "skill://n/a.md"}))
        loader.files = {**loader.files, "a.md": b"two"}
        second = _result(await _post(url, "resources/read", {"uri": "skill://n/a.md"}))
        entry = _result(await _post(url, "skills/get", {"uri": "skill://n/SKILL.md"}))["skill"]

    assert [first["contents"][0]["text"], second["contents"][0]["text"]] == ["one", "two"]
    # the entry keeps the digest of the bytes read on entering (FR-17)
    [file] = [file for file in entry["resources"] if file["uri"] == "skill://n/a.md"]
    assert file["size"] == 3


@pytest.mark.asyncio
async def test_directory_skill_is_prepared_and_read_by_an_application(tmp_path: Path) -> None:
    # the application enters the server outside of any scope, its files are read
    # through haiway Files, which needs one
    root = tmp_path / "n"
    (root / "references").mkdir(parents=True)
    (root / "SKILL.md").write_bytes(_skill_file("n"))
    (root / "references" / "a.md").write_bytes(b"# A")
    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)

    async with _served(MCPServer(name="s", skills=[skill])) as url:
        result = _result(await _post(url, "resources/read", {"uri": "skill://n/references/a.md"}))

    assert result["contents"][0]["text"] == "# A"


# --- FR-10: frontmatter ---


@pytest.mark.asyncio
async def test_frontmatter_holds_every_key_of_skill_md(tmp_path: Path) -> None:
    root = tmp_path / "n"
    root.mkdir()
    (root / "SKILL.md").write_bytes(_skill_file("n", "x-team: core", "date: 2026-01-01"))

    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)

    entry = await _entry(skill)

    assert entry["frontmatter"] == {
        "name": "n",
        "description": "The n skill.",
        "x-team": "core",
        "date": "2026-01-01",
    }


@pytest.mark.asyncio
async def test_frontmatter_without_json_value_fails_entering(tmp_path: Path) -> None:
    root = tmp_path / "n"
    root.mkdir()
    (root / "SKILL.md").write_bytes(_skill_file("n", "x: !!binary aGk="))
    async with ctx.scope("test"):
        server = MCPServer(name="s", skills=[await Skill.from_directory(root)])
        with pytest.raises(ValueError, match="Skill n"):
            await server.__aenter__()


@pytest.mark.parametrize(
    "lines",
    [
        ("x: &a 1",),
        (
            "l0: &l0 [a, a]",
            *(f"l{level}: &l{level} [*l{level - 1}, *l{level - 1}]" for level in range(1, 28)),
        ),
    ],
)
@pytest.mark.asyncio
async def test_frontmatter_with_an_anchor_fails_entering(
    tmp_path: Path, lines: tuple[str, ...]
) -> None:
    root = tmp_path / "n"
    root.mkdir()
    (root / "SKILL.md").write_bytes(_skill_file("n", *lines))
    async with ctx.scope("test"):
        # a local skill still parses its frontmatter as before
        skill: Skill = await Skill.from_directory(root)
        server = MCPServer(name="s", skills=[skill])
        with pytest.raises(ValueError, match="Skill n"):
            await server.__aenter__()


def _padded(size: int) -> bytes:
    # SKILL.md of skill n, the text between its `---` lines of exactly `size` bytes
    head: str = "name: n\ndescription: The n skill.\nx-pad: "
    return f"---\n{head}{'p' * (size - len(head))}\n---\nBody.\n".encode()


@pytest.mark.asyncio
async def test_frontmatter_over_the_limit_fails_entering_unparsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def parsed(self: _UnaliasedLoader) -> Any:
        raise AssertionError("the frontmatter was parsed")

    monkeypatch.setattr(_UnaliasedLoader, "get_single_data", parsed)
    loader = _Loader({"SKILL.md": _padded(_FRONTMATTER_LIMIT + 1)})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=())])

    async with ctx.scope("test"):
        with pytest.raises(ValueError, match="Skill n"):
            await server.__aenter__()


def test_frontmatter_over_the_limit_is_refused_before_its_body_is_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import draive.skills.types as skill_types

    normalized: list[int] = []
    unterminated = skill_types._unterminated  # pyright: ignore[reportPrivateUsage]

    def counted(text: str) -> str:
        normalized.append(len(text))
        return unterminated(text)

    monkeypatch.setattr(skill_types, "_unterminated", counted)
    body: bytes = b"a\n" * 1_000_000
    with pytest.raises(ValueError, match="larger than"):
        ParsedSkillFile.with_values(_padded(_FRONTMATTER_LIMIT + 1) + body)

    assert all(length < len(body) for length in normalized)  # the frontmatter only


@pytest.mark.asyncio
async def test_frontmatter_at_the_limit_is_served() -> None:
    loader = _Loader({"SKILL.md": _padded(_FRONTMATTER_LIMIT)})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=())])

    async with ctx.scope("test"):
        serving = await server.__aenter__()

    assert isinstance(serving, MCPServing)
    (entry,) = serving.skills.entries
    assert len(str(entry.frontmatter["x-pad"])) == _FRONTMATTER_LIMIT - len(
        "name: n\ndescription: The n skill.\nx-pad: "
    )


def _crlf_breaks(count: int) -> bytes:
    # SKILL.md whose frontmatter is `count` line breaks, `\r\n` each, the most characters a
    # frontmatter of `count` bytes takes
    return b"---\r\n" + b"\r\n" * count + b"\r\n---\r\nBody.\r\n"


def test_frontmatter_of_the_limit_in_crlf_breaks_is_parsed() -> None:
    # sized and parsed: no mapping, a frontmatter of breaks only
    with pytest.raises(ValueError, match="not a mapping"):
        ParsedSkillFile.with_values(_crlf_breaks(_FRONTMATTER_LIMIT))


def test_frontmatter_over_the_limit_in_crlf_breaks_is_refused_unparsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def parsed(self: _UnaliasedLoader) -> Any:
        raise AssertionError("the frontmatter was parsed")

    monkeypatch.setattr(_UnaliasedLoader, "get_single_data", parsed)
    # its closing line ends past the characters searched, the match cut short at their end
    with pytest.raises(ValueError, match="larger than"):
        ParsedSkillFile.with_values(_crlf_breaks(_FRONTMATTER_LIMIT + 1))
    # one break more and no closing line is found within them
    with pytest.raises(ValueError, match="not closed"):
        ParsedSkillFile.with_values(_crlf_breaks(_FRONTMATTER_LIMIT + 2))


def _nested(prefix: str, unit: str, suffix: str) -> bytes:
    # SKILL.md of skill n, its frontmatter repeating `unit` between `prefix` and `suffix` as
    # often as the size limit allows
    head: str = f"name: n\ndescription: The n skill.\n{prefix}"
    room: int = _FRONTMATTER_LIMIT - len(head) - len(suffix)
    return f"---\n{head}{unit * (room // len(unit))}{suffix}\n---\nBody.\n".encode()


@pytest.mark.parametrize(
    "skill_file",
    [
        # flow lists 300 deep took PyYAML seconds within the size limit
        _nested("x: [", "[" * 300 + "a," * 350 + "a" + "]" * 300 + ",", "a]"),
        _nested("x: [", "{k: " * 300 + "v" + "}" * 300 + ", ", "a]"),
        _nested("x: [", "[{k: " * 150 + "v" + "}]" * 150 + ", ", "a]"),
        _nested("x:\n", "".join(" " * i + "-\n" for i in range(300)) + " " * 300 + "- a\n", ""),
        _nested("x:\n", "".join(" " * i + f"k{i}:\n" for i in range(1, 9)) + " " * 9 + "v\n", ""),
    ],
)
def test_frontmatter_nested_too_deeply_is_refused_at_once(
    skill_file: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composed: MutableSequence[None] = []  # one item for each node composed
    compose = _UnaliasedLoader.compose_node

    def counted(self: _UnaliasedLoader, parent: Any, index: Any) -> Any:
        composed.append(None)
        return compose(self, parent, index)

    monkeypatch.setattr(_UnaliasedLoader, "compose_node", counted)
    with pytest.raises(ValueError, match="nests nodes deeper than 8"):
        ParsedSkillFile.with_values(skill_file)

    # refused past the depth limit, unguarded PyYAML composes hundreds of nodes
    assert len(composed) <= 4 * _FRONTMATTER_DEPTH


def test_frontmatter_nesting_eight_nodes_is_parsed() -> None:
    # the root mapping, the key's six lists and the string within them
    values, _ = ParsedSkillFile.with_values(_skill_file("n", "x: [[[[[[a]]]]]]"))
    assert values["x"] == (((((("a",),),),),),)


def test_frontmatter_nesting_nine_nodes_is_refused() -> None:
    with pytest.raises(ValueError, match="nests nodes deeper than 8"):
        ParsedSkillFile.with_values(_skill_file("n", "x: [[[[[[[a]]]]]]]"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skill_file",
    [
        _skill_file("other"),  # FR-49: the name differs from the skill's
        b"---\nname: n\ndescription: Another description.\n---\nBody.\n",
        b"no frontmatter",
        b"---\nname: n\ndescription: The n skill.\n---\n\xe9",  # no UTF-8
    ],
)
async def test_skill_md_differing_from_its_skill_fails_entering(skill_file: bytes) -> None:
    loader = _Loader({"SKILL.md": skill_file})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=())])

    async with ctx.scope("test"):
        with pytest.raises(ValueError, match="Skill n"):
            await server.__aenter__()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "a: text\nb: true\nc: null\nd: 1\ne: 1.5",
            {"a": "text", "b": True, "c": None, "d": 1, "e": 1.5},
        ),
        ("t: 2026-01-01T10:00:00Z", {"t": "2026-01-01T10:00:00+00:00"}),
        ("d: 2026-01-01", {"d": "2026-01-01"}),
        ("s: [1, [a]]\nm: {k: v}", {"s": (1, ("a",)), "m": {"k": "v"}}),
        ("1: a\nnull: c\n2026-01-01: d", {"1": "a", "null": "c", "2026-01-01": "d"}),
        ("true: b", {"true": "b"}),
    ],
)
def test_frontmatter_values_map_yaml_to_json(
    source: str, expected: Mapping[str, BasicValue]
) -> None:
    values, _ = ParsedSkillFile.with_values(
        f"---\nname: a\ndescription: A.\n{source}\n---\nbody\n".encode()
    )
    assert values == {"name": "a", "description": "A.", **expected}


@pytest.mark.parametrize(
    "source",
    [
        "x: !!binary aGk=",
        "x: !!set {a: null}",
        "x: .nan",
        "x: .inf",
        "1: a\n'1': b",
        "1.5: a",
        "- a",
        "x: [",
        "x: &a 1",
        "x: &a [1]\ny: *a",
        "&k x: 1",
        # constructors of PyYAML failing with other errors on malformed tagged values
        "x: 1" + ":1" * 200 + ".0",
        "x: !!int",
        "x: !!bool abc",
        "x: !!timestamp abc",
        # an integer too long for a decimal string, JSON has no other form for it
        "x: 0x" + "f" * 60_000,
    ],
)
def test_frontmatter_values_refuse_what_has_no_json_value(source: str) -> None:
    with pytest.raises(ValueError):
        ParsedSkillFile.with_values(
            f"---\nname: a\ndescription: A.\n{source}\n---\nbody\n".encode()
        )


@pytest.mark.parametrize(
    "source",
    ["x: 1" + ":1" * 200 + ".0", "x: !!int", "x: !!bool abc", "x: !!timestamp abc"],
)
def test_skill_file_with_a_malformed_tagged_value_is_refused(source: str) -> None:
    with pytest.raises(ValueError, match="malformed"):
        ParsedSkillFile.from_file(f"---\nname: a\ndescription: A.\n{source}\n---\nbody\n")


# --- FR-11: clients not declaring the extension ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("skills/list", {}),
        ("skills/get", {"uri": "skill://n/SKILL.md"}),
        ("resources/directory/read", {"uri": "skill://n"}),
    ],
)
async def test_client_not_declaring_the_extension_gets_method_not_found(
    method: str,
    params: Mapping[str, BasicValue],
) -> None:
    async with _served(MCPServer(name="s", skills=[_skill("n")])) as url:
        error = _error(await _post(url, method, params, declaring=False), status=404)
        skill_file = _result(
            await _post(url, "resources/read", {"uri": "skill://n/SKILL.md"}, declaring=False)
        )

    assert error["code"] == -32601
    assert skill_file["contents"][0]["uri"] == "skill://n/SKILL.md"


# --- FR-12, FR-8: directory reads ---


@pytest.mark.asyncio
async def test_directory_read_lists_direct_children_sorted_by_uri() -> None:
    skill = _skill("n", files={"templates/a.md": b"a", "templates/eu/b.md": b"b"})
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        templates = _result(
            await _post(url, "resources/directory/read", {"uri": "skill://n/templates"})
        )
        root = _result(await _post(url, "resources/directory/read", {"uri": "skill://n"}))

    assert templates["resources"] == [
        {"uri": "skill://n/templates/a.md", "name": "a.md", "mimeType": "text/markdown"},
        {"uri": "skill://n/templates/eu", "name": "eu", "mimeType": "inode/directory"},
    ]
    assert "nextCursor" not in templates
    assert templates["resultType"] == "complete"
    assert templates["ttlMs"] == 0
    assert templates["cacheScope"] == "private"
    assert root["resources"] == [
        {"uri": "skill://n/SKILL.md", "name": "SKILL.md", "mimeType": "text/markdown"},
        {"uri": "skill://n/templates", "name": "templates", "mimeType": "inode/directory"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"uri": "skill://n/templates/a.md"},
        {"uri": "skill://n/missing"},
        {"uri": "skill://n/"},
        {"uri": "skill://n/templates", "cursor": "x"},
        {},
        {"uri": 5},
    ],
)
async def test_directory_read_refuses_other_uris_and_cursors(
    params: Mapping[str, BasicValue],
) -> None:
    skill = _skill("n", files={"templates/a.md": b"a"})
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        error = _error(await _post(url, "resources/directory/read", params), status=400)

    assert error["code"] == -32602


# --- FR-13: size limits ---


@pytest.mark.asyncio
async def test_skill_beyond_the_file_limit_is_served_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    skill = _skill("big", files={f"f{index:03}.md": b"x" for index in range(512)})
    async with _served(MCPServer(name="s", skills=[skill])) as url:
        result = _result(await _post(url, "skills/get", {"uri": "skill://big/SKILL.md"}))

    assert len(result["skill"]["resources"]) == 513
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "MCP server s serves skill" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "big" in warnings[0]
    assert "512 files" in warnings[0]
    assert "bytes" not in warnings[0]


@pytest.mark.asyncio
async def test_skill_beyond_the_byte_limit_is_served_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    skill = _skill("big", files={"a.bin": b"\0" * 16_777_216}, mime_type="application/octet-stream")
    server = MCPServer(name="s", skills=[skill, _skill("small")])

    async with ctx.scope("test"):
        serving = await server.__aenter__()

    assert isinstance(serving, MCPServing)
    assert [entry.uri for entry in serving.skills.entries] == [
        "skill://big/SKILL.md",
        "skill://small/SKILL.md",
    ]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "MCP server s serves skill" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "big" in warnings[0]
    assert "16777216 bytes" in warnings[0]


# --- FR-15: configuration errors ---


def test_two_skills_with_one_name_are_refused() -> None:
    with pytest.raises(ValueError, match="Two skills"):
        MCPServer(name="s", skills=[_skill("a"), _skill("a")])


def test_skill_file_at_the_uri_of_a_resource_is_refused() -> None:
    resource = Resource.of(b"r", uri="skill://a/SKILL.md", mime_type="text/plain")

    with pytest.raises(ValueError, match=r"skill://a/SKILL\.md"):
        MCPServer(name="s", resources=[resource], skills=[_skill("a")])


@pytest.mark.parametrize("path", ["my file.md", "a\u00a0b.md", "x\u202e.md", "a\nb.md"])
def test_skill_file_with_a_character_no_skill_uri_holds_is_refused(path: str) -> None:
    # its clients would refuse the whole entry (FR-52)
    with pytest.raises(ValueError, match="Skill a has a file path"):
        MCPServer(name="s", skills=[_skill("a", files={path: b"x"})])


@pytest.mark.parametrize("description", ["x\x1b[2J", "a\x00b", "a\x7fb", "a\x9bb", "a\x1b"])
def test_skill_with_a_control_character_in_its_description_is_refused(description: str) -> None:
    # its clients would refuse the whole entry (FR-52, D-72)
    skill: Skill = Skill.of("a", description=description, instructions="Use a.")
    with pytest.raises(ValueError, match="Skill a has a description with a control character"):
        MCPServer(name="s", skills=[skill])


@pytest.mark.asyncio
@pytest.mark.parametrize("description", ["The\ta\r\nskill.\x85", "a\x1cb\x0bc\n"])
async def test_skill_with_whitespace_controls_in_its_description_is_served(
    description: str,
) -> None:
    server = MCPServer(
        name="s",
        skills=[Skill.of("a", description=description, instructions="Use a.")],
    )
    async with ctx.scope("test"):
        serving = await server.__aenter__()

    assert isinstance(serving, MCPServing)
    (entry,) = serving.skills.entries
    assert skill_entry(entry.to_basic_object()).description == description


@pytest.mark.asyncio
async def test_frontmatter_nested_too_deeply_fails_entering() -> None:
    nested: str = "x-deep: " + "[" * 2_000 + "]" * 2_000
    loader = _Loader({"SKILL.md": _skill_file("n", nested)})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=())])
    async with ctx.scope("test"):
        with pytest.raises(ValueError, match="Skill n"):
            await server.__aenter__()


# --- FR-16: failures while serving ---


@pytest.mark.asyncio
async def test_loader_failure_while_reading_is_an_internal_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    loader = _Loader({"SKILL.md": _skill_file("n"), "a.md": b"a"})
    async with _served(MCPServer(name="s", skills=[_loaded("n", loader, paths=("a.md",))])) as url:
        loader.failing = True
        response = await _post(url, "resources/read", {"uri": "skill://n/a.md"})

    assert _error(response, status=200) == {"code": -32603, "message": "Internal error"}
    assert _SECRET not in response.body.decode()
    assert _SECRET not in caplog.text
    assert any(
        record.levelno == logging.ERROR
        and "skill n" in record.getMessage()
        and "RuntimeError" in record.getMessage()
        for record in caplog.records
    )


# --- FR-17: entry preparation ---


@pytest.mark.asyncio
async def test_entering_reads_every_file_once() -> None:
    loader = _Loader({"SKILL.md": _skill_file("n"), "a.md": b"a", "b/c.md": b"c"})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=("a.md", "b/c.md"))])
    async with _served(server) as url:
        _result(await _post(url, "skills/list"))
        _result(await _post(url, "skills/list"))
        _result(await _post(url, "resources/directory/read", {"uri": "skill://n/b"}))

    assert sorted(loader.calls) == ["SKILL.md", "a.md", "b/c.md"]


@pytest.mark.asyncio
async def test_loader_failure_fails_entering() -> None:
    async def failing(path: str, /) -> ResourceContent:
        raise FileException(f"Cannot read {path}")

    server = MCPServer(name="s", skills=[_loaded("n", failing, paths=("a.md",))])

    async with ctx.scope("test"):
        with pytest.raises(FileException):
            await server.__aenter__()


@pytest.mark.asyncio
async def test_each_entering_prepares_a_new_serving_state() -> None:
    loader = _Loader({"SKILL.md": _skill_file("n")})
    server = MCPServer(name="s", skills=[_loaded("n", loader, paths=())])

    async with ctx.scope("test"):
        first = await server.__aenter__()
        second = await server.__aenter__()

    assert isinstance(first, MCPServing)
    assert isinstance(second, MCPServing)
    assert first is not second
    assert [entry.uri for entry in first.skills.entries] == ["skill://n/SKILL.md"]
    assert loader.calls == ["SKILL.md", "SKILL.md"]


# --- FR-52: entry validation (the wire types the client decodes) ---


def _file(uri: str) -> dict[str, BasicValue]:
    return {"uri": uri, "digest": _DIGEST, "size": 1}


_FRONTMATTER: Mapping[str, BasicValue] = {"name": "a", "description": "A."}


def test_valid_entries_are_decoded_ignoring_unknown_members() -> None:
    listed = skill_entry(
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "_meta": {}}, _file("skill://a/b.md")],
            "_meta": {"x": 1},
        }
    )
    dynamic = skill_entry(
        {"uri": "skill://a/SKILL.md", "frontmatter": _FRONTMATTER, "resources": "dynamic"}
    )

    assert isinstance(listed.entry, MCPSkillManifest)
    assert [file.uri for file in listed.entry.resources] == [
        "skill://a/SKILL.md",
        "skill://a/b.md",
    ]
    assert (listed.name, listed.description) == ("a", "A.")
    assert isinstance(dynamic.entry, MCPDynamicSkillManifest)


@pytest.mark.parametrize(
    "entry",
    [
        {"frontmatter": _FRONTMATTER, "resources": "dynamic"},
        {"uri": "skill://a/SKILL.md", "resources": "dynamic"},
        {"uri": "skill://a/SKILL.md", "frontmatter": _FRONTMATTER},
        {"uri": "skill://a/SKILL.md", "frontmatter": _FRONTMATTER, "resources": 5},
        {"uri": "skill://a/SKILL.md", "frontmatter": _FRONTMATTER, "resources": "static"},
        {"uri": "skill://a/SKILL.md", "frontmatter": {"name": "a"}, "resources": "dynamic"},
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": {"name": 1, "description": "A."},
            "resources": "dynamic",
        },
        {"uri": "skill://a/README.md", "frontmatter": _FRONTMATTER, "resources": "dynamic"},
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [_file("skill://a/b.md")],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [_file("skill://a/SKILL.md"), _file("skill://other/x.md")],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [_file("skill://a/SKILL.md"), _file("skill://a/SKILL.md")],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "digest": "sha256:" + "A" * 64}],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "digest": "md5:00"}],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "size": -1}],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "size": 1.5}],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "size": 1.0}],
        },
        {
            "uri": "skill://a/SKILL.md",
            "frontmatter": _FRONTMATTER,
            "resources": [{**_file("skill://a/SKILL.md"), "size": True}],
        },
    ],
)
def test_invalid_entries_are_refused(entry: Mapping[str, BasicValue]) -> None:
    with pytest.raises(ValueError):
        skill_entry(entry)


@pytest.mark.asyncio
async def test_served_entries_pass_entry_validation() -> None:
    entry = await _entry(_skill("n", files={"a/b.md": b"b"}))

    assert isinstance(skill_entry(entry).entry, MCPSkillManifest)


def test_skill_uris_refuse_controls_spaces_separators_and_bidirectional_controls() -> None:
    bidirectional: set[int] = {
        0x061C,
        0x200E,
        0x200F,
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
    }
    refused: list[int] = [
        code for code in range(sys.maxunicode + 1) if _NOT_IN_SKILL_URI.match(chr(code)) is not None
    ]

    assert refused == [
        code
        for code in range(sys.maxunicode + 1)
        if code <= 0x1F
        or 0x7F <= code <= 0x9F
        or code in bidirectional
        or unicodedata.category(chr(code)) in ("Zs", "Zl", "Zp")
    ]


# --- FR-42 (2): wire types stay private ---


def test_wire_types_are_not_exported_from_draive_mcp() -> None:
    assert set(skills_types.__all__).isdisjoint(draive.mcp.__all__)
    assert _SKILLS not in vars(draive.mcp).values()
