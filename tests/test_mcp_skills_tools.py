import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import pytest
import yaml
from haiway import ctx

import draive.mcp
from draive.mcp import MCPClient, MCPSkillsClient
from draive.mcp.skills import types as skills_types
from draive.multimodal import MultimodalContent
from draive.resources import ResourceContent
from draive.tools import Tool, ToolError, ToolsProvider
from tests._mcp_http import serve
from tests.test_mcp_skills_client import (
    _alias_bomb,  # pyright: ignore[reportPrivateUsage]
    _Answer,  # pyright: ignore[reportPrivateUsage]
    _dynamic,  # pyright: ignore[reportPrivateUsage]
    _entry,  # pyright: ignore[reportPrivateUsage]
    _Fail,  # pyright: ignore[reportPrivateUsage]
    _files,  # pyright: ignore[reportPrivateUsage]
    _Hang,  # pyright: ignore[reportPrivateUsage]
    _Server,  # pyright: ignore[reportPrivateUsage]
    _skill_file,  # pyright: ignore[reportPrivateUsage]
    _Skills,  # pyright: ignore[reportPrivateUsage]
)

_SKILLS = "io.modelcontextprotocol/skills"
_LIMIT = 16_777_216

# --- helpers ---


@asynccontextmanager
async def _wrapped(
    servers: Mapping[str, _Server],
    *,
    request_timeout: float = 5.0,
) -> AsyncIterator[Sequence[MCPSkillsClient]]:
    # one entered client per server, named as the key, wrapped in the order of the mapping
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(ctx.scope("test"))
        wrapped: list[MCPSkillsClient] = []
        for identifier, server in servers.items():
            url: str = await stack.enter_async_context(serve(server))
            client = MCPClient.streamable_http(
                identifier,
                url=f"{url}/mcp",
                extensions=(MCPSkillsClient,),
                request_timeout=request_timeout,
            )
            await stack.enter_async_context(client)
            wrapped.append(MCPSkillsClient(client))

        yield wrapped


@asynccontextmanager
async def _loaded(
    server: _Server,
    *,
    limit: int = 100,
) -> AsyncIterator[Mapping[str, Tool]]:
    async with _wrapped({"docs": server}) as (docs,):
        yield _named(await MCPSkillsClient.tools(docs, skills_limit=limit).load())


def _named(tools: Sequence[Tool]) -> Mapping[str, Tool]:
    return {tool.name: tool for tool in tools}


async def _chunks(tool: Tool, **arguments: str) -> Sequence[Any]:
    return [chunk async for chunk in tool.call(**arguments)]


async def _text(tool: Tool, **arguments: str) -> str:
    return MultimodalContent.of(*await _chunks(tool, **arguments)).to_str()


async def _failed(tool: Tool, **arguments: str) -> str:
    with pytest.raises(ToolError) as raised:
        await _chunks(tool, **arguments)

    return raised.value.message


def _described(
    name: str,
    description: str,
    files: Mapping[str, bytes] = {},
) -> tuple[Mapping[str, Any], Mapping[str, bytes]]:
    # the entry of a skill and the files its server answers with
    skill_file: bytes = _skill_file(name, description=description)
    return (
        _entry(
            name,
            files,
            skill_file=skill_file,
            frontmatter={"name": name, "description": description},
        ),
        {
            f"skill://{name}/{path}": data
            for path, data in {"SKILL.md": skill_file, **files}.items()
        },
    )


def _serving(*skills: tuple[Mapping[str, Any], Mapping[str, bytes]], **settings: Any) -> _Server:
    return _Server(
        _Skills(
            listing=[entry for entry, _ in skills],
            files={uri: data for _, files in skills for uri, data in files.items()},
        ),
        settings=settings,
    )


def _warnings(
    caplog: pytest.LogCaptureFixture,
    text: str,
) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and text in record.getMessage()
    ]


def _padded(name: str, size: int) -> bytes:
    # a valid SKILL.md of exactly `size` bytes
    skill_file: bytes = _skill_file(name)
    return skill_file + b"x" * (size - len(skill_file))


def _dynamic_server(files: Mapping[str, bytes], *, directories: bool = False) -> _Server:
    return _Server(
        _Skills(
            listing=[_dynamic("a")],
            files={"skill://a/SKILL.md": _padded("a", 1000), **files},
        ),
        settings={"directoryRead": True} if directories else {},
    )


_A = "skill://a/SKILL.md"

# --- FR-25: no retrieval ahead of need ---


@pytest.mark.asyncio
async def test_building_and_loading_tools_reads_no_file() -> None:
    server = _serving(*(_described(name, f"The {name} skill.") for name in ("a", "b", "c")))
    async with _wrapped({"docs": server}) as (docs,):
        await docs.skills()
        await docs.skill("skill://b/SKILL.md")
        tools = _named(await MCPSkillsClient.tools(docs, skills_limit=1).load())
        assert "search_skills" in tools
        await _text(tools["search_skills"], query="skill")

    assert not server.sent("resources/read")
    assert not server.sent("resources/directory/read")


# --- FR-35: catalog tool ---


@pytest.mark.asyncio
async def test_catalog_lists_name_description_server_and_uri() -> None:
    server = _serving(_described("a", "Alpha"))
    async with _loaded(server) as tools:
        assert set(tools) == {"read_skill", "read_skill_resource"}
        description: str | None = tools["read_skill"].description

    assert description is not None
    for part in ("a", "Alpha", "docs", "skill://a/SKILL.md"):
        assert part in description


@pytest.mark.asyncio
async def test_catalog_shows_a_description_as_one_line() -> None:
    server = _serving(_described("a", "Alpha\n\nbeta  gamma"))
    async with _loaded(server) as tools:
        description: str | None = tools["read_skill"].description

    assert description is not None
    assert "- a: Alpha beta gamma (server docs, URI skill://a/SKILL.md)" in description


@pytest.mark.asyncio
async def test_read_skill_returns_the_base_uri_and_the_body() -> None:
    server = _serving(_described("a", "Alpha"))
    async with _loaded(server) as tools:
        response: str = await _text(tools["read_skill"], server="docs", uri=_A)

    assert response.startswith(
        "Skill a from server docs, base URI skill://a;"
        " resolve relative references against the base URI.\n\n"
    )
    assert response.endswith("Body of a.")


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", [_entry("a"), _dynamic("a")])
async def test_read_skill_parses_the_frontmatter_once(
    entry: Mapping[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parses: list[yaml.SafeLoader] = []
    parse = yaml.SafeLoader.get_single_data

    def counted(self: yaml.SafeLoader) -> Any:
        parses.append(self)
        return parse(self)

    monkeypatch.setattr(yaml.SafeLoader, "get_single_data", counted)
    server = _Server(_Skills(listing=[entry], files=_files("a")))
    async with _loaded(server) as tools:
        response: str = await _text(tools["read_skill"], server="docs", uri=_A)

    assert response.endswith("Body of a.")
    assert len(parses) == 1


@pytest.mark.asyncio
async def test_read_skill_loads_a_skill_missing_from_the_listing() -> None:
    server = _Server(_Skills(hidden=[_entry("hidden")], files=dict(_files("hidden"))))
    async with _loaded(server) as tools:
        response: str = await _text(
            tools["read_skill"], server="docs", uri="skill://hidden/SKILL.md"
        )

    assert "Skill hidden from server docs" in response
    assert len(server.sent("skills/get")) == 1


@pytest.mark.asyncio
async def test_catalog_lists_the_skills_up_to_the_limit_and_points_to_the_search() -> None:
    server = _serving(*(_described(f"skill-{index:03}", "Some skill.") for index in range(101)))
    async with _loaded(server) as tools:
        description: str | None = tools["read_skill"].description
        assert "search_skills" in tools

    assert description is not None
    assert description.count("\n- ") == 100
    assert "skill-099" in description
    assert "skill-100" not in description
    assert "1 not listed above" in description
    assert "search_skills" in description


@pytest.mark.asyncio
async def test_catalog_lists_the_clients_in_order_and_their_skills_in_listing_order() -> None:
    first = _serving(_described("b", "B."), _described("a", "A."))
    second = _serving(_described("c", "C."))
    async with _wrapped({"one": first, "two": second}) as clients:
        tools = _named(await MCPSkillsClient.tools(*clients, skills_limit=2).load())

    description: str | None = tools["read_skill"].description
    assert description is not None
    assert description.index("- b:") < description.index("- a:")
    assert "- c:" not in description
    assert "1 not listed above" in description


@pytest.mark.asyncio
async def test_tools_refuse_no_client_two_clients_of_one_identifier_and_a_low_limit() -> None:
    async with _wrapped({"docs": _serving()}) as (docs,):
        with pytest.raises(ValueError):
            MCPSkillsClient.tools(docs, skills_limit=0)

        with pytest.raises(ValueError):
            MCPSkillsClient.tools()

        with pytest.raises(ValueError):
            MCPSkillsClient.tools(docs, docs)


# --- FR-30: identity and name collisions ---


@pytest.mark.asyncio
async def test_catalog_prefixes_only_names_shared_by_another_client() -> None:
    one = _serving(_described("refunds", "One."), _described("other", "Only one."))
    two = _serving(_described("refunds", "Two."))
    async with _wrapped({"s1": one, "s2": two}) as clients:
        provider: ToolsProvider = MCPSkillsClient.tools(*clients)
        tools = _named(await provider.load())
        description: str | None = tools["read_skill"].description
        response: str = await _text(
            tools["read_skill"], server="s2", uri="skill://refunds/SKILL.md"
        )

    assert description is not None
    assert "- s1_refunds: One." in description
    assert "- s2_refunds: Two." in description
    assert "- other: Only one." in description
    assert response.startswith("Skill refunds from server s2")
    assert not one.sent("skills/get")
    assert two.sent("resources/read") == [{"uri": "skill://refunds/SKILL.md"}]
    assert not one.sent("resources/read")


@pytest.mark.asyncio
async def test_a_name_repeated_on_one_server_is_not_prefixed() -> None:
    # two skills of one name on one server keep it, every line shows their URIs
    first, files = _described("a", "First.")
    nested, nested_files = _described("a", "Nested.")
    other = {
        **nested,
        "uri": "skill://nested/a/SKILL.md",
        "resources": [
            {**file, "uri": file["uri"].replace("skill://a/", "skill://nested/a/")}
            for file in nested["resources"]
        ],
    }
    server = _Server(_Skills(listing=[first, other], files={**files, **nested_files}))
    async with _loaded(server) as tools:
        description: str | None = tools["read_skill"].description

    assert description is not None
    assert "- a: First." in description
    assert "- a: Nested." in description
    assert "- docs_a" not in description


# --- FR-33: untrusted skill content ---


@pytest.mark.asyncio
async def test_skill_body_reaches_the_model_only_as_a_tool_response() -> None:
    server = _serving(_described("a", "Alpha"))
    async with _wrapped({"docs": server}) as (docs,):
        provider: ToolsProvider = MCPSkillsClient.tools(docs)

        def descriptions(tools: Sequence[Tool]) -> list[str | None]:
            return [tool.description for tool in tools]

        before = _named(await provider.load())
        response: str = await _text(before["read_skill"], server="docs", uri=_A)
        after: Sequence[Tool] = await provider.load()

    assert "Body of a." in response
    assert not any("Body of a." in (text or "") for text in descriptions(after))
    assert descriptions(after) == descriptions(tuple(before.values()))


# --- FR-36: model-visible failures ---


@pytest.mark.asyncio
async def test_read_skill_of_an_unknown_server_names_it() -> None:
    async with _loaded(_serving(_described("a", "Alpha"))) as tools:
        message: str = await _failed(tools["read_skill"], server="nope", uri=_A)
        resource_message: str = await _failed(
            tools["read_skill_resource"], server="nope", uri="skill://a/x.md"
        )

    assert "nope" in message
    assert "nope" in resource_message


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["read_skill", "read_skill_resource"])
async def test_read_skill_escapes_the_unknown_server_it_reports(name: str) -> None:
    async with _loaded(_serving(_described("a", "Alpha"))) as tools:
        message: str = await _failed(tools[name], server="z\nforged", uri=_A)

    assert message == "Unknown MCP server: z\\nforged"


@pytest.mark.asyncio
async def test_read_skill_of_a_skill_the_server_does_not_serve_names_the_server_and_uri() -> None:
    async with _loaded(_serving(_described("a", "Alpha"))) as tools:
        message: str = await _failed(
            tools["read_skill"], server="docs", uri="skill://missing/SKILL.md"
        )

    assert "docs" in message
    assert "skill://missing/SKILL.md" in message
    assert "unavailable" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["read_skill", "read_skill_resource"])
async def test_read_skill_escapes_the_uri_it_reports(name: str) -> None:
    async with _loaded(_serving(_described("a", "Alpha"))) as tools:
        message: str = await _failed(
            tools[name], server="docs", uri="skill://missing/x\nforged/SKILL.md"
        )

    assert "\n" not in message
    assert "skill://missing/x\\nforged/SKILL.md" in message


@pytest.mark.asyncio
async def test_read_skill_resource_escapes_the_uri_of_a_failed_read() -> None:
    async with _loaded(_serving(_described("a", "Alpha"))) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/x\nforged.md"
        )

    assert "\n" not in message
    assert "skill://a/x\\nforged.md" in message


@pytest.mark.asyncio
async def test_read_skill_names_the_failure_class_of_a_failed_request() -> None:
    class Hanging(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method == "skills/get":
                return _Hang()

            return await super().__call__(method, params)

    server = _Server(Hanging(listing=[_entry("a")]))
    async with _wrapped({"docs": server}, request_timeout=0.3) as (docs,):
        tools = _named(await MCPSkillsClient.tools(docs).load())
        message: str = await _failed(tools["read_skill"], server="docs", uri="skill://x/SKILL.md")

    assert "docs" in message
    assert "skill://x/SKILL.md" in message
    assert "MCPTimeout" in message


@pytest.mark.asyncio
async def test_failed_skill_file_read_is_a_loading_failure() -> None:
    class Hanging(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method == "resources/read" and params["uri"] == "skill://a/g.md":
                return _Hang()

            return await super().__call__(method, params)

    server = _Server(
        Hanging(
            listing=[_entry("a", {"g.md": b"guide"})], files=dict(_files("a", {"g.md": b"guide"}))
        )
    )
    async with _wrapped({"docs": server}, request_timeout=0.3) as (docs,):
        tools = _named(await MCPSkillsClient.tools(docs).load())
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/g.md"
        )

    assert "skill://a/g.md" in message
    assert "loading failed" in message


@pytest.mark.asyncio
async def test_read_skill_of_an_alias_bomb_is_a_verification_failure() -> None:
    skill_file: bytes = _skill_file("a", *_alias_bomb())
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
        )
    )
    async with _loaded(server) as tools:
        message: str = await _failed(tools["read_skill"], server="docs", uri=_A)

    assert "frontmatter verification failed" in message


@pytest.mark.asyncio
async def test_read_skill_with_a_failing_frontmatter_is_a_verification_failure() -> None:
    # the file matches its entry in size and digest, but not in the frontmatter
    entry = _entry("a", frontmatter={"name": "a", "description": "Different"})
    server = _Server(_Skills(listing=[entry], files=dict(_files("a"))))
    async with _loaded(server) as tools:
        message: str = await _failed(tools["read_skill"], server="docs", uri=_A)

    assert _A in message
    assert "frontmatter verification failed" in message


@pytest.mark.asyncio
async def test_failure_of_a_file_names_the_uri_and_holds_no_content() -> None:
    secret: bytes = b"secret-content-0123"
    served = {**_files("a", {"a.md": b"x" * len(secret)}), "skill://a/a.md": secret}
    server = _Server(_Skills(listing=[_entry("a", {"a.md": b"x" * len(secret)})], files=served))
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/a.md"
        )

    assert "skill://a/a.md" in message
    assert "digest verification failed" in message
    assert secret.decode() not in message


# --- FR-47, FR-44: the read tool ---


@pytest.mark.asyncio
async def test_read_skill_resource_returns_the_text_of_a_file_of_an_activated_skill() -> None:
    server = _Server(
        _Skills(
            listing=[_entry("a", {"references/g.md": b"the guide"})],
            files=dict(_files("a", {"references/g.md": b"the guide"})),
        )
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        response: str = await _text(
            tools["read_skill_resource"], server="docs", uri="skill://a/references/g.md"
        )

    assert response == "the guide"


@pytest.mark.asyncio
async def test_read_skill_resource_returns_a_binary_file_as_content() -> None:
    data: bytes = b"\x89PNG\xff\xfe"
    server = _Server(
        _Skills(
            listing=[_entry("a", {"i.png": data})],
            files=dict(_files("a", {"i.png": data})),
        )
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        (chunk,) = await _chunks(tools["read_skill_resource"], server="docs", uri="skill://a/i.png")

    assert isinstance(chunk, ResourceContent)
    assert chunk.to_bytes() == data


@pytest.mark.asyncio
async def test_read_skill_resource_without_an_activated_skill_asks_for_read_skill() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"g.md": b"g"})], files=dict(_files("a", {"g.md": b"g"})))
    )
    async with _loaded(server) as tools:
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/g.md"
        )

    assert "read_skill" in message
    assert not server.sent("resources/read")


@pytest.mark.asyncio
async def test_read_skill_resource_outside_every_activated_root_asks_for_read_skill() -> None:
    server = _serving(_described("a", "Alpha"), _described("b", "Beta"))
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        for uri in ("skill://b/SKILL.md", "skill://ab/SKILL.md", "skill://b/x.md"):
            assert "read_skill" in await _failed(
                tools["read_skill_resource"], server="docs", uri=uri
            )

    assert [params["uri"] for params in server.sent("resources/read")] == [_A]


@pytest.mark.asyncio
async def test_read_skill_resource_of_a_path_leaving_the_root_asks_for_read_skill() -> None:
    # a server normalizing `skill://a/../b/x.md` would serve b without its activation
    server = _Server(
        _Skills(
            listing=[_dynamic("a"), _dynamic("b")],
            files={**_files("a"), **_files("b", {"x.md": b"b"}), "skill://a/../b/x.md": b"b"},
        )
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        for uri in (
            "skill://a/../b/x.md",
            "skill://a/./x.md",
            "skill://a//x.md",
            "skill://a/x/..",
            "skill://a/",
            "skill://a/%2e%2e/b/x.md",
            "skill://a/..%2fb/x.md",
            "skill://a/%2E/x.md",
        ):
            assert "read_skill" in await _failed(
                tools["read_skill_resource"], server="docs", uri=uri
            )

    assert [params["uri"] for params in server.sent("resources/read")] == [_A]


@pytest.mark.asyncio
async def test_read_skill_resource_of_an_unlisted_file_fails_verification_without_a_request() -> (
    None
):
    server = _Server(
        _Skills(listing=[_entry("a", {"b.md": b"b"})], files=dict(_files("a", {"b.md": b"b"})))
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/c.md"
        )

    assert "skill://a/c.md" in message
    assert "unlisted verification failed" in message
    assert [params["uri"] for params in server.sent("resources/read")] == [_A]


@pytest.mark.asyncio
async def test_read_skill_resource_of_a_missing_file_says_it_is_missing() -> None:
    server = _Server(_Skills(listing=[_dynamic("a")], files=dict(_files("a"))))
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/nothing.md"
        )

    assert "skill://a/nothing.md" in message
    assert "missing" in message


# --- FR-31: directory reads of a skill with a file list ---


def _children(*names: str) -> list[Mapping[str, str]]:
    return [
        {"uri": f"skill://a/t/{name}", "name": name, "mimeType": "text/markdown"} for name in names
    ]


@pytest.mark.asyncio
async def test_directory_of_a_listed_skill_is_listed_filtered_to_its_files() -> None:
    data = _Skills(
        listing=[_entry("a", {"t/x.md": b"x"})],
        files=dict(_files("a", {"t/x.md": b"x"})),
        directories={"skill://a/t": [_children("x.md", "y.md")]},
    )
    async with _loaded(_Server(data, settings={"directoryRead": True})) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        response: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/t")

    assert "- skill://a/t/x.md (text/markdown)" in response
    assert "y.md" not in response


@pytest.mark.asyncio
async def test_directory_on_a_server_without_directory_reads_is_not_available() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"t/x.md": b"x"})], files=dict(_files("a"))), settings={}
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        response: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/t")

    assert "not available" in response
    assert not server.sent("resources/directory/read")


# --- FR-56, FR-57: the search tool ---


@pytest.mark.asyncio
async def test_search_is_loaded_only_above_the_limit() -> None:
    async with _loaded(_serving(*(_described(f"s-{i}", "Some.") for i in range(101)))) as tools:
        assert set(tools) == {"read_skill", "read_skill_resource", "search_skills"}

    async with _loaded(_serving(*(_described(f"s-{i}", "Some.") for i in range(100)))) as tools:
        assert set(tools) == {"read_skill", "read_skill_resource"}


@pytest.mark.asyncio
async def test_search_returns_at_most_twenty_matches() -> None:
    skills = [_described(f"s-{i:02}", "Handles invoice data.") for i in range(30)]
    async with _loaded(_serving(*skills), limit=1) as tools:
        response: str = await _text(tools["search_skills"], query="invoice")

    assert len(response.splitlines()) == 20
    assert response.splitlines()[0] == (
        "- s-00: Handles invoice data. (server docs, URI skill://s-00/SKILL.md)"
    )


@pytest.mark.asyncio
async def test_search_answers_no_match_in_words() -> None:
    async with _loaded(_serving(_described("a", "Alpha"), _described("b", "B.")), limit=1) as tools:
        assert await _text(tools["search_skills"], query="zebra") == "No skill matches."


@pytest.mark.asyncio
async def test_search_requires_every_token_in_the_name_or_the_description() -> None:
    server = _serving(
        _described("pdf-forms", "Fill PDF forms"),
        _described("invoices", "Create PDF invoices"),
    )
    async with _loaded(server, limit=1) as tools:
        only: str = await _text(tools["search_skills"], query="PDF invoice")
        ordered: str = await _text(tools["search_skills"], query="PDF")
        folded: str = await _text(tools["search_skills"], query="  fILL   pdf ")

    assert only.splitlines() == [
        "- invoices: Create PDF invoices (server docs, URI skill://invoices/SKILL.md)"
    ]
    assert [line.split(":")[0] for line in ordered.splitlines()] == ["- pdf-forms", "- invoices"]
    assert [line.split(":")[0] for line in folded.splitlines()] == ["- pdf-forms"]


@pytest.mark.asyncio
async def test_search_orders_equal_matches_by_name_server_and_uri() -> None:
    one = _serving(_described("zeta", "Common."), _described("alpha", "Common."))
    two = _serving(_described("alpha", "Common."))
    async with _wrapped({"s2": two, "s1": one}) as clients:
        tools = _named(await MCPSkillsClient.tools(*clients, skills_limit=1).load())
        response: str = await _text(tools["search_skills"], query="common")

    assert [line.split(":")[0] for line in response.splitlines()] == [
        "- s1_alpha",
        "- s2_alpha",
        "- zeta",
    ]


@pytest.mark.asyncio
async def test_search_with_a_blank_query_asks_for_one() -> None:
    async with _loaded(_serving(_described("a", "Alpha"), _described("b", "B.")), limit=1) as tools:
        message: str = await _failed(tools["search_skills"], query="   ")

    assert "query" in message


# --- FR-62: activation registry ---


@pytest.mark.asyncio
async def test_activation_lasts_across_loads_of_the_provider() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"g.md": b"g"})], files=dict(_files("a", {"g.md": b"g"})))
    )
    async with _wrapped({"docs": server}) as (docs,):
        provider: ToolsProvider = MCPSkillsClient.tools(docs)
        await _text(_named(await provider.load())["read_skill"], server="docs", uri=_A)
        again = _named(await provider.load())
        response: str = await _text(
            again["read_skill_resource"], server="docs", uri="skill://a/g.md"
        )

    assert response == "g"


@pytest.mark.asyncio
async def test_providers_never_share_activations() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"g.md": b"g"})], files=dict(_files("a", {"g.md": b"g"})))
    )
    async with _wrapped({"docs": server}) as (docs,):
        first = _named(await MCPSkillsClient.tools(docs).load())
        second = _named(await MCPSkillsClient.tools(docs).load())
        await _text(first["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            second["read_skill_resource"], server="docs", uri="skill://a/g.md"
        )
        assert await _text(first["read_skill_resource"], server="docs", uri="skill://a/g.md") == "g"

    assert "read_skill" in message


@pytest.mark.asyncio
async def test_activation_verifies_against_its_entry_until_read_skill_again() -> None:
    data = _Skills(listing=[_entry("a", {"a.md": b"v1"})], files=dict(_files("a", {"a.md": b"v1"})))
    async with _loaded(_Server(data)) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        # the server now lists and serves another file, the cache is already expired
        data.listing = [_entry("a", {"a.md": b"v2"})]
        data.files = dict(_files("a", {"a.md": b"v2"}))
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/a.md"
        )
        await _text(tools["read_skill"], server="docs", uri=_A)
        response: str = await _text(
            tools["read_skill_resource"], server="docs", uri="skill://a/a.md"
        )

    assert "digest verification failed" in message
    assert response == "v2"


@pytest.mark.asyncio
async def test_a_failed_read_skill_keeps_the_activation() -> None:
    data = _Skills(listing=[_entry("a", {"g.md": b"g"})], files=dict(_files("a", {"g.md": b"g"})))
    async with _loaded(_Server(data)) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        entries = data.listing
        data.listing = []  # the server stops serving the skill
        await _failed(tools["read_skill"], server="docs", uri=_A)
        data.listing = entries
        response: str = await _text(
            tools["read_skill_resource"], server="docs", uri="skill://a/g.md"
        )

    assert response == "g"


# --- FR-54: concurrent use ---


@pytest.mark.asyncio
async def test_concurrent_tool_calls_give_the_results_of_single_calls() -> None:
    server = _Server(
        _Skills(
            listing=[_entry("a", {"g.md": b"guide"})],
            files=dict(_files("a", {"g.md": b"guide"})),
        )
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        responses = await asyncio.gather(
            *(
                _text(tools["read_skill_resource"], server="docs", uri="skill://a/g.md")
                for _ in range(2)
            )
        )

    assert responses == ["guide", "guide"]


# --- FR-65, FR-39: clients skipped by the tools ---


@pytest.mark.asyncio
async def test_client_failing_to_list_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Failing(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method == "skills/list":
                return _Fail(-32603)

            return await super().__call__(method, params)

    caplog.set_level(logging.WARNING)
    async with _wrapped({"a": _Server(Failing()), "b": _serving(_described("only", "Only."))}) as (
        a,
        b,
    ):
        tools = _named(await MCPSkillsClient.tools(a, b).load())
        message: str = await _failed(tools["read_skill"], server="a", uri="skill://x/SKILL.md")

    description: str | None = tools["read_skill"].description
    assert description is not None
    assert "- only:" in description
    assert "(server a," not in description
    skipped: list[str] = _warnings(caplog, "skipped client")
    assert len(skipped) == 1
    assert "client a" in skipped[0]
    assert "MCPProtocolError" in skipped[0]
    assert "`a`" in message
    assert "skill://x/SKILL.md" in message


@pytest.mark.asyncio
async def test_client_listing_fresh_cursors_is_skipped_at_its_deadline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Endless(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method == "skills/list":
                return {"skills": [], "nextCursor": str(int(params.get("cursor", 0)) + 1)}

            return await super().__call__(method, params)

    caplog.set_level(logging.WARNING)
    async with _wrapped(
        {"a": _Server(Endless()), "b": _serving(_described("only", "Only."))},
        request_timeout=0.3,
    ) as (a, b):
        # bounded, a listing without the deadline would page forever
        tools = _named(await asyncio.wait_for(MCPSkillsClient.tools(a, b).load(), 5.0))

    description: str | None = tools["read_skill"].description
    assert description is not None
    assert "- only:" in description
    skipped: list[str] = _warnings(caplog, "skipped client")
    assert len(skipped) == 1
    assert "client a" in skipped[0]
    assert "MCPTimeout" in skipped[0]


@pytest.mark.asyncio
async def test_search_skips_a_failing_client_on_every_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Failing(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            return _Fail(-32603)

    caplog.set_level(logging.WARNING)
    many = _serving(*(_described(f"s-{i}", "Some skill.") for i in range(3)))
    async with _wrapped({"a": _Server(Failing()), "b": many}) as (a, b):
        tools = _named(await MCPSkillsClient.tools(a, b, skills_limit=1).load())
        response: str = await _text(tools["search_skills"], query="some")

    assert len(response.splitlines()) == 3
    assert len(_warnings(caplog, "skipped client")) == 2


# --- FR-67, FR-69: dynamic skills ---


@pytest.mark.asyncio
async def test_dynamic_reads_are_counted_per_activation() -> None:
    server = _dynamic_server(
        {
            "skill://a/one": b"1" * 16_000_000,
            "skill://a/two": b"2" * 777_217,
            "skill://a/small": b"s" * 1000,
        }
    )
    async with _loaded(server) as tools:
        read, resource = tools["read_skill"], tools["read_skill_resource"]
        await _text(read, server="docs", uri=_A)
        assert len(await _text(resource, server="docs", uri="skill://a/one")) == 16_000_000
        message: str = await _failed(resource, server="docs", uri="skill://a/two")
        # a failed read adds its bytes as well, so the count stays above the limit
        assert "size verification failed" in await _failed(
            resource, server="docs", uri="skill://a/small"
        )
        await _text(read, server="docs", uri=_A)
        assert len(await _text(resource, server="docs", uri="skill://a/small")) == 1000

    assert "skill://a/two" in message
    assert "size verification failed" in message
    assert "2" * 100 not in message


@pytest.mark.asyncio
async def test_dynamic_reads_up_to_the_limit_succeed() -> None:
    server = _dynamic_server({"skill://a/one": b"1" * (_LIMIT - 1000)})
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        content: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/one")

    assert len(content) == _LIMIT - 1000


@pytest.mark.asyncio
async def test_concurrent_dynamic_reads_are_counted_together() -> None:
    server = _dynamic_server({"skill://a/one": b"1" * 9_000_000, "skill://a/two": b"2" * 9_000_000})
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        results = await asyncio.gather(
            _chunks(tools["read_skill_resource"], server="docs", uri="skill://a/one"),
            _chunks(tools["read_skill_resource"], server="docs", uri="skill://a/two"),
            return_exceptions=True,
        )

    assert sum(isinstance(result, ToolError) for result in results) == 1


@pytest.mark.asyncio
async def test_providers_count_their_dynamic_reads_apart() -> None:
    server = _dynamic_server({"skill://a/one": b"1" * 16_000_000, "skill://a/two": b"2" * 800_000})
    async with _wrapped({"docs": server}) as (docs,):
        first = _named(await MCPSkillsClient.tools(docs).load())
        second = _named(await MCPSkillsClient.tools(docs).load())
        for tools in (first, second):
            await _text(tools["read_skill"], server="docs", uri=_A)

        await _text(first["read_skill_resource"], server="docs", uri="skill://a/one")
        await _failed(first["read_skill_resource"], server="docs", uri="skill://a/two")
        assert len(await _text(second["read_skill_resource"], server="docs", uri="skill://a/two"))


@pytest.mark.asyncio
async def test_a_listed_skill_is_not_counted() -> None:
    big: bytes = b"b" * 9_000_000
    server = _Server(
        _Skills(
            listing=[_entry("a", {"one": big, "two": big})],
            files=dict(_files("a", {"one": big, "two": big})),
        )
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        for path in ("one", "two"):
            assert len(
                await _text(tools["read_skill_resource"], server="docs", uri=f"skill://a/{path}")
            ) == len(big)


def _directory_server(*, directory_read: bool, answers: Mapping[str, bytes] = {}) -> _Server:
    data = _Skills(
        listing=[_dynamic("a")],
        files={"skill://a/SKILL.md": _padded("a", 1000), **answers},
        directories={
            "skill://a/t": [
                [
                    {"uri": "skill://a/t/x.md", "name": "x.md", "mimeType": "text/markdown"},
                    {"uri": "skill://a/t/u", "name": "u", "mimeType": "inode/directory"},
                ]
            ]
        },
    )
    return _Server(data, settings={"directoryRead": True} if directory_read else {})


@pytest.mark.asyncio
async def test_dynamic_directory_is_read_after_the_file_read_is_refused() -> None:
    server = _directory_server(directory_read=True, answers={"skill://a/t/x.md": b"x"})
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        listing: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/t")
        file: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/t/x.md")

    assert "- skill://a/t/x.md (text/markdown)" in listing
    assert "- skill://a/t/u (inode/directory)" in listing
    reads: list[str] = [params["uri"] for params in server.sent("resources/read")]
    assert reads == [_A, "skill://a/t", "skill://a/t/x.md"]
    assert server.sent("resources/directory/read") == [{"uri": "skill://a/t"}]
    assert file == "x"


@pytest.mark.asyncio
async def test_dynamic_missing_uri_is_missing_when_the_directory_read_is_refused_too() -> None:
    server = _directory_server(directory_read=True)
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(
            tools["read_skill_resource"], server="docs", uri="skill://a/missing"
        )

    assert "skill://a/missing" in message
    assert "missing" in message
    assert len(server.sent("resources/directory/read")) == 1


@pytest.mark.asyncio
async def test_dynamic_missing_uri_on_a_server_without_directory_reads_is_missing() -> None:
    server = _directory_server(directory_read=False)
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        message: str = await _failed(tools["read_skill_resource"], server="docs", uri="skill://a/t")

    assert "missing" in message
    assert not server.sent("resources/directory/read")


@pytest.mark.asyncio
async def test_directory_listing_adds_nothing_to_the_read_count() -> None:
    server = _directory_server(
        directory_read=True, answers={"skill://a/one": b"1" * (_LIMIT - 1000)}
    )
    async with _loaded(server) as tools:
        await _text(tools["read_skill"], server="docs", uri=_A)
        await _text(tools["read_skill_resource"], server="docs", uri="skill://a/t")
        # exactly the limit with the SKILL.md of 1,000 bytes: a counted listing would exceed it
        content: str = await _text(tools["read_skill_resource"], server="docs", uri="skill://a/one")

    assert len(content) == _LIMIT - 1000


# --- FR-42, NFR-2, NFR-3 ---


def test_only_the_skills_client_of_the_extension_is_exported_from_draive_mcp() -> None:
    wire_types: set[str] = {
        name
        for name, value in vars(skills_types).items()
        if inspect.isclass(value) and value.__module__ == skills_types.__name__
    } | {"MCP_SKILLS_EXTENSION"}
    assert "MCPSkillsClient" in draive.mcp.__all__
    assert wire_types.isdisjoint(draive.mcp.__all__)


def test_tools_is_a_static_method() -> None:
    assert isinstance(inspect.getattr_static(MCPSkillsClient, "tools"), staticmethod)
