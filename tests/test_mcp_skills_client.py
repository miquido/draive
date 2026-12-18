import asyncio
import json
import logging
import time
from base64 import b64encode
from collections.abc import AsyncIterator, Mapping, MutableSequence, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, ClassVar

import pytest
from haiway import ctx

from draive.mcp.client import MCPClient
from draive.mcp.extensions import MCPClientExtension
from draive.mcp.server import MCPServer
from draive.mcp.skills.client import (
    MCPSkillsClient,
    _Directory,
    _DirectoryUnavailable,
    _RemoteSkill,
)
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_PROTOCOL_VERSION,
    MCPException,
    MCPTimeout,
)
from draive.resources import ResourceContent
from draive.skills import (
    Skill,
    SkillLoadingFailed,
    SkillResourceMissing,
    SkillUnavailable,
    SkillVerificationFailed,
)
from draive.skills.types import (
    _FRONTMATTER_DEPTH,  # pyright: ignore[reportPrivateUsage]
    _FRONTMATTER_LIMIT,  # pyright: ignore[reportPrivateUsage]
    _UnaliasedLoader,  # pyright: ignore[reportPrivateUsage]
)
from tests._mcp_http import Message, Receive, Scope, Send, serve

_SKILLS = "io.modelcontextprotocol/skills"

# --- a scriptable skills server ---


@dataclass(frozen=True, slots=True)
class _Fail:
    """A JSON-RPC error answer."""

    code: int = -32602


@dataclass(frozen=True, slots=True)
class _Hang:
    """No answer, until the client disconnects."""


type _Answer = Mapping[str, Any] | _Fail | _Hang


def _digest(data: bytes) -> str:
    return f"sha256:{sha256(data).hexdigest()}"


def _skill_file(name: str, *extra: str, description: str | None = None) -> bytes:
    lines: str = "".join(f"{line}\n" for line in extra)
    text: str = description if description is not None else f"The {name} skill."
    return f"---\nname: {name}\ndescription: {text}\n{lines}---\nBody of {name}.\n".encode()


def _entry(
    name: str,
    files: Mapping[str, bytes] = {},
    *,
    skill_file: bytes | None = None,
    frontmatter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    contents: dict[str, bytes] = {"SKILL.md": skill_file or _skill_file(name), **files}
    return {
        "uri": f"skill://{name}/SKILL.md",
        "frontmatter": frontmatter or {"name": name, "description": f"The {name} skill."},
        "resources": [
            {"uri": f"skill://{name}/{path}", "digest": _digest(data), "size": len(data)}
            for path, data in contents.items()
        ],
    }


def _dynamic(name: str, *, frontmatter: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "uri": f"skill://{name}/SKILL.md",
        "frontmatter": frontmatter or {"name": name, "description": f"The {name} skill."},
        "resources": "dynamic",
    }


def _files(name: str, files: Mapping[str, bytes] = {}) -> dict[str, bytes]:
    return {
        f"skill://{name}/{path}": data
        for path, data in {"SKILL.md": _skill_file(name), **files}.items()
    }


def _alias_bomb() -> tuple[str, ...]:
    # each level holds two aliases of the one before: 2**28 strings once expanded (OQ-22)
    return (
        "l0: &l0 [a, a]",
        *(f"l{level}: &l{level} [*l{level - 1}, *l{level - 1}]" for level in range(1, 28)),
    )


@pytest.fixture
def composed_nodes(monkeypatch: pytest.MonkeyPatch) -> MutableSequence[None]:
    # one item for each node a frontmatter loader composes
    composed: MutableSequence[None] = []
    compose = _UnaliasedLoader.compose_node

    def counted(self: _UnaliasedLoader, parent: Any, index: Any) -> Any:
        composed.append(None)
        return compose(self, parent, index)

    monkeypatch.setattr(_UnaliasedLoader, "compose_node", counted)
    return composed


@dataclass(eq=False)
class _Skills:
    """Answers of the skills methods from data the test may change between calls."""

    listing: list[Mapping[str, Any]] = field(default_factory=list[Mapping[str, Any]])
    hidden: list[Mapping[str, Any]] = field(default_factory=list[Mapping[str, Any]])
    files: dict[str, bytes | _Answer] = field(default_factory=dict[str, bytes | _Answer])
    # pages of children by directory URI
    directories: dict[str, Sequence[Sequence[Mapping[str, Any]]]] = field(
        default_factory=dict[str, Sequence[Sequence[Mapping[str, Any]]]]
    )
    ttl_ms: int = 0
    # skills/list waits for it when set
    listing_gate: asyncio.Event | None = None

    async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
        match method:
            case "skills/list":
                if self.listing_gate is not None:
                    await self.listing_gate.wait()

                return {"skills": list(self.listing), "ttlMs": self.ttl_ms}

            case "skills/get":
                return self._got(params["uri"])

            case "resources/read":
                return _contents(params["uri"], self.files.get(params["uri"], _Fail()))

            case "resources/directory/read":
                return self._directory(params["uri"], int(params.get("cursor", "0")))

            case _:
                return _Fail(-32601)

    def _got(self, uri: str) -> _Answer:
        for entry in (*self.listing, *self.hidden):
            if entry["uri"] == uri:
                return {"skill": entry, "ttlMs": self.ttl_ms}

        return _Fail()

    def _directory(self, uri: str, index: int) -> _Answer:
        pages = self.directories.get(uri)
        if pages is None:
            return _Fail()

        page: dict[str, Any] = {"resources": list(pages[index])}
        if index + 1 < len(pages):
            page["nextCursor"] = str(index + 1)

        return page


def _contents(uri: str, data: bytes | _Answer) -> _Answer:
    if not isinstance(data, bytes):
        return data

    try:  # as draive's server: UTF-8 text, else blob
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": data.decode()}]}

    except UnicodeDecodeError:
        return {
            "contents": [
                {"uri": uri, "mimeType": "application/pdf", "blob": b64encode(data).decode()}
            ]
        }


class _Server:
    """An MCP server answering every request but ``server/discover`` from ``answering``,
    recording them; it declares the skills extension with ``settings`` unless ``None``."""

    def __init__(
        self,
        answering: _Skills,
        *,
        settings: Mapping[str, Any] | None = {},
    ) -> None:
        self.answering = answering
        self.settings = settings
        self.requests: MutableSequence[tuple[str, Mapping[str, Any]]] = []

    def sent(self, method: str) -> list[Mapping[str, Any]]:
        return [
            {key: value for key, value in params.items() if key != "_meta"}
            for name, params in self.requests
            if name == method
        ]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body: bytes = b""
        while True:
            message: Message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        request: Mapping[str, Any] = json.loads(body)
        method: str = request["method"]
        params: Mapping[str, Any] = request.get("params", {})
        self.requests.append((method, params))
        reply: Mapping[str, Any]
        if method == "server/discover":
            reply = {
                "result": {
                    "supportedVersions": [MCP_PROTOCOL_VERSION],
                    "capabilities": {
                        "resources": {},
                        "extensions": {} if self.settings is None else {_SKILLS: self.settings},
                    },
                }
            }

        else:
            match await self.answering(method, params):
                case _Hang():
                    while (await receive())["type"] != "http.disconnect":
                        pass

                    return

                case _Fail(code=code):
                    reply = {"error": {"code": code, "message": "Failed"}}

                case result:
                    reply = {"result": {"resultType": "complete", **result}}

        encoded: bytes = json.dumps({"jsonrpc": "2.0", "id": request["id"], **reply}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(encoded)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": encoded})


@asynccontextmanager
async def _entered(
    server: _Server,
    *,
    request_timeout: float = 5.0,
) -> AsyncIterator[MCPClient]:
    async with serve(server) as url:
        client = MCPClient.streamable_http(
            "docs",
            url=f"{url}/mcp",
            extensions=(MCPSkillsClient,),
            request_timeout=request_timeout,
        )
        async with ctx.scope("test"), client:
            yield client


@asynccontextmanager
async def _client(
    server: _Server,
    *,
    request_timeout: float = 5.0,
) -> AsyncIterator[MCPSkillsClient]:
    async with _entered(server, request_timeout=request_timeout) as client:
        yield MCPSkillsClient(client)


class _OtherClient:
    __MCP_CLIENT_EXTENSION__: ClassVar[MCPClientExtension] = MCPClientExtension(
        identifier="x.example/other",
        settings={},
        unsupported="core",
        result_types={},
    )


# --- FR-66: the wrapper over a client without the extension ---


def test_wrapper_over_a_client_without_the_extension_is_refused() -> None:
    with pytest.raises(ValueError):
        MCPSkillsClient(MCPClient.streamable_http(url="http://127.0.0.1:1/mcp"))

    with pytest.raises(ValueError):
        MCPSkillsClient(
            MCPClient.streamable_http(url="http://127.0.0.1:1/mcp", extensions=(_OtherClient,))
        )


@pytest.mark.asyncio
async def test_wrapper_is_built_before_and_after_entering() -> None:
    server = _Server(_Skills(listing=[_entry("a")]))
    async with serve(server) as url:
        client = MCPClient.streamable_http(
            url=f"{url}/mcp", extensions=(MCPSkillsClient, _OtherClient)
        )
        before = MCPSkillsClient(client)
        async with ctx.scope("test"), client:
            after = MCPSkillsClient(client)
            assert [skill.name for skill in await before.skills()] == ["a"]
            assert [skill.name for skill in await after.skills()] == ["a"]

    assert [method for method, _ in server.requests] == [
        "server/discover",
        "skills/list",
        "skills/list",
    ]


# --- FR-20: declaration ---


@pytest.mark.asyncio
async def test_client_with_the_wrapper_declares_the_extension_in_every_request() -> None:
    server = _Server(_Skills(listing=[_entry("a")]))
    async with _client(server) as skills:
        await skills.skills()

    assert [params["_meta"][MCP_META_CLIENT_CAPABILITIES] for _, params in server.requests] == [
        {"extensions": {_SKILLS: {}}}
    ] * 2


@pytest.mark.asyncio
async def test_client_without_the_wrapper_declares_nothing() -> None:
    server = _Server(_Skills())
    async with serve(server) as url:
        client = MCPClient.streamable_http(url=f"{url}/mcp")
        async with ctx.scope("test"), client:
            await client.request("skills/list", {})

    assert [params["_meta"][MCP_META_CLIENT_CAPABILITIES] for _, params in server.requests] == [
        {}
    ] * 2


@pytest.mark.asyncio
async def test_client_stops_declaring_the_extension_a_server_lacks() -> None:
    server = _Server(_Skills(files=dict(_files("a"))), settings=None)
    async with _entered(server) as client:
        await client.request("resources/read", {"uri": "skill://a/SKILL.md"})

    assert [params["_meta"][MCP_META_CLIENT_CAPABILITIES] for _, params in server.requests] == [
        {"extensions": {_SKILLS: {}}},
        {},
    ]


# --- FR-21, FR-22: use only after the server's declaration ---


@pytest.mark.asyncio
async def test_server_not_declaring_the_extension_gets_no_request() -> None:
    server = _Server(_Skills(listing=[_entry("a")]), settings=None)
    async with _client(server) as skills:
        assert await skills.skills() == ()
        with pytest.raises(SkillUnavailable) as raised:
            await skills.skill("skill://a/SKILL.md")

    assert raised.value.reason == "unsupported"
    assert [method for method, _ in server.requests] == ["server/discover"]


@pytest.mark.asyncio
async def test_server_declaring_a_revision_counts_as_not_declaring() -> None:
    server = _Server(_Skills(listing=[_entry("a")]), settings={"revision": "2"})
    async with _client(server) as skills:
        assert await skills.skills() == ()

    assert [method for method, _ in server.requests] == ["server/discover"]


@pytest.mark.asyncio
async def test_cached_listing_is_not_used_after_the_client_exits() -> None:
    server = _Server(_Skills(listing=[_entry("a")], ttl_ms=60_000))
    async with _client(server) as skills:
        await skills.skills()

    with pytest.raises(MCPException):
        await skills.skills()

    with pytest.raises(MCPException):
        await skills.skill("skill://a/SKILL.md")


# --- FR-23: listing ---


@pytest.mark.asyncio
async def test_listing_follows_cursors() -> None:
    first, second = _entry("a"), _entry("b")

    class Paged(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if params.get("cursor") == "c":
                return {"skills": [second]}

            return {"skills": [first], "nextCursor": "c"}

    server = _Server(Paged())
    async with _client(server) as skills:
        listed = await skills.skills()

    assert [skill.name for skill in listed] == ["a", "b"]
    assert server.sent("skills/list") == [{}, {"cursor": "c"}]


@pytest.mark.asyncio
async def test_listing_stops_at_a_repeated_cursor() -> None:
    class Cycling(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            return {"skills": [_entry("a")], "nextCursor": "c"}

    server = _Server(Cycling())
    async with _client(server) as skills:
        listed = await skills.skills()

    assert len(listed) == 2
    assert server.sent("skills/list") == [{}, {"cursor": "c"}]


@pytest.mark.asyncio
async def test_listing_of_fresh_cursors_times_out_at_one_deadline() -> None:
    class Endless(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            return {"skills": [_entry("a")], "nextCursor": str(int(params.get("cursor", 0)) + 1)}

    server = _Server(Endless())
    async with _client(server, request_timeout=0.3) as skills:
        with pytest.raises(MCPTimeout) as raised:
            # bounded, a listing without the deadline would page forever and fail as the
            # wait does, with no MCPTimeout
            await asyncio.wait_for(skills.skills(), 5.0)

    assert raised.value.method == "skills/list"
    assert raised.value.timeout == 0.3
    assert len(server.sent("skills/list")) > 1


@pytest.mark.asyncio
async def test_listed_skill_carries_its_identity_and_frontmatter_metadata() -> None:
    entry = _entry(
        "a",
        frontmatter={
            "name": "a",
            "description": "The a skill.",
            "license": "MIT",
            "metadata": {"owner": "docs", "level": 3},
            "allowed-tools": "Bash",
        },
    )
    async with _client(_Server(_Skills(listing=[entry]))) as skills:
        (skill,) = await skills.skills()

    assert skill.name == "a"
    assert skill.description == "The a skill."
    assert skill.resources != "dynamic"
    assert set(skill.resources) == {"SKILL.md"}
    assert skill.meta["mcp_server"] == "docs"
    assert skill.meta["skill_uri"] == "skill://a/SKILL.md"
    assert skill.meta["license"] == "MIT"
    assert skill.meta["owner"] == "docs"
    assert skill.meta["allowed-tools"] == "Bash"
    assert "level" not in skill.meta


# --- FR-24: caching skills results ---


@pytest.mark.asyncio
async def test_listing_is_reused_within_its_ttl() -> None:
    server = _Server(_Skills(listing=[_entry("a")], ttl_ms=60_000))
    async with _client(server) as skills:
        await skills.skills()
        await skills.skills()
        skill = await skills.skill("skill://a/SKILL.md")

    assert skill.name == "a"
    assert [method for method, _ in server.requests] == ["server/discover", "skills/list"]


@pytest.mark.asyncio
async def test_get_result_is_reused_within_its_ttl() -> None:
    server = _Server(_Skills(hidden=[_entry("a")], ttl_ms=60_000))
    async with _client(server) as skills:
        first = await skills.skill("skill://a/SKILL.md")
        second = await skills.skill("skill://a/SKILL.md")

    assert first is second
    assert len(server.sent("skills/get")) == 1


@pytest.mark.asyncio
async def test_results_without_ttl_are_never_reused() -> None:
    server = _Server(_Skills(listing=[_entry("a")]))
    async with _client(server) as skills:
        await skills.skills()
        await skills.skills()
        await skills.skill("skill://a/SKILL.md")
        await skills.skill("skill://a/SKILL.md")

    assert len(server.sent("skills/list")) == 2
    assert len(server.sent("skills/get")) == 2


@pytest.mark.asyncio
async def test_listing_is_reused_only_until_its_ttl_passes() -> None:
    server = _Server(_Skills(listing=[_entry("a")], ttl_ms=50))
    async with _client(server) as skills:
        await skills.skills()
        await asyncio.sleep(0.1)
        await skills.skills()

    assert len(server.sent("skills/list")) == 2


@pytest.mark.asyncio
async def test_listing_lifetime_counts_each_page_from_its_receipt() -> None:
    class Paged(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if params.get("cursor") == "c":
                await asyncio.sleep(1.0)
                return {"skills": [_entry("b")], "ttlMs": 60_000}

            return {"skills": [_entry("a")], "nextCursor": "c", "ttlMs": 2_000}

    server = _Server(Paged())
    async with _client(server) as skills:
        await skills.skills()
        await skills.skills()  # within 2 s of the first page, 1 s after it
        await asyncio.sleep(1.5)
        # past 2 s of the first page by 0.5 s, though within 2 s of the listing's end
        await skills.skills()

    assert server.sent("skills/list") == [{}, {"cursor": "c"}, {}, {"cursor": "c"}]


# --- FR-43: loading by URI ---


@pytest.mark.asyncio
async def test_unlisted_skill_is_loaded_by_uri() -> None:
    server = _Server(_Skills(hidden=[_entry("hidden")]))
    async with _client(server) as skills:
        assert await skills.skills() == ()
        skill = await skills.skill("skill://hidden/SKILL.md")

    assert skill.name == "hidden"
    assert server.sent("skills/get") == [{"uri": "skill://hidden/SKILL.md"}]


@pytest.mark.asyncio
async def test_skill_the_server_does_not_serve_is_unavailable() -> None:
    async with _client(_Server(_Skills())) as skills:
        with pytest.raises(SkillUnavailable) as raised:
            await skills.skill("skill://nope/SKILL.md")

    assert raised.value.reason == "not_served"


@pytest.mark.asyncio
async def test_get_answering_another_skill_is_invalid() -> None:
    class Other(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            return {"skill": _entry("b")}

    async with _client(_Server(Other())) as skills:
        with pytest.raises(SkillUnavailable) as raised:
            await skills.skill("skill://a/SKILL.md")

    assert raised.value.reason == "invalid"


# --- FR-52: invalid entries ---


@pytest.mark.asyncio
async def test_invalid_entry_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    invalid = {**_entry("b"), "resources": 5}
    async with _client(_Server(_Skills(listing=[_entry("a"), invalid]))) as skills:
        listed = await skills.skills()

    assert [skill.name for skill in listed] == ["a"]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "skipped the invalid skill entry" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "docs" in warnings[0]
    assert "skill://b/SKILL.md" in warnings[0]


@pytest.mark.parametrize(
    "invalid",
    [
        {
            **_entry("b"),
            "resources": [{"uri": "skill://other/x.md", "digest": _digest(b""), "size": 0}],
        },
        {
            **_entry("b"),
            "resources": [
                *_entry("b")["resources"],
                {"uri": "skill://b/../x.md", "digest": _digest(b""), "size": 0},
            ],
        },
        {
            **_entry("b"),
            "resources": [
                *_entry("b")["resources"],
                {"uri": "skill://b/x//y.md", "digest": _digest(b""), "size": 0},
            ],
        },
        {
            **_entry("b"),
            "resources": [
                *_entry("b")["resources"],
                {"uri": "skill://b/x.md", "digest": "sha256:XYZ", "size": 0},
            ],
        },
        {
            **_entry("b"),
            "resources": [
                *_entry("b")["resources"],
                {"uri": "skill://b/x.md", "digest": _digest(b""), "size": -1},
            ],
        },
        {**_entry("b"), "frontmatter": {"name": "b"}},
        {"uri": "skill://b/SKILL.md", "frontmatter": {"name": "b", "description": "B"}},
        "skill://b/SKILL.md",
        {**_entry("b"), "uri": "skill://b/README.md"},
    ],
)
@pytest.mark.asyncio
async def test_invalid_entries_are_skipped_and_unavailable_by_uri(invalid: Any) -> None:
    class Invalid(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            match method:
                case "skills/list":
                    return {"skills": [invalid, _entry("a")]}

                case _:
                    return {"skill": invalid}

    async with _client(_Server(Invalid())) as skills:
        assert [skill.name for skill in await skills.skills()] == ["a"]
        with pytest.raises(SkillUnavailable) as raised:
            await skills.skill("skill://b/SKILL.md")

    assert raised.value.reason == "invalid"


def _rooted(root: str, *files: str) -> dict[str, Any]:
    # an entry of skill b at `root`, listing its SKILL.md and `files` below the root
    return {
        "uri": f"{root}/SKILL.md",
        "frontmatter": {"name": "b", "description": "The b skill."},
        "resources": [
            {"uri": f"{root}/{path}", "digest": _digest(b""), "size": 0}
            for path in ("SKILL.md", *files)
        ],
    }


@pytest.mark.parametrize(
    "invalid",
    [
        {**_entry("b"), "frontmatter": {"name": "b\n- forged: x", "description": "B"}},
        {**_entry("b"), "frontmatter": {"name": "Skill_B", "description": "B"}},
        {**_entry("b"), "frontmatter": {"name": "b", "description": "x" * 1025}},
        {**_entry("b"), "frontmatter": {"name": "b", "description": ""}},
        _rooted("skill://b\n- forged"),
        _rooted("skill://b\x9b"),
        _rooted("skill://b", "x\x7f.md"),
        _rooted("skill://b", "x\x85.md"),
        {**_dynamic("b"), "uri": "skill://b\r/SKILL.md"},
        {**_entry("b"), "frontmatter": {"name": "b", "description": "B\x1b[2J"}},
        {**_entry("b"), "frontmatter": {"name": "b", "description": "B\x9b\n"}},
        _rooted("skill://b\u2028- forged"),
        _rooted("skill://b", "x\u2029.md"),
        _rooted("skill://b", "x\u202e.md"),
        {**_dynamic("b"), "uri": "skill://b\u2066/SKILL.md"},
        _rooted("skill://b x"),
        _rooted("skill://b", "x\u00a0.md"),
        _rooted("skill://b", "x\u3000.md"),
    ],
)
@pytest.mark.asyncio
async def test_entries_breaking_the_name_description_or_uri_rules_are_skipped(
    invalid: Mapping[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Invalid(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            match method:
                case "skills/list":
                    return {"skills": [_entry("a"), invalid, _entry("c")]}

                case _:
                    return {"skill": invalid}

    caplog.set_level(logging.WARNING)
    async with _client(_Server(Invalid())) as skills:
        assert [skill.name for skill in await skills.skills()] == ["a", "c"]
        with pytest.raises(SkillUnavailable) as raised:
            await skills.skill(invalid["uri"])

    assert raised.value.reason == "invalid"
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "skipped the invalid skill entry" in record.getMessage()
    ]
    assert len(warnings) == 2  # the listing and the get
    assert all("\n" not in warning and "\x7f" not in warning for warning in warnings)


@pytest.mark.asyncio
async def test_descriptions_with_whitespace_controls_are_accepted() -> None:
    # a folded YAML description ends in a line break, the catalog collapses whitespace
    listing = [
        {**_entry("a"), "frontmatter": {"name": "a", "description": "The a skill.\n"}},
        {**_entry("b"), "frontmatter": {"name": "b", "description": "The\tb\r\nskill.\x85"}},
    ]
    async with _client(_Server(_Skills(listing=listing))) as skills:
        listed = await skills.skills()

    assert [(skill.name, skill.description) for skill in listed] == [
        ("a", "The a skill.\n"),
        ("b", "The\tb\r\nskill.\x85"),
    ]


# --- FR-29: size limits ---


@pytest.mark.asyncio
async def test_entry_beyond_the_limits_is_accepted() -> None:
    size: int = 20 * 1_048_576 // 600 + 1
    entry = _entry("big")
    entry["resources"] = [
        *entry["resources"],
        *(
            {"uri": f"skill://big/f{index}.bin", "digest": _digest(b""), "size": size}
            for index in range(599)
        ),
    ]
    async with _client(_Server(_Skills(listing=[entry]))) as skills:
        (skill,) = await skills.skills()

    assert skill.resources != "dynamic"
    assert len(skill.resources) == 600


# --- FR-25: no retrieval ahead of need ---


@pytest.mark.asyncio
async def test_listing_and_getting_read_no_file() -> None:
    data = _Skills(listing=[_entry("a"), _entry("b"), _entry("c")])
    server = _Server(data)
    async with _client(server) as skills:
        await skills.skills()
        await skills.skill("skill://b/SKILL.md")
        await skills.skill("skill://c/SKILL.md")

    assert not server.sent("resources/read")
    assert not server.sent("resources/directory/read")


# --- FR-26, FR-55, FR-54: digest and size verification, verified files ---


def _served_files(
    name: str,
    files: Mapping[str, bytes],
    *,
    served: Mapping[str, bytes] | None = None,
    ttl_ms: int = 0,
) -> _Server:
    # the entry promises `files`, the server answers `served` instead where given
    return _Server(
        _Skills(
            listing=[_entry(name, files)],
            files=dict(_files(name, {**files, **(served or {})})),
            ttl_ms=ttl_ms,
        )
    )


@pytest.mark.asyncio
async def test_listed_file_is_returned_verified() -> None:
    server = _served_files("a", {"a.md": b"hello"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        content = await skill.resource("a.md")

    assert content.to_bytes() == b"hello"
    assert server.sent("resources/read") == [{"uri": "skill://a/a.md"}]


@pytest.mark.asyncio
async def test_digest_mismatch_fails_verification() -> None:
    server = _served_files("a", {"a.md": b"hello"}, served={"a.md": b"hellp"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("a.md")

    assert raised.value.reason == "digest"


@pytest.mark.asyncio
async def test_length_mismatch_fails_size_verification() -> None:
    server = _served_files("a", {"a.md": b"hello"}, served={"a.md": b"hello!"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("a.md")

    assert raised.value.reason == "size"


@pytest.mark.asyncio
async def test_blob_is_verified_by_its_decoded_bytes() -> None:
    server = _served_files("a", {"a.md": b"hello"})
    server.answering.files["skill://a/a.md"] = {
        "contents": [{"uri": "skill://a/a.md", "blob": "aGVsbG8="}]
    }
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        content = await skill.resource("a.md")

    assert content.to_bytes() == b"hello"
    assert content.mime_type == "application/octet-stream"


@pytest.mark.asyncio
async def test_binary_file_round_trips_as_blob() -> None:
    data: bytes = b"\x00\xe9\xff"
    server = _served_files("a", {"doc.pdf": data})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        content = await skill.resource("doc.pdf")

    assert content.to_bytes() == data
    assert content.mime_type == "application/pdf"


@pytest.mark.parametrize(
    "answer",
    [
        {"contents": []},
        {
            "contents": [
                {"uri": "skill://a/a.md", "text": "a"},
                {"uri": "skill://a/a.md", "text": "a"},
            ]
        },
        {"contents": [{"uri": "skill://a/a.md", "blob": "not base64!"}]},
        # a lone surrogate has no UTF-8 encoding
        {"contents": [{"uri": "skill://a/a.md", "text": "\ud800"}]},
        {"nothing": True},
    ],
)
@pytest.mark.asyncio
async def test_invalid_read_result_fails_loading(answer: Mapping[str, Any]) -> None:
    server = _served_files("a", {"a.md": b"a"})
    server.answering.files["skill://a/a.md"] = answer
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillLoadingFailed):
            await skill.resource("a.md")


@pytest.mark.asyncio
async def test_verified_file_is_read_once() -> None:
    server = _served_files("a", {"a.md": b"hello"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        await skill.resource("a.md")
        content = await skill.resource("a.md")
        # another skill of the same entry shares the cache of the wrapper
        (again,) = await skills.skills()
        await again.resource("a.md")

    assert content.to_bytes() == b"hello"
    assert len(server.sent("resources/read")) == 1


@pytest.mark.asyncio
async def test_failed_file_is_not_cached() -> None:
    server = _served_files("a", {"a.md": b"hello"}, served={"a.md": b"hellp"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        for _ in range(2):
            with pytest.raises(SkillVerificationFailed):
                await skill.resource("a.md")

    assert len(server.sent("resources/read")) == 2


@pytest.mark.asyncio
async def test_concurrent_reads_return_verified_content() -> None:
    server = _served_files("a", {"a.md": b"hello"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        first, second = await asyncio.gather(skill.resource("a.md"), skill.resource("a.md"))

    assert first.to_bytes() == second.to_bytes() == b"hello"


@pytest.mark.asyncio
async def test_concurrent_reads_of_a_failing_file_both_fail() -> None:
    server = _served_files("a", {"a.md": b"hello"}, served={"a.md": b"hellp"})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        results = await asyncio.gather(
            skill.resource("a.md"), skill.resource("a.md"), return_exceptions=True
        )

    assert all(isinstance(result, SkillVerificationFailed) for result in results)


# --- FR-27: frontmatter verification ---


@pytest.mark.asyncio
async def test_instructions_of_a_verified_skill_are_its_body() -> None:
    server = _served_files("a", {})
    async with _client(server) as skills:
        skill = await skills.skill("skill://a/SKILL.md")
        instructions = await skill.instructions()

    assert instructions == "Body of a."


@pytest.mark.asyncio
async def test_frontmatter_differing_from_the_entry_fails_verification() -> None:
    entry = _entry("a", skill_file=_skill_file("a", description="B"))
    entry["frontmatter"] = {"name": "a", "description": "A"}
    server = _Server(
        _Skills(listing=[entry], files={"skill://a/SKILL.md": _skill_file("a", description="B")})
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

    assert raised.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_extra_frontmatter_key_fails_verification_also_of_a_read() -> None:
    skill_file: bytes = _skill_file("a", "license: MIT")
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as instructions:
            await skill.instructions()

        with pytest.raises(SkillVerificationFailed) as read:
            await skill.resource("SKILL.md")

    assert instructions.value.reason == read.value.reason == "frontmatter"


@pytest.mark.parametrize(
    ("lines", "frontmatter"),
    [
        (("date: 2026-01-01",), {"date": "2026-01-01"}),
        (("count: 1",), {"count": 1.0}),
        (("tags: [a, b]", "flag: true"), {"tags": ["a", "b"], "flag": True}),
        (("nested: {x: null}",), {"nested": {"x": None}}),
    ],
)
@pytest.mark.asyncio
async def test_equal_frontmatter_values_pass_verification(
    lines: tuple[str, ...], frontmatter: Mapping[str, Any]
) -> None:
    skill_file: bytes = _skill_file("a", *lines)
    entry = _entry("a", skill_file=skill_file)
    entry["frontmatter"] = {"name": "a", "description": "The a skill.", **frontmatter}
    server = _Server(_Skills(listing=[entry], files={"skill://a/SKILL.md": skill_file}))
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        assert await skill.instructions() == "Body of a."


@pytest.mark.parametrize(
    ("lines", "frontmatter"),
    [
        (("flag: true",), {"flag": 1}),
        (("count: 1",), {"count": "1"}),
        (("tags: [a, b]",), {"tags": ["b", "a"]}),
        (("nested: {x: 1}",), {"nested": {"x": 1, "y": 2}}),
        (("value: null",), {"value": False}),
    ],
)
@pytest.mark.asyncio
async def test_unequal_frontmatter_values_fail_verification(
    lines: tuple[str, ...], frontmatter: Mapping[str, Any]
) -> None:
    skill_file: bytes = _skill_file("a", *lines)
    entry = _entry("a", skill_file=skill_file)
    entry["frontmatter"] = {"name": "a", "description": "The a skill.", **frontmatter}
    server = _Server(_Skills(listing=[entry], files={"skill://a/SKILL.md": skill_file}))
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("SKILL.md")

    assert raised.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_cached_skill_file_is_checked_against_each_entry_frontmatter() -> None:
    # two entries hold one SKILL.md by URI and digest, the second with another frontmatter
    skill_file: bytes = _skill_file("a")
    data = _Skills(listing=[_entry("a")], files={"skill://a/SKILL.md": skill_file})
    async with _client(_Server(data)) as skills:
        (first,) = await skills.skills()
        await first.instructions()
        changed = _entry("a")
        changed["frontmatter"] = {"name": "a", "description": "The a skill.", "extra": 1}
        data.listing = [changed]
        (second,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await second.resource("SKILL.md")

    assert raised.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_too_deeply_nested_frontmatter_fails_verification_and_refreshes() -> None:
    skill_file: bytes = _skill_file("a", "x: " + "[" * 5000 + "]" * 5000)
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
            ttl_ms=60_000,
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

        await skills.skills()

    assert raised.value.reason == "frontmatter"
    assert len(server.sent("skills/list")) == 2


@pytest.mark.asyncio
async def test_frontmatter_nested_deeply_within_the_limit_fails_verification_at_once(
    composed_nodes: MutableSequence[None],
) -> None:
    # flow lists 300 deep took PyYAML seconds within the size limit
    skill_file: bytes = _skill_file(
        "a", "x: [" + ("[" * 300 + "a," * 350 + "a" + "]" * 300 + ",") * 48 + "a]"
    )
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
            ttl_ms=60_000,
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

        await skills.skills()

    assert raised.value.reason == "frontmatter"
    # refused past the depth limit, unguarded PyYAML composes hundreds of nodes
    assert len(composed_nodes) <= 4 * _FRONTMATTER_DEPTH
    assert len(server.sent("skills/list")) == 2


@pytest.mark.asyncio
async def test_alias_bomb_frontmatter_fails_verification_at_once_and_refreshes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def constructed(self: _UnaliasedLoader, node: Any) -> Any:
        raise AssertionError("the frontmatter was constructed")

    # expanding the aliases never ends
    monkeypatch.setattr(_UnaliasedLoader, "construct_document", constructed)
    skill_file: bytes = _skill_file("a", *_alias_bomb())
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
            ttl_ms=60_000,
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

        await skills.skills()

    assert raised.value.reason == "frontmatter"
    assert len(server.sent("skills/list")) == 2


@pytest.mark.parametrize(
    ("lines", "frontmatter"),
    [
        (("x: &a 1",), {"x": 1}),
        (("x: &a [1]", "y: *a"), {"x": [1], "y": [1]}),
        (("x: &a {k: v}", "y: *a"), {"x": {"k": "v"}, "y": {"k": "v"}}),
    ],
)
@pytest.mark.asyncio
async def test_frontmatter_with_an_anchor_fails_verification_even_matching_the_entry(
    lines: tuple[str, ...], frontmatter: Mapping[str, Any]
) -> None:
    skill_file: bytes = _skill_file("a", *lines)
    entry = _entry("a", skill_file=skill_file)
    entry["frontmatter"] = {"name": "a", "description": "The a skill.", **frontmatter}
    server = _Server(_Skills(listing=[entry], files={"skill://a/SKILL.md": skill_file}))
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("SKILL.md")

    assert raised.value.reason == "frontmatter"


def _padded(size: int, pad: str = "p") -> tuple[bytes, dict[str, Any]]:
    # SKILL.md of skill a and its frontmatter, the text between its `---` lines holding
    # `pad` repeated up to at least `size` UTF-8 bytes, exactly `size` for one byte pads
    head: str = "name: a\ndescription: The a skill.\nx-pad: "
    padding: str = pad * -(-(size - len(head)) // len(pad.encode()))
    return (
        f"---\n{head}{padding}\n---\nBody of a.\n".encode(),
        {"name": "a", "description": "The a skill.", "x-pad": padding},
    )


@pytest.mark.parametrize("pad", ["p", "\u00e9"])
@pytest.mark.asyncio
async def test_frontmatter_over_the_limit_fails_verification_unparsed_and_refreshes(
    pad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def parsed(self: _UnaliasedLoader) -> Any:
        raise AssertionError("the frontmatter was parsed")

    monkeypatch.setattr(_UnaliasedLoader, "get_single_data", parsed)
    # one byte over the limit, or under it in characters but over it in bytes
    skill_file, frontmatter = _padded(_FRONTMATTER_LIMIT + 1, pad)
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file, frontmatter=frontmatter)],
            files={"skill://a/SKILL.md": skill_file},
            ttl_ms=60_000,
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

        await skills.skills()

    assert raised.value.reason == "frontmatter"
    assert len(server.sent("skills/list")) == 2


@pytest.mark.asyncio
async def test_frontmatter_at_the_limit_is_verified() -> None:
    skill_file, frontmatter = _padded(_FRONTMATTER_LIMIT)
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file, frontmatter=frontmatter)],
            files={"skill://a/SKILL.md": skill_file},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        instructions = await skill.instructions()

    assert instructions == "Body of a."


# --- FR-39: observability ---


@pytest.mark.asyncio
async def test_verification_failure_is_logged_without_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret: bytes = b"secret-content-0123"
    server = _served_files("a", {"a.md": b"x" * len(secret)}, served={"a.md": secret})
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed):
            await skill.resource("a.md")

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "verification" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "docs" in warnings[0]
    assert "skill://a/SKILL.md" in warnings[0]
    assert "digest" in warnings[0]
    assert secret.decode() not in caplog.text


# --- FR-28: dynamic skills ---


@pytest.mark.asyncio
async def test_dynamic_skill_reads_any_path_unverified() -> None:
    server = _Server(
        _Skills(
            listing=[_dynamic("d")],
            files={"skill://d/SKILL.md": _skill_file("d"), "skill://d/x/y.md": b"generated"},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        content = await skill.resource("x/y.md")
        instructions = await skill.instructions()

    assert skill.resources == "dynamic"
    assert content.to_bytes() == b"generated"
    assert instructions == "Body of d."
    assert server.sent("resources/read")[0] == {"uri": "skill://d/x/y.md"}


@pytest.mark.asyncio
async def test_dynamic_skill_reads_are_not_limited() -> None:
    chunk: bytes = b"x" * 8_388_609
    server = _Server(
        _Skills(
            listing=[_dynamic("d")],
            files={"skill://d/a.md": chunk, "skill://d/b.md": chunk},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        first = await skill.resource("a.md")
        second = await skill.resource("b.md")

    assert len(first.to_bytes()) + len(second.to_bytes()) == 16_777_218


@pytest.mark.asyncio
async def test_dynamic_skill_frontmatter_mismatch_fails_verification() -> None:
    server = _Server(
        _Skills(
            listing=[_dynamic("d", frontmatter={"name": "d", "description": "Other."})],
            files={"skill://d/SKILL.md": _skill_file("d")},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.instructions()

    assert raised.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_dynamic_skill_files_are_not_cached() -> None:
    server = _Server(_Skills(listing=[_dynamic("d")], files={"skill://d/a.md": b"a"}))
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        await skill.resource("a.md")
        await skill.resource("a.md")

    assert len(server.sent("resources/read")) == 2


# --- FR-34: failures ---


@pytest.mark.asyncio
async def test_read_timing_out_fails_loading() -> None:
    server = _served_files("a", {"a.md": b"a"})
    server.answering.files["skill://a/a.md"] = _Hang()
    async with _client(server, request_timeout=0.3) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillLoadingFailed) as raised:
            await skill.resource("a.md")

    assert isinstance(raised.value.__cause__, MCPTimeout)


@pytest.mark.asyncio
async def test_read_answered_invalid_params_is_a_missing_file() -> None:
    server = _served_files("a", {"a.md": b"a"})
    del server.answering.files["skill://a/a.md"]
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillResourceMissing) as raised:
            await skill.resource("a.md")

    assert raised.value.path == "a.md"


@pytest.mark.asyncio
async def test_read_answered_another_error_fails_loading() -> None:
    server = _served_files("a", {"a.md": b"a"})
    server.answering.files["skill://a/a.md"] = _Fail(-32603)
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillLoadingFailed):
            await skill.resource("a.md")


# --- FR-44, FR-45: reads restricted to the manifest, refresh ---


@pytest.mark.asyncio
async def test_unlisted_path_fails_verification_without_a_request() -> None:
    server = _served_files("a", {"b.md": b"b"})
    server.answering.files["skill://a/c.md"] = b"c"
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("c.md")

    assert raised.value.reason == "unlisted"
    assert not server.sent("resources/read")


@pytest.mark.asyncio
async def test_verification_failure_refreshes_listing_and_entry_without_retry() -> None:
    server = _served_files("a", {"a.md": b"hello"}, served={"a.md": b"hellp"}, ttl_ms=60_000)
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        await skills.skill("skill://a/SKILL.md")  # from the listing
        with pytest.raises(SkillVerificationFailed):
            await skill.resource("a.md")

        await skills.skill("skill://a/SKILL.md")
        await skills.skills()

    assert [method for method, _ in server.requests] == [
        "server/discover",
        "skills/list",
        "resources/read",
        "skills/get",
        "skills/list",
    ]


@pytest.mark.asyncio
async def test_unlisted_read_refreshes_the_entry() -> None:
    server = _served_files("a", {}, ttl_ms=60_000)
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed):
            await skill.resource("c.md")

        await skills.skill("skill://a/SKILL.md")

    assert len(server.sent("skills/get")) == 1


@pytest.mark.asyncio
async def test_verification_failure_drops_the_verified_files_of_the_skill() -> None:
    data = _Skills(
        listing=[_entry("a", {"a.md": b"a", "b.md": b"b"})],
        files=_files("a", {"a.md": b"a", "b.md": b"bad"}),
    )
    server = _Server(data)
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        await skill.resource("a.md")
        with pytest.raises(SkillVerificationFailed):
            await skill.resource("b.md")

        await skill.resource("a.md")

    assert server.sent("resources/read") == [
        {"uri": "skill://a/a.md"},
        {"uri": "skill://a/b.md"},
        {"uri": "skill://a/a.md"},
    ]


@pytest.mark.asyncio
async def test_listing_requested_before_a_verification_failure_is_not_kept() -> None:
    gate = asyncio.Event()
    data = _Skills(
        listing=[_entry("a", {"a.md": b"hello"})],
        files=_files("a", {"a.md": b"hellp"}),
        ttl_ms=60_000,
    )
    server = _Server(data)
    async with _client(server) as skills:
        skill = await skills.skill("skill://a/SKILL.md")
        data.listing_gate = gate
        listing = asyncio.create_task(skills.skills())
        while not server.sent("skills/list"):
            await asyncio.sleep(0.01)

        with pytest.raises(SkillVerificationFailed):
            await skill.resource("a.md")

        gate.set()
        await listing
        await skills.skills()

    assert len(server.sent("skills/list")) == 2


@pytest.mark.asyncio
async def test_file_read_before_a_verification_failure_is_not_kept() -> None:
    gate = asyncio.Event()

    class Gated(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method == "resources/read" and params["uri"] == "skill://a/a.md":
                await gate.wait()

            return await super().__call__(method, params)

    server = _Server(
        Gated(
            listing=[_entry("a", {"a.md": b"a", "b.md": b"b"})],
            files=_files("a", {"a.md": b"a", "b.md": b"bad"}),
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        reading = asyncio.create_task(skill.resource("a.md"))
        while not server.sent("resources/read"):
            await asyncio.sleep(0.01)

        with pytest.raises(SkillVerificationFailed):
            await skill.resource("b.md")

        gate.set()
        await reading
        await skill.resource("a.md")

    assert server.sent("resources/read") == [
        {"uri": "skill://a/a.md"},
        {"uri": "skill://a/b.md"},
        {"uri": "skill://a/a.md"},
    ]


# --- FR-46: entry held by a skill ---


@pytest.mark.asyncio
async def test_skill_verifies_against_the_entry_it_was_built_from() -> None:
    data = _Skills(listing=[_entry("a", {"a.md": b"hello"})], files=_files("a", {"a.md": b"hello"}))
    async with _client(_Server(data)) as skills:
        (old,) = await skills.skills()
        data.listing = [_entry("a", {"a.md": b"world!"})]
        data.files = dict(_files("a", {"a.md": b"world!"}))
        (new,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await old.resource("a.md")

        content = await new.resource("a.md")

    assert raised.value.reason == "size"
    assert content.to_bytes() == b"world!"


# --- FR-31, FR-44, FR-55, FR-64, FR-69: reads by URI for the skills tools ---


async def _remote(skills: MCPSkillsClient, uri: str) -> _RemoteSkill:
    return await skills.__mcp_skill__(uri)


async def _at(skills: MCPSkillsClient, remote: _RemoteSkill, uri: str) -> Any:
    return await skills.__mcp_resource_at__(remote, uri)


def _children(read: Any) -> list[tuple[str, str]]:
    assert isinstance(read, _Directory)
    return [(child.uri, child.mime_type) for child in read.children]


@pytest.mark.asyncio
async def test_directory_read_is_filtered_to_the_held_entry() -> None:
    data = _Skills(
        listing=[_entry("a", {"t/x.md": b"x"})],
        directories={
            "skill://a/t": [
                [
                    {"uri": "skill://a/t/x.md", "name": "x.md", "mimeType": "text/markdown"},
                    {"uri": "skill://a/t/y.md", "name": "y.md", "mimeType": "text/markdown"},
                ]
            ],
            "skill://a": [
                [
                    {"uri": "skill://a/SKILL.md", "name": "SKILL.md", "mimeType": "text/markdown"},
                    {"uri": "skill://a/t", "name": "t", "mimeType": "inode/directory"},
                    {"uri": "skill://a/u", "name": "u", "mimeType": "inode/directory"},
                ]
            ],
        },
    )
    server = _Server(data, settings={"directoryRead": True})
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        below = await _at(skills, remote, "skill://a/t")
        root = await _at(skills, remote, "skill://a")

    assert _children(below) == [("skill://a/t/x.md", "text/markdown")]
    assert _children(root) == [
        ("skill://a/SKILL.md", "text/markdown"),
        ("skill://a/t", "inode/directory"),
    ]


@pytest.mark.asyncio
async def test_directory_read_on_a_server_without_it_sends_nothing() -> None:
    server = _Server(_Skills(listing=[_entry("a", {"t/x.md": b"x"})]), settings={})
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        read = await _at(skills, remote, "skill://a/t")

    assert isinstance(read, _DirectoryUnavailable)
    assert not server.sent("resources/directory/read")


@pytest.mark.asyncio
async def test_directory_read_follows_cursors_and_stops_at_a_repeat() -> None:
    child = {"uri": "skill://a/t/x.md", "name": "x.md", "mimeType": "text/markdown"}
    other = {"uri": "skill://a/t/y.md", "name": "y.md", "mimeType": "text/markdown"}

    class Paged(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method != "resources/directory/read":
                return await super().__call__(method, params)

            if params["uri"] == "skill://a/t":
                return {
                    "resources": [child] if "cursor" not in params else [other],
                    "nextCursor": "c",
                }

            return _Fail()

    server = _Server(
        Paged(listing=[_entry("a", {"t/x.md": b"x", "t/y.md": b"y"})]),
        settings={"directoryRead": True},
    )
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        read = await _at(skills, remote, "skill://a/t")

    assert _children(read) == [
        ("skill://a/t/x.md", "text/markdown"),
        ("skill://a/t/y.md", "text/markdown"),
    ]
    assert server.sent("resources/directory/read") == [
        {"uri": "skill://a/t"},
        {"uri": "skill://a/t", "cursor": "c"},
    ]


@pytest.mark.asyncio
async def test_directory_read_of_fresh_cursors_times_out_at_one_deadline() -> None:
    child = {"uri": "skill://a/t/x.md", "name": "x.md", "mimeType": "text/markdown"}

    class Endless(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            if method != "resources/directory/read":
                return await super().__call__(method, params)

            return {"resources": [child], "nextCursor": str(int(params.get("cursor", 0)) + 1)}

    server = _Server(
        Endless(listing=[_entry("a", {"t/x.md": b"x"})]),
        settings={"directoryRead": True},
    )
    async with _client(server, request_timeout=0.3) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        with pytest.raises(SkillLoadingFailed) as raised:
            # bounded, a read without the deadline would page forever and fail as the wait
            # does, with no MCPTimeout
            await asyncio.wait_for(_at(skills, remote, "skill://a/t"), 5.0)

    cause = raised.value.__cause__
    assert isinstance(cause, MCPTimeout)
    assert cause.method == "resources/directory/read"
    assert cause.timeout == 0.3
    assert len(server.sent("resources/directory/read")) > 1


@pytest.mark.asyncio
async def test_directory_children_with_invalid_uris_or_mime_types_are_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def child(uri: str, mime_type: str = "text/markdown") -> dict[str, Any]:
        return {"uri": uri, "name": "x", "mimeType": mime_type}

    caplog.set_level(logging.WARNING)
    server = _Server(
        _Skills(
            listing=[_dynamic("a"), _entry("b", {"t/x.md": b"x", "t/y.md": b"y"})],
            directories={
                "skill://a/t": [
                    [
                        child("skill://a/t/x.md"),
                        child("skill://a/t/y\n- forged.md"),
                        child("skill://a/t/z\u202e.md"),
                        child("skill://a/t/u", "inode/directory\x1b[2J"),
                    ],
                    [child("skill://a/t/w.md", "text/plain")],
                ],
                "skill://b/t": [
                    [child("skill://b/t/x.md", "text/\x9bmarkdown"), child("skill://b/t/y.md")]
                ],
            },
        ),
        settings={"directoryRead": True},
    )
    async with _client(server) as skills:
        dynamic = await _at(skills, await _remote(skills, "skill://a/SKILL.md"), "skill://a/t")
        listed = await _at(skills, await _remote(skills, "skill://b/SKILL.md"), "skill://b/t")

    assert _children(dynamic) == [
        ("skill://a/t/x.md", "text/markdown"),
        ("skill://a/t/w.md", "text/plain"),
    ]
    assert _children(listed) == [("skill://b/t/y.md", "text/markdown")]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "skipped the invalid child" in record.getMessage()
    ]
    assert len(warnings) == 4
    assert all("\n" not in warning and "\x1b" not in warning for warning in warnings)


@pytest.mark.asyncio
async def test_unlisted_uri_fails_verification_without_a_request() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"b.md": b"b"})]), settings={"directoryRead": True}
    )
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        for uri in ("skill://a/c.md", "skill://a/b.md/x", "skill://a/"):
            with pytest.raises(SkillVerificationFailed) as raised:
                await _at(skills, remote, uri)

            assert raised.value.reason == "unlisted"

    assert [method for method, _ in server.requests] == ["server/discover", "skills/get"]


@pytest.mark.asyncio
async def test_directory_above_a_deep_file_is_decided_without_its_prefixes() -> None:
    # a 32 KB entry of one file 16,000 directories deep: building the URI of every directory
    # above it took about a second and hundreds of MB for each decision
    deep: str = "d/" * 16_000 + "x.md"
    server = _Server(_Skills(listing=[_entry("a", {deep: b"x"})]))
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        started: float = time.perf_counter()
        read = await _at(skills, remote, f"skill://a/{deep.removesuffix('/x.md')}")
        with pytest.raises(SkillVerificationFailed):
            await _at(skills, remote, f"skill://a/{deep.removesuffix('x.md')}y.md")

        elapsed: float = time.perf_counter() - started

    assert isinstance(read, _DirectoryUnavailable)
    # decisions took above a second together without the guard, a few microseconds with it
    assert elapsed < 0.5


@pytest.mark.asyncio
async def test_file_read_by_uri_is_verified_and_read_once() -> None:
    data = _Skills(
        listing=[_entry("a", {"r/g.md": b"guide"})], files=_files("a", {"r/g.md": b"guide"})
    )
    server = _Server(data)
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        first = await _at(skills, remote, "skill://a/r/g.md")
        second = await _at(skills, remote, "skill://a/r/g.md")

    assert isinstance(first, ResourceContent)
    assert first.to_bytes() == b"guide"
    assert second == first
    assert len(server.sent("resources/read")) == 1


def _dynamic_server(*, directory_read: bool) -> _Server:
    return _Server(
        _Skills(
            listing=[_dynamic("a")],
            files={"skill://a/SKILL.md": _skill_file("a"), "skill://a/t/x.md": b"x"},
            directories={
                "skill://a/t": [
                    [
                        {"uri": "skill://a/t/x.md", "name": "x.md", "mimeType": "text/markdown"},
                        {"uri": "skill://a/t/u", "name": "u", "mimeType": "inode/directory"},
                    ]
                ]
            },
        ),
        settings={"directoryRead": True} if directory_read else {},
    )


@pytest.mark.asyncio
async def test_dynamic_directory_is_read_after_the_file_read_fails() -> None:
    server = _dynamic_server(directory_read=True)
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        read = await _at(skills, remote, "skill://a/t")

    assert _children(read) == [
        ("skill://a/t/x.md", "text/markdown"),
        ("skill://a/t/u", "inode/directory"),
    ]
    assert [(method, params.get("uri")) for method, params in server.requests[2:]] == [
        ("resources/read", "skill://a/t"),
        ("resources/directory/read", "skill://a/t"),
    ]


@pytest.mark.asyncio
async def test_dynamic_file_read_by_uri_sends_no_directory_read() -> None:
    server = _dynamic_server(directory_read=True)
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        read = await _at(skills, remote, "skill://a/t/x.md")
        skill_file = await _at(skills, remote, "skill://a/SKILL.md")

    assert isinstance(read, ResourceContent)
    assert read.to_bytes() == b"x"
    assert isinstance(skill_file, ResourceContent)
    assert not server.sent("resources/directory/read")


@pytest.mark.asyncio
async def test_dynamic_uri_missing_as_file_and_directory_is_missing() -> None:
    server = _dynamic_server(directory_read=True)
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        with pytest.raises(SkillResourceMissing):
            await _at(skills, remote, "skill://a/missing")

    assert len(server.sent("resources/directory/read")) == 1


@pytest.mark.asyncio
async def test_dynamic_uri_on_a_server_without_directory_reads_is_missing() -> None:
    server = _dynamic_server(directory_read=False)
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")
        with pytest.raises(SkillResourceMissing):
            await _at(skills, remote, "skill://a/t")

    assert not server.sent("resources/directory/read")


# --- against draive's MCPServer ---


@pytest.mark.asyncio
async def test_skills_of_a_draive_server_are_listed_read_and_verified() -> None:
    served = Skill.of(
        "guide",
        description="The guide.",
        instructions="Read references/g.md.",
        files={
            "references/g.md": ResourceContent.of(b"# Guide", mime_type="text/markdown"),
            "data.bin": ResourceContent.of(b"\x00\xff", mime_type="application/octet-stream"),
        },
    )
    async with serve(MCPServer(name="s", skills=[served]).asgi(), lifespan="on") as url:
        client = MCPClient.streamable_http("docs", url=f"{url}/mcp", extensions=(MCPSkillsClient,))
        skills = MCPSkillsClient(client)
        async with ctx.scope("test"), client:
            (skill,) = await skills.skills()
            instructions = await skill.instructions()
            guide = await skill.resource("references/g.md")
            data = await skill.resource("data.bin")
            remote = await _remote(skills, "skill://guide/SKILL.md")
            root = await _at(skills, remote, "skill://guide")

    assert skill.name == "guide"
    assert instructions == "Read references/g.md."
    assert guide.to_bytes() == b"# Guide"
    assert data.to_bytes() == b"\x00\xff"
    assert _children(root) == [
        ("skill://guide/SKILL.md", "text/markdown"),
        ("skill://guide/data.bin", "application/octet-stream"),
        ("skill://guide/references", "inode/directory"),
    ]


@pytest.mark.parametrize(
    "skill_file",
    [b"No frontmatter.\n", _skill_file("a", "key: !!binary aGk=")],
)
@pytest.mark.asyncio
async def test_skill_file_without_frontmatter_values_fails_verification(skill_file: bytes) -> None:
    server = _Server(
        _Skills(
            listing=[_entry("a", skill_file=skill_file)],
            files={"skill://a/SKILL.md": skill_file},
        )
    )
    async with _client(server) as skills:
        (skill,) = await skills.skills()
        with pytest.raises(SkillVerificationFailed) as raised:
            await skill.resource("SKILL.md")

    assert raised.value.reason == "frontmatter"


@pytest.mark.asyncio
async def test_get_answered_another_error_raises_it() -> None:
    class Failing(_Skills):
        async def __call__(self, method: str, params: Mapping[str, Any]) -> _Answer:
            return _Fail(-32603)

    async with _client(_Server(Failing())) as skills:
        with pytest.raises(MCPException):
            await skills.skill("skill://a/SKILL.md")


@pytest.mark.asyncio
async def test_directory_read_after_the_client_exits_fails_loading() -> None:
    server = _Server(
        _Skills(listing=[_entry("a", {"t/x.md": b"x"})]), settings={"directoryRead": True}
    )
    async with _client(server) as skills:
        remote = await _remote(skills, "skill://a/SKILL.md")

    with pytest.raises(SkillLoadingFailed):
        await _at(skills, remote, "skill://a/t")
