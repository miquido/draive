import asyncio
from contextlib import suppress

import httpx2
import pytest

from tests._mcp_http import (
    Delay,
    Drop,
    FakeMCPServer,
    Hang,
    Receive,
    Respond,
    Scope,
    Send,
    Sse,
    SseFrame,
    request,
    send_and_disconnect,
    serve,
    stream_events,
)


def _rpc(method: str) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": 1, "method": method}


async def _hello_app(scope: Scope, receive: Receive, send: Send) -> None:
    await receive()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"hello"})


@pytest.mark.asyncio
async def test_serve_two_servers_on_different_ports() -> None:
    async with serve(_hello_app) as first, serve(_hello_app) as second:
        assert first != second
        results = [await request("POST", url, body=b"x") for url in (first, second)]
    assert [result.body for result in results] == [b"hello", b"hello"]


@pytest.mark.asyncio
async def test_serve_exits_with_hanging_request() -> None:
    fake = FakeMCPServer(scripts={"hang": (Hang(),)})
    async with serve(fake) as url:
        pending = asyncio.create_task(request("POST", url, body=_rpc("hang")))
        await fake.wait_for_requests(1)
    # the in-flight request is ended by the server shutdown instead of hanging
    with suppress(httpx2.TransportError):
        await asyncio.wait_for(pending, 2)


@pytest.mark.asyncio
async def test_json_step_and_request_recording() -> None:
    fake = FakeMCPServer(
        scripts={"tools/list": (Respond(body={"result": {"tools": []}}),)},
    )
    async with serve(fake) as url:
        result = await request(
            "POST",
            f"{url}/mcp",
            headers=[("Authorization", "Bearer"), ("X-Custom", "a")],
            body=_rpc("tools/list"),
        )
    assert result.status == 200
    assert result.json == {"result": {"tools": []}}
    assert result.headers.get("Content-Type") == "application/json"
    [recorded] = fake.requests
    assert recorded.method == "POST"
    assert recorded.path == "/mcp"
    assert recorded.headers.get("authorization") == "Bearer"
    assert recorded.json == _rpc("tools/list")


@pytest.mark.asyncio
async def test_default_step_and_raw_body() -> None:
    fake = FakeMCPServer()
    async with serve(fake) as url:
        result = await request("POST", url, body=b"not json")
    assert result.status == 202
    assert fake.requests[0].body == b"not json"


@pytest.mark.asyncio
async def test_sse_step_parses_frames() -> None:
    fake = FakeMCPServer(
        default=(
            Sse(
                frames=(
                    SseFrame(data="one", event="message", id="1"),
                    SseFrame(data="two\nlines"),
                )
            ),
        ),
    )
    async with serve(fake) as url:
        result = await request("POST", url, body=_rpc("x"))
    assert result.events is not None
    assert [(e.event, e.data, e.id) for e in result.events] == [
        ("message", "one", "1"),
        (None, "two\nlines", None),
    ]


@pytest.mark.asyncio
async def test_sse_frames_arrive_incrementally_then_disconnect() -> None:
    fake = FakeMCPServer(
        default=(
            Sse(
                frames=(SseFrame(data="first"), SseFrame(data="second", delay=0.3)),
                stay_open=True,
            ),
        ),
    )
    async with serve(fake) as url, stream_events("POST", url, body=_rpc("x")) as stream:
        assert stream.status == 200
        frames = [await anext(stream.events), await anext(stream.events)]
    assert [timed.event.data for timed in frames] == ["first", "second"]
    assert frames[1].received_at - frames[0].received_at >= 0.25
    await asyncio.wait_for(fake.disconnected.wait(), 2)


@pytest.mark.asyncio
async def test_delay_step() -> None:
    fake = FakeMCPServer(default=(Delay(seconds=0.2, then=Respond(body={"ok": True})),))
    async with serve(fake) as url:
        started = asyncio.get_running_loop().time()
        result = await request("POST", url, body=_rpc("x"))
        elapsed = asyncio.get_running_loop().time() - started
    assert result.json == {"ok": True}
    assert elapsed >= 0.15


@pytest.mark.asyncio
async def test_hang_step_sees_raw_disconnect() -> None:
    fake = FakeMCPServer(default=(Hang(),))
    async with serve(fake) as url:
        await send_and_disconnect(
            url,
            headers={"Content-Type": "application/json"},
            body=b'{"jsonrpc": "2.0", "method": "x"}',
        )
        await asyncio.wait_for(fake.disconnected.wait(), 2)


@pytest.mark.asyncio
async def test_raw_disconnect_reads_response_bytes() -> None:
    async with serve(_hello_app) as url:
        received = await send_and_disconnect(url, body=b"x", read_at_least=5)
    assert received.startswith(b"HTTP/1.1 200")


@pytest.mark.asyncio
async def test_drop_step_breaks_the_connection() -> None:
    fake = FakeMCPServer(default=(Drop(),))
    async with serve(fake) as url:
        with pytest.raises(httpx2.TransportError):
            await request("POST", url, body=_rpc("x"))


@pytest.mark.asyncio
async def test_unauthorized_with_two_www_authenticate_values() -> None:
    fake = FakeMCPServer(
        default=(
            Respond(
                status=401,
                headers=(
                    ("WWW-Authenticate", 'Bearer realm="a"'),
                    ("www-authenticate", 'Bearer resource_metadata="https://x/y"'),
                ),
            ),
        ),
    )
    async with serve(fake) as url:
        result = await request("POST", url, body=_rpc("x"))
    assert result.status == 401
    assert result.headers.get_all("WWW-Authenticate") == (
        'Bearer realm="a"',
        'Bearer resource_metadata="https://x/y"',
    )


@pytest.mark.asyncio
async def test_redirect_is_not_followed() -> None:
    fake = FakeMCPServer(default=(Respond(status=307, headers=(("Location", "/elsewhere"),)),))
    async with serve(fake) as url:
        result = await request("POST", url, body=_rpc("x"))
    assert result.status == 307
    assert result.headers.get("location") == "/elsewhere"
    assert len(fake.requests) == 1


@pytest.mark.asyncio
async def test_sequenced_script_consumed_one_per_request() -> None:
    fake = FakeMCPServer(
        scripts={
            "tools/list": (Respond(status=401), Respond(body={"result": "ok"})),
        },
    )
    async with serve(fake) as url:
        statuses = [(await request("POST", url, body=_rpc("tools/list"))).status for _ in range(3)]
        other = await request("POST", url, body=_rpc("ping"))
    assert statuses == [401, 200, 200]
    assert other.status == 202
