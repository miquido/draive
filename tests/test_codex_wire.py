from typing import Any

import pytest

from draive.codex._wire import (
    AgentMessage,
    CompletedTurn,
    FileChange,
    FileUpdate,
    ItemNotification,
    OtherChange,
    OtherItem,
    RpcErrorResponse,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    RpcUnexpected,
    decoded_rpc,
    parsed,
)
from draive.codex.process import Turn
from draive.codex.runtime import _Output  # pyright: ignore[reportPrivateUsage]
from draive.codex.types import CodexProtocolError


@pytest.mark.parametrize(
    "item",
    [
        {"type": "somethingNew", "id": "x", "extra": 1},
        {"type": "agentMessage", "id": "x", "text": 5},  # a known item which does not match
        {"type": "commandExecution", "id": "x", "status": "completed"},  # required fields missing
    ],
)
def test_unmatched_items_fall_to_the_catch_all(item: dict[str, Any]) -> None:
    notification = parsed(ItemNotification, {"item": item, "threadId": "t"})
    assert notification is not None
    assert isinstance(notification.item, OtherItem)
    assert notification.item.type == item["type"]


def test_known_item_keeps_its_type_and_drops_unknown_keys() -> None:
    notification = parsed(
        ItemNotification,
        {"item": {"type": "agentMessage", "id": "a", "text": "hi", "phase": None, "extra": [1]}},
    )
    assert notification is not None
    assert isinstance(notification.item, AgentMessage)
    assert notification.item.text == "hi"


def test_sequences_have_per_element_catch_alls() -> None:
    notification = parsed(
        ItemNotification,
        {
            "item": {
                "type": "fileChange",
                "id": "f",
                "status": "completed",
                "changes": [{"path": "a", "kind": {"type": "add"}, "diff": ""}, {"unexpected": 1}],
            }
        },
    )
    assert notification is not None
    assert isinstance(notification.item, FileChange)
    first, second = notification.item.changes
    assert isinstance(first, FileUpdate)
    assert isinstance(second, OtherChange)


@pytest.mark.parametrize(
    "turn",
    [
        {"id": 1, "status": "completed"},
        {"id": "t"},
        {"id": "t", "status": "failed", "durationMs": "7"},
    ],
)
def test_malformed_values_fail_as_a_whole(turn: dict[str, Any]) -> None:
    assert parsed(CompletedTurn, {"turn": turn}) is None


@pytest.mark.parametrize("message", [[], "x", None, 5])
def test_messages_which_are_not_objects_are_rejected(message: Any) -> None:
    assert decoded_rpc(message) is None


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"id": 1, "method": "m", "params": {"a": 1}}, RpcRequest),
        ({"id": "x", "method": "m"}, RpcRequest),
        ({"method": "m", "params": {"a": 1}}, RpcNotification),
        ({"method": "m"}, RpcNotification),
        ({"id": 1, "result": {}}, RpcResponse),
        ({"id": 1, "error": {"code": 1, "message": "m"}}, RpcErrorResponse),
        ({"id": None, "error": {"code": 1, "message": "m"}}, RpcUnexpected),
        ({"id": 1, "result": None}, RpcUnexpected),
        ({"id": 1}, RpcUnexpected),
        ({"id": 1, "method": 5}, RpcUnexpected),
        ({"id": None, "method": "m"}, RpcUnexpected),  # a request is never a notification
        ({"id": True, "method": "m"}, RpcUnexpected),
        ({"id": 1.5, "method": "m"}, RpcUnexpected),
        ({"id": True, "result": {}}, RpcUnexpected),
        ({"id": 1, "result": {}, "error": {"code": 1, "message": "m"}}, RpcErrorResponse),
        ({"id": 1, "result": {}, "error": None}, RpcUnexpected),
        ({"id": 1, "method": "m", "params": 5}, RpcUnexpected),
        ({}, RpcUnexpected),
    ],
)
def test_messages_land_in_their_own_variant(message: dict[str, Any], expected: type) -> None:
    assert type(decoded_rpc(message)) is expected


def test_a_request_keeps_its_identifier_and_is_not_a_notification() -> None:
    message = decoded_rpc({"id": 7, "method": "item/tool/call", "params": {"tool": "t"}})

    assert message == RpcRequest(id=7, method="item/tool/call", params={"tool": "t"})


@pytest.mark.parametrize("method", ["error", "turn/completed"])
def test_a_terminal_notification_with_a_malformed_scope_fails_the_turn(method: str) -> None:
    output = _Output(Turn("t", "u", None), structured=False, secrets=lambda: ())

    with pytest.raises(CodexProtocolError):
        output.step(RpcNotification(method=method, params={"threadId": 5}))

    assert not output.finished


def test_another_notification_with_a_malformed_scope_is_ignored() -> None:
    output = _Output(Turn("t", "u", None), structured=False, secrets=lambda: ())

    assert output.step(RpcNotification(method="warning", params={"threadId": 5})) == ()
