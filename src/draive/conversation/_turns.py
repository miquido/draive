import json

from draive.conversation.types import (
    ConversationAssistantTurn,
    ConversationTurn,
    ConversationUserTurn,
)

__all__ = ("decoded_turn",)


def decoded_turn(
    payload: str,
    /,
) -> ConversationTurn:
    match json.loads(payload):
        case {"turn": "user"}:
            return ConversationUserTurn.from_json(payload)

        case {"turn": "assistant"}:
            return ConversationAssistantTurn.from_json(payload)

        case {"turn": turn_kind}:
            raise ValueError(f"Unsupported conversation turn payload: {turn_kind}")

        case _:
            raise ValueError("Unsupported conversation turn payload: no turn kind")
