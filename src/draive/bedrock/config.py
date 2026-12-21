from collections.abc import Sequence
from typing import final

from haiway import Configuration, Missing, State

__all__ = (
    "BedrockChatConfig",
    "BedrockGuardrail",
    "BedrockInputGuardrailsConfig",
    "BedrockOutputGuardrailsConfig",
)


@final
class BedrockGuardrail(State):
    """Reference to a Bedrock guardrail enforced inline by a generation request.

    Attributes
    ----------
    identifier
        Identifier or ARN of the guardrail.
    version
        Version of the guardrail to apply.
    """

    identifier: str
    version: str


class BedrockChatConfig(Configuration):
    model: str
    temperature: float | Missing = Missing
    top_p: float | Missing = Missing
    max_output_tokens: int | Missing = Missing
    stop_sequences: Sequence[str] | Missing = Missing
    # a guardrail enforced inline by the generation request itself, which avoids the
    # extra round trip of verifying the content through a separate call
    guardrail: BedrockGuardrail | Missing = Missing


class BedrockInputGuardrailsConfig(Configuration):
    guardrail_identifier: str
    guardrail_version: str


class BedrockOutputGuardrailsConfig(Configuration):
    guardrail_identifier: str
    guardrail_version: str
