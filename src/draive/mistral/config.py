from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from haiway import Configuration, Missing, Validator

from draive.guardrails.moderation._providers import verified_near_miss_floor

__all__ = (
    "MistralChatConfig",
    "MistralEmbeddingConfig",
    "MistralModerationConfig",
)


class MistralChatConfig(Configuration):
    model: str
    temperature: float | Missing = Missing
    top_p: float | Missing = Missing
    seed: int | Missing = Missing
    max_output_tokens: int | Missing = Missing
    stop_sequences: Sequence[str] | Missing = Missing
    # reasoning models require explicitly requesting the reasoning prompt
    # mode to produce and report their thinking
    prompt_mode: Literal["reasoning"] | Missing | None = Missing
    # accepted values are model dependent, the request is rejected for unsupported ones
    reasoning_effort: Literal["none", "low", "medium", "high"] | Missing = Missing


class MistralEmbeddingConfig(Configuration):
    model: str
    batch_size: int = 128


class MistralModerationConfig(Configuration):
    model: str = "mistral-moderation-latest"
    category_thresholds: Mapping[str, float] | Missing = Missing
    # categories which are not violated but score at or above it are near misses
    near_miss_floor: Annotated[float | Missing, Validator(verified_near_miss_floor)] = Missing
