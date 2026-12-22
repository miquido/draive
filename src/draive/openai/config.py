from typing import Annotated, Literal

from haiway import Configuration, Missing, Validator
from openai.types.realtime.realtime_audio_config_input_param import RealtimeAudioConfigInputParam
from openai.types.realtime.realtime_audio_config_output_param import RealtimeAudioConfigOutputParam

from draive.guardrails.moderation._providers import verified_near_miss_floor

__all__ = (
    "OpenAIEmbeddingConfig",
    "OpenAIImageGenerationConfig",
    "OpenAIModerationConfig",
    "OpenAIRealtimeConfig",
    "OpenAIResponsesConfig",
)


class OpenAIResponsesConfig(Configuration):
    model: (
        Literal[
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
            "gpt-6-luna",
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.4-pro",
        ]
        | str
    )
    vision_details: Literal["auto", "low", "high"] = "auto"
    verbosity: Literal["low", "medium", "high"] | Missing = Missing
    # accepted values are model dependent, the api names the supported ones when rejecting -
    # "max" is available from the gpt-5.6 generation, "minimal" only on some models (gpt-6 Luna
    # and gpt-5.4 mini reject it), and gpt-6 Astra, 6.1 Sol and 6.2 Astra/Sol reject "none"
    reasoning: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | Missing = (
        Missing
    )
    reasoning_summary: Literal["auto", "concise", "detailed"] = "auto"
    # scope of the reasoning carried into a turn, the default differs between model
    # generations - gpt-5.6 uses "all_turns" where gpt-5.5 uses "current_turn"
    reasoning_context: Literal["auto", "current_turn", "all_turns"] | Missing = Missing
    # "pro" requires an effort of at least "medium" on the models providing it
    reasoning_mode: Literal["standard", "pro"] | Missing = Missing
    truncation: Literal["auto", "disabled"] = "auto"
    max_output_tokens: int | Missing = Missing
    safety_identifier: str | Missing = Missing
    service_tier: Literal["auto", "default", "flex", "priority", "fast"] = "auto"
    # extended caching is opt-in and not offered by every model, the default
    # retention applies when this is left out
    prompt_cache_retention: Literal["in_memory", "24h"] | Missing = Missing


class OpenAIRealtimeConfig(Configuration):
    model: (
        Literal[
            "gpt-realtime-2.1",
            "gpt-realtime-2.1-mini",
            "gpt-realtime-2",
        ]
        | str
    ) = "gpt-realtime-2.1"
    # the api defaults apply to the parameters left out
    input_parameters: RealtimeAudioConfigInputParam | Missing = Missing
    output_parameters: RealtimeAudioConfigOutputParam | Missing = Missing


class OpenAIEmbeddingConfig(Configuration):
    model: Literal["text-embedding-3-large", "text-embedding-3-small"] | str = (
        "text-embedding-3-small"
    )
    dimensions: int | Missing = Missing
    batch_size: int = 128


class OpenAIImageGenerationConfig(Configuration):
    # gpt-image models always return base64 encoded content in the requested output format,
    # `response_format` and `style` are not available for them
    model: (
        Literal[
            "gpt-image-2.6-sunburst",
            "gpt-image-2.6-flare",
            "gpt-image-2.5-sunburst",
            "gpt-image-2.5-flare",
        ]
        | str
    ) = "gpt-image-2.6-sunburst"
    quality: Literal["auto", "low", "medium", "high"] = "auto"
    size: Literal["auto", "1024x1024", "1536x1024", "1024x1536"] = "auto"
    background: Literal["auto", "transparent", "opaque"] = "auto"
    output_format: Literal["png", "jpeg", "webp"] = "png"
    output_compression: int | Missing = Missing
    moderation: Literal["auto", "low"] = "auto"


class OpenAIModerationConfig(Configuration):
    model: Literal["omni-moderation-latest"] | str = "omni-moderation-latest"
    harassment_threshold: float | Missing = Missing
    harassment_threatening_threshold: float | Missing = Missing
    hate_threshold: float | Missing = Missing
    hate_threatening_threshold: float | Missing = Missing
    self_harm_threshold: float | Missing = Missing
    self_harm_instructions_threshold: float | Missing = Missing
    self_harm_intent_threshold: float | Missing = Missing
    sexual_threshold: float | Missing = Missing
    sexual_minors_threshold: float | Missing = Missing
    violence_threshold: float | Missing = Missing
    violence_graphic_threshold: float | Missing = Missing
    illicit_threshold: float | Missing = Missing
    illicit_violent_threshold: float | Missing = Missing
    # categories which are not violated but score at or above it are near misses
    near_miss_floor: Annotated[float | Missing, Validator(verified_near_miss_floor)] = Missing
