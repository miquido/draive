from typing import Any

import pytest
from haiway import ctx

from draive.guardrails import (
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsSafety,
    GuardrailsSafetyException,
)
from draive.multimodal import MultimodalContent


async def _provider_down(content: MultimodalContent, /, **extra: Any) -> MultimodalContent:
    raise GuardrailsFailure("provider down", cause=RuntimeError("network"))


async def _generic(content: MultimodalContent, /, **extra: Any) -> MultimodalContent:
    raise GuardrailsException("generic block", meta={"source": "unit"})


async def _crashing(content: MultimodalContent, /, **extra: Any) -> MultimodalContent:
    raise RuntimeError("provider exploded")


@pytest.mark.asyncio
async def test_safety_sanitizer_failure_stays_a_failure() -> None:
    async with ctx.scope("test", GuardrailsSafety(sanitization=_provider_down)):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await GuardrailsSafety.sanitize("hello")

    assert str(exc_info.value) == "provider down"


@pytest.mark.asyncio
async def test_safety_generic_guardrails_exception_blocks_content() -> None:
    async with ctx.scope("test", GuardrailsSafety(sanitization=_generic)):
        with pytest.raises(GuardrailsSafetyException) as exc_info:
            await GuardrailsSafety.sanitize("hello")

    assert exc_info.value.reason == "generic block"
    assert exc_info.value.content.to_str() == "hello"
    assert exc_info.value.meta["source"] == "unit"


@pytest.mark.asyncio
async def test_safety_wraps_unexpected_error_as_failure() -> None:
    async with ctx.scope("test", GuardrailsSafety(sanitization=_crashing)):
        with pytest.raises(GuardrailsFailure) as exc_info:
            await GuardrailsSafety.sanitize("hello")

    assert str(exc_info.value) == "Safety guardrails failed: provider exploded"
    assert isinstance(exc_info.value.cause, RuntimeError)
