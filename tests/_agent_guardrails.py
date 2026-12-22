"""Shared part of the tests of agent guardrails."""

import logging
from collections.abc import Awaitable, Callable, MutableSequence, Sequence
from typing import Any

import pytest

from draive.agents import Agent, AgentGuardrails, AgentMemory
from draive.guardrails import (
    GuardrailsAssessment,
    GuardrailsMode,
    GuardrailsModeration,
    GuardrailsPrivacy,
    GuardrailsQualityVerification,
    GuardrailsRedactingMode,
    GuardrailsRedaction,
    GuardrailsSafety,
    GuardrailsViolation,
)
from draive.models import ModelContext
from draive.multimodal import MultimodalContent
from draive.tools import Tool, Toolbox
from tests._agent_turns import IDENTITY

SECRET = "xyzzy-secret"
REDACTED = "[REDACTED_1]"
BLOCKED_RESULT = (
    "<error>The tool finished, but guardrails blocked its result. The result is not available."
    " Do not repeat the call to get it.</error>"
)
UNCHECKED_RESULT = (
    "<error>The tool finished, but its result could not be checked and is not available."
    " Do not repeat the call to get it.</error>"
)


async def _passing(content: str) -> None:
    pass


class Checks:
    """Backend of any guardrail finding the secret, records the text of each call."""

    def __init__(self, before: Callable[[str], Awaitable[None]] = _passing) -> None:
        self.calls: MutableSequence[str] = []
        self._before: Callable[[str], Awaitable[None]] = before

    async def assessing(self, content: MultimodalContent, /, **extra: Any) -> GuardrailsAssessment:
        self.calls.append(content.to_str())
        await self._before(content.to_str())
        if SECRET not in content.to_str():
            return GuardrailsAssessment(findings={})

        return GuardrailsAssessment(
            findings={"rule": GuardrailsViolation(score=None)},
            meta={"report": content.to_str()},
        )

    async def redacting(self, content: MultimodalContent, /, **extra: Any) -> GuardrailsRedaction:
        assessment: GuardrailsAssessment = await self.assessing(content)
        return GuardrailsRedaction(
            content=MultimodalContent.of(content.to_str().replace(SECRET, REDACTED))
            if assessment.violations
            else content,
            assessment=assessment,
            restore=None,
        )

    def safety(self, mode: GuardrailsRedactingMode = "blocking") -> GuardrailsSafety:
        return GuardrailsSafety(mode=mode, sanitization=self.redacting)

    def privacy(self, mode: GuardrailsRedactingMode = "redacting") -> GuardrailsPrivacy:
        return GuardrailsPrivacy(mode=mode, detecting=self.redacting)

    def quality(self, mode: GuardrailsMode = "blocking") -> GuardrailsQualityVerification:
        return GuardrailsQualityVerification(verifying=self.assessing, mode=mode)


def moderation(
    input: Checks,  # noqa: A002
    output: Checks,
    mode: GuardrailsMode = "blocking",
) -> GuardrailsModeration:
    return GuardrailsModeration(
        input_checking=input.assessing,
        input_mode=mode,
        output_checking=output.assessing,
        output_mode=mode,
    )


def failing(error: BaseException) -> Checks:
    async def fail(content: str) -> None:
        raise error

    return Checks(fail)


def guarded(
    memory: AgentMemory,
    guardrails: AgentGuardrails | None,
    *tools: Tool,
) -> Agent:
    return Agent.generative(
        IDENTITY,
        instructions="",
        tools=Toolbox.of(tools),
        memory=memory,
        guardrails=guardrails,
    )


def dumped(contexts: Sequence[ModelContext]) -> str:
    return "\n".join(item.to_json() for context in contexts for item in context)


def records_holding(content: str, caplog: pytest.LogCaptureFixture) -> Sequence[str]:
    """Every record as written, with its traceback and its chained errors."""
    formatter = logging.Formatter()
    return [record for record in map(formatter.format, caplog.records) if content in record]
