from asyncio import CancelledError, Task, current_task
from collections.abc import Sequence
from typing import Any, Final, Literal

from haiway import ctx

from draive.agents.types import AgentException, AgentGuardrail, AgentGuardrails
from draive.guardrails import (
    GuardrailsException,
    GuardrailsFailure,
    GuardrailsModeration,
    GuardrailsPrivacy,
    GuardrailsQualityVerification,
    GuardrailsSafety,
)
from draive.models import ModelOutput, ModelToolHandling, ModelToolRequest, ModelToolResponse
from draive.multimodal import MultimodalContent

__all__ = (
    "checked_content",
    "checked_output",
    "checked_response",
)

_BLOCKED_RESULT: Final[MultimodalContent] = MultimodalContent.of(
    "<error>The tool finished, but guardrails blocked its result. The result is not available."
    " Do not repeat the call to get it.</error>"
)
_UNCHECKED_RESULT: Final[MultimodalContent] = MultimodalContent.of(
    "<error>The tool finished, but its result could not be checked and is not available."
    " Do not repeat the call to get it.</error>"
)


async def checked_content(
    guardrails: Sequence[AgentGuardrail],
    content: MultimodalContent,
    /,
    *,
    moderation: Literal["input", "output"],
) -> MultimodalContent:
    # Gives the content to use onward or raises, each guardrail gets what the previous one gave.
    try:
        for guardrail in guardrails:
            if not content.parts:
                break  # there is nothing to check

            content = await _checked_by(guardrail, content, moderation=moderation)

        return content

    except CancelledError:
        task: Task[Any] | None = current_task()
        if task is not None and task.cancelling() > 0:
            raise  # actual cancellation of the call, propagate

        # The backend awaited something cancelled. Merged streams of tools take it for an end of
        # their source, the result would be lost. Its message could come from the backend.
        raise GuardrailsFailure(
            "Guardrails were cancelled from within",
            cause=AgentException("Guardrails were cancelled from within"),
            meta={"error_type": "CancelledError"},
        ) from None


async def _checked_by(
    guardrail: AgentGuardrail,
    content: MultimodalContent,
    /,
    *,
    moderation: Literal["input", "output"],
) -> MultimodalContent:
    match guardrail:
        case GuardrailsSafety():
            return (await guardrail.sanitize(content)).content

        case GuardrailsPrivacy():
            return (await guardrail.protect(content)).content

        case GuardrailsModeration():
            match moderation:
                case "input":
                    await guardrail.check_input(content)

                case "output":
                    await guardrail.check_output(content)

            return content

        case GuardrailsQualityVerification():
            await guardrail.verify(content)
            return content


async def checked_response(
    guardrails: AgentGuardrails,
    request: ModelToolRequest,
    response: ModelToolResponse,
    /,
    *,
    handling: ModelToolHandling,
) -> ModelToolResponse:
    # Gives the response to use onward, one without the result when its check did not pass.
    withheld: MultimodalContent
    try:
        content: MultimodalContent = await checked_content(
            guardrails.tools,
            response.content,
            moderation="input",  # the result is an input of the model
        )
        if handling == "output":  # the result is an answer as well
            content = await checked_content(
                guardrails.output,
                content,
                moderation="output",
            )

        return response.updating(content=content)

    except Exception as exc:  # whatever fails the check, the result of a finished call is withheld
        # only the type - the exception can hold the content or the text of a backend error
        ctx.log_warning(
            f"Withheld the result of tool `{request.tool}` request [{request.identifier}]"
            f" due to {type(exc).__name__}"
        )
        withheld = (
            _BLOCKED_RESULT
            if isinstance(exc, GuardrailsException) and not isinstance(exc, GuardrailsFailure)
            else _UNCHECKED_RESULT
        )

    return ModelToolResponse(
        identifier=response.identifier,
        tool=response.tool,
        status="error",
        content=withheld,
    )


async def checked_output(
    guardrails: AgentGuardrails,
    output: ModelOutput,
    /,
) -> ModelOutput:
    content: MultimodalContent = output.content
    checked: MultimodalContent = await checked_content(
        guardrails.output,
        content,
        moderation="output",
    )
    if checked == content:
        return output

    # without the reasoning, it can repeat what was redacted
    return ModelOutput.of(checked, meta=output.meta)
