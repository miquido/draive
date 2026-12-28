"""Builders of what agent memories are given, shared by the tests of the memories themselves."""

from collections.abc import Sequence
from uuid import UUID, uuid4

from haiway import Meta

from draive.agents import AgentThread
from draive.models import (
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, TextContent


def thread_of(
    of: AgentThread | None = None,
    /,
    *,
    agent_uri: str = "agent://agent",
    enclosing: Sequence[UUID] = (),
) -> AgentThread:
    """A new execution on the given thread or on a new one."""
    return AgentThread(
        identifier=of.identifier if of is not None else uuid4(),
        agent_uri=of.agent_uri if of is not None else agent_uri,
        enclosing=enclosing,
    )


def message(
    text: str,
    identifier: UUID | None = None,
) -> ModelInput:
    return ModelInput.of(
        MultimodalContent.of(text),
        meta=Meta.empty.with_identifier(identifier if identifier is not None else uuid4()),
    )


def output(text: str) -> ModelOutput:
    return ModelOutput.of(MultimodalContent.of(text))


def requesting(*identifiers: str) -> ModelOutput:
    return ModelOutput.of(
        *(ModelToolRequest.of(identifier, tool="tool") for identifier in identifiers)
    )


def response(identifier: str) -> ModelToolResponse:
    return ModelToolResponse.of(
        identifier,
        tool="tool",
        content=f"result of {identifier}",
    )


def direct_output(identifier: str) -> ModelOutput:
    return ModelOutput.of(
        MultimodalContent.of(
            TextContent.of(f"output of {identifier}", meta={"request": identifier}),
        )
    )
