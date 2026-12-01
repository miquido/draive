from collections.abc import AsyncGenerator, Iterable
from typing import overload
from urllib.parse import quote
from uuid import UUID

from haiway import Meta, MetaValues, ctx

from draive.agents import Agent, AgentIdentity, AgentMessage, AgentThread
from draive.codex.config import CodexConfig
from draive.codex.sessions import CodexSession, CodexSessions
from draive.codex.tools import verify_tools
from draive.codex.types import CodexException, CodexRequest, CodexRunner, CodexUnavailable
from draive.multimodal import MultimodalContentPart, Template, TemplatesRepository
from draive.tools import Tool, Toolbox
from draive.utils import ProcessingEvent

__all__ = ("codex_agent",)


@overload
def codex_agent(
    agent: AgentIdentity,
    *,
    instructions: Template | str = "",
    sessions: CodexSessions | None = None,
    config: CodexConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
) -> Agent: ...


@overload
def codex_agent(
    agent: str,
    *,
    description: str = "",
    instructions: Template | str = "",
    sessions: CodexSessions | None = None,
    config: CodexConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
    meta: Meta | MetaValues | None = None,
) -> Agent: ...


def codex_agent(
    agent: AgentIdentity | str,
    *,
    description: str = "",
    instructions: Template | str = "",
    sessions: CodexSessions | None = None,
    config: CodexConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
    meta: Meta | MetaValues | None = None,
) -> Agent:
    """Create a Codex-backed agent with a managed process for each invocation.

    Parameters
    ----------
    agent : AgentIdentity | str
        Agent name or explicit identity.
    description : str, default=""
        Description of a named agent.
    instructions : Template | str, default=""
        Developer instructions, resolved per call when given as a template. Native
        sessions retain their initial instructions; use a new thread to change them.
    sessions : CodexSessions | None, default=None
        Persistent native Codex threads. Omit for fresh, ephemeral conversations.
        Reuse the same Draive thread UUID across calls to resume its native context.
    config : CodexConfig | None, default=None
        Per-agent configuration, or ``CodexConfig`` from the active scope.
    tools : Toolbox | Iterable[Tool], default=Toolbox.empty
        Draive response tools exposed through the experimental dynamic-tool API.
        They run in the calling Python context, independently of native sandbox
        restrictions. Native sessions retain their tool schemas; changed schemas
        require a new thread.
    meta : Meta | MetaValues | None, default=None
        Metadata of a named agent, ignored when an explicit identity is supplied.

    Returns
    -------
    Agent
        Ordinary Draive agent requiring the ``Codex`` disposable in its scope. It
        accepts text and inline images and yields text with ``codex.*`` progress
        events. Close the call stream explicitly when leaving iteration early.

    Raises
    ------
    ValueError
        When a tool cannot be represented, input is unsupported, or stored session
        metadata is invalid or describes different tool declarations.
    CodexUnavailable
        When no runner is installed or the app-server cannot start.
    CodexFailed
        When execution fails, times out or violates the protocol.
    """
    toolbox = Toolbox.of(tools)
    verify_tools(toolbox)
    identity = (
        AgentIdentity.of(
            f"agent://codex/{quote(agent, safe='')}", name=agent, description=description, meta=meta
        )
        if isinstance(agent, str)
        else agent
    )

    async def executing(
        message: AgentMessage,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        async with ctx.scope("agent.codex"):
            if not ctx.contains_state(CodexRunner):
                raise CodexUnavailable("Enter a Codex disposable before calling the agent")
            runner = ctx.state(CodexRunner)
            thread = ctx.state(AgentThread)
            resolved = (
                await TemplatesRepository.resolve_str(instructions)
                if isinstance(instructions, Template)
                else instructions
            )
            stream = runner.running(
                CodexRequest(
                    binary=runner.binary,
                    credential=runner.credential,
                    config=config or ctx.state(CodexConfig),
                    instructions=resolved,
                    content=message.content,
                    tools=toolbox,
                    session=CodexSession(
                        state_directory=sessions.state_directory,
                        identifier=UUID(CodexSessions.identifier(identity.uri, thread.identifier)),
                    )
                    if sessions is not None
                    else None,
                    handling=runner.handling,
                )
            )
            try:
                async for chunk in stream:
                    yield chunk
            except CodexException:
                ctx.record_info(attributes={"codex.failed": True})
                raise
            finally:
                await stream.aclose()

    return Agent(identity, executing)
