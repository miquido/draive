from collections.abc import AsyncGenerator, Iterable
from typing import overload
from urllib.parse import quote

from haiway import Meta, MetaValues, ctx

from draive.agents import Agent, AgentIdentity, AgentMessage
from draive.agents.state import current_thread
from draive.codex._callbacks import CallbackExpired, CallbackFailed, callback_result
from draive.codex.config import CodexConfig
from draive.codex.sessions import CodexSession, CodexSessions
from draive.codex.tools import verify_tools
from draive.codex.types import (
    CodexErrored,
    CodexException,
    CodexFailed,
    CodexRequest,
    CodexRunner,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.multimodal import MultimodalContentPart, Template, TemplatesRepository
from draive.tools import Tool, Toolbox
from draive.utils import ProcessingEvent
from draive.utils._deadline import Deadline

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
        require a new thread. Tools must cooperate with cancellation; cleanup gets
        up to ``stop_grace`` seconds, slower cleanup is supervised independently and
        can outlive the invocation.
    meta : Meta | MetaValues | None, default=None
        Metadata of a named agent, ignored when an explicit identity is supplied.

    Returns
    -------
    Agent
        Ordinary Draive agent requiring the ``Codex`` disposable in its scope. It
        accepts text and inline images and yields text with ``codex.*`` progress
        events. With ``CodexConfig.output_schema`` the decoded final message is also
        yielded as an ``ArtifactContent`` of the category ``codex.structured_output``,
        before ``codex.result``. Close the call stream explicitly when leaving
        iteration early.

    Raises
    ------
    ValueError
        When a tool cannot be represented, input is unsupported, or stored session
        metadata is invalid or describes different tool declarations.
    CodexUnavailable
        When no runner is installed or the app-server cannot start.
    CodexFailed
        When execution fails, times out or violates the protocol. ``CodexErrored``
        carries the kind of an error of the model provider, ``CodexAuthenticationFailed``
        is the rejection of the credential, ``CodexEnded`` an app-server which ended.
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
            stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] | None = None
            raised: CodexException | None = None
            try:
                if not ctx.contains_state(CodexRunner):
                    raise CodexUnavailable("Enter a Codex disposable before calling the agent")
                runner = ctx.state(CodexRunner)
                thread = current_thread()
                resolved, configuration = await _resolved(
                    instructions, config or ctx.state(CodexConfig)
                )
                stream = runner.running(
                    CodexRequest(
                        binary=runner.binary,
                        credential=runner.credential,
                        config=configuration,
                        instructions=resolved,
                        content=message.content,
                        tools=toolbox,
                        session=CodexSession(
                            state_directory=sessions.state_directory,
                            agent_uri=identity.uri,
                            thread=thread.identifier,
                        )
                        if sessions is not None
                        else None,
                        handling=runner.handling,
                    )
                )
                finished = False
                async for chunk in stream:
                    finished = finished or _is_result(chunk)
                    yield chunk
                if not finished:
                    raise CodexFailed("Codex ended without a turn result")
            except CodexException as exc:
                raised = exc  # reported once the stream is released, see below
            finally:
                try:
                    if stream is not None:
                        await stream.aclose()
                except Exception as cleanup:
                    if raised is None:
                        raise
                    # the failure of the call is the one to report
                    raised.add_note(f"Cleanup failed with {type(cleanup).__name__}")

            if raised is not None:
                # after the process, the session lock and the staged config are released - a
                # consumer holding on to the event does not keep them, and nothing is yielded
                # while the call is closed
                ctx.record_info(attributes={"codex.failed": True})
                yield ProcessingEvent.of(
                    "codex.failed",
                    meta={
                        "error": type(raised).__name__,
                        **({"kind": raised.kind} if isinstance(raised, CodexErrored) else {}),
                    },
                )
                raise raised

    return Agent(identity, executing)


async def _resolved(
    instructions: Template | str, configuration: CodexConfig
) -> tuple[str, CodexConfig]:
    if not isinstance(instructions, Template):
        return instructions, configuration
    deadline = Deadline.after(configuration.timeout)
    try:
        resolved = await callback_result(
            lambda: TemplatesRepository.resolved_str(
                instructions, attribute="instructions.template"
            ),
            deadline=deadline,
            grace=configuration.stop_grace,
        )
    except CallbackExpired:
        raise CodexTimedOut("Codex timed out resolving instructions") from None
    except CallbackFailed as exc:
        raise CodexFailed(f"Codex instructions resolution failed with {exc.error}") from None
    remaining = deadline.remaining()
    if remaining <= 0:
        raise CodexTimedOut("Codex timed out resolving instructions")
    # the runner starts its deadline from the budget left after resolution
    return resolved, configuration.updating(timeout=remaining)


def _is_result(chunk: MultimodalContentPart | ProcessingEvent) -> bool:
    return isinstance(chunk, ProcessingEvent) and chunk.event == "codex.result"
