import asyncio
import json
import os
from collections.abc import AsyncGenerator, Awaitable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Final, final, overload
from urllib.parse import quote

from haiway import BasicValue, Meta, MetaValues, Missing, State, ctx

from draive.agents import Agent, AgentIdentity, AgentMessage, AgentThread
from draive.claude._storage import (
    ClaudeCodeSessionRoot,
    prepare_session_root,
    session_lock,
)
from draive.claude.config import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeConfig,
    ClaudeCodeConnectors,
    ClaudeCodeNoConnectors,
)
from draive.claude.credentials import ClaudeCodeLocalLogin, ClaudeCodeResolvedCredential
from draive.claude.events import (
    ClaudeCodeDelta,
    ClaudeCodeEvent,
    ClaudeCodeFailure,
    ClaudeCodeResult,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
    ClaudeCodeText,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.prompt import prompt_blocks
from draive.claude.sessions import (
    ClaudeCodeNewSession,
    ClaudeCodeNoSession,
    ClaudeCodeResumedSession,
    ClaudeCodeSession,
    ClaudeCodeSessions,
)
from draive.claude.tools import TOOLS_SERVER_KEY, ClaudeCodeToolsBridge
from draive.claude.types import (
    ClaudeCodeErrored,
    ClaudeCodeException,
    ClaudeCodeRunner,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.models import record_usage_metrics
from draive.multimodal import (
    MultimodalContentPart,
    Template,
    TemplatesRepository,
    TextContent,
)
from draive.tools import Tool, Toolbox
from draive.utils import ProcessingEvent

__all__ = ("claude_code_agent",)

_PROVIDER: Final[str] = "claude_code"
# connectors named by the record and the warning, the rest is counted
_REPORTED_CONNECTORS: Final[int] = 10

type _Chunk = MultimodalContentPart | ProcessingEvent

_PARAGRAPH: Final[str] = "\n\n"  # separates the text blocks of the main agent
_LINE_BREAKS: Final[str] = "\r\n"


@final
class _Streamed(State):
    """What was streamed of a run so far, the only source of its text, session and result."""

    previewed: str = ""  # streamed deltas which their complete block is not to repeat
    text: str = ""  # text of the main agent exactly as it was streamed
    separated: bool = False  # a block of the text ended, the next one starts a paragraph
    started: str | None = None
    result: ClaudeCodeResult | None = None


@overload
def claude_code_agent(
    agent: AgentIdentity,
    *,
    instructions: Template | str = "",
    sessions: ClaudeCodeSessions | None = None,
    config: ClaudeCodeConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
) -> Agent: ...


@overload
def claude_code_agent(
    agent: str,
    *,
    description: str = "",
    instructions: Template | str = "",
    sessions: ClaudeCodeSessions | None = None,
    config: ClaudeCodeConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
    meta: Meta | MetaValues | None = None,
) -> Agent: ...


def claude_code_agent(
    agent: AgentIdentity | str,
    *,
    description: str = "",
    instructions: Template | str = "",
    sessions: ClaudeCodeSessions | None = None,
    config: ClaudeCodeConfig | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
    meta: Meta | MetaValues | None = None,
) -> Agent:
    """Create an agent which runs Claude Code, fully managed.

    Every call runs the ``claude`` executable as a process isolated from the user setup of
    Claude Code, streams its work and stops it whatever way the call ends. The text of the
    agent is streamed as text parts, its tool use and results as ``ProcessingEvent``s named
    ``claude_code.tool_use``, ``claude_code.tool_result`` and ``claude_code.result``.

    With ``sessions`` Claude Code keeps the session of each thread in the state directory and
    resumes it with the whole context it had - tool use, compaction and prompt caching. Every
    session has home, configuration, temporary and working directories of its own, and calls of
    the same session wait for each other. Without sessions every call is a fresh session and
    nothing is kept.

    The timeout of the configuration limits the whole call, also the preparation before the
    process starts - the process gets what is left of it.

    Failures of tools are reported to the model without their details, except for the arguments
    which do not match the tool. A failed call yields the ``claude_code.failed`` event before it
    raises.

    The call is an async generator, close it when it is left early, i.e. with ``ctx.closing``.

    Parameters
    ----------
    agent
        Identity of the agent, or its name. The identity made of a name is stable, so agents
        of the same name share the sessions of their threads, also after a restart.
    description
        Description of the agent, only with a name.
    instructions
        Instructions of the agent, appended to the system prompt of Claude Code, or replacing
        it according to the configuration.
    sessions
        Sessions of the threads kept by Claude Code, every call is a fresh session when not set.
    config
        Configuration of the runs, ``ClaudeCodeConfig`` of the scope when not set.
    tools
        Draive tools exposed to every run as the MCP server ``draive``, they appear as
        ``mcp__draive__<tool>`` within the tool events and are allowed automatically. Distinct
        from ``ClaudeCodeConfig.tools``, which selects the built-in tools of Claude Code. They run
        within the process and the context of the agent, only the tools with ``response`` handling
        are supported. Requires the ``mcp`` extra.
    meta
        Metadata of the identity, only with a name.

    Returns
    -------
    Agent
        Agent running Claude Code, it requires ``ClaudeCode`` entered within the scope.

    Raises
    ------
    ClaudeCodeUnavailable
        When called without the ``ClaudeCode`` disposable, or the executable can not be started.
    ClaudeCodeFailed
        When the run failed or reported an error, ``ClaudeCodeTimedOut`` when it, or its
        preparation, did not finish within the timeout.
    ValueError
        When the message or the working directory is not supported, or a tool can not be exposed
        to Claude Code - its handling is not ``response`` or its name is not accepted.
    """
    toolbox: Toolbox = Toolbox.of(tools)
    if toolbox.tools:
        ClaudeCodeToolsBridge.verify(toolbox)

    identity: AgentIdentity = (
        # stable, as the sessions are found by it after a restart
        AgentIdentity.of(
            f"agent://claude-code/{quote(agent, safe='')}",
            name=agent,
            description=description,
            meta=meta,
        )
        if isinstance(agent, str)
        else agent
    )

    def executing(
        message: AgentMessage,
    ) -> AsyncGenerator[_Chunk]:
        return _executing(
            message,
            identity=identity,
            instructions=instructions,
            sessions=sessions,
            config=config,
            toolbox=toolbox,
        )

    return Agent(identity, executing)


async def _executing(
    message: AgentMessage,
    /,
    *,
    identity: AgentIdentity,
    instructions: Template | str,
    sessions: ClaudeCodeSessions | None,
    config: ClaudeCodeConfig | None,
    toolbox: Toolbox,
) -> AsyncGenerator[_Chunk]:
    async with ctx.scope("agent.claude_code"):
        stack: AsyncExitStack = AsyncExitStack()
        stream: AsyncGenerator[ClaudeCodeEvent] | None = None
        raised: ClaudeCodeException | None = None
        try:
            runner: ClaudeCodeRunner = _installed_runner()
            resolved: ClaudeCodeConfig = _resolved_config(config)
            # everything before the process counts, it gets what is left
            budget: _Budget = _Budget.of(resolved.timeout)
            thread: AgentThread = _current_thread()
            prepared: _Prepared = await _prepare(
                stack,
                budget,
                runner,
                resolved,
                identity=identity,
                thread=thread,
                instructions=instructions,
                sessions=sessions,
                toolbox=toolbox,
                message=message,
            )
            credential: ClaudeCodeResolvedCredential | Missing = prepared.launch.credential
            tools_server: bool = prepared.tools_server
            streamed: _Streamed = _Streamed()
            stream = runner.running(prepared.launch)
            async for event in stream:
                if isinstance(event, ClaudeCodeStarted):
                    _verify_authentication(event, credential)
                    _report_started(
                        resolved,
                        event,
                        resolved.connectors,
                        tools_server=tools_server,
                    )

                chunks, streamed = _step(event, streamed)
                for chunk in chunks:
                    yield chunk

            result: ClaudeCodeResult = _concluded(streamed)
            match result.outcome:
                case ClaudeCodeFailure() as failure:
                    raise _failed(failure, session_id=result.session_id)

                case ClaudeCodeSuccess(text=answer):
                    if not streamed.text.strip() and answer:
                        yield TextContent.of(answer)  # nothing else carried the text

                    yield _summary(result)

        except ClaudeCodeException as exc:
            raised = exc  # reported once the run is released, see below

        finally:
            await _released(stream, stack, raised)

        if raised is not None:
            # after the process, the tools and the lock are released - a consumer holding on to
            # the event does not keep them, and nothing is yielded while the call is closed
            ctx.record_info(attributes={"claude_code.failed": True})
            yield ProcessingEvent.of("claude_code.failed", meta={"error": type(raised).__name__})
            raise raised


async def _released(
    stream: AsyncGenerator[ClaudeCodeEvent] | None,
    stack: AsyncExitStack,
    failure: ClaudeCodeException | None,
    /,
) -> None:
    try:
        try:
            if stream is not None:
                await stream.aclose()

        finally:
            await stack.aclose()

    except Exception as cleanup:
        if failure is None:
            raise

        # the failure of the call is the one to report
        failure.add_note(f"Cleanup failed with {type(cleanup).__name__}")


@final
class _Prepared(State):
    """Everything before the process, the launch and what is reported of it."""

    launch: ClaudeCodeLaunch
    tools_server: bool


async def _prepare(
    stack: AsyncExitStack,
    budget: _Budget,
    runner: ClaudeCodeRunner,
    config: ClaudeCodeConfig,
    /,
    *,
    identity: AgentIdentity,
    thread: AgentThread,
    instructions: Template | str,
    sessions: ClaudeCodeSessions | None,
    toolbox: Toolbox,
    message: AgentMessage,
) -> _Prepared:
    text: str = await budget.within(_resolved(instructions))
    root: ClaudeCodeSessionRoot | None = (
        None if sessions is None else sessions.root(identity.uri, thread.identifier)
    )
    if root is not None:
        await budget.within(prepare_session_root(root))
        # held until the run is over, the next call of the thread continues it
        await budget.within(stack.enter_async_context(session_lock(root)))

    workspace: ClaudeCodeWorkspace = await budget.within(
        stack.enter_async_context(ClaudeCodeWorkspace.prepare(config, root))
    )
    workspace = workspace.updating(protected=_protected_directories(runner))
    tools_server: Mapping[str, BasicValue] | None = await budget.within(
        stack.enter_async_context(_serving(toolbox, config.stop_grace))
    )
    if "project" in config.setting_sources and await budget.within(workspace.reaches_user_agents()):
        ctx.log_warning(
            "Claude Code loads the subagents of ~/.claude of the user as the ones of"
            " the project, the working directory is within the home and outside of"
            " a git repository"
        )

    session: ClaudeCodeSession = await budget.within(_session(root, workspace=workspace))
    # every run gets a token which is valid now
    credential: ClaudeCodeResolvedCredential | Missing = (
        Missing
        if runner.credential is Missing
        else await budget.within(runner.resolving(runner.credential, binary=runner.binary))
    )
    return _Prepared(
        launch=ClaudeCodeLaunch.of(
            config,
            binary=runner.binary,
            prompt=prompt_blocks(message.content),
            workspace=workspace,
            instructions=text,
            session=session,
            credential=credential,
            tools_server=tools_server,
            budget=budget.remaining(),
            base_url=None if runner.base_url is Missing else runner.base_url,
            # inside of the scope of the agent, so the run continues its trace
            trace_context=ctx.trace_context(),
            resource_attributes={
                "draive.agent": identity.name,
                "draive.agent.uri": identity.uri,
                "draive.thread": str(thread.identifier),
            },
        ).updating(handling=runner.handling),
        tools_server=tools_server is not None,
    )


@final
class _Budget:
    """The time of a call, started with it."""

    __slots__ = ("_deadline", "_timeout")

    def __init__(
        self,
        deadline: float,
        timeout: float,
        /,
    ) -> None:
        self._deadline: float = deadline
        self._timeout: float = timeout

    @classmethod
    def of(
        cls,
        timeout: float,
        /,
    ) -> _Budget:
        return cls(asyncio.get_running_loop().time() + timeout, timeout)

    def remaining(self) -> float:
        left: float = self._deadline - asyncio.get_running_loop().time()
        if left <= 0:
            raise ClaudeCodeTimedOut(timeout=self._timeout)

        return left

    async def within[Result](
        self,
        awaiting: Awaitable[Result],
        /,
    ) -> Result:
        # cancelling a step runs the cleanup of the context managers it enters
        limit: asyncio.Timeout = asyncio.timeout_at(self._deadline)
        try:
            async with limit:
                return await awaiting

        except TimeoutError:
            if limit.expired():
                raise ClaudeCodeTimedOut(timeout=self._timeout) from None

            raise


@asynccontextmanager
async def _serving(
    toolbox: Toolbox,
    grace: float,
    /,
) -> AsyncGenerator[Mapping[str, BasicValue] | None]:
    if not toolbox.tools:
        yield None
        return

    async with ClaudeCodeToolsBridge.serve(toolbox, grace=grace) as bridge:
        yield bridge.mcp_server


def _protected_directories(
    runner: ClaudeCodeRunner,
    /,
) -> Sequence[str]:
    # the refresh token of a login is never to be read by the run, whatever it can execute
    if isinstance(runner.credential, ClaudeCodeLocalLogin):
        return (os.path.abspath(os.path.expanduser(runner.credential.config_directory)),)

    return ()


def _installed_runner() -> ClaudeCodeRunner:
    if not ctx.contains_state(ClaudeCodeRunner):
        raise ClaudeCodeUnavailable("Enter a ClaudeCode disposable before calling the agent")

    return ctx.state(ClaudeCodeRunner)


def _resolved_config(
    config: ClaudeCodeConfig | None,
    /,
) -> ClaudeCodeConfig:
    return config or ctx.state(ClaudeCodeConfig)


def _current_thread() -> AgentThread:
    if not ctx.contains_state(AgentThread):
        raise ClaudeCodeException("AgentThread not specified")

    return ctx.state(AgentThread)


async def _resolved(
    instructions: Template | str,
    /,
) -> str:
    if isinstance(instructions, Template):
        return await TemplatesRepository.resolve_str(instructions)

    return instructions


async def _session(
    root: ClaudeCodeSessionRoot | None,
    /,
    *,
    workspace: ClaudeCodeWorkspace,
) -> ClaudeCodeSession:
    if root is None:
        return ClaudeCodeNoSession()

    # also a session which did not finish is stored, and can not be started again
    if await workspace.has_session(root.identifier):
        return ClaudeCodeResumedSession(identifier=root.identifier)

    return ClaudeCodeNewSession(identifier=root.identifier)


def _step(
    event: ClaudeCodeEvent,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    match event:
        case ClaudeCodeStarted(session_id=session_id):
            return (), streamed.updating(started=session_id)

        case ClaudeCodeDelta(text=text):
            chunks, streamed = _streaming(text, streamed)
            return chunks, streamed.updating(previewed=streamed.previewed + text)

        case ClaudeCodeText(text=text, parent=parent):
            if parent is None:  # the main agent
                return _completed(text, streamed)

            return _subagent_text(text, parent), streamed

        case ClaudeCodeToolUse() | ClaudeCodeToolResult():
            return (_tool_event(event),), streamed

        case ClaudeCodeResult():
            return (), streamed.updating(result=event)


def _completed(
    text: str,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    chunks: Sequence[_Chunk]
    if streamed.previewed.startswith(text):  # its deltas were streamed already
        chunks = ()
        streamed = streamed.updating(previewed=streamed.previewed[len(text) :])

    else:  # a preview which the block does not continue is stale, it would never match again
        chunks, streamed = _streaming(text, streamed.updating(previewed=""))

    return chunks, streamed.updating(separated=streamed.separated or bool(text.strip()))


def _streaming(
    text: str,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    # only line breaks are dropped between blocks, the indentation of a block is its content
    content: str = text.lstrip(_LINE_BREAKS) if streamed.separated or not streamed.text else text
    if not content:
        return (), streamed  # blank between blocks, the paragraph separates them already

    piece: str = f"{_PARAGRAPH}{content}" if streamed.separated else content
    return (TextContent.of(piece),), streamed.updating(text=streamed.text + piece, separated=False)


def _subagent_text(
    text: str,
    parent: str,
    /,
) -> Sequence[_Chunk]:
    if not text.strip():
        return ()

    return (ProcessingEvent.of("claude_code.subagent_text", text, meta={"parent": parent}),)


def _tool_event(
    event: ClaudeCodeToolUse | ClaudeCodeToolResult,
    /,
) -> ProcessingEvent:
    match event:
        case ClaudeCodeToolUse():
            return _tool_use(event)

        case ClaudeCodeToolResult():
            return _tool_result(event)


def _tool_use(
    event: ClaudeCodeToolUse,
    /,
) -> ProcessingEvent:
    return ProcessingEvent.of(
        "claude_code.tool_use",
        meta={
            "tool": event.tool,
            "identifier": event.identifier,
            "arguments": json.dumps(event.arguments, default=str),
            **({"parent": event.parent} if event.parent else {}),
        },
    )


def _tool_result(
    event: ClaudeCodeToolResult,
    /,
) -> ProcessingEvent:
    return ProcessingEvent.of(
        "claude_code.tool_result",
        event.content,
        meta={
            "identifier": event.identifier,
            "failed": event.failed,
            **({"parent": event.parent} if event.parent else {}),
        },
    )


def _failed(
    failure: ClaudeCodeFailure,
    /,
    *,
    session_id: str | None,
) -> ClaudeCodeException:
    if failure.startup_failure is not None:
        # the run never started - the setup is missing something, i.e. the dependencies of the
        # sandbox, which is no failure of a run
        return ClaudeCodeUnavailable(
            f"Claude Code did not start the run ({failure.startup_failure}): {failure.reason}"
        )

    return ClaudeCodeErrored.of(failure, session_id=session_id)


def _concluded(
    streamed: _Streamed,
    /,
) -> ClaudeCodeResult:
    if streamed.result is None:  # a custom runner which ended its stream without a result
        raise ClaudeCodeUnfinished(session_id=streamed.started)

    _record_result(streamed.result)
    return streamed.result


def _verify_authentication(
    started: ClaudeCodeStarted,
    credential: ClaudeCodeResolvedCredential | Missing,
    /,
) -> None:
    # never run on a local session of Claude Code - the one of the user or of an earlier login
    if credential is Missing:
        return

    if started.api_key_source != credential.reported_source:
        raise ClaudeCodeUnavailable(
            f"Claude Code authenticates with '{started.api_key_source}'"
            f" instead of the provided {credential.label}"
        )


def _connectors_of(
    started: ClaudeCodeStarted,
    connectors: ClaudeCodeConnectors,
    /,
) -> tuple[Sequence[str], Sequence[str]]:
    match connectors:
        case ClaudeCodeNoConnectors():
            return (), ()

        case ClaudeCodeAccountConnectors():
            # connectors removed by the filters are not reported by Claude Code at all
            return started.unavailable_connectors, started.failed_connectors


def _named(
    names: Sequence[str],
    /,
) -> str:
    more: int = len(names) - _REPORTED_CONNECTORS
    return ", ".join(names[:_REPORTED_CONNECTORS]) + (f" and {more} more" if more > 0 else "")


def _report_started(
    config: ClaudeCodeConfig,
    started: ClaudeCodeStarted,
    connectors: ClaudeCodeConnectors,
    /,
    *,
    tools_server: bool,
) -> None:
    unavailable: Sequence[str]
    failed: Sequence[str]
    unavailable, failed = _connectors_of(started, connectors)
    ctx.record_info(
        attributes={
            "claude_code.session": started.session_id,
            "claude_code.model": started.model,
            "claude_code.version": started.version,
            "claude_code.permission_mode": started.permission_mode,
            "claude_code.tools": list(started.tools),
            "claude_code.mcp_servers": [server.name for server in started.mcp_servers],
            "claude_code.mcp_failed": list(started.failed_mcp_servers),
            "claude_code.connectors_unavailable": list(unavailable[:_REPORTED_CONNECTORS]),
        },
    )
    # a server which settings filtered out is not reported at all, so it has to be connected
    if tools_server and not any(
        server.name == TOOLS_SERVER_KEY and server.connected for server in started.mcp_servers
    ):
        raise ClaudeCodeUnavailable(
            "the draive tools server of the run did not connect, the agent would run without"
            " its tools"
        )

    if started.failed_mcp_servers:
        ctx.log_warning(
            f"Claude Code could not connect MCP servers: {', '.join(started.failed_mcp_servers)}"
        )

    # connectors which need an authorization are only recorded - most were never authorized by
    # the account, a warning about them would come with every run
    if failed:
        ctx.log_warning(f"Claude Code could not connect connectors: {_named(failed)}")

    if leaked := ClaudeCodeLaunch.leaked_plugins(config, started.plugins):
        ctx.log_warning(
            "Claude Code loaded built-in plugins unknown to the isolating settings, which are"
            f" not disabled: {', '.join(leaked)}"
        )

    if enforced := ClaudeCodeLaunch.enforced_plugins(config, started.plugins):
        ctx.log_info(
            "Claude Code loaded built-in plugins enforced by the organization of the account:"
            f" {', '.join(enforced)}"
        )


def _record_result(
    result: ClaudeCodeResult,
    /,
) -> None:
    for usage in result.usage:
        record_usage_metrics(
            provider=_PROVIDER,
            model=usage.model,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cache_read_tokens,
            output_tokens=usage.output_tokens,
        )

    match result.outcome:
        case ClaudeCodeFailure(terminal_reason=terminal_reason):
            reason: str = terminal_reason or "failed"

        case ClaudeCodeSuccess():
            reason = "completed"

    if result.cost_usd is not None:
        ctx.record_info(
            metric="agent.claude_code.cost",
            value=result.cost_usd,
            unit="usd",
            kind="counter",
            attributes={"claude_code.terminal_reason": reason},
        )

    ctx.record_info(
        attributes={
            "claude_code.session": result.session_id,
            "claude_code.turns": result.turns,
            "claude_code.failed": result.failed,
        }
    )


def _summary(
    result: ClaudeCodeResult,
    /,
) -> ProcessingEvent:
    return ProcessingEvent.of(
        "claude_code.result",
        meta={
            "session": result.session_id,
            "turns": result.turns,
            "duration_ms": result.duration_ms,
            "cost_usd": result.cost_usd,
            "permission_denials": result.permission_denials,
        },
    )
