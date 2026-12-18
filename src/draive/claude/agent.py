import asyncio
import json
import os
from collections.abc import AsyncGenerator, Awaitable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Final, final, overload
from urllib.parse import quote

from haiway import BasicValue, Default, Meta, MetaValues, Missing, State, ctx

from draive.agents import Agent, AgentIdentity, AgentMessage, AgentThread
from draive.claude._storage import ClaudeCodeSessionRoot
from draive.claude.config import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeConfig,
    ClaudeCodeConnectors,
    ClaudeCodeNoConnectors,
)
from draive.claude.credentials import (
    ClaudeCodeApiKey,
    ClaudeCodeLocalLogin,
    ClaudeCodeOAuthToken,
    ClaudeCodeResolvedCredential,
)
from draive.claude.events import (
    ClaudeCodeCompacted,
    ClaudeCodeDelta,
    ClaudeCodeEvent,
    ClaudeCodeFailure,
    ClaudeCodeRateLimit,
    ClaudeCodeReasoning,
    ClaudeCodeReasoningDelta,
    ClaudeCodeRequestFinished,
    ClaudeCodeRequestStarted,
    ClaudeCodeResult,
    ClaudeCodeRetrying,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
    ClaudeCodeText,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.login import ClaudeCodeLoginFile
from draive.claude.prompt import prompt_blocks
from draive.claude.sessions import (
    ClaudeCodeNewSession,
    ClaudeCodeNoSession,
    ClaudeCodeResumedSession,
    ClaudeCodeSession,
    ClaudeCodeSessions,
    record_session,
)
from draive.claude.tools import TOOLS_SERVER_KEY, ClaudeCodeToolsBridge
from draive.claude.types import (
    ClaudeCodeErrored,
    ClaudeCodeException,
    ClaudeCodeRunner,
    ClaudeCodeStructuredOutputMissing,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.models import record_usage_metrics
from draive.multimodal import (
    ArtifactContent,
    MultimodalContentPart,
    Template,
    TemplatesRepository,
    TextContent,
)
from draive.skills import Skill
from draive.tools import Tool, Toolbox
from draive.utils import ProcessingEvent

__all__ = ("claude_code_agent",)

_PROVIDER: Final[str] = "claude_code"
_UNAUTHORIZED: Final[int] = 401  # HTTP status of a rejected credential
# connectors named by the record and the warning, the rest is counted
_REPORTED_CONNECTORS: Final[int] = 10

type _Chunk = MultimodalContentPart | ProcessingEvent

_PARAGRAPH: Final[str] = "\n\n"  # separates the text blocks of the main agent
_LINE_BREAKS: Final[str] = "\r\n"
_STRUCTURED_OUTPUT_CATEGORY: Final[str] = "claude_code.structured_output"


@final
class _Streamed(State):
    """What was streamed of a run so far, the only source of its text, session and result."""

    previewed: str = ""  # streamed deltas which their complete block is not to repeat
    text: str = ""  # text of the main agent exactly as it was streamed
    separated: bool = False  # a block of the text ended, the next one starts a paragraph
    reasoned: str = ""  # streamed thinking deltas which their complete block is not to repeat
    # API requests of the main agent by their message, until their usage is complete
    requests: Mapping[str, ClaudeCodeRequestStarted] = Default(
        factory=dict[str, ClaudeCodeRequestStarted]
    )
    started: ClaudeCodeStarted | None = None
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
    ``claude_code.tool_use``, ``claude_code.tool_result`` and ``claude_code.result``, with
    ``claude_code.reasoning``, ``claude_code.subagent_text``, ``claude_code.usage`` (each API
    request of the main agent), ``claude_code.compaction``, ``claude_code.retry`` and
    ``claude_code.rate_limit`` when Claude Code reports them. With ``output_schema`` of the
    configuration the structured output is yielded as an ``ArtifactContent`` of the category
    ``claude_code.structured_output`` before the result. The usage of the result is of the call
    only, also when it resumes a session - its token usage and cost per model are recorded as
    metrics.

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
        to Claude Code - its handling is not ``response`` or its name is not accepted. A run
        also raises it at its start, before Claude Code is launched, when
        ``ClaudeCodeConfig.skills`` holds two skills of one name, a dynamic skill, a skill whose
        description holds a control character other than whitespace, or a skill file path
        holding a control, space or bidirectional character.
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
        streamed: _Streamed = _Streamed()
        try:
            if not ctx.contains_state(ClaudeCodeRunner):
                raise ClaudeCodeUnavailable(
                    "Enter a ClaudeCode disposable before calling the agent"
                )

            runner: ClaudeCodeRunner = ctx.state(ClaudeCodeRunner)
            resolved: ClaudeCodeConfig = config or ctx.state(ClaudeCodeConfig)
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
            stream = runner.running(prepared.launch)
            async for event in stream:
                if isinstance(event, ClaudeCodeStarted):
                    _verify_authentication(event, credential)
                    _report_started(resolved, event, tools_server=tools_server)
                    await _record(budget, prepared.root, identity, thread)

                _wake_on_rejection(event, prepared.login)

                chunks, streamed = _step(event, streamed, deltas=resolved.stream_deltas)
                for chunk in chunks:
                    yield chunk

            result: ClaudeCodeResult = _concluded(
                streamed, structured=resolved.output_schema is not Missing
            )
            match result.outcome:
                case ClaudeCodeFailure() as failure:
                    raise _failed(failure, session_id=result.session_id)

                case ClaudeCodeSuccess() as success:
                    for chunk in _succeeded(success, streamed, result=result):
                        yield chunk

        except ClaudeCodeException as exc:
            raised = exc  # reported once the run is released, see below

        finally:
            await _released(stream, stack, raised)

        if raised is not None:
            # after the process, the tools and the lock are released - a consumer holding on to
            # the event does not keep them, and nothing is yielded while the call is closed
            ctx.record_info(attributes={"claude_code.failed": True})
            yield ProcessingEvent.of("claude_code.failed", meta=_failure_meta(raised, streamed))
            raise raised


def _wake_on_rejection(
    event: ClaudeCodeEvent,
    login: ClaudeCodeLoginFile | None,
    /,
) -> None:
    # the run retries within a second or two, a renewed login has to be in its credentials file
    # by then - the stored one is read at once instead of at the next interval
    if (
        login is not None
        and isinstance(event, ClaudeCodeRetrying)
        and event.error_status == _UNAUTHORIZED
    ):
        login.wake()


def _failure_meta(
    raised: ClaudeCodeException,
    streamed: _Streamed,
    /,
) -> MetaValues:
    kind: str
    match raised:
        case ClaudeCodeErrored():
            kind = raised.kind

        case ClaudeCodeStructuredOutputMissing():
            kind = "structured_output"

        case _:  # not the failure of a run which ended with its result
            return {"error": type(raised).__name__}

    # both are raised only for the result of the run
    stats: MetaValues = {} if streamed.result is None else _stats(streamed.result, streamed.started)
    return {"error": type(raised).__name__, "kind": kind, **stats}


def _succeeded(
    success: ClaudeCodeSuccess,
    streamed: _Streamed,
    /,
    *,
    result: ClaudeCodeResult,
) -> Sequence[_Chunk]:
    chunks: list[_Chunk] = []
    if not streamed.text.strip() and success.text:
        chunks.append(TextContent.of(success.text))  # nothing else carried the text

    if success.structured_output is not Missing:
        chunks.append(
            ArtifactContent.of(success.structured_output, category=_STRUCTURED_OUTPUT_CATEGORY)
        )

    chunks.append(ProcessingEvent.of("claude_code.result", meta=_stats(result, streamed.started)))
    return chunks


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
    root: ClaudeCodeSessionRoot | None
    login: ClaudeCodeLoginFile | None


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
    # held until the run is over, the next call of the thread continues it
    root: ClaudeCodeSessionRoot | None = (
        None
        if sessions is None
        else await budget.within(
            stack.enter_async_context(
                sessions.opened(ClaudeCodeSessions.identifier(identity.uri, thread.identifier))
            )
        )
    )

    workspace: ClaudeCodeWorkspace = await budget.within(
        stack.enter_async_context(
            ClaudeCodeWorkspace.prepare(config, root, protected=_protected_directories(runner))
        )
    )
    # every run gets a token which is valid now, a login is exited before its workspace
    login: ClaudeCodeLoginFile | None = None
    credential: ClaudeCodeResolvedCredential | Missing = Missing
    if runner.credential is not Missing:
        match runner.credential:
            case ClaudeCodeLocalLogin() as local:
                login = await budget.within(
                    stack.enter_async_context(ClaudeCodeLoginFile.held(local, workspace))
                )
                credential = login.token

            case ClaudeCodeApiKey() | ClaudeCodeOAuthToken() as value:
                credential = value

    tools_server: Mapping[str, BasicValue] | None = await budget.within(
        stack.enter_async_context(_serving(toolbox, config.skills, config.stop_grace))
    )
    if "project" in config.setting_sources and await budget.within(workspace.reaches_user_agents()):
        ctx.log_warning(
            "Claude Code loads the subagents of ~/.claude of the user as the ones of"
            " the project, the working directory is within the home and outside of"
            " a git repository"
        )

    session: ClaudeCodeSession = await budget.within(_session(root, workspace=workspace))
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
        root=root,
        login=login,
    )


async def _record(
    budget: _Budget,
    root: ClaudeCodeSessionRoot | None,
    identity: AgentIdentity,
    thread: AgentThread,
    /,
) -> None:
    # only a session which Claude Code established is recorded
    if root is not None:
        await budget.within(record_session(root, identity.uri, thread.identifier))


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
    skills: Sequence[Skill],
    grace: float,
    /,
) -> AsyncGenerator[Mapping[str, BasicValue] | None]:
    if not toolbox.tools and not skills:
        yield None
        return

    async with ClaudeCodeToolsBridge.serve(toolbox, skills=skills, grace=grace) as bridge:
        yield bridge.mcp_server


def _protected_directories(
    runner: ClaudeCodeRunner,
    /,
) -> Sequence[str]:
    # the login of the user is never to be read by the run, whatever it can execute
    if isinstance(runner.credential, ClaudeCodeLocalLogin):
        return (os.path.abspath(ClaudeCodeLoginFile.directory(runner.credential)),)

    return ()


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
    *,
    deltas: bool,
) -> tuple[Sequence[_Chunk], _Streamed]:
    match event:
        case ClaudeCodeDelta() | ClaudeCodeReasoningDelta() if not deltas:
            return (), streamed  # the run streams them always, for the usage of its requests

        case (
            ClaudeCodeStarted()
            | ClaudeCodeRequestStarted()
            | ClaudeCodeRequestFinished()
            | ClaudeCodeResult()
        ):
            return _noted(event, streamed)

        case ClaudeCodeDelta(text=text):
            chunks, streamed = _streaming(text, streamed)
            return chunks, streamed.updating(previewed=streamed.previewed + text)

        case ClaudeCodeText(text=text, parent=parent):
            return _block(text, parent, streamed)

        case ClaudeCodeReasoningDelta() | ClaudeCodeReasoning():
            return _reasoned(event, streamed)

        case (
            ClaudeCodeToolUse()
            | ClaudeCodeToolResult()
            | ClaudeCodeCompacted()
            | ClaudeCodeRetrying()
            | ClaudeCodeRateLimit()
        ):
            return (_reported(event),), streamed


def _noted(
    event: ClaudeCodeStarted
    | ClaudeCodeRequestStarted
    | ClaudeCodeRequestFinished
    | ClaudeCodeResult,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    match event:
        case ClaudeCodeStarted():
            return (), streamed.updating(started=event)

        case ClaudeCodeRequestStarted():
            return (), streamed.updating(requests={**streamed.requests, event.message_id: event})

        case ClaudeCodeRequestFinished():
            started: ClaudeCodeRequestStarted | None = streamed.requests.get(event.message_id)
            if started is None:
                return (), streamed  # its start was not reported, the usage would be incomplete

            usage: ProcessingEvent = ProcessingEvent.of(
                "claude_code.usage",
                meta={
                    "model": started.model,
                    "message_id": started.message_id,
                    "input_tokens": started.input_tokens,
                    "output_tokens": event.output_tokens,
                    "cache_read_tokens": started.cache_read_tokens,
                    "cache_write_tokens": started.cache_creation_tokens,
                    **({"ttft_ms": started.ttft_ms} if started.ttft_ms is not None else {}),
                },
            )
            return (usage,), streamed.updating(
                requests={
                    identifier: request
                    for identifier, request in streamed.requests.items()
                    if identifier != event.message_id
                }
            )

        case ClaudeCodeResult():
            return (), streamed.updating(result=event)


def _block(
    text: str,
    parent: str | None,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    if parent is None:  # the main agent
        return _completed(text, streamed)

    return _subagent_text(text, parent), streamed


def _reasoned(
    event: ClaudeCodeReasoningDelta | ClaudeCodeReasoning,
    streamed: _Streamed,
    /,
) -> tuple[Sequence[_Chunk], _Streamed]:
    match event:
        case ClaudeCodeReasoningDelta(text=text):
            return (_reasoning(text, parent=None, delta=True),), streamed.updating(
                reasoned=streamed.reasoned + text
            )

        case ClaudeCodeReasoning(text=text, parent=parent):
            if parent is not None:  # the preview is of the main agent only
                return (_reasoning(text, parent=parent, delta=False),), streamed

            if streamed.reasoned.startswith(text):  # its deltas were streamed
                return (), streamed.updating(reasoned=streamed.reasoned[len(text) :])

            # a preview which the block does not continue is stale, it would never match again
            return (_reasoning(text, parent=None, delta=False),), streamed.updating(reasoned="")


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


def _reasoning(
    text: str,
    /,
    *,
    parent: str | None,
    delta: bool,
) -> ProcessingEvent:
    return ProcessingEvent.of(
        "claude_code.reasoning",
        text,
        meta={
            **({"delta": True} if delta else {}),
            **({"parent": parent} if parent else {}),
        },
    )


def _reported(
    event: ClaudeCodeToolUse
    | ClaudeCodeToolResult
    | ClaudeCodeCompacted
    | ClaudeCodeRetrying
    | ClaudeCodeRateLimit,
    /,
) -> ProcessingEvent:
    match event:
        case ClaudeCodeToolUse():
            return _tool_use(event)

        case ClaudeCodeToolResult():
            return _tool_result(event)

        case ClaudeCodeCompacted():
            return ProcessingEvent.of(
                "claude_code.compaction",
                meta={
                    "trigger": event.trigger,
                    "pre_tokens": event.pre_tokens,
                    **({"post_tokens": event.post_tokens} if event.post_tokens is not None else {}),
                },
            )

        case ClaudeCodeRetrying():
            return ProcessingEvent.of(
                "claude_code.retry",
                meta={
                    "attempt": event.attempt,
                    "max_retries": event.max_retries,
                    "delay_ms": event.delay_ms,
                    **(
                        {"error_status": event.error_status}
                        if event.error_status is not None
                        else {}
                    ),
                    **({"error": event.error} if event.error is not None else {}),
                },
            )

        case ClaudeCodeRateLimit():
            return ProcessingEvent.of(
                "claude_code.rate_limit",
                meta={
                    "status": event.status,
                    **(
                        {"rate_limit_type": event.rate_limit_type}
                        if event.rate_limit_type is not None
                        else {}
                    ),
                    **({"resets_at": event.resets_at} if event.resets_at is not None else {}),
                    **({"utilization": event.utilization} if event.utilization is not None else {}),
                    **(
                        {"overage_status": event.overage_status}
                        if event.overage_status is not None
                        else {}
                    ),
                },
            )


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
    *,
    structured: bool,
) -> ClaudeCodeResult:
    result: ClaudeCodeResult | None = streamed.result
    if result is None:  # a custom runner which ended its stream without a result
        raise ClaudeCodeUnfinished(
            session_id=None if streamed.started is None else streamed.started.session_id
        )

    missing: bool = (
        structured
        and isinstance(result.outcome, ClaudeCodeSuccess)
        and result.outcome.structured_output is Missing
    )
    # a run without its required structured output is recorded as the failure it is
    _record_result(result, failed=result.failed or missing)
    if missing:
        raise ClaudeCodeStructuredOutputMissing(session_id=result.session_id)

    return result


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
    /,
    *,
    tools_server: bool,
) -> None:
    unavailable: Sequence[str]
    failed: Sequence[str]
    unavailable, failed = _connectors_of(started, config.connectors)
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
            "claude_code.mcp_server_errors": [
                f"{error.name}: {error.category}" for error in started.mcp_server_errors
            ],
            "claude_code.plugin_errors": [
                f"{error.name}: {error.category}" for error in started.plugin_errors
            ],
        },
    )
    # a server which settings filtered out is not reported at all, so it has to be connected
    if tools_server and not any(
        server.name == TOOLS_SERVER_KEY and server.connected for server in started.mcp_servers
    ):
        raise ClaudeCodeUnavailable(
            "the draive tools server of the run did not connect, the agent would run without"
            " its tools - they need Claude Code 2.1.292 or newer, which the run launches with"
            " MCP_SDK_GENERATION=v2 and MCP_PROTOCOL_NEGOTIATION=auto"
        )

    if started.failed_mcp_servers:
        ctx.log_warning(
            f"Claude Code could not connect MCP servers: {', '.join(started.failed_mcp_servers)}"
        )

    # connectors which need an authorization are only recorded - most were never authorized by
    # the account, a warning about them would come with every run
    if failed:
        ctx.log_warning(f"Claude Code could not connect connectors: {_named(failed)}")

    if started.mcp_server_errors:
        ctx.log_warning(
            "Claude Code skipped MCP servers of an invalid configuration: "
            + ", ".join(f"{error.name} ({error.category})" for error in started.mcp_server_errors)
        )

    if started.plugin_errors:
        ctx.log_warning(
            "Claude Code did not load plugins: "
            + ", ".join(f"{error.name} ({error.category})" for error in started.plugin_errors)
        )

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
    *,
    failed: bool,
) -> None:
    match result.outcome:
        case ClaudeCodeFailure(terminal_reason=terminal_reason):
            reason: str = terminal_reason or "failed"

        case ClaudeCodeSuccess():
            reason = "failed" if failed else "completed"

    # of this run only, the totals of the session would count its earlier runs again
    for usage in result.usage:
        record_usage_metrics(
            provider=_PROVIDER,
            model=usage.model,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cache_read_tokens,
            cache_write_input_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_output_tokens=usage.thinking_tokens,
        )
        if usage.cost_usd is not None:
            ctx.record_info(
                metric="agent.claude_code.cost",
                value=usage.cost_usd,
                unit="usd",
                kind="counter",
                attributes={
                    "model.provider": _PROVIDER,
                    "model.name": usage.model,
                    "claude_code.terminal_reason": reason,
                },
            )

    ctx.record_info(
        attributes={
            "claude_code.session": result.session_id,
            "claude_code.turns": result.turns,
            "claude_code.failed": failed,
        }
    )


def _stats(
    result: ClaudeCodeResult,
    started: ClaudeCodeStarted | None,
    /,
) -> MetaValues:
    optional: Mapping[str, BasicValue] = {
        "cost_usd": result.cost_usd,
        "stop_reason": result.stop_reason,
        "ttft_ms": result.ttft_ms,
        "terminal_reason": result.terminal_reason,
        "session_cost_usd": result.session_cost_usd,
        "session_duration_api_ms": result.session_duration_api_ms,
        "model": None if started is None else started.model,
        "version": None if started is None else started.version,
    }
    return {
        "session": result.session_id,
        "turns": result.turns,
        "duration_ms": result.duration_ms,
        "permission_denials": len(result.permission_denials),
        # the names only, the input of a denied tool can carry anything
        "denied_tools": [denial.tool for denial in result.permission_denials],
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cache_read_tokens": result.cache_read_tokens,
        "cache_write_tokens": result.cache_write_tokens,
        "thinking_tokens": result.thinking_tokens,
        "web_search_requests": result.web_search_requests,
        **{key: value for key, value in optional.items() if value is not None},
        "models": {
            usage.model: {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_creation_tokens,
                "thinking_tokens": usage.thinking_tokens,
                "web_search_requests": usage.web_search_requests,
                **{
                    key: value
                    for key, value in {
                        "cost_usd": usage.cost_usd,
                        "context_window": usage.context_window,
                        "max_output_tokens": usage.max_output_tokens,
                    }.items()
                    if value is not None
                },
            }
            for usage in result.usage
        },
    }
