import asyncio
import errno
import json
import os
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Final, NamedTuple, final
from uuid import uuid4

from haiway import BasicObject, BasicValue, Missing, State, Subprocess, ctx

from draive.claude._settings import json_value
from draive.claude._storage import unavailable_on_os_error
from draive.claude._wire import (
    WireCanUseTool,
    WireControlCancel,
    WireControlRequest,
    WireControlResponse,
    WireEntry,
    WireErrorResult,
    WireInitialized,
    WireInitializeFailure,
    WireInitializeSuccess,
    WireMalformedPermission,
    WireMalformedResult,
    WireMessage,
    WireNamed,
    WireOther,
    WireSuccessResult,
    WireSuggestion,
    WireUnrecognized,
    WireUnsupportedControl,
    decode_message,
)
from draive.claude.credentials import (
    ClaudeCodeAccessToken,
    ClaudeCodeApiKey,
    ClaudeCodeOAuthToken,
)
from draive.claude.events import (
    ClaudeCodeEvent,
    ClaudeCodeFailure,
    ClaudeCodeResult,
    ClaudeCodeStarted,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
    events_of,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.permissions import (
    DENIED_WITHOUT_HANDLER,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDeny,
    ClaudeCodePermissionHandling,
    ClaudeCodePermissionRequest,
    ClaudeCodePermissionRule,
)
from draive.claude.types import (
    ClaudeCodeEnded,
    ClaudeCodeFailed,
    ClaudeCodeHandlerFailed,
    ClaudeCodeOutputTooLarge,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.claude.workspace import CREDENTIALS_FILE, ClaudeCodeWorkspace
from draive.utils._pipes import Lines, OutputOverLimit
from draive.utils._processes import (
    ProcessHold,
    ProcessStartFailed,
    ProcessStopFailed,
    held_process,
)
from draive.utils._tasks import abandon, completed

__all__ = ("run_process",)

# the output of a process which exited is complete once reads waited this long for more of it,
# whoever else holds its pipe
_OUTPUT_DRAIN: Final[float] = 1.0
# the turn ended by an interrupt - reported as a failed result
_INTERRUPTED: Final[tuple[str, ...]] = ("aborted_streaming", "aborted_tools")
# a sandbox which could not start is reported by the result of the run when it is missing, when it
# is broken every command fails with this text as its whole result instead
_SANDBOX_FAILURES: Final[tuple[str, ...]] = (
    "Sandbox is required but failed to initialize",
    "Sandbox is enabled but failed to initialize",
)
_SANDBOX_REASON_LIMIT: Final[int] = 300


def _drained_within(
    grace: float,
    /,
) -> float:
    # whoever waits for a process to exit or flush waits at least for its output to drain, also
    # when the grace to stop it is shorter
    return max(grace, _OUTPUT_DRAIN)


@final
class _Observed(State):
    """What was seen of a run so far, the only source of its session and its result."""

    started: str | None = None
    result: ClaudeCodeResult | None = None
    commands: Sequence[str] = ()  # identifiers of the uses of `Bash`

    @property
    def session_id(self) -> str | None:
        return (self.result.session_id if self.result is not None else None) or self.started

    def after(
        self,
        event: ClaudeCodeEvent,
        /,
    ) -> _Observed:
        match event:
            case ClaudeCodeStarted():
                return self.updating(started=event.session_id)

            case ClaudeCodeResult():
                return self.updating(result=event)

            case ClaudeCodeToolUse(identifier=identifier, tool="Bash"):
                return self.updating(commands=(*self.commands, identifier))

            case _:
                return self


def _credential_pipe(
    credential: str,
    /,
) -> int:
    # the size of a credential is bounded by its type to fit the capacity of a pipe
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, credential.encode())

    except BaseException:
        os.close(read_fd)  # the descriptor would not be closed by dropping its number
        raise

    finally:
        os.close(write_fd)

    return read_fd


async def _next_line(
    lines: Lines,
    observed: _Observed,
    /,
) -> bytes:
    try:
        return await lines.next()

    except OutputOverLimit:
        raise ClaudeCodeOutputTooLarge(session_id=observed.session_id) from None


async def _exit_code(
    process: Subprocess,
    timeout: float,
    /,
) -> int | None:
    try:
        return await asyncio.wait_for(process.wait(), timeout)

    except TimeoutError:
        return None  # still running


@final
class _Input:
    """The only writer of the input of the process, one line at a time.

    The input is never closed here, its end is the first step of the stop of the process.
    """

    __slots__ = ("_closed", "_grace", "_lock", "_stdin")

    def __init__(
        self,
        stdin: asyncio.StreamWriter,
        /,
        *,
        grace: float,
    ) -> None:
        self._stdin: asyncio.StreamWriter = stdin
        self._grace: float = _drained_within(grace)
        self._lock: asyncio.Lock = asyncio.Lock()
        self._closed: bool = False

    async def send(
        self,
        payload: Mapping[str, BasicValue],
        /,
    ) -> None:
        # escaped to ASCII, text which can not be encoded - a lone surrogate - would not be sent
        await self.line(json.dumps(payload, default=json_value))

    async def line(
        self,
        line: str,
        /,
    ) -> None:
        # lines are written in order, none is dropped while it waits for the ones before it
        async with self._lock:
            if self._closed:
                return

            try:
                self._stdin.write(line.encode() + b"\n")
                # only the flush is bounded - a process which does not read must not hold back
                # whoever is stopping it, the line stays buffered for when it does
                await asyncio.wait_for(self._stdin.drain(), self._grace)

            except TimeoutError:
                pass

            except BrokenPipeError, ConnectionResetError:
                self._closed = True  # the process ended already, its output tells why

    async def interrupt(self) -> None:
        await self.send(
            {
                "type": "control_request",
                "request_id": f"draive-interrupt-{uuid4().hex}",
                "request": {"subtype": "interrupt"},
            }
        )

    async def respond(
        self,
        request_id: str,
        /,
        *,
        response: Mapping[str, BasicValue] | None = None,
        error: str | None = None,
    ) -> None:
        body: dict[str, BasicValue] = {"request_id": request_id}
        if error is None:
            body["subtype"] = "success"
            body["response"] = response if response is not None else {}

        else:
            body["subtype"] = "error"
            body["error"] = error

        await self.send({"type": "control_response", "response": body})


def _session_rules(
    rules: Sequence[ClaudeCodePermissionRule],
    /,
) -> list[BasicValue]:
    # the only updates ever sent, bound to the session - never to the settings files
    grouped: dict[str, list[BasicValue]] = {}
    for rule in rules:
        value: dict[str, BasicValue] = {"toolName": rule.tool}
        if rule.content is not None:
            value["ruleContent"] = rule.content

        grouped.setdefault(rule.behavior, []).append(value)

    return [
        {"type": "addRules", "rules": values, "behavior": behavior, "destination": "session"}
        for behavior, values in grouped.items()
    ]


def _suggested_rules(
    suggestions: Sequence[WireSuggestion | WireUnrecognized],
    /,
) -> Sequence[ClaudeCodePermissionRule]:
    rules: list[ClaudeCodePermissionRule] = []
    for suggestion in suggestions:
        if not isinstance(suggestion, WireSuggestion):
            continue  # other updates are not offered

        for rule in suggestion.rules:
            if isinstance(rule, WireUnrecognized) or not rule.tool_name:
                continue

            rules.append(
                ClaudeCodePermissionRule(
                    tool=rule.tool_name,
                    content=rule.rule_content,
                    behavior=suggestion.behavior,
                )
            )

    return tuple(rules)


def _permission_response(
    decision: ClaudeCodePermissionAllow | ClaudeCodePermissionDeny,
    /,
) -> Mapping[str, BasicValue]:
    match decision:
        case ClaudeCodePermissionAllow():
            allowed: dict[str, BasicValue] = {"behavior": "allow"}
            if decision.updated_input is not Missing:
                allowed["updatedInput"] = dict(decision.updated_input)

            if updates := _session_rules(decision.session_rules):
                allowed["updatedPermissions"] = updates

            return allowed

        case ClaudeCodePermissionDeny():
            denied: dict[str, BasicValue] = {"behavior": "deny", "message": decision.message}
            if decision.interrupt:
                denied["interrupt"] = True

            return denied


def _permission_request(
    request: WireCanUseTool,
    /,
) -> ClaudeCodePermissionRequest | None:
    if not request.tool_name:
        return None

    return ClaudeCodePermissionRequest(
        tool_name=request.tool_name,
        input=request.input,
        tool_use_id=request.tool_use_id,
        description=request.description,
        decision_reason=request.decision_reason,
        blocked_path=request.blocked_path,
        title=request.title,
        display_name=request.display_name,
        agent_id=request.agent_id,
        suggested_rules=(
            ()
            if request.suppress_always_allow_rule
            else _suggested_rules(request.permission_suggestions)
        ),
    )


@final
class _Handlers:
    """Permission requests in flight, each decided by the handler in its own task."""

    __slots__ = ("_grace", "_handling", "_input", "_stop_run", "_stopped", "_tasks", "failure")

    def __init__(
        self,
        handling: ClaudeCodePermissionHandling | Missing,
        input: _Input,  # noqa: A002
        /,
        *,
        grace: float,
        stop_run: Callable[[], None],
    ) -> None:
        self._handling: ClaudeCodePermissionHandling | Missing = handling
        self._input: _Input = input
        self._grace: float = grace
        # ends the turn once a handler failed
        self._stop_run: Callable[[], None] = stop_run
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._stopped: bool = False
        self.failure: str | None = None

    async def request(
        self,
        request_id: str,
        wire: WireCanUseTool | None,
        /,
    ) -> None:
        request: ClaudeCodePermissionRequest | None = (
            None if wire is None else _permission_request(wire)
        )
        if request is None:
            await self._input.respond(request_id, error="Malformed permission request")
            return

        ctx.record_info(
            event="claude_code.permission.requested",
            attributes={
                "claude_code.tool": request.tool_name,
                "claude_code.tool_use_id": request.tool_use_id,
            },
        )
        handling: ClaudeCodePermissionHandling | Missing = self._handling
        if self._stopped or handling is Missing:  # a request buffered before the stop
            await self._decided(
                request_id,
                request,
                ClaudeCodePermissionDeny(message=DENIED_WITHOUT_HANDLER),
            )
            return

        task: asyncio.Task[None] = asyncio.create_task(self._decide(handling, request_id, request))
        self._tasks[request_id] = task
        task.add_done_callback(partial(self._finished, request_id))

    def _finished(
        self,
        request_id: str,
        task: asyncio.Task[None],
        /,
    ) -> None:
        if self._tasks.get(request_id) is task:
            del self._tasks[request_id]

    async def _decide(
        self,
        handling: ClaudeCodePermissionHandling,
        request_id: str,
        request: ClaudeCodePermissionRequest,
        /,
    ) -> None:
        async with ctx.scope("claude_code.permission"):
            failure: str
            try:
                decision = await handling(request)

            except Exception as exc:
                # errors of a handler can carry secrets, only the type may be kept
                failure = type(exc).__name__

            else:
                match decision:
                    case ClaudeCodePermissionAllow() | ClaudeCodePermissionDeny():
                        try:
                            await self._decided(request_id, request, decision)

                        except Exception as exc:
                            # an answer which can not be sent leaves the process waiting for it
                            failure = type(exc).__name__

                        else:
                            return

                    case _:  # a handler returning anything else
                        failure = "InvalidDecision"

        self.failure = self.failure or failure
        self._stop_run()

    async def _decided(
        self,
        request_id: str,
        request: ClaudeCodePermissionRequest,
        decision: ClaudeCodePermissionAllow | ClaudeCodePermissionDeny,
        /,
    ) -> None:
        ctx.record_info(
            event="claude_code.permission.decided",
            attributes={
                "claude_code.tool": request.tool_name,
                "claude_code.tool_use_id": request.tool_use_id,
                "claude_code.decision": decision.type,
            },
        )
        await self._input.respond(request_id, response=_permission_response(decision))

    def withdraw(
        self,
        request_id: str,
        /,
    ) -> None:
        if (task := self._tasks.get(request_id)) is not None and not task.cancelling():
            task.cancel()

    def cancel(self) -> None:
        for task in tuple(self._tasks.values()):
            if not task.cancelling():  # a second cancellation would cut its cleanup short
                task.cancel()

    def stop(self) -> None:
        """The turn is being stopped, nothing is to be approved anymore."""
        self._stopped = True
        self.cancel()

    async def abandon(self) -> None:
        await abandon(tuple(self._tasks.values()), grace=self._grace)


@final
class _Stopper:
    """Limit of the duration of a run and the way to stop it.

    The turn is interrupted first - the session stays resumable - and the process released to
    its hold after the grace period, which closes its input, terminates and kills it. A result
    arriving ends the escalation, the run ends on its own then. The release does not wait for
    whoever consumes the run, a paused consumer included.
    """

    __slots__ = (
        "_escalation",
        "_grace",
        "_hold",
        "_input",
        "_on_stop",
        "_timer",
        "expired",
        "settled",
    )

    def __init__(
        self,
        hold: ProcessHold,
        input: _Input,  # noqa: A002
        /,
        *,
        timeout: float,
        grace: float,
        on_stop: Callable[[], None],
    ) -> None:
        self._hold: ProcessHold = hold
        self._input: _Input = input
        self._grace: float = grace
        self._on_stop: Callable[[], None] = on_stop
        self.expired: bool = False
        self.settled: bool = False
        self._escalation: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle = asyncio.get_running_loop().call_later(
            timeout, self._expire
        )

    def _expire(self) -> None:
        self.expired = True
        self.stop()

    def stop(self) -> None:
        """Begin stopping the turn, once."""
        if self._escalation is not None or self.settled:
            return

        self._on_stop()
        self._escalation = asyncio.create_task(self._escalate())

    async def _escalate(self) -> None:
        try:
            # taken while the process is the parent of what its tools run - the interrupt stops
            # them, which can leave what they detached without a parent
            await self._hold.process.snapshot()
            await self._input.interrupt()
            await asyncio.sleep(self._grace)

        finally:
            if not self.settled:  # a result ended the escalation, the run ends on its own
                self.release()

    def settle(self) -> None:
        """The result is there, nothing is to be stopped anymore."""
        self.settled = True
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()

    def release(self) -> None:
        """Let the hold stop the process now."""
        self._hold.release()

    async def released(self) -> None:
        """Wait until the turn was interrupted and the process released after the grace."""
        if self._escalation is not None:
            await asyncio.wait((self._escalation,))

    async def ended(self) -> None:
        """The cleanup takes over, nothing is stopped by the deadline anymore."""
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()
            await asyncio.gather(self._escalation, return_exceptions=True)


async def _ended(
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    observed: _Observed,
    exit_code: int | None,
    hold: ProcessHold,
    /,
) -> ClaudeCodeFailed | ClaudeCodeUnavailable:
    if handlers.failure is not None:
        return ClaudeCodeHandlerFailed(error=handlers.failure, session_id=observed.session_id)

    if stopper.expired:
        return ClaudeCodeTimedOut(timeout=launch.timeout, session_id=observed.session_id)

    if exit_code is None:  # the output was closed but the process kept running
        return ClaudeCodeUnfinished(
            stderr=hold.stderr.text,
            session_id=observed.session_id,
        )

    # the error output has ended with the process, let the tail be complete - unless a child
    # holds it open, what was read is what there is then
    await hold.ended(_OUTPUT_DRAIN)
    return ClaudeCodeEnded(
        exit_code=exit_code, stderr=hold.stderr.text, session_id=observed.session_id
    )


async def _begun(
    launch: ClaudeCodeLaunch,
    input: _Input,  # noqa: A002
    lines: Lines,
    observed: _Observed,
    stopper: _Stopper,
    handlers: _Handlers,
    hold: ProcessHold,
    /,
) -> list[WireMessage]:
    # initialization first, the prompt only when its settings were applied - the messages the
    # process wrote meanwhile are returned last first
    initialized: _Initialized = await _initialized(
        launch, input, lines, observed, stopper, handlers, hold
    )
    _check_initialization_timeout(launch, stopper, observed)
    if initialized.confirmed:  # otherwise the run ended already, with no prompt to answer
        await input.line(launch.prompt)  # the user message of the turn

    return list(reversed(initialized.pending))


async def _next_message(
    pending: list[WireMessage],
    lines: Lines,
    observed: _Observed,
    /,
) -> WireMessage | Missing | None:
    # what was read before the prompt goes first, ``Missing`` is the end of the output
    if pending:
        return pending.pop()

    if line := await _next_line(lines, observed):
        return decode_message(line)

    return Missing


def _unconfirmed(
    detail: str,
    /,
) -> ClaudeCodeUnavailable:
    return ClaudeCodeUnavailable(
        "Claude Code did not confirm it applied the initialization settings of the run, "
        f"the prompt was not sent: {detail[:_SANDBOX_REASON_LIMIT]}"
    )


def _check_initialization_timeout(
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    observed: _Observed,
    /,
) -> None:
    if stopper.expired:
        raise ClaudeCodeTimedOut(timeout=launch.timeout, session_id=observed.session_id)


def _check_initialization_message(message: WireMessage | None, /) -> None:
    match message:
        case (
            WireSuccessResult(is_error=False)
            | WireControlRequest()
            | WireMalformedPermission()
            | WireUnsupportedControl()
            | WireOther(type="control_request")
        ):
            raise _unconfirmed("the process started before confirming initialization")

        case _:
            pass


def _reported(
    subagents: Mapping[str, BasicValue],
    agents: Sequence[WireNamed | WireEntry],
    /,
) -> bool:
    # no flag confirms the subagents, the process lists the ones it knows
    known: set[str] = {agent.name for agent in agents if isinstance(agent, WireNamed)}
    return all(name in known for name in subagents)


class _Initialized(NamedTuple):
    # whether the process applied the rules, and what it wrote before it answered - when it
    # ended the run instead, i.e. refused to start, the result is the last of them
    confirmed: bool
    pending: Sequence[WireMessage]


async def _initialized(
    launch: ClaudeCodeLaunch,
    input: _Input,  # noqa: A002
    lines: Lines,
    observed: _Observed,
    stopper: _Stopper,
    handlers: _Handlers,
    hold: ProcessHold,
    /,
) -> _Initialized:
    # The process waits for initialization before it does anything. The settings, MCP servers,
    # subagents, instructions, file-tool rules and additional directories can be too large for
    # arguments or carry credentials; the prompt follows only after the process confirms they
    # were applied.
    request_id: str = f"draive-initialize-{uuid4().hex}"
    pending: list[WireMessage] = []
    await input.send(
        {
            "type": "control_request",
            "request_id": request_id,
            "request": launch.initialize_request(),
        }
    )
    while line := await _next_line(lines, observed):
        _check_initialization_timeout(launch, stopper, observed)
        message: WireMessage | None = decode_message(line)
        _check_initialization_message(message)
        match message:
            case None:
                continue

            case WireControlResponse(
                response=WireInitializeSuccess(
                    request_id=answered,
                    response=WireInitialized(
                        disallowed_tools_applied=True,
                        additional_directories_applied=True,
                        settings_applied=True,
                        plugins_applied=plugins_applied,
                        mcp_servers_applied=mcp_servers_applied,
                        agents=agents,
                    ),
                )
            ) if (
                answered == request_id
                and (plugins_applied is True or not launch.plugin_directories)
                and (mcp_servers_applied is True or not launch.mcp_servers)
                and _reported(launch.subagents, agents)
            ):
                return _Initialized(True, pending)

            case WireControlResponse(response=WireInitializeSuccess(request_id=answered)) if (
                answered == request_id
            ):
                raise _unconfirmed("the response reports initialization settings as not applied")

            case WireControlResponse(response=WireInitializeFailure(request_id=answered)) if (
                answered == request_id
            ):
                raise _unconfirmed("the request was refused")

            case WireOther(type="control_response"):  # not the shape it should have
                raise _unconfirmed("the response is malformed")

            case WireControlResponse():  # an answer to another request
                continue

            case WireSuccessResult() | WireErrorResult() | WireMalformedResult():
                # the run ended before the process read the request, i.e. it refused to start -
                # the result is the one of the run, which is never given a prompt
                pending.append(message)
                return _Initialized(False, pending)

            case _:
                pending.append(message)  # reported in its order once the run goes on

    # the output ended before the answer
    exit_code: int | None = await _exit_code(hold.process, _drained_within(launch.grace))
    failure: ClaudeCodeFailed | ClaudeCodeUnavailable = await _ended(
        launch, stopper, handlers, observed, exit_code, hold
    )
    if isinstance(failure, ClaudeCodeEnded | ClaudeCodeUnfinished):
        raise _unconfirmed("the process ended before confirming initialization") from None

    raise failure


def _verify_sandbox(
    event: ClaudeCodeEvent,
    observed: _Observed,
    /,
) -> None:
    # the text is the whole result of a command which was refused, whatever a command printed
    # follows the exit code of it instead - results of the other tools are theirs
    if (
        not isinstance(event, ClaudeCodeToolResult)
        or not event.failed
        or event.identifier not in observed.commands
    ):
        return

    content: str = event.content.strip()
    if any(content.startswith(failure) for failure in _SANDBOX_FAILURES):
        raise ClaudeCodeUnavailable(
            f"the sandbox of Claude Code failed to start: {content[:_SANDBOX_REASON_LIMIT]}"
        )


def _interrupted(
    result: ClaudeCodeResult,
    /,
) -> bool:
    match result.outcome:
        case ClaudeCodeFailure(terminal_reason=reason):
            return reason in _INTERRUPTED

        case _:
            return False


async def _control(
    message: WireControlRequest
    | WireMalformedPermission
    | WireUnsupportedControl
    | WireControlCancel,
    input: _Input,  # noqa: A002
    handlers: _Handlers,
    /,
) -> None:
    match message:
        case WireControlCancel():
            handlers.withdraw(message.request_id)

        case WireControlRequest():
            await handlers.request(message.request_id, message.request)

        case WireMalformedPermission():
            await handlers.request(message.request_id, None)

        case WireUnsupportedControl():  # a control request this integration does not know
            await input.respond(message.request_id, error="Unsupported control request")


def _concluded(
    result: ClaudeCodeResult,
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    /,
) -> None:
    stopper.settle()
    handlers.cancel()  # nothing is asked anymore, the turn is over
    if handlers.failure is not None:
        raise ClaudeCodeHandlerFailed(error=handlers.failure, session_id=result.session_id)

    if stopper.expired and _interrupted(result):
        raise ClaudeCodeTimedOut(timeout=launch.timeout, session_id=result.session_id)

    # nothing follows the turn - its input ends and the process exits, also while the consumer
    # holds the result, what its tools left behind is taken before
    stopper.release()


def _controls(
    launch: ClaudeCodeLaunch,
    hold: ProcessHold,
    input: _Input,  # noqa: A002
    /,
) -> tuple[_Stopper, _Handlers]:
    # a stopping run stops its handlers and a failing handler stops the run, each is given what
    # stops the other when it is made
    def stop_handlers() -> None:
        handlers.stop()

    stopper: _Stopper = _Stopper(
        hold,
        input,
        timeout=launch.budget,
        grace=launch.grace,
        on_stop=stop_handlers,
    )
    handlers: _Handlers = _Handlers(
        launch.handling, input, grace=launch.grace, stop_run=stopper.stop
    )
    return stopper, handlers


async def run_process(
    launch: ClaudeCodeLaunch,
    /,
) -> AsyncGenerator[ClaudeCodeEvent]:
    """Run the Claude Code process and stream the events of its output.

    The process runs in its own session with a key or a token handed over through a file
    descriptor only, the access token of a login through the credentials file the agent
    prepared. The prompt is sent as a message of the ``stream-json`` input, which stays
    open for the single turn and carries the control channel: approvals of tool uses are decided
    by the permission handler of the launch - denied without one - and requests the integration
    does not know are answered with an error. The output is read line by line and the error
    output kept as a bounded tail.

    Stopping the run - closing the stream, cancellation, the deadline or a failing handler -
    interrupts the turn, which keeps the session resumable, and waits for its result for up to
    the grace period. Then the input is closed and the process terminated and killed, each step
    after another grace period, and what its tools left running is killed - also what the
    interrupt left without a parent, which is taken right before it. The deadline stops the
    process also while the consumer does not resume the stream.

    Parameters
    ----------
    launch
        Prepared launch of the process.

    Yields
    ------
    ClaudeCodeEvent
        Events in the order of the output, the result is the last one.

    Raises
    ------
    ClaudeCodeUnavailable
        When the process can not be started or its sandbox can not start, or it did not confirm
        that it applied the initialization settings (it answered otherwise, with an error, or
        ended before answering) - the prompt is never sent then. Also when the run yielded a
        successful result and the process or what it left running could not be stopped - a
        failure to stop a run which failed, also by its result, or was stopped otherwise is
        logged only. Also when its files can not be
        written to the launch directory of the workspace - a workspace is meant for one run, the
        launch files are written exclusively and those of an earlier run refuse the next. Also,
        before anything is written or started, when the credential is the access token of a login
        and the configuration directory does not link the credentials file of this run - only
        runs of ``claude_code_agent`` prepare it, a launch of its own takes a key or a token.
    ClaudeCodeTimedOut
        When the budget of the run expired, also while initialization was not confirmed yet.
    ClaudeCodeOutputTooLarge
        When the output of the process exceeded its limit.
    ClaudeCodeFailed
        When the process timed out, its permission handler failed, it ended without reporting a
        result or its output was not readable.

    Notes
    -----
    A process which ends the run before it reads the request of the denied tools, i.e. it refuses
    to start, reports a result - which is yielded as the result of the run, no prompt is sent.
    """
    await _verify_login_linked(launch)
    with unavailable_on_os_error("Claude Code could not prepare the files of its launch"):
        for name, content in launch.files.items():
            # exclusively, readable by the user only and never through a link - the directory
            # is removed with the workspace, a file left by an earlier run refuses this one
            await launch.workspace.launch.write(name, content, mode=0o600)

    environment: dict[str, str] = dict(launch.environment)
    credential: int | None = None  # the descriptor until the process has its own copy
    result: ClaudeCodeResult | None = None  # once yielded, the last event of the run
    try:
        # the access token of a login is in the credentials file of the run, it has no descriptor
        if isinstance(launch.credential, ClaudeCodeApiKey | ClaudeCodeOAuthToken):
            credential = _credential_pipe(launch.credential.value)
            environment[launch.credential.descriptor] = str(credential)

        async with held_process(
            launch.binary,
            *launch.arguments,
            environment=environment,
            directory=launch.workspace.directory,
            descriptors=() if credential is None else (credential,),
            grace=launch.grace,
            output_limit=launch.max_output_bytes,
            secrets=launch.redactions,
        ) as hold:
            if credential is not None:
                os.close(credential)
                credential = None

            events: AsyncGenerator[ClaudeCodeEvent] = _streamed(launch, hold)
            try:
                async for event in events:
                    if isinstance(event, ClaudeCodeResult):
                        result = event

                    yield event

            finally:
                await events.aclose()

    except ProcessStartFailed as exc:  # carries neither the arguments nor the environment
        raise ClaudeCodeUnavailable(f"failed to start '{launch.binary}' - {exc}") from exc

    except ProcessStopFailed as exc:
        # a run which failed keeps its failure, the result reports it - recorded by the hold
        if result is not None and result.failed:
            ctx.log_error("Claude Code could not be stopped after its run failed", exception=exc)

        else:  # the run succeeded, what is left of it is not stopped
            raise ClaudeCodeUnavailable(f"'{launch.binary}' could not be stopped - {exc}") from exc

    finally:
        if credential is not None:
            os.close(credential)


async def _verify_login_linked(
    launch: ClaudeCodeLaunch,
    /,
) -> None:
    if not isinstance(launch.credential, ClaudeCodeAccessToken):
        return  # a key or a token goes through a descriptor, a run without one needs nothing

    # policy: the access token of a login is never handed over by the run, only the credentials
    # file ``claude_code_agent`` links for it delivers the token - without that link, also with
    # one an earlier run left behind, the process would start with no credential at all
    with unavailable_on_os_error("Claude Code could not read the credentials link of its run"):
        linked: bool = await asyncio.to_thread(_login_linked, launch.workspace)

    if not linked:
        raise ClaudeCodeUnavailable(
            "the access token of a login reaches Claude Code only through the credentials file"
            " a run of claude_code_agent prepares, a launch of its own takes an API key or an"
            " OAuth token"
        )


def _login_linked(
    workspace: ClaudeCodeWorkspace,
    /,
) -> bool:
    try:
        return os.readlink(Path(workspace.config_directory) / CREDENTIALS_FILE) == str(
            workspace.launch.path / CREDENTIALS_FILE
        )

    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.EINVAL):  # missing, or not a link
            return False

        raise


async def _streamed(
    launch: ClaudeCodeLaunch,
    hold: ProcessHold,
    /,
) -> AsyncGenerator[ClaudeCodeEvent]:
    process: Subprocess = hold.process
    lines: Lines = hold.lines
    input: _Input = _Input(process.stdin, grace=launch.grace)  # noqa: A001
    stopper, handlers = _controls(launch, hold, input)
    exit_task: asyncio.Task[None] = asyncio.create_task(_end_output_after_exit(hold))
    observed: _Observed = _Observed()
    try:
        pending: list[WireMessage] = await _begun(
            launch, input, lines, observed, stopper, handlers, hold
        )
        while (message := await _next_message(pending, lines, observed)) is not Missing:
            match message:
                case None:
                    continue

                case (
                    WireControlRequest()
                    | WireMalformedPermission()
                    | WireUnsupportedControl()
                    | WireControlCancel()
                ):
                    await _control(message, input, handlers)
                    continue

                case _:
                    pass

            for reported in events_of(message):
                event: ClaudeCodeEvent = _redacted(reported, launch.redactions)
                observed = observed.after(event)
                _verify_sandbox(event, observed)
                if isinstance(event, ClaudeCodeResult):
                    _concluded(event, launch, stopper, handlers)

                yield event

            if observed.result is not None:
                return  # nothing follows the result, children keeping the output open do not matter

        # a process which closed its output exits right after, unless it is stuck - which is not
        # to hold the run back until its deadline. The cleanup stops what did not exit
        exit_code: int | None = await _exit_code(process, _drained_within(launch.grace))
        raise await _ended(launch, stopper, handlers, observed, exit_code, hold)

    finally:
        # cleanup has to complete however the run ended, cancellation included
        await completed(asyncio.create_task(_dispose(process, lines, stopper, handlers, exit_task)))


def _redacted(
    event: ClaudeCodeEvent,
    secrets: Sequence[str],
    /,
) -> ClaudeCodeEvent:
    # Claude Code can echo what it was configured with in whatever text it reports - the
    # descriptions of load errors, the answers of the model, the results of tools - so every
    # value of an event is redacted, the keys of mappings included
    if not secrets:
        return event

    shown: BasicObject = event.to_basic_object()  # what from_mapping reads back
    match _hidden(shown, secrets):
        case Mapping() as hidden if hidden != shown:
            return type(event).from_mapping(hidden)

        case _:
            return event


def _hidden(
    value: BasicValue,
    secrets: Sequence[str],
    /,
) -> BasicValue:
    match value:
        case str():
            return _hidden_text(value, secrets)

        case Mapping():
            return {
                _hidden_text(key, secrets): _hidden(item, secrets) for key, item in value.items()
            }

        case Sequence():
            return tuple(_hidden(item, secrets) for item in value)

        case _:
            return value


def _hidden_text(
    text: str,
    secrets: Sequence[str],
    /,
) -> str:
    for secret in secrets:
        if secret:  # an empty one would be found everywhere
            text = text.replace(secret, "***")

    return text


async def _end_output_after_exit(
    hold: ProcessHold,
    /,
) -> None:
    # a child of the process which inherited its output keeps the pipe open after the exit,
    # the reader would wait for it - and for the deadline of the run - without an end. What the
    # process wrote is read nonetheless, also by a consumer which resumes much later
    await hold.process.wait()
    hold.lines.end_after_waiting(_OUTPUT_DRAIN)


async def _result_seen(
    lines: Lines,
    /,
) -> bool:
    # nobody reads the output anymore, the result of an interrupted turn is waited for here
    while line := await lines.next():
        match decode_message(line):
            case WireSuccessResult() | WireErrorResult() | WireMalformedResult():
                return True

            case _:
                pass

    return False


async def _dispose(
    process: Subprocess,
    lines: Lines,
    stopper: _Stopper,
    handlers: _Handlers,
    exit_task: asyncio.Task[None],
    /,
) -> None:
    handlers.cancel()
    await handlers.abandon()
    if not stopper.settled and process.returncode is None:
        # the turn is still running, ended gracefully the session stays resumable - the stop
        # releases the process after the grace, which ends the reading
        stopper.stop()
        try:
            if await _result_seen(lines):
                stopper.settle()

        except OutputOverLimit:  # the result can not be read, the turn is given the whole grace
            await stopper.released()

    await stopper.ended()
    exit_task.cancel()
    await asyncio.gather(exit_task, return_exceptions=True)
