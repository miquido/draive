import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Final, cast, final
from uuid import uuid4

from haiway import BasicValue, Missing, State, ctx

from draive.claude._completion import completed, threaded
from draive.claude._storage import private_directory, remove_tree
from draive.claude.config import RUN_MARKER_VARIABLE
from draive.claude.events import (
    ClaudeCodeEvent,
    ClaudeCodeFailure,
    ClaudeCodeResult,
    ClaudeCodeStarted,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
    parse_payload,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.permissions import (
    DENIED_WITHOUT_HANDLER,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDeny,
    ClaudeCodePermissionHandling,
    ClaudeCodePermissionRequest,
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
from draive.utils.processes import ProcessReaper

__all__ = ("run_process",)

# tool results are reported within a single output line, `StreamReader` would refuse
# lines above its limit - 64 KiB by default
_LINE_LIMIT: Final[int] = 64 * 1024 * 1024
_STDERR_TAIL: Final[int] = 8 * 1024
# the output of a process which exited is complete after this time, whoever else holds its pipe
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
                return _Observed(
                    started=event.session_id, result=self.result, commands=self.commands
                )

            case ClaudeCodeResult():
                return _Observed(started=self.started, result=event, commands=self.commands)

            case ClaudeCodeToolUse(identifier=identifier, tool="Bash"):
                return _Observed(
                    started=self.started,
                    result=self.result,
                    commands=(*self.commands, identifier),
                )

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


@final
class _Output:
    """Read end of an output pipe of the process, closing it ends the reader."""

    __slots__ = ("_transport", "reader")

    def __init__(
        self,
        reader: asyncio.StreamReader,
        transport: asyncio.ReadTransport,
        /,
    ) -> None:
        self.reader: asyncio.StreamReader = reader
        self._transport: asyncio.ReadTransport = transport

    def close(self) -> None:
        # whatever is written to the pipe later reaches nobody
        self._transport.close()


async def _output_pipe() -> tuple[_Output, int]:
    # the pipe is owned here and not by the process object, so it can be closed whoever else
    # holds its write end - the reader ends with its transport
    read_fd, write_fd = os.pipe()
    source: BinaryIO | None = None
    try:
        source = os.fdopen(read_fd, "rb", 0)
        reader: asyncio.StreamReader = asyncio.StreamReader(limit=_LINE_LIMIT)
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader),
            source,
        )
        return _Output(reader, transport), write_fd

    except BaseException:
        os.close(write_fd)
        if source is None:
            os.close(read_fd)

        else:
            source.close()

        raise


async def _spawn(
    launch: ClaudeCodeLaunch,
    /,
) -> _Spawned:
    environment: dict[str, str] = {**launch.environment, RUN_MARKER_VARIABLE: launch.marker}
    inherited: tuple[int, ...] = ()
    pipes: list[int] = []
    outputs: list[_Output] = []
    try:
        if launch.credential is not Missing:
            descriptor: int = _credential_pipe(launch.credential.value)
            inherited = (descriptor,)
            environment[launch.credential.descriptor] = str(descriptor)

        for _ in range(2):  # the output and the error output
            output, write_fd = await _output_pipe()
            outputs.append(output)
            pipes.append(write_fd)

        stdout, stderr = outputs
        process: asyncio.subprocess.Process = await asyncio.create_subprocess_exec(
            launch.binary,
            *launch.arguments,
            stdin=asyncio.subprocess.PIPE,
            stdout=pipes[0],
            stderr=pipes[1],
            cwd=launch.directory,
            env=environment,
            start_new_session=True,  # own process group, stopped together with its children
            pass_fds=inherited,
        )
        return _Spawned(process, stdout, stderr)

    except OSError as exc:
        _close_outputs(outputs)
        raise ClaudeCodeUnavailable(
            f"failed to start '{launch.binary}' - {type(exc).__name__}: {exc.strerror or exc}"
        ) from exc

    except BaseException:
        _close_outputs(outputs)
        raise

    finally:
        for descriptor in (*inherited, *pipes):
            os.close(descriptor)


@final
class _Spawned:
    """The process and the readers of its output, released together."""

    __slots__ = ("process", "stderr", "stdout")

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        stdout: _Output,
        stderr: _Output,
        /,
    ) -> None:
        self.process: asyncio.subprocess.Process = process
        self.stdout: _Output = stdout
        self.stderr: _Output = stderr


def _close_outputs(
    outputs: Sequence[_Output],
    /,
) -> None:
    for output in outputs:
        output.close()


def _write_files(
    launch: ClaudeCodeLaunch,
    /,
) -> str:
    # readable by the user only, a file of an earlier run which was left is replaced
    directory: Path = Path(launch.files_directory)
    try:
        private_directory(directory)
        for name, content in launch.files.items():
            path: Path = directory / name
            with suppress(FileNotFoundError):
                path.unlink()

            descriptor: int = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(descriptor, "wb") as file:
                file.write(content.encode())

    except OSError as exc:
        remove_tree(directory)
        raise ClaudeCodeUnavailable(
            f"Claude Code could not prepare the files of its launch: {exc.strerror}"
        ) from None

    return str(directory)


def _remove_files(
    directory: str,
    /,
) -> None:
    remove_tree(Path(directory))


async def _read_line(
    stdout: _Output,
    observed: _Observed,
    /,
) -> bytes:
    try:
        return await stdout.reader.readline()

    except ValueError as exc:  # a line above the limit
        raise ClaudeCodeOutputTooLarge(session_id=observed.session_id) from exc


async def _exit_code(
    process: asyncio.subprocess.Process,
    grace: float,
    /,
) -> int | None:
    # a process which closed its output exits right after, unless it is stuck - which is not to
    # hold the run back until its deadline, also when there is no grace to stop it
    try:
        return await asyncio.wait_for(process.wait(), max(grace, _OUTPUT_DRAIN))

    except TimeoutError:
        return None  # the cleanup kills it


@final
class _Input:
    """The only writer of the input of the process, one line at a time."""

    __slots__ = ("_closed", "_grace", "_lock", "_stdin")

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        /,
        *,
        grace: float,
    ) -> None:
        assert process.stdin is not None  # nosec: B101
        self._stdin: asyncio.StreamWriter = process.stdin
        self._grace: float = max(grace, _OUTPUT_DRAIN)
        self._lock: asyncio.Lock = asyncio.Lock()
        self._closed: bool = False

    async def send(
        self,
        payload: Mapping[str, BasicValue],
        /,
    ) -> None:
        # escaped to ASCII, text which can not be encoded - a lone surrogate - would not be sent
        await self.line(json.dumps(payload))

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
                self.close()  # the process ended already, its output tells why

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

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True  # idempotent, the end of the input is what lets the process exit
        self._stdin.close()


async def _reap[Result](
    task: asyncio.Task[Result],
    /,
) -> None:
    await asyncio.wait((task,))
    if not task.cancelled() and (error := task.exception()) is not None:
        raise error  # surfaced by the background task group as a failed task


async def _abandon(
    tasks: Sequence[asyncio.Task[None]],
    /,
    *,
    grace: float,
) -> None:
    # cleanup finishing within the grace period stays inside the scope of the run, anything
    # slower is handed over to background supervision
    for task in tasks:
        if not task.cancelling():  # a second cancellation would cut its cleanup short
            task.cancel()

    if not tasks:
        return

    try:
        await asyncio.wait(tasks, timeout=grace)

    finally:
        for task in tasks:
            if not task.done():
                ctx.spawn_background(_reap, task)


def _permission_response(
    decision: ClaudeCodePermissionAllow | ClaudeCodePermissionDeny,
    /,
) -> Mapping[str, BasicValue]:
    match decision:
        case ClaudeCodePermissionAllow():
            allowed: dict[str, BasicValue] = {"behavior": "allow"}
            if decision.updated_input is not Missing:
                allowed["updatedInput"] = dict(decision.updated_input)

            return allowed

        case ClaudeCodePermissionDeny():
            denied: dict[str, BasicValue] = {"behavior": "deny", "message": decision.message}
            if decision.interrupt:
                denied["interrupt"] = True

            return denied


def _permission_request(
    payload: Mapping[str, Any],
    /,
) -> ClaudeCodePermissionRequest | None:
    name: Any = payload.get("tool_name")
    if not isinstance(name, str) or not name:
        return None

    arguments: Mapping[str, Any] = _object_of(payload.get("input")) or {}
    suggestions: Any = payload.get("permission_suggestions")
    return ClaudeCodePermissionRequest(
        tool_name=name,
        input=cast(Mapping[str, BasicValue], arguments),
        tool_use_id=_text_of(payload.get("tool_use_id")),
        description=_text_of(payload.get("description")),
        decision_reason=_text_of(payload.get("decision_reason")),
        suggestions=cast(Sequence[BasicValue], suggestions)
        if isinstance(suggestions, list)
        else (),
    )


def _object_of(
    value: Any,
    /,
) -> Mapping[str, Any] | None:
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else None


def _text_of(
    value: Any,
    /,
) -> str | None:
    return value if isinstance(value, str) else None


def _nothing() -> None:
    pass


@final
class _Handlers:
    """Permission requests in flight, each decided by the handler in its own task."""

    __slots__ = ("_grace", "_handling", "_input", "_stopped", "_tasks", "failure", "stopping")

    def __init__(
        self,
        handling: ClaudeCodePermissionHandling | Missing,
        input: _Input,  # noqa: A002
        /,
        *,
        grace: float,
    ) -> None:
        self._handling: ClaudeCodePermissionHandling | Missing = handling
        self._input: _Input = input
        self._grace: float = grace
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._stopped: bool = False
        self.failure: str | None = None
        # ends the turn once a handler failed, set by the owner of the stop
        self.stopping: Callable[[], None] = _nothing

    async def request(
        self,
        request_id: str,
        payload: Mapping[str, Any],
        /,
    ) -> None:
        request: ClaudeCodePermissionRequest | None = _permission_request(payload)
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
        self.stopping()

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
        await _abandon(tuple(self._tasks.values()), grace=self._grace)


@final
class _Stopper:
    """Limit of the duration of a run and the way to stop it.

    The turn is interrupted first - the session stays resumable - then the input is closed and
    the process terminated and killed, each step after the grace period. A result arriving
    ends the escalation, the run ends on its own then.
    """

    __slots__ = (
        "_escalation",
        "_grace",
        "_input",
        "_on_stop",
        "_process",
        "_reaper",
        "_timer",
        "expired",
        "settled",
    )

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        input: _Input,  # noqa: A002
        reaper: ProcessReaper,
        /,
        *,
        timeout: float,
        grace: float,
        on_stop: Callable[[], None],
    ) -> None:
        self._process: asyncio.subprocess.Process = process
        self._input: _Input = input
        self._reaper: ProcessReaper = reaper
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
        await self._reaper.snapshot()
        await self._input.interrupt()
        await asyncio.sleep(self._grace)
        await _terminate(self._process, self._input, self._reaper, self._grace)

    def settle(self) -> None:
        """The result is there, nothing is to be stopped anymore."""
        self.settled = True
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()

    async def release(self) -> None:
        """The cleanup takes over, a late signal could hit a group which was reused."""
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()
            await asyncio.gather(self._escalation, return_exceptions=True)


async def _exited(
    process: asyncio.subprocess.Process,
    timeout: float,
    /,
) -> bool:
    try:
        await asyncio.wait_for(process.wait(), timeout)

    except TimeoutError:
        return False

    return True


async def _terminate(
    process: asyncio.subprocess.Process,
    input: _Input,  # noqa: A002
    reaper: ProcessReaper,
    grace: float,
    /,
) -> None:
    # the end of the input is the polite way, signals follow one grace period each - the
    # descendants are taken before each of them, while the process still is their parent
    await reaper.snapshot()
    input.close()
    if await _exited(process, grace):
        return

    await reaper.snapshot()
    _signal_group(process, signal.SIGTERM)
    if await _exited(process, grace):
        return

    await reaper.snapshot()
    _signal_group(process, signal.SIGKILL)
    await process.wait()


async def _ended(
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    observed: _Observed,
    exit_code: int | None,
    stderr_task: asyncio.Task[None],
    stderr_tail: bytearray,
    /,
) -> ClaudeCodeFailed | ClaudeCodeUnavailable:
    if handlers.failure is not None:
        return ClaudeCodeHandlerFailed(error=handlers.failure, session_id=observed.session_id)

    if stopper.expired:
        return ClaudeCodeTimedOut(timeout=launch.timeout, session_id=observed.session_id)

    if exit_code is None:  # the output was closed but the process kept running
        return ClaudeCodeUnfinished(
            stderr=stderr_tail.decode(errors="replace").strip(),
            session_id=observed.session_id,
        )

    # the error output has ended with the process, let the tail be complete
    try:
        await asyncio.wait_for(asyncio.shield(stderr_task), 1.0)

    except TimeoutError:
        pass  # held open by a child, what was read is what there is

    stderr: str = stderr_tail.decode(errors="replace").strip()
    return ClaudeCodeEnded(exit_code=exit_code, stderr=stderr, session_id=observed.session_id)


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
    payload: Mapping[str, Any],
    input: _Input,  # noqa: A002
    handlers: _Handlers,
    /,
) -> None:
    request_id: Any = payload.get("request_id")
    if not isinstance(request_id, str):
        return

    match payload.get("type"):
        case "control_cancel_request":
            handlers.withdraw(request_id)

        case "control_request":
            request: Mapping[str, Any] | None = _object_of(payload.get("request"))
            if request is not None and request.get("subtype") == "can_use_tool":
                await handlers.request(request_id, request)

            else:  # a control request this integration does not know
                await input.respond(request_id, error="Unsupported control request")

        case _:
            pass  # replies to what was not asked for


def _decoded(
    line: bytes,
    /,
) -> Mapping[str, Any] | None:
    try:
        payload: Any = json.loads(line)

    except ValueError:
        return None

    return _object_of(payload)


async def _concluded(
    result: ClaudeCodeResult,
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    reaper: ProcessReaper,
    input: _Input,  # noqa: A002
    /,
) -> None:
    stopper.settle()
    handlers.cancel()  # nothing is asked anymore, the turn is over
    if handlers.failure is not None:
        raise ClaudeCodeHandlerFailed(error=handlers.failure, session_id=result.session_id)

    if stopper.expired and _interrupted(result):
        raise ClaudeCodeTimedOut(timeout=launch.timeout, session_id=result.session_id)

    # taken while the process is the parent of what its tools left behind
    await reaper.snapshot()
    input.close()  # nothing follows the turn, the process exits


async def run_process(
    launch: ClaudeCodeLaunch,
    /,
) -> AsyncGenerator[ClaudeCodeEvent]:
    """Run the Claude Code process and stream the events of its output.

    The process runs in its own session with the credential handed over through a file
    descriptor only. The prompt is sent as a message of the ``stream-json`` input, which stays
    open for the single turn and carries the control channel: approvals of tool uses are decided
    by the permission handler of the launch - denied without one - and requests the integration
    does not know are answered with an error. The output is read line by line and the error
    output kept as a bounded tail.

    Stopping the run - closing the stream, cancellation, the deadline or a failing handler -
    interrupts the turn, which keeps the session resumable, and waits for its result for up to
    the grace period. Then the input is closed and the process terminated and killed, each step
    after another grace period, and what its tools left running is killed.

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
        When the process can not be started or its sandbox can not start.
    ClaudeCodeFailed
        When the process timed out, its permission handler failed, it ended without reporting a
        result or its output was not readable.
    """
    if sys.platform == "win32":
        raise ClaudeCodeUnavailable("Claude Code runs require a POSIX platform")

    await threaded(partial(_write_files, launch), cleanup=_remove_files)
    try:
        spawned: _Spawned = await _spawn(launch)

    except BaseException:
        await completed(
            asyncio.create_task(asyncio.to_thread(remove_tree, Path(launch.files_directory)))
        )
        raise

    process: asyncio.subprocess.Process = spawned.process
    stderr_tail: bytearray = bytearray()
    stderr_task: asyncio.Task[None] = asyncio.create_task(
        _drain(spawned.stderr, stderr_tail, launch.redactions)
    )
    exit_task: asyncio.Task[None] = asyncio.create_task(_end_output_after_exit(spawned))
    input: _Input = _Input(process, grace=launch.grace)  # noqa: A001
    reaper: ProcessReaper = ProcessReaper(process.pid, marker=(RUN_MARKER_VARIABLE, launch.marker))
    handlers: _Handlers = _Handlers(launch.handling, input, grace=launch.grace)
    stopper: _Stopper = _Stopper(
        process,
        input,
        reaper,
        timeout=launch.budget,
        grace=launch.grace,
        on_stop=handlers.stop,
    )
    handlers.stopping = stopper.stop
    observed: _Observed = _Observed()
    try:
        await input.line(launch.prompt)  # the user message of the turn
        while line := await _read_line(spawned.stdout, observed):
            payload: Mapping[str, Any] | None = _decoded(line)
            if payload is None:
                continue

            if str(payload.get("type", "")).startswith("control_"):
                await _control(payload, input, handlers)
                continue

            for event in parse_payload(payload):
                observed = observed.after(event)
                _verify_sandbox(event, observed)
                if isinstance(event, ClaudeCodeResult):
                    await _concluded(event, launch, stopper, handlers, reaper, input)

                yield event

            if observed.result is not None:
                break  # nothing follows the result, children keeping the output open do not matter

        exit_code: int | None = await _exit_code(process, launch.grace)
        if observed.result is None:
            raise await _ended(
                launch,
                stopper,
                handlers,
                observed,
                exit_code,
                stderr_task,
                stderr_tail,
            )

    finally:
        await _finish(
            _Run(spawned, (stderr_task, exit_task), input, reaper, stopper, handlers),
            launch,
        )


async def _drain(
    stderr: _Output,
    tail: bytearray,
    secrets: Sequence[str],
    /,
) -> None:
    # an unread error output fills its pipe and blocks the process, only the tail is kept
    hidden: Sequence[bytes] = tuple(secret.encode() for secret in secrets)
    while chunk := await stderr.reader.read(4096):
        tail.extend(chunk)
        # redacted before the tail is cut, which could leave a part of a secret behind
        for secret in hidden:
            if secret in tail:
                tail[:] = bytes(tail).replace(secret, b"***")

        if len(tail) > _STDERR_TAIL:
            del tail[: len(tail) - _STDERR_TAIL]


async def _end_output_after_exit(
    spawned: _Spawned,
    /,
) -> None:
    # a child of the process which inherited its output keeps the pipe open after the exit,
    # the reader would wait for it - and for the deadline of the run - without an end
    await spawned.process.wait()
    await asyncio.sleep(_OUTPUT_DRAIN)
    spawned.stdout.close()
    spawned.stderr.close()


def _signal_group(
    process: asyncio.subprocess.Process,
    signum: int,
    /,
) -> None:
    try:
        os.killpg(process.pid, signum)

    except ProcessLookupError, PermissionError:
        pass  # the group is gone already


@final
class _Run:
    """What the cleanup of a run has to release."""

    __slots__ = ("handlers", "input", "reaper", "spawned", "stopper", "tasks")

    def __init__(
        self,
        spawned: _Spawned,
        tasks: Sequence[asyncio.Task[None]],
        input: _Input,  # noqa: A002
        reaper: ProcessReaper,
        stopper: _Stopper,
        handlers: _Handlers,
        /,
    ) -> None:
        self.spawned: _Spawned = spawned
        self.tasks: Sequence[asyncio.Task[None]] = tasks
        self.input: _Input = input
        self.reaper: ProcessReaper = reaper
        self.stopper: _Stopper = stopper
        self.handlers: _Handlers = handlers


async def _finish(
    run: _Run,
    launch: ClaudeCodeLaunch,
    /,
) -> None:
    # cleanup has to complete however the run ended, cancellation included
    await completed(asyncio.create_task(_dispose(run, launch)))


async def _result_seen(
    spawned: _Spawned,
    /,
) -> None:
    # nobody reads the output anymore, the result of an interrupted turn is waited for here
    while line := await spawned.stdout.reader.readline():
        payload: Mapping[str, Any] | None = _decoded(line)
        if payload is not None and payload.get("type") == "result":
            return


async def _dispose(
    run: _Run,
    launch: ClaudeCodeLaunch,
    /,
) -> None:
    process: asyncio.subprocess.Process = run.spawned.process
    await run.stopper.release()
    run.handlers.cancel()
    await run.handlers.abandon()
    if process.returncode is None:
        if not run.stopper.settled:
            # the turn is still running, ended gracefully the session stays resumable
            await run.reaper.snapshot()
            await run.input.interrupt()
            with suppress(TimeoutError, ValueError):
                await asyncio.wait_for(_result_seen(run.spawned), launch.grace)

        await _terminate(process, run.input, run.reaper, launch.grace)

    # whatever the process left running, i.e. children of its tools - its group only while it
    # is not reaped, its identifier could be someone else's afterwards, the reaper verifies
    if process.returncode is None:
        _signal_group(process, signal.SIGKILL)

    await run.reaper.kill()
    run.input.close()
    run.spawned.stdout.close()
    run.spawned.stderr.close()
    for task in run.tasks:
        task.cancel()

    await asyncio.gather(*run.tasks, return_exceptions=True)
    await asyncio.to_thread(remove_tree, Path(launch.files_directory))
