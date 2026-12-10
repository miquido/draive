import asyncio
import json
import math
import os
import signal
import sys
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Final, NamedTuple, final

from haiway import BasicValue, Subprocess, SubprocessException

from draive.codex._callbacks import within
from draive.codex._commit import Commit
from draive.codex._deadline import Deadline
from draive.codex._directories import Directories
from draive.codex._json import strict_loads_object
from draive.codex._wire import TurnWatch, parsed
from draive.codex.types import (
    CodexEnded,
    CodexFailed,
    CodexOutputTooLarge,
    CodexProtocolError,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.utils._files import write_atomic
from draive.utils._pipes import OutputPipe, StderrTail, discarding, output_pipe
from draive.utils._tasks import completed
from draive.utils.processes import ProcessReaper, signal_group


def _toml(value: BasicValue) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return repr(value)
    if isinstance(value, Mapping):
        return (
            "{ " + ", ".join(f"{_toml(key)} = {_toml(item)}" for key, item in value.items()) + " }"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    raise ValueError("Unsupported Codex setting value")


RUN_MARKER_VARIABLE: Final[str] = "DRAIVE_CODEX_RUN"
_ENDED_WAIT: Final[float] = 0.5  # the exit and the end of the error output follow the output
_CATALOG_GRACE: Final[float] = 0.5  # each step of stopping the catalog process


def _overflow() -> CodexOutputTooLarge:
    return CodexOutputTooLarge("Codex output exceeded the limit")


@final
class Turn(NamedTuple):
    thread: str
    turn: str
    model: str | None


@final
class _Malformed(NamedTuple):
    reason: str


@final
class CodexConnection:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        stdout: OutputPipe,
        stderr: OutputPipe,
        *,
        deadline: Deadline,
        stop_grace: float,
        max_output_bytes: int,
        marker: str,
        secrets: Sequence[str] = (),
    ) -> None:
        self._process = process
        self._deadline = deadline
        self._max_output_bytes = max_output_bytes
        self._output_bytes = 0
        self._timed_out = False
        self._failure: CodexFailed | None = None
        self._grace = stop_grace
        self._stdout = stdout
        self._stderr = stderr
        self._turn: Turn | None = None
        self._turn_ended = asyncio.Event()  # also set when nothing else will arrive
        self._output_ended = False
        self._completed_turns: set[str] = set()
        self._messages: asyncio.Queue[Mapping[str, Any] | CodexFailed | _Malformed] = (
            asyncio.Queue()
        )
        self._reaper = ProcessReaper(process.pid, marker=(RUN_MARKER_VARIABLE, marker))
        self._stopping: asyncio.Task[None] | None = None
        self._stderr_tail = StderrTail(secrets)
        self._draining = asyncio.create_task(self._stderr_tail.drain(stderr.reader))
        self._pump = asyncio.create_task(self._pumping())
        self._timer = asyncio.get_running_loop().call_at(deadline.at, self._expire)

    @property
    def deadline(self) -> Deadline:
        return self._deadline

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    def hide(self, secret: str) -> None:
        # a credential which appears while the process runs, a refreshed token, is redacted from
        # its error output too, the ones known upfront are given at construction
        self._stderr_tail.hide(secret)

    def begin_turn(self, turn: Turn) -> None:
        self._turn = turn
        if self._output_ended or turn.turn in self._completed_turns:
            # its end was read before the caller got to know the turn, or nothing else will arrive
            self._turn_ended.set()

    def _expire(self) -> None:
        self._timed_out = True
        self._messages.put_nowait(CodexTimedOut())  # wakes a reader waiting for output
        self._start_stopping()

    def _start_stopping(self) -> asyncio.Task[None]:
        # the stop is shielded from callers: it has to finish whatever happens to them
        if self._stopping is None:
            self._stopping = asyncio.create_task(self._stop())
        return self._stopping

    async def send(self, message: Mapping[str, Any]) -> None:
        if self.timed_out:
            raise CodexTimedOut()
        try:
            await self._write(message)
        except (BrokenPipeError, ConnectionResetError) as exc:
            if self.timed_out:
                raise CodexTimedOut() from None
            raise CodexEnded(
                "Codex process input closed",
                exit_code=self._process.returncode,
                stderr=self._stderr_tail.text,
            ) from exc
        except TypeError, ValueError, UnicodeError:
            raise CodexProtocolError("Unable to encode Codex message") from None

    async def _write(self, message: Mapping[str, Any]) -> None:
        assert self._process.stdin is not None  # nosec: B101
        payload = json.dumps(dict(message), allow_nan=False, separators=(",", ":")).encode() + b"\n"
        self._process.stdin.write(payload)
        await self._process.stdin.drain()

    async def _pumping(self) -> None:
        # the only reader of the output, so teardown can watch it while nobody consumes it
        try:
            while True:
                try:
                    line = await self._stdout.reader.readuntil(b"\n")
                except asyncio.LimitOverrunError:
                    self._messages.put_nowait(_overflow())
                    return
                except asyncio.IncompleteReadError as exc:
                    self._messages.put_nowait(
                        CodexProtocolError("Incomplete Codex message")
                        if exc.partial
                        else await self._ended("Codex process output closed")
                    )
                    return
                self._output_bytes += len(line)
                if self._output_bytes > self._max_output_bytes:
                    self._messages.put_nowait(_overflow())
                    return
                self._messages.put_nowait(self._parsed(line))
        finally:
            self._output_ended = True
            self._turn_ended.set()  # nothing else will arrive

    async def _ended(self, reason: str) -> CodexEnded:
        exiting = asyncio.create_task(self._process.wait())
        try:
            await asyncio.wait((exiting, self._draining), timeout=_ENDED_WAIT)
        finally:
            exiting.cancel()
        return CodexEnded(reason, exit_code=self._process.returncode, stderr=self._stderr_tail.text)

    def _parsed(self, line: bytes) -> Mapping[str, Any] | _Malformed:
        try:
            message = strict_loads_object(line)
        except ValueError, UnicodeError, RecursionError:  # too deeply nested
            return _Malformed("Invalid Codex message")
        if message is None:
            return _Malformed("Codex message is not an object")
        self._watch(message)
        return message

    def _watch(self, message: Mapping[str, Any]) -> None:
        if (ended := parsed(TurnWatch, message)) is None:
            return
        identifier = ended.params.turn.id
        self._completed_turns.add(identifier)
        if self._turn is not None and identifier == self._turn.turn:
            self._turn_ended.set()

    async def receive(self) -> Mapping[str, Any]:
        if self.timed_out:
            raise CodexTimedOut()
        if self._failure is not None:
            raise self._failure
        item = await self._messages.get()
        if self.timed_out:
            raise CodexTimedOut()
        if isinstance(item, CodexFailed):
            self._failure = item
            raise item
        if isinstance(item, _Malformed):
            raise CodexProtocolError(item.reason)
        return item

    async def _exited(self) -> bool:
        try:
            await asyncio.wait_for(self._process.wait(), self._grace)
        except TimeoutError:
            return False
        return True

    async def _interrupt(self) -> None:
        turn = self._turn
        if turn is None or self._process.returncode is not None or self._turn_ended.is_set():
            return

        async def interrupting() -> None:
            await self._write(
                {
                    "id": "draive-interrupt",
                    "method": "turn/interrupt",
                    "params": {"threadId": turn.thread, "turnId": turn.turn},
                }
            )
            await self._turn_ended.wait()

        try:
            await asyncio.wait_for(interrupting(), self._grace)
        except TimeoutError, OSError, ValueError:
            pass  # the process is terminated next

    async def _stop(self) -> None:
        process = self._process
        # the reaper has to see the commands while the app-server is still their parent
        await self._reaper.snapshot()
        await self._interrupt()
        await self._reaper.snapshot()
        if process.stdin is not None:
            process.stdin.close()  # end of input is the orderly way for the app-server to leave
        if not await self._exited():
            await self._reaper.snapshot()
            signal_group(process, signal.SIGTERM)
            if not await self._exited():
                await self._reaper.snapshot()
        if process.returncode is None:  # the group is no longer ours to signal once reaped
            signal_group(process, signal.SIGKILL)
        self._stdout.close()  # a command which left holds the pipes open, the readers end here
        self._stderr.close()
        await process.wait()
        await self._reaper.kill()

    async def dispose(self) -> None:
        self._timer.cancel()
        await completed(self._start_stopping())
        self._pump.cancel()
        self._draining.cancel()
        await asyncio.gather(self._pump, self._draining, return_exceptions=True)


def _write_config(directory: str, files: Mapping[str, str], commit: Commit) -> None:
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, content in files.items():
        if not write_atomic(
            root / name, content, prefix=".config-", durable=False, replace=commit.replace
        ):
            return  # abandoned, the directory belongs to someone else by now


def _remove_config(directory: str, names: Sequence[str]) -> None:
    for name in names:
        (Path(directory) / name).unlink(missing_ok=True)


_INHERITED: Final[tuple[str, ...]] = (
    "PATH",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    # network reachability: proxies and trusted certificate authorities
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CODEX_CA_CERTIFICATE",
)


def _environment(
    environment: Mapping[str, str], directories: Directories, marker: str | None
) -> dict[str, str]:
    env = {key: os.environ[key] for key in _INHERITED if key in os.environ}
    env.update(environment)
    env.update(HOME=directories.home, CODEX_HOME=directories.config, TMPDIR=directories.temporary)
    if marker is not None:
        env[RUN_MARKER_VARIABLE] = marker
    return env


async def _spawn(
    binary: str,
    *arguments: str,
    directory: str,
    directories: Directories,
    environment: Mapping[str, str],
    marker: str | None,
    stdin: int,
    stdout: int,
    stderr: int,
) -> asyncio.subprocess.Process:
    if sys.platform == "win32":
        raise CodexUnavailable("Codex requires a POSIX platform")
    try:
        return await asyncio.create_subprocess_exec(
            binary,
            *arguments,
            cwd=directory,
            env=_environment(environment, directories, marker),
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    except OSError:
        raise CodexUnavailable("Unable to start Codex process") from None


async def _read_bounded(stream: asyncio.StreamReader, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while chunk := await stream.read(65536):
        size += len(chunk)
        if size > limit:
            raise _overflow()
        chunks.append(chunk)
    return b"".join(chunks)


async def bundled_catalog(
    *,
    binary: str,
    directories: Directories,
    environment: Mapping[str, str],
    deadline: Deadline,
    max_output_bytes: int,
) -> Mapping[str, Any]:
    with discarding(failure="Draining the Codex catalog output failed") as discard:
        try:
            async with AsyncExitStack() as stack:
                try:
                    process: Subprocess = await stack.enter_async_context(
                        Subprocess.running(
                            binary,
                            "debug",
                            "models",
                            "--bundled",
                            environment=_environment(environment, directories, None),
                            directory=directories.temporary,
                            grace=_CATALOG_GRACE,
                        )
                    )

                except SubprocessException:
                    raise CodexUnavailable("Unable to start Codex process") from None

                # stopped with its process group by the scope, also when it hangs
                process.stdin.close()
                discard(process.stderr)
                try:
                    output = await within(
                        _read_bounded(process.stdout, max_output_bytes),
                        deadline=deadline,
                        what="Codex timed out reading its model catalog",
                    )

                except BaseException:
                    discard(process.stdout)  # the rest is read while it is stopped
                    raise

                status = await within(
                    process.wait(),
                    deadline=deadline,
                    what="Codex timed out reading its model catalog",
                )

        except SubprocessException:
            raise CodexUnavailable("Unable to stop the Codex model catalog process") from None

    if status != 0:
        raise CodexUnavailable("Unable to read the Codex model catalog")
    try:
        catalog = strict_loads_object(output)
    except ValueError:
        raise CodexProtocolError("Invalid Codex model catalog") from None
    if catalog is None:
        raise CodexProtocolError("Invalid Codex model catalog")
    return catalog


async def _discard(directory: str, files: Sequence[str], writing: asyncio.Task[None]) -> None:
    # an abandoned write can still land, the files are removed once it finished
    await asyncio.wait((writing,))
    await asyncio.to_thread(_remove_config, directory, files)


async def _stage(directory: str, files: Mapping[str, str], *, deadline: Deadline) -> None:
    names = tuple(files)
    commit = Commit()
    writing = asyncio.create_task(asyncio.to_thread(_write_config, directory, files, commit))
    try:
        done, _ = await asyncio.wait((writing,), timeout=deadline.remaining())
    except asyncio.CancelledError:
        await completed(asyncio.create_task(_discard(directory, names, writing)))
        raise
    if not done:
        # the directory is reused by the next run of the session, so the abandoned write must
        # not land in it anymore - once abandoned the worker replaces nothing, what it already
        # replaced is removed here, still within the session lock
        try:
            if not commit.abandon():  # replacing right now, which is quick
                with suppress(Exception):
                    await completed(writing)
        finally:
            await _remove(directory, names, "Unable to remove the Codex configuration")
        raise CodexTimedOut("Codex timed out preparing its configuration")
    try:
        writing.result()
    except OSError, UnicodeError:
        await _remove(directory, names, "Unable to stage the Codex configuration")
        raise CodexUnavailable("Unable to stage the Codex configuration") from None


async def _remove(directory: str, names: Sequence[str], failure: str) -> None:
    try:
        await completed(asyncio.create_task(asyncio.to_thread(_remove_config, directory, names)))
    except OSError:
        raise CodexUnavailable(failure) from None


async def _spawn_server(
    binary: str,
    *,
    directories: Directories,
    environment: Mapping[str, str],
    marker: str,
    limit: int,
) -> tuple[asyncio.subprocess.Process, OutputPipe, OutputPipe]:
    if sys.platform == "win32":
        raise CodexUnavailable("Codex requires a POSIX platform")  # before any pipe is allocated
    pipes: list[OutputPipe] = []
    writers: list[int] = []
    try:
        for _ in range(2):  # the output and the error output
            pipe, writer = await output_pipe(limit)
            pipes.append(pipe)
            writers.append(writer)
        process = await _spawn(
            binary,
            "app-server",
            "--listen",
            "stdio://",
            directory=directories.workspace,
            directories=directories,
            environment=environment,
            marker=marker,
            stdin=asyncio.subprocess.PIPE,
            stdout=writers[0],
            stderr=writers[1],
        )
        return process, pipes[0], pipes[1]
    except BaseException:
        for pipe in pipes:
            pipe.close()
        raise
    finally:
        for writer in writers:  # the process holds its own copies
            os.close(writer)


@asynccontextmanager
async def connect(
    *,
    binary: str,
    directories: Directories,
    settings: Mapping[str, BasicValue],
    environment: Mapping[str, str],
    deadline: Deadline,
    stop_grace: float,
    max_output_bytes: int,
    marker: str,
    files: Mapping[str, str],
    secrets: Sequence[str] = (),
) -> AsyncGenerator[CodexConnection]:
    content = "".join(f"{_toml(key)} = {_toml(value)}\n" for key, value in settings.items())
    staged = {**files, "config.toml": content}
    await _stage(directories.config, staged, deadline=deadline)
    try:
        if deadline.expired():
            raise CodexTimedOut("Codex timed out preparing its configuration")
        process, stdout, stderr = await _spawn_server(
            binary,
            directories=directories,
            environment=environment,
            marker=marker,
            limit=max(1, max_output_bytes),
        )
        connection = CodexConnection(
            process,
            stdout,
            stderr,
            deadline=deadline,
            stop_grace=stop_grace,
            max_output_bytes=max_output_bytes,
            marker=marker,
            secrets=secrets,
        )
        try:
            if deadline.expired():
                raise CodexTimedOut("Codex timed out starting the process")
            yield connection
        finally:
            await completed(asyncio.create_task(connection.dispose()))
    finally:
        await _remove(directories.config, tuple(staged), "Unable to remove the Codex configuration")
