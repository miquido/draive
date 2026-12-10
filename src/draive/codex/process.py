import asyncio
import json
import math
import os
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Final, NamedTuple, final

from haiway import BasicValue, Subprocess, SubprocessException, SubprocessMarker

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
from draive.utils._pipes import Lines, OutputOverLimit, StderrTail, discarding
from draive.utils._processes import ProcessHold, held_process
from draive.utils._tasks import completed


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
        hold: ProcessHold,
        discard: Callable[[asyncio.StreamReader], None],
        *,
        deadline: Deadline,
        stop_grace: float,
        max_output_bytes: int,
        secrets: Sequence[str] = (),
    ) -> None:
        self._hold = hold
        self._discard = discard
        self._deadline = deadline
        self._timed_out = False
        self._failure: CodexFailed | None = None
        self._grace = stop_grace
        self._lines = Lines(hold.process.stdout, limit=max_output_bytes)
        self._turn: Turn | None = None
        self._turn_ended = asyncio.Event()  # also set when nothing else will arrive
        self._output_ended = False
        self._completed_turns: set[str] = set()
        self._messages: asyncio.Queue[Mapping[str, Any] | CodexFailed | _Malformed] = (
            asyncio.Queue()
        )
        self._stopping: asyncio.Task[None] | None = None
        self._stderr_tail = StderrTail(secrets)
        self._draining = asyncio.create_task(self._stderr_tail.drain(hold.process.stderr))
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
                exit_code=self._hold.process.returncode,
                stderr=self._stderr_tail.text,
            ) from exc
        except TypeError, ValueError, UnicodeError:
            raise CodexProtocolError("Unable to encode Codex message") from None

    async def _write(self, message: Mapping[str, Any]) -> None:
        payload = json.dumps(dict(message), allow_nan=False, separators=(",", ":")).encode() + b"\n"
        stdin = self._hold.process.stdin
        stdin.write(payload)
        await stdin.drain()

    async def _pumping(self) -> None:
        # the only reader of the output, so teardown can watch it while nobody consumes it
        try:
            while True:
                try:
                    line = await self._lines.next()
                except OutputOverLimit:
                    self._messages.put_nowait(_overflow())
                    return
                if not line.endswith(b"\n"):  # the end of the output, within a message or not
                    self._messages.put_nowait(
                        CodexProtocolError("Incomplete Codex message")
                        if line
                        else await self._ended("Codex process output closed")
                    )
                    return
                self._messages.put_nowait(self._parsed(line))
        finally:
            self._output_ended = True
            self._turn_ended.set()  # nothing else will arrive

    async def _ended(self, reason: str) -> CodexEnded:
        process = self._hold.process
        exiting = asyncio.create_task(process.wait())
        try:
            await asyncio.wait((exiting, self._draining), timeout=_ENDED_WAIT)
        finally:
            exiting.cancel()
        return CodexEnded(reason, exit_code=process.returncode, stderr=self._stderr_tail.text)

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
        if self.timed_out:  # before anything the stop left behind
            raise CodexTimedOut()
        if isinstance(item, CodexFailed):
            self._failure = item
            raise item
        if isinstance(item, _Malformed):
            raise CodexProtocolError(item.reason)
        return item

    async def _interrupt(self) -> None:
        turn = self._turn
        process = self._hold.process
        if turn is None or process.returncode is not None or self._turn_ended.is_set():
            return
        # the commands are recorded while the app-server is still their parent, the interrupt
        # can orphan them - the stop of the process kills what was recorded
        await process.snapshot()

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
            pass  # the process is stopped next

    async def _stop(self) -> None:
        await self._interrupt()
        # the output is read while the process is stopped, a full pipe would block it
        self._lines.end()
        self._discard(self._hold.process.stdout)
        self._draining.cancel()  # what it did not read stays in the reader
        await asyncio.wait((self._draining,))
        self._discard(self._hold.process.stderr)
        self._hold.release()

    async def dispose(self) -> None:
        self._timer.cancel()
        await completed(self._start_stopping())
        self._pump.cancel()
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


def _environment(environment: Mapping[str, str], directories: Directories) -> dict[str, str]:
    env = {key: os.environ[key] for key in _INHERITED if key in os.environ}
    env.update(environment)
    env.update(HOME=directories.home, CODEX_HOME=directories.config, TMPDIR=directories.temporary)
    return env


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
                            environment=_environment(environment, directories),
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
    files: Mapping[str, str],
    secrets: Sequence[str] = (),
    marker: SubprocessMarker | None = None,
) -> AsyncGenerator[CodexConnection]:
    content = "".join(f"{_toml(key)} = {_toml(value)}\n" for key, value in settings.items())
    staged = {**files, "config.toml": content}
    await _stage(directories.config, staged, deadline=deadline)
    try:
        if deadline.expired():
            raise CodexTimedOut("Codex timed out preparing its configuration")
        # encloses the process, its output is read until it is stopped
        with discarding(failure="Draining the Codex output failed") as discard:
            async with AsyncExitStack() as stack:
                try:
                    hold = await stack.enter_async_context(
                        held_process(
                            binary,
                            "app-server",
                            "--listen",
                            "stdio://",
                            environment=_environment(environment, directories),
                            directory=directories.workspace,
                            grace=stop_grace,
                            marker=marker,
                        )
                    )

                except SubprocessException as exc:  # names neither arguments nor environment
                    raise CodexUnavailable(str(exc)) from None

                connection = CodexConnection(
                    hold,
                    discard,
                    deadline=deadline,
                    stop_grace=stop_grace,
                    max_output_bytes=max_output_bytes,
                    secrets=secrets,
                )
                try:
                    if deadline.expired():
                        raise CodexTimedOut("Codex timed out starting the process")
                    yield connection
                finally:
                    await completed(asyncio.create_task(connection.dispose()))

                # the run succeeded, a failure to stop its process is its outcome now - the hold
                # of a failed or cancelled run only logs it, the run keeps its own failure
                try:
                    await stack.aclose()

                except SubprocessException:
                    raise CodexUnavailable("Unable to stop the Codex process") from None
    finally:
        await _remove(directories.config, tuple(staged), "Unable to remove the Codex configuration")
