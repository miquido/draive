import asyncio
import json
import math
import os
import signal
import sys
import tempfile
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Final, cast, final

from haiway import BasicValue

from draive.codex._completion import completed
from draive.codex.sessions import Commit
from draive.codex.types import (
    CodexFailed,
    CodexOutputTooLarge,
    CodexProtocolError,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.utils.processes import ProcessReaper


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


def _signal_group(process: asyncio.subprocess.Process, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError, PermissionError:
        pass


RUN_MARKER_VARIABLE: Final[str] = "DRAIVE_CODEX_RUN"


@final
class CodexConnection:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        deadline: float,
        stop_grace: float,
        max_output_bytes: int,
        marker: str,
    ) -> None:
        self._process = process
        self._end = deadline
        self._max_output_bytes = max_output_bytes
        self._output_bytes = 0
        self._timed_out = False
        self._failure: CodexFailed | None = None
        self._grace = stop_grace
        self._turn: tuple[str, str] | None = None
        self._turn_ended = asyncio.Event()
        self._output_ended = False
        self._completed_turns: set[str] = set()
        self._messages: asyncio.Queue[bytes | CodexFailed] = asyncio.Queue()
        self._reaper = ProcessReaper(process.pid, marker=(RUN_MARKER_VARIABLE, marker))
        self._stopping: asyncio.Task[None] | None = None
        self._pump = asyncio.create_task(self._pumping())
        self._timer = asyncio.get_running_loop().call_at(deadline, self._expire)

    @property
    def deadline(self) -> float:
        return self._end

    @property
    def remaining(self) -> float:
        return max(0.0, self._end - asyncio.get_running_loop().time())

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    def begin_turn(self, thread: str, turn: str) -> None:
        self._turn = (thread, turn)
        if self._output_ended or turn in self._completed_turns:
            # its end was read before the caller got to know the turn, or nothing else will arrive
            self._turn_ended.set()
        else:
            self._turn_ended.clear()

    def end_turn(self) -> None:
        self._turn = None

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
            raise CodexFailed("Codex process input closed") from exc
        except TypeError, ValueError, UnicodeError:
            raise CodexProtocolError("Unable to encode Codex message") from None

    async def _write(self, message: Mapping[str, Any]) -> None:
        assert self._process.stdin is not None  # nosec: B101
        payload = json.dumps(dict(message), allow_nan=False, separators=(",", ":")).encode() + b"\n"
        self._process.stdin.write(payload)
        await self._process.stdin.drain()

    async def _pumping(self) -> None:
        # the only reader of the output, so teardown can watch it while nobody consumes it
        assert self._process.stdout is not None  # nosec: B101
        try:
            while True:
                try:
                    line = await self._process.stdout.readuntil(b"\n")
                except asyncio.LimitOverrunError:
                    self._messages.put_nowait(
                        CodexOutputTooLarge("Codex output exceeded the limit")
                    )
                    return
                except asyncio.IncompleteReadError as exc:
                    self._messages.put_nowait(
                        CodexProtocolError("Incomplete Codex message")
                        if exc.partial
                        else CodexFailed("Codex process output closed")
                    )
                    return
                self._output_bytes += len(line)
                if self._output_bytes > self._max_output_bytes:
                    self._messages.put_nowait(
                        CodexOutputTooLarge("Codex output exceeded the limit")
                    )
                    return
                self._watch(line)
                self._messages.put_nowait(line)
        finally:
            self._output_ended = True
            self._turn_ended.set()  # nothing else will arrive

    def _watch(self, line: bytes) -> None:
        if b"turn/completed" not in line:
            return
        try:
            value = json.loads(line)
            if value["method"] != "turn/completed":
                return
            identifier = value["params"]["turn"]["id"]
        except ValueError, LookupError, TypeError:
            return
        if not isinstance(identifier, str):
            return
        self._completed_turns.add(identifier)
        if self._turn is not None and identifier == self._turn[1]:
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
        try:
            value = json.loads(item, parse_constant=_reject_constant)
        except ValueError, UnicodeError:
            raise CodexProtocolError("Invalid Codex message") from None
        if not isinstance(value, dict):
            raise CodexProtocolError("Codex message is not an object")
        return cast(dict[str, Any], value)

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
        thread, identifier = turn

        async def interrupting() -> None:
            await self._write(
                {
                    "id": "draive-interrupt",
                    "method": "turn/interrupt",
                    "params": {"threadId": thread, "turnId": identifier},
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
            _signal_group(process, signal.SIGTERM)
            if not await self._exited():
                await self._reaper.snapshot()
        if process.returncode is None:  # the group is no longer ours to signal once reaped
            _signal_group(process, signal.SIGKILL)
        transport: asyncio.SubprocessTransport | None = getattr(process, "_transport", None)
        if transport is not None:
            for fd in (1, 2):
                pipe = transport.get_pipe_transport(fd)
                if pipe is not None:
                    pipe.close()
        await process.wait()
        await self._reaper.kill()

    async def dispose(self, stderr_task: asyncio.Task[None]) -> None:
        self._timer.cancel()
        await completed(self._start_stopping())
        self._pump.cancel()
        stderr_task.cancel()
        await asyncio.gather(self._pump, stderr_task, return_exceptions=True)


def _reject_constant(value: str) -> None:
    raise ValueError("Invalid JSON constant")


async def _drain(stderr: asyncio.StreamReader) -> None:
    while await stderr.read(4096):
        pass


def _write_config(directory: str, files: Mapping[str, str], commit: Commit) -> None:
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, content in files.items():
        descriptor, temporary = tempfile.mkstemp(prefix=".config-", dir=root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(content)
            if not commit.replace(temporary, root / name):
                return  # abandoned, the directory belongs to someone else by now
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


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
    environment: Mapping[str, str],
    *,
    home: str,
    config_directory: str,
    temporary_directory: str,
    marker: str | None = None,
) -> dict[str, str]:
    env = {key: os.environ[key] for key in _INHERITED if key in os.environ}
    env.update(environment)
    env.update(HOME=home, CODEX_HOME=config_directory, TMPDIR=temporary_directory)
    if marker is not None:
        env[RUN_MARKER_VARIABLE] = marker
    return env


async def _read_bounded(stream: asyncio.StreamReader, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while chunk := await stream.read(65536):
        size += len(chunk)
        if size > limit:
            raise CodexOutputTooLarge("Codex output exceeded the limit")
        chunks.append(chunk)
    return b"".join(chunks)


async def bundled_catalog(
    *,
    binary: str,
    home: str,
    config_directory: str,
    temporary_directory: str,
    environment: Mapping[str, str],
    deadline: float,
    max_output_bytes: int,
) -> Mapping[str, Any]:
    if sys.platform == "win32":
        raise CodexUnavailable("Codex requires a POSIX platform")
    try:
        process = await asyncio.create_subprocess_exec(
            binary,
            "debug",
            "models",
            "--bundled",
            cwd=temporary_directory,
            env=_environment(
                environment,
                home=home,
                config_directory=config_directory,
                temporary_directory=temporary_directory,
            ),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        raise CodexUnavailable("Unable to start Codex process") from None
    assert process.stdout is not None  # nosec: B101
    try:
        output = await asyncio.wait_for(
            _read_bounded(process.stdout, max_output_bytes),
            timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
        )
        status = await asyncio.wait_for(
            process.wait(), timeout=max(0.0, deadline - asyncio.get_running_loop().time())
        )
    except TimeoutError:
        raise CodexTimedOut("Codex timed out reading its model catalog") from None
    finally:
        if process.returncode is None:
            _signal_group(process, signal.SIGKILL)
            await completed(asyncio.create_task(process.wait()))
    if status != 0:
        raise CodexUnavailable("Unable to read the Codex model catalog")
    try:
        catalog = json.loads(output, parse_constant=_reject_constant)
    except ValueError:
        raise CodexProtocolError("Invalid Codex model catalog") from None
    if not isinstance(catalog, dict):
        raise CodexProtocolError("Invalid Codex model catalog")
    return cast(Mapping[str, Any], catalog)


async def _discard(directory: str, files: Sequence[str], writing: asyncio.Task[None]) -> None:
    # an abandoned write can still land, the files are removed once it finished
    await asyncio.wait((writing,))
    await asyncio.to_thread(_remove_config, directory, files)


async def _stage(directory: str, files: Mapping[str, str], *, deadline: float) -> None:
    names = tuple(files)
    commit = Commit()
    writing = asyncio.create_task(asyncio.to_thread(_write_config, directory, files, commit))
    try:
        done, _ = await asyncio.wait(
            (writing,), timeout=max(0.0, deadline - asyncio.get_running_loop().time())
        )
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
    directory: str,
    home: str,
    config_directory: str,
    temporary_directory: str,
    settings: Mapping[str, BasicValue],
    environment: Mapping[str, str],
    deadline: float,
    stop_grace: float,
    max_output_bytes: int,
    marker: str,
    files: Mapping[str, str] | None = None,
) -> AsyncGenerator[CodexConnection]:
    if sys.platform == "win32":
        raise CodexUnavailable("Codex requires a POSIX platform")
    content = "".join(f"{_toml(key)} = {_toml(value)}\n" for key, value in settings.items())
    arguments = ["app-server", "--listen", "stdio://"]
    env = _environment(
        environment,
        home=home,
        config_directory=config_directory,
        temporary_directory=temporary_directory,
        marker=marker,
    )
    staged = {**(files or {}), "config.toml": content}
    await _stage(config_directory, staged, deadline=deadline)
    try:
        if asyncio.get_running_loop().time() >= deadline:
            raise CodexTimedOut("Codex timed out preparing its configuration")
        try:
            process = await asyncio.create_subprocess_exec(
                binary,
                *arguments,
                cwd=directory,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                limit=max(1, max_output_bytes),
            )
        except OSError:
            raise CodexUnavailable("Unable to start Codex process") from None
        assert process.stderr is not None  # nosec: B101
        stderr_task = asyncio.create_task(_drain(process.stderr))
        connection = CodexConnection(
            process,
            deadline=deadline,
            stop_grace=stop_grace,
            max_output_bytes=max_output_bytes,
            marker=marker,
        )
        try:
            if connection.remaining <= 0:
                raise CodexTimedOut("Codex timed out starting the process")
            yield connection
        finally:
            await completed(asyncio.create_task(connection.dispose(stderr_task)))
    finally:
        await _remove(config_directory, tuple(staged), "Unable to remove the Codex configuration")
