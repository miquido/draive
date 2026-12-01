import asyncio
import json
import math
import os
import signal
import sys
import tempfile
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast, final

from haiway import BasicValue

from draive.codex._completion import completed
from draive.codex.types import (
    CodexFailed,
    CodexOutputTooLarge,
    CodexProtocolError,
    CodexTimedOut,
    CodexUnavailable,
)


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


@final
class CodexConnection:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        timeout: float,
        stop_grace: float,
        max_output_bytes: int,
    ) -> None:
        self._process = process
        self._end = asyncio.get_running_loop().time() + timeout
        self._max_output_bytes = max_output_bytes
        self._output_bytes = 0
        self._timed_out = False
        self._escalation: asyncio.TimerHandle | None = None
        self._grace = stop_grace
        self._timer = asyncio.get_running_loop().call_later(timeout, self._expire)

    @property
    def deadline(self) -> float:
        return self._end

    @property
    def remaining(self) -> float:
        return max(0.0, self._end - asyncio.get_running_loop().time())

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    def _expire(self) -> None:
        self._timed_out = True
        _signal_group(self._process, signal.SIGTERM)
        self._escalation = asyncio.get_running_loop().call_later(
            self._grace, _signal_group, self._process, signal.SIGKILL
        )

    async def send(self, message: Mapping[str, Any]) -> None:
        if self.timed_out:
            raise CodexTimedOut()
        assert self._process.stdin is not None  # nosec: B101
        try:
            payload = (
                json.dumps(dict(message), allow_nan=False, separators=(",", ":")).encode() + b"\n"
            )
            self._process.stdin.write(payload)
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            if self.timed_out:
                raise CodexTimedOut() from None
            raise CodexFailed("Codex process input closed") from exc
        except TypeError, ValueError, UnicodeError:
            raise CodexProtocolError("Unable to encode Codex message") from None

    async def receive(self) -> Mapping[str, Any]:
        if self.timed_out:
            raise CodexTimedOut()
        assert self._process.stdout is not None  # nosec: B101
        try:
            line = await self._process.stdout.readuntil(b"\n")
        except asyncio.LimitOverrunError:
            raise CodexOutputTooLarge("Codex output exceeded the limit") from None
        except asyncio.IncompleteReadError as exc:
            if self.timed_out:
                raise CodexTimedOut() from None
            if exc.partial:
                raise CodexProtocolError("Incomplete Codex message") from None
            raise CodexFailed("Codex process output closed") from None
        self._output_bytes += len(line)
        if self._output_bytes > self._max_output_bytes:
            raise CodexOutputTooLarge("Codex output exceeded the limit")
        if self.timed_out:
            raise CodexTimedOut()
        try:
            value = json.loads(line, parse_constant=_reject_constant)
        except ValueError, UnicodeError:
            raise CodexProtocolError("Invalid Codex message") from None
        if not isinstance(value, dict):
            raise CodexProtocolError("Codex message is not an object")
        return cast(dict[str, Any], value)

    async def dispose(self, stderr_task: asyncio.Task[None]) -> None:
        process = self._process
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()
        _signal_group(process, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), self._grace)
        except TimeoutError:
            pass
        _signal_group(process, signal.SIGKILL)
        if process.stdin is not None:
            process.stdin.close()
        transport: asyncio.SubprocessTransport | None = getattr(process, "_transport", None)
        if transport is not None:
            for fd in (1, 2):
                pipe = transport.get_pipe_transport(fd)
                if pipe is not None:
                    pipe.close()
        await process.wait()
        stderr_task.cancel()
        await asyncio.gather(stderr_task, return_exceptions=True)


def _reject_constant(value: str) -> None:
    raise ValueError("Invalid JSON constant")


async def _drain(stderr: asyncio.StreamReader) -> None:
    while await stderr.read(4096):
        pass


def _write_config(directory: str, content: str) -> None:
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".config-", dir=root)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(content)
        os.replace(temporary, root / "config.toml")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _remove_config(directory: str) -> None:
    (Path(directory) / "config.toml").unlink(missing_ok=True)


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
    timeout: float,
    stop_grace: float,
    max_output_bytes: int,
    deadline: float | None = None,
) -> AsyncGenerator[CodexConnection]:
    if sys.platform == "win32":
        raise CodexUnavailable("Codex requires a POSIX platform")
    expires = deadline if deadline is not None else asyncio.get_running_loop().time() + timeout
    content = "".join(f"{_toml(key)} = {_toml(value)}\n" for key, value in settings.items())
    arguments = ["app-server", "--listen", "stdio://"]
    allowed = ("PATH", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "WINDIR")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(environment)
    env.update(HOME=home, CODEX_HOME=config_directory, TMPDIR=temporary_directory)
    try:
        await completed(
            asyncio.create_task(asyncio.to_thread(_write_config, config_directory, content))
        )
        if asyncio.get_running_loop().time() >= expires:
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
            timeout=max(0.0, expires - asyncio.get_running_loop().time()),
            stop_grace=stop_grace,
            max_output_bytes=max_output_bytes,
        )
        try:
            if connection.remaining <= 0:
                raise CodexTimedOut("Codex timed out starting the process")
            yield connection
        finally:
            await completed(asyncio.create_task(connection.dispose(stderr_task)))
    finally:
        await completed(asyncio.create_task(asyncio.to_thread(_remove_config, config_directory)))
