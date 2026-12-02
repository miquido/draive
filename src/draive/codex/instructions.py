import asyncio
import errno
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from haiway import BasicValue

_DEFAULT_LIMIT: Final[int] = 32768


async def project_instructions(
    directory: str, options: Mapping[str, BasicValue], *, managed: bool
) -> str:
    # Native discovery requires trusting project configuration. Read only the instruction
    # files when that separate capability is disabled, without enabling .codex settings.
    return await asyncio.to_thread(_read, Path(directory), options, managed)


async def project_root(directory: str, options: Mapping[str, BasicValue], *, managed: bool) -> str:
    # Codex resolves project settings and trust from the marker root, not the working directory
    return str(await asyncio.to_thread(_root, Path(directory), _markers(options), managed))


def _markers(options: Mapping[str, BasicValue]) -> Sequence[str]:
    value = options.get("project_root_markers")
    return (".git",) if value is None else _filenames(value, "project_root_markers")


def _filenames(value: BasicValue, setting: str) -> Sequence[str]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise ValueError(f"Codex {setting} must be a sequence of filenames")
    names: list[str] = []
    for name in value:
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Codex {setting} must contain filenames without path components")
        names.append(name)
    return names


def _root(directory: Path, markers: Sequence[str], managed: bool) -> Path:
    if managed:
        return directory  # a Draive workspace is a project of its own, whatever encloses it
    for candidate in (directory, *directory.parents):
        if any((candidate / marker).exists() for marker in markers):
            return candidate
    return directory


def _read(directory: Path, options: Mapping[str, BasicValue], managed: bool) -> str:
    limit = options.get("project_doc_max_bytes", _DEFAULT_LIMIT)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("Codex project_doc_max_bytes must be a nonnegative integer")
    if not limit:
        return ""
    markers = _markers(options)
    filenames = (
        "AGENTS.override.md",
        "AGENTS.md",
        *_filenames(
            options.get("project_doc_fallback_filenames", []), "project_doc_fallback_filenames"
        ),
    )
    root = _root(directory, markers, managed)
    directories = [root]
    for part in directory.relative_to(root).parts:
        directories.append(directories[-1] / part)
    documents: list[str] = []
    for current in directories:
        text, consumed = _document(current, filenames, limit)
        if text:
            documents.append(text)
            limit -= consumed
        if not limit:
            break
    return "\n\n".join(documents)


def _document(directory: Path, filenames: Sequence[str], limit: int) -> tuple[str, int]:
    for name in filenames:
        path = directory / name
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    continue
                content = os.read(descriptor, limit)
            finally:
                os.close(descriptor)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR):
                continue
            raise
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            continue
        return f"# {name} instructions for {directory}\n\n{text}", len(content)
    return "", 0
