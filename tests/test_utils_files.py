import asyncio
import errno
import fcntl
import os
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest

from draive.utils._files import locked, private_directory, remove_tree, removed, write_atomic


@pytest.mark.parametrize("readonly_directory", [True, False])
def test_remove_tree_handles_read_only_entries(tmp_path: Path, readonly_directory: bool) -> None:
    root = tmp_path / "root"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "file").write_text("x")
    (root / "locked.txt").write_text("x")
    (root / "locked.txt").chmod(0o400)
    if readonly_directory:
        nested.chmod(0o500)
    assert remove_tree(root) is True
    assert not root.exists()


@pytest.mark.parametrize("mode", [0o000, 0o100, 0o500])
def test_remove_tree_handles_unreadable_directories(tmp_path: Path, mode: int) -> None:
    root = tmp_path / "root"
    hidden = root / "hidden" / "deep"
    hidden.mkdir(parents=True)
    (hidden / "file").write_text("x")
    (root / "hidden").chmod(mode)
    assert remove_tree(root) is True
    assert not root.exists()


def test_remove_tree_failure_returns_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("failure")

    monkeypatch.setattr(shutil, "rmtree", fail)
    assert remove_tree(tmp_path) is False
    assert tmp_path.exists()


def test_remove_tree_treats_a_missing_root_as_removed(tmp_path: Path) -> None:
    assert remove_tree(tmp_path / "missing") is True


def test_remove_tree_never_follows_links(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("x")
    outside.chmod(0o500)
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside)
    try:
        assert remove_tree(root) is True
        assert (outside / "file").exists()
    finally:
        outside.chmod(0o700)


@pytest.mark.asyncio
async def test_removed_reports_the_removal(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    assert await removed(root) is True
    assert not root.exists()


@pytest.mark.asyncio
async def test_removed_finishes_when_the_caller_is_cancelled(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "nested").mkdir(parents=True)
    waiting = asyncio.create_task(removed(root))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    for _ in range(100):
        if not root.exists():
            break
        await asyncio.sleep(0.01)
    assert not root.exists()


@pytest.mark.asyncio
async def test_locked_excludes_other_holders_of_the_same_file(tmp_path: Path) -> None:
    path = tmp_path / "file.lock"
    async with locked(path, unavailable=lambda exc: exc):
        with pytest.raises(TimeoutError):
            async with locked(path, unavailable=lambda exc: exc, timeout=0.2):
                pytest.fail("the lock is held")

    async with asyncio.timeout(2), locked(path, unavailable=lambda exc: exc):
        pass  # released with the context


@pytest.mark.asyncio
async def test_locked_waits_until_the_holder_releases(tmp_path: Path) -> None:
    path = tmp_path / "file.lock"
    acquired = asyncio.Event()

    async def waiting() -> None:
        async with locked(path, unavailable=lambda exc: exc):
            acquired.set()

    async with locked(path, unavailable=lambda exc: exc):
        task = asyncio.create_task(waiting())
        await asyncio.sleep(0.15)
        assert not acquired.is_set()

    await asyncio.wait_for(task, 2)
    assert acquired.is_set()


@pytest.mark.asyncio
async def test_locked_translates_a_failure_to_open_only(tmp_path: Path) -> None:
    class Unavailable(Exception):
        pass

    with pytest.raises(Unavailable):
        async with locked(
            tmp_path / "missing" / "file.lock",
            unavailable=lambda exc: Unavailable(exc.strerror),
        ):
            pytest.fail("not opened")

    with pytest.raises(OSError, match="body"):  # not translated
        async with locked(tmp_path / "file.lock", unavailable=lambda exc: Unavailable()):
            raise OSError("body")


@pytest.mark.asyncio
async def test_locked_closes_the_descriptor_when_cancelled_while_waiting(tmp_path: Path) -> None:
    path = tmp_path / "file.lock"
    descriptors = len(os.listdir("/dev/fd"))
    async with locked(path, unavailable=lambda exc: exc):

        async def waiting() -> None:
            async with locked(path, unavailable=lambda exc: exc):
                pytest.fail("the lock is held")

        task = asyncio.create_task(waiting())
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert len(os.listdir("/dev/fd")) <= descriptors


@pytest.mark.asyncio
async def test_locked_excludes_a_newcomer_after_the_file_was_unlinked(tmp_path: Path) -> None:
    path = tmp_path / "file.lock"
    inside: list[str] = []
    overlapped: list[str] = []

    async def holding(name: str, duration: float) -> None:
        async with locked(path, unavailable=lambda exc: exc):
            if inside:
                overlapped.append(name)
            inside.append(name)
            await asyncio.sleep(duration)
            inside.remove(name)

    async with locked(path, unavailable=lambda exc: exc):
        waiting = asyncio.create_task(holding("waiting", 0.3))
        await asyncio.sleep(0.15)  # it waits on the descriptor of the file which is unlinked next
        path.unlink()
        newcomer = asyncio.create_task(holding("newcomer", 0.3))  # a file of its own, locked now
        await asyncio.sleep(0.15)

    async with asyncio.timeout(5):
        await asyncio.gather(waiting, newcomer)

    assert overlapped == []


def test_write_atomic_replaces_the_destination_and_leaves_no_temporary(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"
    destination.write_text("old")
    assert write_atomic(destination, "new", prefix=".r-", durable=True) is True
    assert destination.read_text() == "new"
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


def test_write_atomic_keeps_the_destination_when_declined(tmp_path: Path) -> None:
    destination = tmp_path / "record.json"
    destination.write_text("old")

    def decline(source: str, target: Path) -> bool:
        return False

    declined = write_atomic(destination, "new", prefix=".r-", durable=False, replace=decline)
    assert declined is False
    assert destination.read_text() == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


@pytest.mark.asyncio
async def test_locked_translates_every_failure_of_the_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unavailable(Exception):
        pass

    def unsupported(descriptor: int, operation: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", unsupported)
    with pytest.raises(Unavailable):
        async with locked(tmp_path / "file.lock", unavailable=lambda exc: Unavailable()):
            pytest.fail("the lock is not available")


@pytest.mark.asyncio
async def test_locked_attempts_once_before_the_timeout(tmp_path: Path) -> None:
    path = tmp_path / "file.lock"
    async with locked(path, unavailable=lambda exc: exc, timeout=0):
        with pytest.raises(TimeoutError):
            async with locked(path, unavailable=lambda exc: exc, timeout=0):
                pytest.fail("the lock is held")


@pytest.mark.asyncio
async def test_locked_rejects_a_negative_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        async with locked(tmp_path / "file.lock", unavailable=lambda exc: exc, timeout=-1):
            pytest.fail("the timeout is invalid")


def test_read_record_strict_distinguishes_missing_malformed_and_unreadable(
    tmp_path: Path,
) -> None:
    from draive.utils._sessions import read_record, read_record_strict

    assert read_record_strict(tmp_path / "missing.json") is None
    path = tmp_path / "record.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        read_record_strict(path)

    assert read_record(path) is None
    path.write_text("{}")
    path.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            read_record(path)

    finally:
        path.chmod(0o600)


def test_private_directory_creates_every_missing_level_private(tmp_path: Path) -> None:
    tmp_path.chmod(0o755)
    existing = tmp_path / "existing"
    existing.mkdir(mode=0o755)
    existing.chmod(0o755)
    leaf = existing / "a" / "b" / "c"

    private_directory(leaf)

    for level in (existing / "a", existing / "a" / "b", leaf):
        assert stat.S_IMODE(level.stat().st_mode) == 0o700
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755  # left as it is


def test_private_directory_leaves_an_existing_directory_as_it_is(tmp_path: Path) -> None:
    directory = tmp_path / "shared"
    directory.mkdir()
    directory.chmod(0o750)

    private_directory(directory)

    assert stat.S_IMODE(directory.stat().st_mode) == 0o750


def test_private_directory_refuses_a_file_in_its_place(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")

    with pytest.raises(FileExistsError):
        private_directory(tmp_path / "file")

    with pytest.raises(NotADirectoryError):
        private_directory(tmp_path / "file" / "below")
