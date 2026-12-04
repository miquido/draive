import json
from pathlib import Path

import pytest

from draive.utils import _sessions
from draive.utils._sessions import SessionPlace


def test_a_failed_commit_leaves_neither_the_root_nor_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    (temporary / "data").write_text("content")
    place = SessionPlace("id", tmp_path / "id", tmp_path / "id.json", tmp_path / "id.lock")

    synced = 0

    def failing_sync(directory: Path, /) -> None:
        nonlocal synced
        synced += 1
        if synced == 2:  # the directory of the record, which is replaced already
            raise OSError("sync failed")

    monkeypatch.setattr(_sessions, "fsync_directory", failing_sync)
    monkeypatch.setattr("draive.utils._files.fsync_directory", failing_sync)

    with pytest.raises(OSError):
        _sessions._committed(temporary, place, {"a": 1})  # pyright: ignore[reportPrivateUsage]

    assert not place.root.exists()
    assert not place.record.exists()

    # a retry is not rejected as existing
    temporary.mkdir()
    synced = -100
    _sessions._committed(temporary, place, {"a": 1})  # pyright: ignore[reportPrivateUsage]
    assert json.loads(place.record.read_text()) == {"a": 1}
