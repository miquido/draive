import os
from pathlib import Path

import pytest

from draive.codex.instructions import project_instructions, project_root


@pytest.mark.asyncio
async def test_instruction_hierarchy_stops_at_repository_root(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("PARENT_NOT_LOADED")
    root = tmp_path / "repository"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("ROOT_GUIDANCE")
    child = root / "child"
    child.mkdir()
    (child / "AGENTS.md").write_text("CHILD_GUIDANCE")
    text = await project_instructions(str(child), {}, managed=False)
    assert "PARENT_NOT_LOADED" not in text
    assert text.index("ROOT_GUIDANCE") < text.index("CHILD_GUIDANCE")


@pytest.mark.asyncio
async def test_override_precedence_fallback_and_byte_limit(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("STANDARD")
    override = tmp_path / "AGENTS.override.md"
    override.write_text("OVERRIDE")
    assert "OVERRIDE" in await project_instructions(str(tmp_path), {}, managed=False)
    assert "STANDARD" not in await project_instructions(str(tmp_path), {}, managed=False)
    assert (
        await project_instructions(str(tmp_path), {"project_doc_max_bytes": 0}, managed=False) == ""
    )
    limited = await project_instructions(str(tmp_path), {"project_doc_max_bytes": 4}, managed=False)
    assert limited.split("\n\n", 1)[1] == "OVER"
    override.unlink()
    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "GUIDE.md").write_text("FALLBACK")
    assert "FALLBACK" in await project_instructions(
        str(tmp_path), {"project_doc_fallback_filenames": ["GUIDE.md"]}, managed=False
    )


@pytest.mark.asyncio
async def test_nonrepository_directory_does_not_read_parent_instructions(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("PARENT_NOT_LOADED")
    child = tmp_path / "child"
    child.mkdir()
    (child / "AGENTS.md").write_text("LOCAL_GUIDANCE")
    text = await project_instructions(str(child), {}, managed=False)
    assert "PARENT_NOT_LOADED" not in text
    assert "LOCAL_GUIDANCE" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["symlink", "directory", "fifo"])
async def test_only_regular_instruction_files_are_read(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("OUTSIDE_PRIVATE_MARKER")
    override = root / "AGENTS.override.md"
    if kind == "symlink":
        override.symlink_to(outside)
    elif kind == "directory":
        override.mkdir()
    else:
        os.mkfifo(override)
    (root / "AGENTS.md").write_text("REGULAR_GUIDANCE")
    text = await project_instructions(str(root), {}, managed=False)
    assert "OUTSIDE_PRIVATE_MARKER" not in text
    assert "REGULAR_GUIDANCE" in text


@pytest.mark.asyncio
async def test_managed_workspace_is_its_own_project_root(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("HOST_REPOSITORY_GUIDANCE")
    workspace = tmp_path / "state" / "runs" / "run" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "AGENTS.md").write_text("WORKSPACE_GUIDANCE")
    text = await project_instructions(str(workspace), {}, managed=True)
    assert "HOST_REPOSITORY_GUIDANCE" not in text
    assert "WORKSPACE_GUIDANCE" in text
    assert await project_root(str(workspace), {}, managed=True) == str(workspace)
    assert await project_root(str(workspace), {}, managed=False) == str(tmp_path)
