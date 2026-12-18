"""The rules refusing the file tools reach the process as its first message, and are confirmed."""

import json
from pathlib import Path
from typing import Any

import pytest

from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeFailure,
    ClaudeCodeResult,
    ClaudeCodeSandbox,
    ClaudeCodeText,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
)
from draive.claude._settings import file_tool_denials
from draive.claude.process import run_process
from tests._claude_cli import launch_for, write_fake_claude


async def _events(launch: Any) -> list[Any]:
    return [event async for event in run_process(launch)]


def _recorded(directory: Path) -> Any:
    return json.loads((directory / "record.json").read_text())


@pytest.mark.asyncio
async def test_the_first_message_carries_the_derived_denials_and_the_prompt_follows(
    tmp_path: Path,
) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        tools=("Read", "Edit"),
        additional_directories=(str(tmp_path / "data"),),
        setting_sources=("project",),
        sandbox=ClaudeCodeSandbox(allowed_reads=(str(tmp_path / "shared" / "deep" / "dir"),)),
    )

    await _events(launch)

    recorded = _recorded(tmp_path)
    request = recorded["initialize"]
    config = ClaudeCodeConfig(
        tools=("Read", "Edit"),
        additional_directories=(str(tmp_path / "data"),),
        setting_sources=("project",),
        sandbox=ClaudeCodeSandbox(allowed_reads=(str(tmp_path / "shared" / "deep" / "dir"),)),
    )
    derived = list(file_tool_denials(config, launch.workspace))
    assert request["type"] == "control_request"
    assert request["request"]["subtype"] == "initialize"
    assert request["request"]["disallowedTools"] == derived
    assert request["request"]["additionalDirectories"] == [str(tmp_path / "data")]
    assert request["request"]["forwardSubagentText"] is True
    assert len(derived) > 10  # the layout is hidden around the allowed directory
    assert list(launch.denied_tools) == derived
    # and the prompt is what the process read after it
    assert json.loads(recorded["line"])["type"] == "user"


@pytest.mark.asyncio
async def test_the_denials_are_not_arguments_nor_settings(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, tools=("Read",))

    await _events(launch)

    arguments = _recorded(tmp_path)["arguments"]
    assert "--await-initialize" in arguments
    assert "--initialize-fields=settings,disallowedTools,additionalDirectories" in arguments
    assert "--disallowedTools" not in arguments
    assert launch.denied_tools
    for rule in launch.denied_tools:
        assert not any(rule in argument for argument in arguments)
        assert rule not in json.dumps(launch.settings)


@pytest.mark.asyncio
async def test_plugins_and_the_output_schema_are_sent_with_the_request_and_confirmed(
    tmp_path: Path,
) -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        plugin_directories=(str(tmp_path / "plugin-a"), str(tmp_path / "plugin-b")),
        output_schema=schema,
    )

    await _events(launch)

    arguments = _recorded(tmp_path)["arguments"]
    assert "--plugin-dir" not in arguments
    assert "--json-schema" not in arguments
    request = _recorded(tmp_path)["initialize"]["request"]
    assert request["plugins"] == [
        {"type": "local", "path": str(tmp_path / "plugin-a")},
        {"type": "local", "path": str(tmp_path / "plugin-b")},
    ]
    assert request["jsonSchema"] == schema
    assert json.loads(_recorded(tmp_path)["line"])["type"] == "user"  # the prompt followed


@pytest.mark.asyncio
async def test_a_request_without_plugins_carries_neither_plugins_nor_schema(
    tmp_path: Path,
) -> None:
    await _events(launch_for(write_fake_claude(tmp_path), tmp_path))

    request = _recorded(tmp_path)["initialize"]["request"]
    assert "plugins" not in request
    assert "jsonSchema" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["plugins-not-applied", "plugins-absent"])
async def test_a_run_fails_closed_unless_the_process_confirms_the_plugins(
    tmp_path: Path,
    answer: str,
) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        plugin_directories=(str(tmp_path / "plugin"),),
        env={"FAKE_CLAUDE_INIT": answer, "FAKE_CLAUDE_AFTER_INIT": str(after)},
    )

    with pytest.raises(ClaudeCodeUnavailable, match="did not confirm"):
        await _events(launch)

    _no_prompt(after)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
async def test_plugins_are_not_required_to_be_confirmed_when_there_are_none(
    tmp_path: Path,
) -> None:
    await _events(
        launch_for(
            write_fake_claude(tmp_path), tmp_path, env={"FAKE_CLAUDE_INIT": "plugins-absent"}
        )
    )

    assert json.loads(_recorded(tmp_path)["line"])["type"] == "user"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "options"),
    [
        ("settings-not-applied", {}),
        ("settings-absent", {}),
        (
            "mcp-not-applied",
            {"mcp_servers": {"docs": {"type": "http", "url": "https://docs.example"}}},
        ),
        ("agents-missing", {"subagents": {"helper": {"description": "d", "prompt": "p"}}}),
    ],
)
async def test_a_run_fails_closed_unless_the_process_confirms_the_initialization_content(
    tmp_path: Path,
    answer: str,
    options: dict[str, Any],
) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        env={"FAKE_CLAUDE_INIT": answer, "FAKE_CLAUDE_AFTER_INIT": str(after)},
        **options,
    )

    with pytest.raises(ClaudeCodeUnavailable, match="did not confirm"):
        await _events(launch)

    _no_prompt(after)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["agents-missing", "mcp-not-applied"])
async def test_servers_and_subagents_are_not_required_to_be_confirmed_when_none_are_sent(
    tmp_path: Path,
    answer: str,
) -> None:
    await _events(
        launch_for(write_fake_claude(tmp_path), tmp_path, env={"FAKE_CLAUDE_INIT": answer})
    )

    request = _recorded(tmp_path)["initialize"]["request"]
    assert "mcpServers" not in request
    assert "agents" not in request
    assert request["settings"]["verbose"] is True


@pytest.mark.asyncio
async def test_the_initialization_carries_what_has_no_other_form(tmp_path: Path) -> None:
    servers = {"docs": {"type": "http", "url": "https://docs.example"}}
    agents = {"helper": {"description": "helps", "prompt": "help"}}
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        instructions="rules",
        mcp_servers=servers,
        subagents=agents,
    )

    await _events(launch)

    recorded = _recorded(tmp_path)
    request = recorded["initialize"]["request"]
    assert request["settings"]["verbose"] is True
    assert request["mcpServers"] == servers
    assert request["agents"] == agents
    assert request["appendSystemPrompt"] == "rules"
    assert "systemPrompt" not in request
    assert not {"--settings", "--verbose", "--mcp-config", "--agents"} & set(recorded["arguments"])
    assert json.loads(recorded["line"])["type"] == "user"


def _written_after(path: Path) -> list[Any]:
    # every line the process read after the request, parsed - the prompt is a `user` message
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _no_prompt(path: Path) -> None:
    assert all(message.get("type") != "user" for message in _written_after(path))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "unapplied",
        "missing",
        "directory_unapplied",
        "directory_missing",
        "error",
        "malformed",
        "tools_one",
        "tools_string",
        "directory_one",
        "directory_string",
    ],
)
async def test_a_run_fails_closed_unless_the_process_confirms_the_rules(
    tmp_path: Path,
    answer: str,
) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        env={"FAKE_CLAUDE_INIT": answer, "FAKE_CLAUDE_AFTER_INIT": str(after)},
    )

    with pytest.raises(ClaudeCodeUnavailable, match="did not confirm"):
        await _events(launch)

    _no_prompt(after)  # what the process read next was the stop of the run, never the prompt
    assert not (tmp_path / "record.json").exists()  # nothing was started on the prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["wrong_id", "silent"])
async def test_an_answer_to_another_request_or_none_ends_with_a_timeout_and_no_prompt(
    tmp_path: Path,
    answer: str,
) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        timeout=1.0,
        grace=0.5,
        env={"FAKE_CLAUDE_INIT": answer, "FAKE_CLAUDE_AFTER_INIT": str(after)},
    )

    with pytest.raises(ClaudeCodeTimedOut):
        await _events(launch)

    _no_prompt(after)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["success_first", "permission_first"])
async def test_starting_before_confirmation_fails_without_a_prompt(
    tmp_path: Path,
    answer: str,
) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        env={"FAKE_CLAUDE_INIT": answer, "FAKE_CLAUDE_AFTER_INIT": str(after)},
    )

    with pytest.raises(ClaudeCodeUnavailable, match="did not confirm"):
        await _events(launch)

    _no_prompt(after)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
async def test_a_late_confirmation_does_not_send_the_prompt(tmp_path: Path) -> None:
    after = tmp_path / "after-initialize"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        timeout=0.25,
        grace=1.5,
        env={"FAKE_CLAUDE_INIT": "delayed", "FAKE_CLAUDE_AFTER_INIT": str(after)},
    )

    with pytest.raises(ClaudeCodeTimedOut):
        await _events(launch)

    _no_prompt(after)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["result_first", "event_then_result"])
async def test_a_result_before_the_answer_is_the_result_of_the_run_without_a_prompt(
    tmp_path: Path,
    answer: str,
) -> None:
    # i.e. a session to resume which is missing - the process reports it and exits
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        env={"FAKE_CLAUDE_INIT": answer},
    )

    events = await _events(launch)

    result = events[-1]
    assert isinstance(result, ClaudeCodeResult)
    assert isinstance(result.outcome, ClaudeCodeFailure)
    assert result.outcome.startup_failure == "resume_target_not_found"
    assert (answer == "event_then_result") is any(isinstance(e, ClaudeCodeText) for e in events)
    assert not (tmp_path / "record.json").exists()  # no prompt was ever read


@pytest.mark.asyncio
async def test_a_run_fails_when_the_process_ends_before_it_answers(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, env={"FAKE_CLAUDE_INIT": "exit"})

    with pytest.raises(
        ClaudeCodeUnavailable, match="ended before confirming initialization"
    ) as exc:
        await _events(launch)

    assert "fatal: unknown option" not in str(exc.value)
    assert not (tmp_path / "record.json").exists()
