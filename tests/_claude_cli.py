import json
import os
import shlex
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from haiway import BasicValue, Missing, TemporaryDirectory

from draive.claude import (
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeCredential,
    ClaudeCodeLaunch,
    ClaudeCodeNoSession,
    ClaudeCodeSession,
)
from draive.claude._settings import file_tool_denials, settings_value
from draive.claude.launch import (
    _prepare_arguments,  # pyright: ignore[reportPrivateUsage]
    _prepare_files,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.workspace import ClaudeCodeWorkspace

SECRET = "sk-ant-api03-secret-credential"

# a fake `claude` executable speaking the stream-json protocol, the scenario is selected by
# FAKE_CLAUDE_SCENARIO and whatever it received is written to FAKE_CLAUDE_RECORD, every line of
# its input to FAKE_CLAUDE_RECEIVED, its identifier to FAKE_CLAUDE_PIDS. Like Claude Code it
# stays alive after the result until its input ends, which FAKE_CLAUDE_EOF reports with a file;
# an interrupt of the turn is answered by the scenarios which read their input (`message()`),
# the others ignore their input
_SCRIPT = """\
#!{python}
import json, os, signal, subprocess, sys, time, uuid

scenario = os.environ.get("FAKE_CLAUDE_SCENARIO", "echo")
record = os.environ.get("FAKE_CLAUDE_RECORD")
if os.environ.get("FAKE_CLAUDE_PIDS"):  # found again by a test, which leads its own group
    with open(os.environ["FAKE_CLAUDE_PIDS"], "a") as file:
        file.write(str(os.getpid()) + chr(10))
line = sys.stdin.readline()
variable = next(
    (name for name in os.environ if name.endswith("_FILE_DESCRIPTOR")),
    None,
)
key = os.read(int(os.environ[variable]), 4096).decode() if variable else None
# a local login is reached in its own store, on macOS through links of the home
login_links = {{
    name: os.readlink(os.path.join(os.environ["HOME"], name))
    if os.path.islink(os.path.join(os.environ["HOME"], name))
    else None
    for name in (".claude", "Library/Keychains")
}}
arguments = sys.argv[1:]
initialize = None
if "--await-initialize" in arguments:
    # the first line of the input is the request with the denied tools, FAKE_CLAUDE_INIT selects
    # the answer - ok, unapplied, missing, error, malformed, wrong_id (for another request),
    # silent, exit (before answering), result_first, event_then_result, plugins-absent,
    # plugins-not-applied, settings-not-applied, settings-absent, mcp-not-applied or
    # agents-missing
    initialize = json.loads(line)
    answer = os.environ.get("FAKE_CLAUDE_INIT", "ok")
    request_id = initialize["request_id"]
    if answer == "exit":
        sys.stderr.write("fatal: unknown option\\n")
        sys.exit(5)

    def send(payload):
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()

    if answer in ("result_first", "event_then_result"):
        # the run ends before the request is read, i.e. a session to resume which is missing
        if answer == "event_then_result":
            send({{"type": "assistant", "message": {{"role": "assistant", "content": [
                {{"type": "text", "text": "before the answer"}}]}}}})
        send({{
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "errors": ["no conversation found"],
            "startup_failure_reason": "resume_target_not_found",
        }})
        sys.exit(0)

    if answer in ("success_first", "permission_first"):
        if answer == "success_first":
            send({{"type": "result", "subtype": "success", "is_error": False}})
        else:
            send({{"type": "control_request", "request_id": "tool", "request": {{
                "subtype": "can_use_tool", "tool_name": "Read", "input": {{}}
            }}}})
        with open(os.environ["FAKE_CLAUDE_AFTER_INIT"], "w") as after_init:
            for later in iter(sys.stdin.readline, ""):
                after_init.write(later)
                after_init.flush()
        sys.exit(0)

    # the plugins are confirmed when the request carried them, the settings always, the servers
    # when it carried them and the subagents are listed (with keys of no interest as well)
    sent = initialize["request"]
    plugins_applied = {{"plugins_applied": True}} if sent.get("plugins") else {{}}
    confirmed = {{"settings_applied": True}}
    if sent.get("mcpServers"):
        confirmed["mcp_servers_applied"] = True
    confirmed["agents"] = [
        {{"name": name, "source": "flagSettings"}} for name in sent.get("agents", {{}})
    ]
    applied = {{"disallowed_tools_applied": True, "additional_directories_applied": True,
               **plugins_applied, **confirmed}}
    bodies = {{
        "ok": {{"subtype": "success", "request_id": request_id, "response": applied}},
        "plugins-absent": {{
            "subtype": "success",
            "request_id": request_id,
            "response": {{"disallowed_tools_applied": True,
                         "additional_directories_applied": True, **confirmed}},
        }},
        "plugins-not-applied": {{
            "subtype": "success",
            "request_id": request_id,
            "response": {{"disallowed_tools_applied": True,
                         "additional_directories_applied": True, "plugins_applied": False,
                         **confirmed}},
        }},
        "settings-not-applied": {{
            "subtype": "success", "request_id": request_id,
            "response": {{**applied, "settings_applied": False}},
        }},
        "settings-absent": {{
            "subtype": "success", "request_id": request_id,
            "response": {{
                key: value for key, value in applied.items() if key != "settings_applied"
            }},
        }},
        "mcp-not-applied": {{
            "subtype": "success", "request_id": request_id,
            "response": {{**applied, "mcp_servers_applied": False}},
        }},
        "agents-missing": {{
            "subtype": "success", "request_id": request_id,
            "response": {{**applied, "agents": []}},
        }},
        "wrong_id": {{
            "subtype": "success",
            "request_id": "another-request",
            "response": applied,
        }},
        "unapplied": {{
            "subtype": "success",
            "request_id": request_id,
            "response": {{"disallowed_tools_applied": False,
                         "additional_directories_applied": True, **confirmed}},
        }},
        "directory_unapplied": {{
            "subtype": "success", "request_id": request_id,
            "response": {{"disallowed_tools_applied": True,
                         "additional_directories_applied": False, **confirmed}},
        }},
        "directory_missing": {{
            "subtype": "success", "request_id": request_id,
            "response": {{"disallowed_tools_applied": True, **confirmed}},
        }},
        "missing": {{"subtype": "success", "request_id": request_id, "response": {{}}}},
        "error": {{"subtype": "error", "request_id": request_id, "error": "refused"}},
        "malformed": {{"subtype": "success", "request_id": request_id, "response": "yes"}},
    }}
    if answer in ("tools_one", "tools_string", "directory_one", "directory_string"):
        field = ("disallowed_tools_applied" if answer.startswith("tools")
                 else "additional_directories_applied")
        value = 1 if answer.endswith("one") else "true"
        bodies[answer] = {{
            "subtype": "success", "request_id": request_id,
            "response": {{**applied, field: value}},
        }}
    if answer == "delayed":
        time.sleep(0.65)
        bodies["delayed"] = bodies["ok"]

    if answer != "silent":  # silent never answers
        send({{"type": "control_response", "response": bodies[answer]}})

    # plugins-absent is the answer of a process which does not report plugins, fine without them -
    # the same goes for the servers and the subagents which were not sent
    if answer != "ok" and not (
        (answer == "plugins-absent" and not sent.get("plugins"))
        or (answer == "mcp-not-applied" and not sent.get("mcpServers"))
        or (answer == "agents-missing" and not sent.get("agents"))
    ):
        # whatever follows is written to FAKE_CLAUDE_AFTER_INIT, a line per line, until the end
        # of the input - the process does nothing else
        with open(os.environ.get("FAKE_CLAUDE_AFTER_INIT", os.devnull), "w") as after_init:
            for later in iter(sys.stdin.readline, ""):
                after_init.write(later)
                after_init.flush()

        sys.exit(0)

    line = sys.stdin.readline()


def after(flag):
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


sent = initialize["request"] if initialize else {{}}
settings = sent.get("settings")
mcp_servers = sent.get("mcpServers")
agents = sent.get("agents")
append_system_prompt = sent.get("appendSystemPrompt")
system_prompt = sent.get("systemPrompt")
instructions = append_system_prompt if system_prompt is None else system_prompt
env_file = os.environ.get("CLAUDE_ENV_FILE")
files = {{}}
if env_file:
    files[os.path.basename(env_file)] = {{
        "mode": oct(os.stat(env_file).st_mode & 0o777),
        "content": open(env_file).read(),
    }}
directory_mode = oct(os.stat(os.path.dirname(env_file)).st_mode & 0o777) if env_file else None
session = after("--session-id") or after("--resume") or str(uuid.uuid4())
if "--no-session-persistence" not in arguments and os.environ.get("CLAUDE_CONFIG_DIR"):
    # the transcript is written while the session runs, a finished one or not
    project = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "fake-project")
    os.makedirs(project, exist_ok=True)
    open(os.path.join(project, session + ".jsonl"), "a").close()
prompt = json.loads(line)["message"]["content"] if line.strip() else []
text = "\\n".join(block["text"] for block in prompt if block.get("type") == "text")
if record:
    with open(record, "w") as file:
        json.dump(
            {{
                "arguments": arguments,
                "settings": settings,
                "mcp_servers": mcp_servers,
                "agents": agents,
                "instructions": instructions,
                "append_system_prompt": append_system_prompt,
                "system_prompt": system_prompt,
                "files": files,
                "directory_mode": directory_mode,
                "environment": dict(os.environ),
                "initialize": initialize,
                "line": line,
                "key": key,
                "variable": variable,
                "login_links": login_links,
                "directory": os.getcwd(),
                "text": text,
            }},
            file,
        )


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\\n")
    sys.stdout.flush()


def result(**fields):
    emit(
        {{
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": session,
            "result": fields.pop("result", "ok"),
            "num_turns": 1,
            "duration_ms": 12,
            "ttft_ms": 7,
            "terminal_reason": "completed",
            # of the whole session, as Claude Code restores them for a resumed one
            "total_cost_usd": 1.5,
            "duration_api_ms": 900,
            "modelUsage": {{
                "fake-model": {{
                    "inputTokens": 30,
                    "outputTokens": 15,
                    "cacheReadInputTokens": 6,
                    "cacheCreationInputTokens": 3,
                    "costUSD": 1.5,
                }}
            }},
            # of this process only
            "model_usage_since_last_result": {{
                "fake-model": {{
                    "inputTokens": 10,
                    "outputTokens": 5,
                    "cacheReadInputTokens": 2,
                    "cacheCreationInputTokens": 1,
                    "thinkingTokens": 3,
                    "webSearchRequests": 0,
                    "costUSD": 0.5,
                    "contextWindow": 200000,
                    "maxOutputTokens": 32000,
                }}
            }},
            "permission_denials": [],
            **fields,
        }}
    )


def assistant(*blocks, **fields):
    message = {{"role": "assistant", "content": list(blocks)}}
    emit({{"type": "assistant", "message": message, **fields}})


pending = None
received = os.environ.get("FAKE_CLAUDE_RECEIVED")
commands = []  # what the tools of the turn run, an interrupt kills them


def finish():
    # the input has ended, as the host ends it after the result
    marker = os.environ.get("FAKE_CLAUDE_EOF")
    if marker:
        with open(marker, "w") as file:
            file.write("eof")
    sys.exit(0)


def message():
    # the next line of the input, an interrupt ends the turn and the process waits for its end
    incoming = sys.stdin.readline()
    if not incoming:
        finish()
    if received:
        with open(received, "a") as file:
            file.write(incoming)
    payload = json.loads(incoming)
    request = payload.get("request") or {{}}
    if payload.get("type") == "control_request" and request.get("subtype") == "interrupt":
        for command in commands:
            command.kill()
            command.wait()
        if pending:
            emit({{"type": "control_cancel_request", "request_id": pending}})
        emit(
            {{
                "type": "control_response",
                "response": {{
                    "subtype": "success",
                    "request_id": payload["request_id"],
                    "response": {{}},
                }},
            }}
        )
        aborted()
        while sys.stdin.readline():
            pass
        finish()
    return payload


def aborted():
    result(
        subtype="error_during_execution",
        is_error=True,
        terminal_reason="aborted_tools",
        result="",
    )


def bridge(method, params=None, *, authorized=True, name=None):
    # a request to the draive tools server over HTTP, as Claude Code sends it - ``initialize``
    # is the earlier handshake, without the metadata and the headers of the current protocol
    import urllib.error, urllib.request
    server = mcp_servers["draive"]
    headers = {{
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }}
    body = {{"jsonrpc": "2.0", "id": 1, "method": method, "params": dict(params or {{}})}}
    if method != "initialize":
        version = "2026-07-28"
        headers.update({{"MCP-Protocol-Version": version, "Mcp-Method": method}})
        body["params"]["_meta"] = {{
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {{}},
        }}
    if authorized:
        headers.update(server["headers"])
    if name is not None:
        headers["Mcp-Name"] = name
    request = urllib.request.Request(
        server["url"], data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    # never through a proxy of the environment
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, None


def ask(request_id, request):
    # a request of the process to the host, answered by a control response
    global pending
    pending = request_id
    emit({{"type": "control_request", "request_id": request_id, "request": request}})
    while True:
        reply = message()
        if reply.get("type") == "control_response":
            pending = None
            return reply["response"]


def permission(name="Write"):
    request = {{
        "subtype": "can_use_tool",
        "tool_name": name,
        "display_name": name,
        "input": json.loads(os.environ.get("FAKE_CLAUDE_INPUT", "{{}}")),
        "description": "fake request",
        "permission_suggestions": json.loads(os.environ.get("FAKE_CLAUDE_SUGGESTIONS", "[]")),
        "suppress_always_allow_rule": os.environ.get("FAKE_CLAUDE_SUPPRESS") == "1",
        "decision_reason": "fake reason",
        "blocked_path": "/outside/a.txt",
        "title": "fake title",
        "agent_id": "agent-7",
        "tool_use_id": "t1",
    }}
    if os.environ.get("FAKE_CLAUDE_NO_TOOL_USE_ID"):
        del request["tool_use_id"]
    return request


if received:
    with open(received, "a") as file:
        file.write(line)

# a command which detached a process of its own, left without a parent once the command is killed
if scenario == "command":
    detaching = (
        "import subprocess, time; "
        "child = subprocess.Popen(['sleep', '300'], start_new_session=True); "
        "print(child.pid, flush=True); time.sleep(300)"
    )
    commands.append(
        subprocess.Popen([sys.executable, "-c", detaching], stdout=subprocess.PIPE)
    )
    with open(os.environ["FAKE_CLAUDE_CHILD"], "w") as file:
        file.write(commands[0].stdout.readline().decode().strip())

# children of the process, to be stopped with it
if scenario in ("hang", "orphans", "interruptible", "manylines_alive"):
    detached = bool(os.environ.get("FAKE_CLAUDE_DETACH"))
    children = [subprocess.Popen(["sleep", "300"], start_new_session=detached)]
    if scenario == "orphans":  # one in the group and one which left it, both outlive the process
        children.append(subprocess.Popen(["sleep", "300"], start_new_session=True))
    with open(os.environ["FAKE_CLAUDE_CHILD"], "w") as file:
        file.write(" ".join(str(child.pid) for child in children))

# servers reported as failed, and load errors reported besides FAKE_CLAUDE_MCP_ERRORS
failed_servers = []
load_errors = []
if scenario == "bridge_initialize":
    # a Claude Code connecting with the earlier handshake, which the draive tools refuse
    status, answer = bridge(
        "initialize",
        {{
            "protocolVersion": "2025-11-25",
            "capabilities": {{}},
            "clientInfo": {{"name": "claude-code", "version": "2.1.0"}},
        }},
    )
    if answer is None or "error" in answer:
        failed_servers.append("draive")

if scenario == "leak":
    # the token of the draive tools echoed back, as the status of the servers holds their
    # configuration and display text can hold anything
    token = mcp_servers["draive"]["headers"]["Authorization"].partition(" ")[2]
    emit(
        {{
            "type": "control_response",
            "response": {{
                "subtype": "success",
                "request_id": "status-1",
                "response": {{
                    "mcpServers": [
                        {{"name": "draive", "status": "connected", "config": mcp_servers["draive"]}}
                    ]
                }},
            }},
        }}
    )
    load_errors.append({{"name": "other", "type": "invalid", "message": "rejected " + token}})

emit(
    {{
        "type": "system",
        "subtype": "init",
        "session_id": session,
        "model": "fake-model",
        "claude_code_version": "0.0.0",
        "permissionMode": "dontAsk",
        "apiKeySource": os.environ.get("FAKE_CLAUDE_SOURCE")
        or ("ANTHROPIC_API_KEY" if (variable or "").startswith("CLAUDE_CODE_API_KEY") else "none"),
        "tools": [],
        # the configured servers connect, as with Claude Code, unless a scenario reports others
        "mcp_servers": json.loads(os.environ["FAKE_CLAUDE_MCP"])
        if "FAKE_CLAUDE_MCP" in os.environ
        else [
            {{"name": name, "status": "failed" if name in failed_servers else "connected"}}
            for name in (mcp_servers or {{}})
        ],
        "plugins": {plugins},
        "mcp_server_errors": json.loads(os.environ.get("FAKE_CLAUDE_MCP_ERRORS", "[]"))
        + load_errors,
    }}
)

if scenario == "echo":
    assistant({{"type": "text", "text": "echo: " + text}})
    result(result="echo: " + text)

elif scenario == "login":
    # as Claude Code reports a login it can not use, FAKE_CLAUDE_LOGIN selects what of it
    reported = os.environ.get("FAKE_CLAUDE_LOGIN", "synthetic,failed").split(",")
    reason = "Not logged in · Please run /login " + (key or "")
    if "synthetic" in reported:
        assistant({{"type": "text", "text": reason}}, error="authentication_failed")
    if "subagent" in reported:  # of a subagent, not of the run
        assistant(
            {{"type": "text", "text": reason}},
            error="authentication_failed",
            parent_tool_use_id="toolu_subagent",
        )
    if "failed" in reported:
        result(result=reason, is_error=True, terminal_reason="api_error")
    else:
        result(result="done")

elif scenario == "bridge":
    # calls the draive tool FAKE_CLAUDE_BRIDGE_TOOL, answers with its text
    status, discovered = bridge("server/discover")
    assert status == 200 and "result" in discovered, (status, discovered)
    called = os.environ.get("FAKE_CLAUDE_BRIDGE_TOOL", "read_note")
    status, answer = bridge("tools/call", {{"name": called, "arguments": {{}}}}, name=called)
    assert status == 200 and "result" in answer, (status, answer)
    text = "".join(block.get("text", "") for block in answer["result"]["content"])
    assistant({{"type": "text", "text": text}})
    result(result=text)

elif scenario == "bridge_initialize":
    assistant({{"type": "text", "text": "without tools"}})
    result(result="without tools")

elif scenario == "leak":
    assistant({{"type": "text", "text": "the token is " + token}})
    sys.stderr.write("connecting with " + token + chr(10))
    sys.stderr.flush()
    sys.exit(1)

elif scenario == "tools":
    assistant(
        {{"type": "text", "text": "reading"}},
        {{"type": "tool_use", "id": "t1", "name": "Read", "input": {{"path": "a.txt"}}}},
    )
    emit(
        {{
            "type": "user",
            "message": {{
                "role": "user",
                "content": [{{"type": "tool_result", "tool_use_id": "t1", "content": "file body"}}],
            }},
        }}
    )
    assistant({{"type": "text", "text": "done"}})
    result(result="done")

elif scenario in ("sandbox_failed", "command_failed", "other_tool_failed"):
    assistant(
        {{
            "type": "tool_use",
            "id": "t1",
            "name": "mcp__server__tool" if scenario == "other_tool_failed" else "Bash",
            "input": {{"command": "ls"}},
        }}
    )
    failure = "Sandbox is required but failed to initialize: Failed to create bridge sockets"
    emit(
        {{
            "type": "user",
            "message": {{
                "role": "user",
                "content": [
                    {{
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "is_error": True,
                        # a command can print anything, its output follows its exit code
                        "content": failure
                        if scenario in ("sandbox_failed", "other_tool_failed")
                        else "Exit code 1\\n" + failure,
                    }}
                ],
            }},
        }}
    )
    assistant({{"type": "text", "text": "done"}})
    result(result="done")

elif scenario == "permission":
    response = ask("req-1", permission(os.environ.get("FAKE_CLAUDE_TOOL", "Write")))
    body = response.get("response") or {{}}
    if body.get("behavior") == "deny" and body.get("interrupt"):
        aborted()
    else:
        assistant({{"type": "text", "text": "reply: " + json.dumps(response, sort_keys=True)}})
        result(result="decided")

elif scenario == "permission_cancel":
    pending = "req-1"
    emit({{"type": "control_request", "request_id": "req-1", "request": permission()}})
    time.sleep(float(os.environ.get("FAKE_CLAUDE_CANCEL_AFTER", "0.3")))
    emit({{"type": "control_cancel_request", "request_id": "req-1"}})
    pending = None
    assistant({{"type": "text", "text": "withdrawn"}})
    result(result="withdrawn")

elif scenario == "permission_unanswered":
    # the turn ends while a request is still waiting for its answer
    emit({{"type": "control_request", "request_id": "req-1", "request": permission()}})
    time.sleep(float(os.environ.get("FAKE_CLAUDE_CANCEL_AFTER", "0.5")))
    assistant({{"type": "text", "text": "unanswered"}})
    result(result="unanswered")
    while sys.stdin.readline():
        pass
    finish()

elif scenario == "permission_late":
    # a request written before the interrupt was read, which reaches the host after the stop
    emit({{"type": "control_request", "request_id": "req-1", "request": permission()}})
    time.sleep(float(os.environ.get("FAKE_CLAUDE_LATE_AFTER", "2.0")))
    emit({{"type": "control_request", "request_id": "req-2", "request": permission()}})
    while True:
        incoming = sys.stdin.readline()
        if not incoming:
            finish()
        if received:
            with open(received, "a") as file:
                file.write(incoming)
        payload = json.loads(incoming)
        if (
            payload.get("type") == "control_response"
            and payload["response"]["request_id"] == "req-2"
        ):
            break
    aborted()
    while sys.stdin.readline():
        pass
    finish()

elif scenario == "unknown_control":
    response = ask("req-9", {{"subtype": "elicitation", "message": "?"}})
    assistant({{"type": "text", "text": "reply: " + json.dumps(response, sort_keys=True)}})
    result(result="answered")

elif scenario == "malformed_permission":
    response = ask("req-8", {{"subtype": "can_use_tool", "tool_name": 5, "input": 3}})
    assistant({{"type": "text", "text": "reply: " + json.dumps(response, sort_keys=True)}})
    result(result="answered")

elif scenario == "malformed_result":
    emit({{"type": "result", "subtype": "success", "session_id": session, "num_turns": "3"}})
    while sys.stdin.readline():  # the process reads its input until it ends
        pass
    finish()

elif scenario == "keep_alive":
    emit({{"type": "keep_alive"}})
    assistant({{"type": "text", "text": "alive"}})
    emit({{"type": "keep_alive"}})
    result(result="alive")

elif scenario in ("interruptible", "command"):
    assistant({{"type": "text", "text": "working"}})
    while True:
        message()

elif scenario == "deltas":
    # the usage of an API request of the main agent, a subagent streams none of its own
    emit(
        {{
            "type": "stream_event",
            "event": {{
                "type": "message_start",
                "message": {{
                    "id": "msg_1",
                    "model": "fake-model",
                    "usage": {{
                        "input_tokens": 10,
                        "cache_read_input_tokens": 2,
                        "cache_creation_input_tokens": 1,
                        "output_tokens": 1,
                    }},
                }},
            }},
            "parent_tool_use_id": None,
            "ttft_ms": 7,
            "api_message_id": "msg_1",
        }}
    )
    for part in ("hel", "lo"):
        emit(
            {{
                "type": "stream_event",
                "event": {{
                    "type": "content_block_delta",
                    "delta": {{"type": "text_delta", "text": part}},
                }},
            }}
        )
    emit(
        {{
            "type": "stream_event",
            "event": {{
                "type": "message_delta",
                "delta": {{"stop_reason": "end_turn"}},
                "usage": {{"output_tokens": 5}},
            }},
            "parent_tool_use_id": None,
            "api_message_id": "msg_1",
        }}
    )
    assistant({{"type": "text", "text": "hello"}})
    result(result="hello")

elif scenario == "error401":
    assistant(
        {{"type": "text", "text": "Invalid API key"}},
        error="authentication_failed",
        is_api_error_message=True,
    )
    result(
        result="Invalid API key",
        is_error=True,
        api_error_status=401,
        terminal_reason="api_error",
    )
    sys.exit(1)

elif scenario == "overloaded":
    result(
        result="Overloaded",
        is_error=True,
        api_error_status=529,
        api_error_type="overloaded_error",
        terminal_reason="api_error",
    )
    sys.exit(1)

elif scenario == "bigline":
    emit(
        {{
            "type": "user",
            "message": {{
                "role": "user",
                "content": [
                    {{"type": "tool_result", "tool_use_id": "t1", "content": "x" * 300000}}
                ],
            }},
        }}
    )
    result(result="big")

elif scenario == "manylines":
    for _ in range(20):
        assistant({{"type": "text", "text": "y" * 1000}})
    result(result="many")

elif scenario == "manylines_alive":  # the output is over its limit, the process stays alive
    if os.environ.get("FAKE_CLAUDE_STUBBORN"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for _ in range(20):
        assistant({{"type": "text", "text": "y" * 1000}})
    while True:
        time.sleep(0.1)

elif scenario == "stderr_flood":
    sys.stderr.write("e" * 3000000)
    sys.stderr.flush()
    assistant({{"type": "text", "text": "survived"}})
    result(result="survived")

elif scenario == "garbage":
    sys.stdout.write("not json at all\\n[1, 2]\\n{{}}\\n")
    sys.stdout.write("[" * 2000000 + "]" * 2000000 + "\\n")  # deeper than the parser follows
    sys.stdout.flush()
    assistant({{"type": "text", "text": "after garbage"}})
    result(result="after garbage")

elif scenario == "init_then_exit":
    sys.stderr.write("crashed after init" + chr(10))
    sys.exit(4)

elif scenario == "split_secret":
    sys.stderr.write("E" * 9000 + key[:10])
    sys.stderr.flush()
    time.sleep(0.4)
    sys.stderr.write(key[10:] + chr(10))
    sys.stderr.flush()
    sys.exit(3)

elif scenario == "late_output":
    code = (
        "import sys, time; time.sleep(2.5); "
        "sys.stdout.write('late'); sys.stdout.flush(); "
        "sys.stderr.write('late'); sys.stderr.flush()"
    )
    child = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    with open(os.environ["FAKE_CLAUDE_CHILD"], "w") as file:
        file.write(str(child.pid))
    assistant({{"type": "text", "text": "done"}})
    result(result="done")

elif scenario == "stderr_held":
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(4)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
    )
    with open(os.environ["FAKE_CLAUDE_CHILD"], "w") as file:
        file.write(str(child.pid))
    sys.exit(5)

elif scenario == "closed_output":
    sys.stderr.write("closing the output" + chr(10))
    sys.stderr.flush()
    os.close(1)
    while True:
        time.sleep(0.1)

elif scenario == "noresult":
    sys.stderr.write("fatal: bad credentials " + (key or "") + "\\n")
    sys.exit(3)

elif scenario == "orphans":
    assistant({{"type": "text", "text": "leaving children behind"}})
    result(result="done")

elif scenario == "hang":
    if os.environ.get("FAKE_CLAUDE_STUBBORN"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    elif os.environ.get("FAKE_CLAUDE_GRACEFUL"):
        def terminated(*_):
            with open(os.environ["FAKE_CLAUDE_GRACEFUL"], "w") as file:
                file.write("terminated")
            sys.exit(0)
        signal.signal(signal.SIGTERM, terminated)
    assistant({{"type": "text", "text": "working"}})
    while True:
        time.sleep(0.1)

# the turn is over, the process lives until its input ends
while sys.stdin.readline():
    pass
finish()
"""


def write_fake_sandbox_tools(
    directory: Path,
    /,
) -> str:
    """Write fake ``bwrap`` and ``socat``, returns the directory to put on the ``PATH``."""
    binaries: Path = directory / "sandbox-tools"
    binaries.mkdir(exist_ok=True)
    for name in ("bwrap", "socat"):
        executable: Path = binaries / name
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)

    return str(binaries)


def write_fake_claude(
    directory: Path,
    /,
    *,
    plugins: str = "[]",
) -> str:
    """Write the fake executable, returns its path."""
    # its own directory, the one given is the root of a run, which has a `claude` of its own
    binaries: Path = directory / "bin"
    binaries.mkdir(exist_ok=True)
    script: Path = binaries / "claude.py"
    script.write_text(_SCRIPT.format(python="/usr/bin/env python3", plugins=plugins))
    # a shebang can not take an interpreter path containing spaces, the launcher can
    path: Path = binaries / "claude"
    command: str = f"exec {shlex.quote(sys.executable)} {shlex.quote(str(script))}"
    path.write_text(f'#!/bin/sh\n{command} "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def launch_for(
    binary: str,
    directory: Path,
    /,
    scenario: str = "echo",
    *,
    prompt: str = "hello",
    instructions: str = "",
    credential: ClaudeCodeCredential | Missing = ClaudeCodeApiKey(value=SECRET),  # noqa: B008
    session: ClaudeCodeSession = ClaudeCodeNoSession(),  # noqa: B008
    timeout: float = 30.0,
    grace: float = 2.0,
    env: Mapping[str, str] | None = None,
    workspace: ClaudeCodeWorkspace | None = None,
    **config: object,
) -> ClaudeCodeLaunch:
    """Prepare a launch of the fake executable within the given directory.

    Without a workspace the launch directory refuses writes, a run with files needs a prepared one.
    """
    (directory / "work").mkdir(exist_ok=True)
    return ClaudeCodeLaunch.of(
        ClaudeCodeConfig(
            timeout=timeout,
            stop_grace=grace,
            env={
                "FAKE_CLAUDE_SCENARIO": scenario,
                "FAKE_CLAUDE_RECORD": str(directory / "record.json"),
                "FAKE_CLAUDE_CHILD": str(directory / "child.pid"),
                "FAKE_CLAUDE_PIDS": str(directory / "pids"),
                **(env or {}),
            },
            **config,  # pyright: ignore[reportArgumentType]
        ),
        binary=binary,
        prompt=({"type": "text", "text": prompt},),
        instructions=instructions,
        workspace=workspace
        or ClaudeCodeWorkspace(
            runs="/runs",
            root=str(directory),
            directory=str(directory / "work"),
            launch=launch_at(str(directory / "launch")),
        ),
        session=session,
        credential=credential,
    )


def alive(
    pid: int,
    /,
) -> bool:
    """Whether the process is running."""
    try:
        os.kill(pid, 0)

    except ProcessLookupError:
        return False

    # a stopped child which nobody reaped - i.e. within a container - still has its identifier
    state: str = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def launch_at(
    path: str,
    /,
) -> TemporaryDirectory:
    """A launch directory which was never created, every operation on it fails."""

    def refused(*_: object, **__: object) -> NoReturn:
        raise AssertionError(f"the launch directory {path} is not prepared")

    async def refused_writing(*_: object, **__: object) -> NoReturn:
        refused()

    return TemporaryDirectory(
        Path(path), writing=refused_writing, copying=refused_writing, accessing=refused
    )


WORKSPACE = ClaudeCodeWorkspace(
    runs="/runs", root="/private", directory="/private/work", launch=launch_at("/private/launch")
)
FILES = WORKSPACE.launch_directory


def workspace_at(
    directory: str,
    /,
) -> ClaudeCodeWorkspace:
    """The workspace of the tests running within the given working directory."""
    return WORKSPACE.updating(directory=directory)


def prepare_arguments(
    config: ClaudeCodeConfig,
    /,
    **arguments: Any,
) -> Sequence[str]:
    """Arguments of a launch."""
    return _prepare_arguments(config, **arguments)


def launch_files(
    config: ClaudeCodeConfig,
    /,
    *,
    workspace: ClaudeCodeWorkspace = WORKSPACE,
) -> Mapping[str, str]:
    """Contents of the files of a launch by their names."""
    return _prepare_files(config, workspace=workspace)


def denials_of(
    config: ClaudeCodeConfig,
    /,
    *,
    workspace: ClaudeCodeWorkspace = WORKSPACE,
) -> list[str]:
    """Rules refusing the file tools what the sandbox hides, sent to the process on its start."""
    return list(file_tool_denials(config, workspace))


def rules_of(
    config: ClaudeCodeConfig,
    key: str,
    /,
    *,
    workspace: ClaudeCodeWorkspace = WORKSPACE,
    tools_server: Mapping[str, BasicValue] | None = None,
) -> list[str]:
    """Permission rules (``allow`` or ``deny``) of the settings of a launch."""
    return (
        settings_of(config, workspace=workspace, tools_server=tools_server)
        .get("permissions", {})
        .get(key, [])
    )


def settings_of(
    config: ClaudeCodeConfig,
    /,
    *,
    workspace: ClaudeCodeWorkspace = WORKSPACE,
    tools_server: Mapping[str, BasicValue] | None = None,
) -> Any:
    """Settings of a launch."""
    return settings_value(config, workspace, tools_server)


def mcp_servers_of(
    config: ClaudeCodeConfig,
    /,
    *,
    workspace: ClaudeCodeWorkspace = WORKSPACE,
    **arguments: Any,
) -> Any:
    """MCP servers sent within the initialize request of a launch."""
    launch = ClaudeCodeLaunch.of(
        config,
        binary="/bin/claude",
        prompt=[],
        workspace=workspace,
        **arguments,
    )
    return json.loads(json.dumps(launch.mcp_servers))
