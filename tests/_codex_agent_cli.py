import shlex
import stat
import sys
from pathlib import Path

_SCRIPT = """\
import json, os, sys, time
from pathlib import Path
if sys.argv[1:3] == ["debug", "models"]:
    if os.environ.get("CATALOG") == "fail":
        sys.exit(1)
    if os.environ.get("CATALOG") in ("hang", "large"):
        with open(os.environ["CATALOG_PID"], "w") as f:
            f.write(str(os.getpid()))
        if os.environ["CATALOG"] == "large":
            print("x" * 100000, flush=True)
        time.sleep(60)
    model = {"slug": "fake-model", "tool_mode": "code_mode_only",
             "apply_patch_tool_type": "freeform", "experimental_supported_tools": ["clock"],
             "base_instructions": "fake"}
    print(json.dumps({"models": [model]}), flush=True)
    sys.exit(0)
scenario = os.environ.get("SCENARIO", "text")
log = os.environ["EVENT_LOG"]
def record(value):
    with open(log, "a") as f:
        f.write(json.dumps(value) + "\\n")
def send(value):
    print(json.dumps(value), flush=True)
def notify(method, params):
    send({"method": method, "params": params})
def interrupted(message):
    record({"method": message["method"], "params": message["params"]})
    send({"id": message["id"], "result": {}})
    turn = {"id": message["params"]["turnId"], "status": "interrupted", "items": [], "error": None}
    notify("turn/completed", {"threadId": message["params"]["threadId"],
                              "turnId": message["params"]["turnId"], "turn": turn})
def request(method, params, ident):
    send({"id": ident, "method": method, "params": params})
    while True:
        line = sys.stdin.readline()
        if not line:
            sys.exit(0)
        reply = json.loads(line)
        if reply.get("method") == "turn/interrupt":
            interrupted(reply)
            continue
        record({"reply": reply})
        return
record({"argv": sys.argv[1:], "pid": os.getpid(), "home": os.environ["HOME"],
        "config": Path(os.environ["CODEX_HOME"], "config.toml").read_text(),
        "environment_names": sorted(os.environ), "codex_home": os.environ["CODEX_HOME"],
        "tmpdir": os.environ["TMPDIR"], "directory": os.getcwd(),
        "catalog": (Path(os.environ["CODEX_HOME"]) / "draive-models.json").read_text()
        if (Path(os.environ["CODEX_HOME"]) / "draive-models.json").exists() else None})
thread = "native-" + str(os.getpid())
for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    if method == "initialized":
        continue
    if method == "turn/interrupt":
        interrupted(message)
        continue
    if method == "account/login/start":
        record({"login": message["params"]})
    if method != "account/login/start":
        record({"method": method, "params": message.get("params")})
    if method == "initialize":
        if scenario == "malformed":
            print("not-json", flush=True)
            break
        result = {"userAgent": "fake", "platformFamily": "unix", "platformOs": "test"}
    elif method == "account/login/start":
        result = {"type": "apiKey"}
    elif method in ("thread/start", "thread/resume"):
        if method == "thread/resume":
            thread = message["params"]["threadId"]
            if scenario == "missing_rollout":
                send({"id": message["id"], "error": {"code": -32600,
                     "message": "no rollout found for thread id " + thread}})
                continue
            if scenario == "mismatch":
                thread = "unexpected-thread"
        else:
            thread = "native-" + str(os.getpid())
        info = {"id": thread, "cliVersion": "1.0", "createdAt": 0, "updatedAt": 0,
                "cwd": os.getcwd(), "ephemeral": False, "modelProvider": "openai",
                "preview": "", "projectId": None, "sessionId": thread, "source": "appServer",
                "status": {"type": "idle"}, "turns": []}
        result = {"thread": {} if scenario == "missing_thread" else info,
                  "approvalPolicy": "never", "approvalsReviewer": "user", "cwd": os.getcwd(),
                  "model": "fake", "modelProvider": "openai", "sandbox": {"type": "readOnly"}}
    elif method == "turn/start":
        if scenario == "before_turn":
            send({"id": message["id"], "error": {"code": -32603, "message": "failed"}})
            continue
        if scenario == "stall":
            time.sleep(60)
        turn = {"id": "turn-1", "status": "inProgress", "items": [], "error": None}
        send({"id": message["id"], "result": {"turn": turn}})
        base = {"threadId": thread, "turnId": "turn-1"}
        if scenario == "tool_ids":
            args = {**base, "callId": "0", "namespace": "draive", "tool": "read_marker",
                    "arguments": {}}
            for key, value in json.loads(os.environ["OVERRIDE"]).items():
                if value is None:
                    args.pop(key)
                else:
                    args[key] = value
            request("item/tool/call", args, 100)
        if scenario == "commentary":
            note = {"type": "agentMessage", "id": "c", "text": "", "phase": "commentary",
                    "memoryCitation": None}
            notify("item/started", {**base, "item": note})
            notify("item/agentMessage/delta", {**base, "itemId": "c", "delta": "Look"})
            notify("item/completed", {**base, "item": {**note, "text": "Looking"}})
            notify("item/agentMessage/delta", {**base, "itemId": "f", "delta": "Answer"})
            final = {"type": "agentMessage", "id": "f", "text": "Answer", "phase": "final_answer",
                     "memoryCitation": None}
            notify("item/completed", {**base, "item": final})
        if scenario == "diverge":
            notify("item/agentMessage/delta", {**base, "itemId": "a", "delta": "Hel"})
            item = {"type": "agentMessage", "id": "a", "text": "Other", "phase": None,
                    "memoryCitation": None}
            notify("item/completed", {**base, "item": item})
        if scenario in ("terminal_error", "retry_error"):
            notify("error", {**base, "willRetry": scenario == "retry_error",
                             "error": {"message": "secret failure", "codexErrorInfo": None,
                                       "additionalDetails": None}})
        if scenario == "login_failed":
            notify("account/login/completed",
                   {"success": False, "error": "secret", "loginId": None})
        if scenario == "hold":
            continue
        if scenario == "tool":
            for i, name in enumerate(("read_marker", "fail_marker")):
                args = {**base, "callId": str(i), "namespace": "draive",
                        "tool": name, "arguments": {}}
                request("item/tool/call", args, 100+i)
        if scenario == "call":
            for i, (name, arguments) in enumerate(json.loads(os.environ["CALLS"])):
                args = {**base, "callId": str(i), "namespace": "draive",
                        "tool": name, "arguments": arguments}
                request("item/tool/call", args, 100+i)
        if scenario == "usage":
            last = {"inputTokens": 10, "cachedInputTokens": 4, "outputTokens": 5,
                    "reasoningOutputTokens": 2, "totalTokens": 15}
            notify("thread/tokenUsage/updated", {**base, "tokenUsage": {"last": last,
                                                                       "total": last}})
        if scenario == "approval":
            args = {**base, "itemId": "cmd", "reason": None}
            request("item/commandExecution/requestApproval", args, 105)
        if scenario == "requests":
            for i, name in enumerate(os.environ["REQUEST_METHODS"].split(",")):
                request(name, {**base, "itemId": "req"}, 200+i)
        if scenario == "items":
            for kind in ("commandExecution", "plan", "contextCompaction"):
                item = {"type": kind, "id": kind + "-1", "status": "inProgress"}
                notify("item/started", {**base, "item": item})
                notify("item/completed", {**base, "item": {**item, "status": "completed"}})
            for status in ("failed", "declined"):
                item = {"type": "fileChange", "id": status + "-1", "status": "inProgress"}
                notify("item/started", {**base, "item": item})
                notify("item/completed", {**base, "item": {**item, "status": status}})
        if scenario == "text":
            notify("item/agentMessage/delta", {**base, "itemId": "a", "delta": "Hel"})
            notify("item/agentMessage/delta", {**base, "itemId": "a", "delta": "lo"})
            for ident, text in (("a", "Hello"), ("b", "World")):
                item = {"type": "agentMessage", "id": ident, "text": text,
                        "phase": None, "memoryCitation": None}
                notify("item/completed", {**base, "item": item})
        status = {"failed": "failed", "interrupted": "interrupted"}.get(scenario, "completed")
        turn = {"id": "turn-1", "status": status, "items": [], "error": None}
        notify("turn/completed", {**base, "turn": turn})
        continue
    else:
        continue
    ident = message["id"]
    if scenario == "badid" and method == "thread/start":
        ident += 1000
    send({"id": ident, "result": result})
"""


def write_fake_agent_codex(directory: Path) -> str:
    script = directory / "fake_agent_codex.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    executable = directory / "agent-codex"
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    return str(executable)
