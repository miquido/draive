import shlex
import stat
import sys
from pathlib import Path

_SCRIPT = """\
import json, os, sys, time
from pathlib import Path
scenario = os.environ.get("SCENARIO", "text")
log = os.environ["EVENT_LOG"]
def record(value):
    with open(log, "a") as f:
        f.write(json.dumps(value) + "\\n")
def send(value):
    print(json.dumps(value), flush=True)
def notify(method, params):
    send({"method": method, "params": params})
def request(method, params, ident):
    send({"id": ident, "method": method, "params": params})
    reply = json.loads(sys.stdin.readline())
    record({"reply": reply})
record({"argv": sys.argv[1:], "pid": os.getpid(), "home": os.environ["HOME"],
        "config": Path(os.environ["CODEX_HOME"], "config.toml").read_text()})
thread = "native-" + str(os.getpid())
for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    if method == "initialized":
        continue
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
        if scenario == "tool":
            for i, name in enumerate(("read_marker", "fail_marker")):
                args = {**base, "callId": str(i), "namespace": "draive",
                        "tool": name, "arguments": {}}
                request("item/tool/call", args, 100+i)
        if scenario == "approval":
            args = {**base, "itemId": "cmd", "reason": None}
            request("item/commandExecution/requestApproval", args, 105)
        if scenario == "text":
            notify("item/agentMessage/delta", {**base, "itemId": "a", "delta": "Hel"})
            notify("item/agentMessage/delta", {**base, "itemId": "a", "delta": "lo"})
            for ident, text in (("a", "Hello"), ("b", "World")):
                item = {"type": "agentMessage", "id": ident, "text": text,
                        "phase": None, "memoryCitation": None}
                notify("item/completed", {**base, "item": item})
        status = "failed" if scenario == "failed" else "completed"
        turn = {"id": "turn-1", "status": status, "items": [], "error": None}
        notify("turn/completed", {**base, "turn": turn})
        continue
    else:
        continue
    send({"id": message["id"], "result": result})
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
