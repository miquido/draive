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
    if os.environ.get("CATALOG") == "deep":  # deeper than the C stack of the parser
        print('{"models":' + "[" * 2000000 + "]" * 2000000 + "}", flush=True)
        sys.exit(0)
    if os.environ.get("CATALOG") == "noisy":
        sys.stderr.write("e" * 1000000)  # more than a pipe holds
        sys.stderr.flush()
    if os.environ.get("CATALOG") in ("hang", "large", "terminate"):
        with open(os.environ["CATALOG_PID"], "w") as f:
            f.write(str(os.getpid()))
        if os.environ["CATALOG"] == "terminate":
            import signal
            marker = Path(os.environ["CATALOG_PID"] + ".terminated")
            def stop(*_):
                # more than a pipe holds on both streams while stopping, it is read meanwhile
                sys.stdout.write("x" * 1000000)
                sys.stdout.flush()
                sys.stderr.write("e" * 1000000)
                sys.stderr.flush()
                marker.write_text("x")
                sys.exit(0)
            signal.signal(signal.SIGTERM, stop)
            sys.stderr.write("e" * 1000000)  # more than a pipe holds, it is read meanwhile
            sys.stderr.flush()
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
        return reply
def tool_call(base, call_id, name, arguments, ident):
    item = {"type": "dynamicToolCall", "id": call_id, "namespace": "draive", "tool": name,
            "arguments": arguments, "status": "inProgress", "contentItems": None,
            "success": None, "durationMs": None}
    notify("item/started", {**base, "item": item})
    args = {**base, "callId": call_id, "namespace": "draive", "tool": name,
            "arguments": arguments}
    result = request("item/tool/call", args, ident).get("result") or {}
    status = "completed" if result.get("success") else "failed"
    notify("item/completed", {**base, "item": {**item, "status": status, "durationMs": 1,
                                               "contentItems": result.get("contentItems"),
                                               "success": result.get("success")}})
record({"argv": sys.argv[1:], "pid": os.getpid(), "home": os.environ["HOME"],
        "config": Path(os.environ["CODEX_HOME"], "config.toml").read_text(),
        "environment_names": sorted(os.environ), "codex_home": os.environ["CODEX_HOME"],
        "tmpdir": os.environ["TMPDIR"], "marker": os.environ.get("HAIWAY_SUBPROCESS"),
        "directory": os.getcwd(),
        "catalog": (Path(os.environ["CODEX_HOME"]) / "draive-models.json").read_text()
        if (Path(os.environ["CODEX_HOME"]) / "draive-models.json").exists() else None,
        "mcp_environment": {k: v for k, v in os.environ.items() if k.startswith("DRAIVE_MCP_")}})
if scenario == "mcp_leak":
    print(" ".join(v for k, v in os.environ.items() if k.startswith("DRAIVE_MCP_")),
          file=sys.stderr, flush=True)
    sys.exit(3)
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
                             "error": {"message": "secret failure",
                                       "codexErrorInfo": json.loads(os.environ.get("ERROR_INFO",
                                                                                   "null")),
                                       "additionalDetails": None}})
        if scenario == "login_failed":
            notify("account/login/completed",
                   {"success": False, "error": "secret", "loginId": None})
        if scenario == "hold":
            continue
        if scenario == "tool":
            for i, name in enumerate(("read_marker", "fail_marker")):
                tool_call(base, str(i), name, {}, 100+i)
        if scenario == "call":
            for i, (name, arguments) in enumerate(json.loads(os.environ["CALLS"])):
                tool_call(base, str(i), name, arguments, 100+i)
        if scenario == "usage":
            last = {"inputTokens": 10, "cachedInputTokens": 4, "cacheWriteInputTokens": 3,
                    "outputTokens": 5, "reasoningOutputTokens": 2, "totalTokens": 15}
            total = {"inputTokens": 30, "cachedInputTokens": 8, "cacheWriteInputTokens": 6,
                     "outputTokens": 15, "reasoningOutputTokens": 4, "totalTokens": 45}
            notify("thread/tokenUsage/updated", {**base, "tokenUsage": {
                "last": last, "total": total, "modelContextWindow": 1000}})
        if scenario == "approvals":
            for i, (name, params) in enumerate(json.loads(os.environ["APPROVALS"])):
                request(name, {**base, **params}, 300+i)
        if scenario in ("refresh", "refresh_echo"):
            reply = request("account/chatgptAuthTokens/refresh",
                            {"reason": "unauthorized", "previousAccountId": "account-1"}, 400)
            if scenario == "refresh_echo":  # a server echoes the token it was given
                token = reply["result"]["accessToken"]
                notify("mcpServer/startupStatus/updated",
                       {"name": "r", "status": "failed", "threadId": None,
                        "error": "refused " + token, "failureReason": "bad " + token})
        if scenario == "notices":
            notify("warning", {"threadId": None, "message": "Be careful"})
            notify("configWarning", {"summary": "Bad config", "details": "see docs",
                                     "path": "/x/config.toml"})
            notify("deprecationNotice", {"summary": "Old option", "details": None})
            notify("mcpServer/startupStatus/updated", {"name": "files", "status": "ready",
                                                       "threadId": None, "error": None})
            notify("mcpServer/startupStatus/updated",
                   {"name": "search", "status": "failed", "threadId": None,
                    "error": "refused", "failureReason": "reauthenticationRequired"})
            notify("warning", {"threadId": "other-thread", "message": "Not ours"})
            staged = ("`[features].multi_agent` is deprecated. It still controls the V1 fallback. "
                      "`[agents].enabled = false` disables subagent tools even when the model "
                      "selects a subagent version, unless `[features].multi_agent_v2` is enabled.")
            notify("configWarning", {"summary": staged, "details": None})
            notify("warning", {"threadId": base["threadId"], "message": staged})
            notify("model/rerouted", {**base, "fromModel": "fake", "toModel": "safer",
                                      "reason": "highRiskCyberActivity"})
            last = {"inputTokens": 1, "cachedInputTokens": 0, "outputTokens": 1,
                    "reasoningOutputTokens": 0, "totalTokens": 2}
            notify("thread/tokenUsage/updated", {**base, "tokenUsage": {"last": last,
                                                                       "total": last}})
        if scenario == "mcp_failed_leak":
            leaked = " ".join(v for k, v in os.environ.items() if k.startswith("DRAIVE_MCP_"))
            notify("mcpServer/startupStatus/updated",
                   {"name": "r", "status": "failed", "threadId": None,
                    "error": "refused " + leaked, "failureReason": "bad " + leaked})
        if scenario == "native":
            specs = [
                {"type": "commandExecution", "id": "cmd", "command": "ls -la", "cwd": "/work",
                 "status": "inProgress", "aggregatedOutput": None, "exitCode": None,
                 "durationMs": None},
                {"type": "fileChange", "id": "patch", "status": "inProgress",
                 "changes": [{"path": "/work/a.py", "diff": "", "kind": {"type": "add"}},
                             {"path": "/work/b.py", "diff": "",
                              "kind": {"type": "update", "move_path": None}}]},
                {"type": "mcpToolCall", "id": "mcp", "server": "files", "tool": "read",
                 "arguments": {"path": "x"}, "status": "inProgress", "result": None,
                 "error": None, "durationMs": None},
                {"type": "mcpToolCall", "id": "mcp-bad", "server": "files", "tool": "write",
                 "arguments": {}, "status": "inProgress", "result": None, "error": None,
                 "durationMs": None},
                {"type": "webSearch", "id": "web", "query": "draive", "action": None},
            ]
            done = [
                {"status": "completed", "aggregatedOutput": "total 0\\n", "exitCode": 0,
                 "durationMs": 12},
                {"status": "declined"},
                {"status": "completed", "durationMs": 5,
                 "result": {"content": [{"type": "text", "text": "file body"},
                                        {"type": "image", "data": "x"}]}},
                {"status": "failed", "error": {"message": "denied"}},
                {},
            ]
            for item, update in zip(specs, done):
                notify("item/started", {**base, "item": item})
                notify("item/completed", {**base, "item": {**item, **update}})
            reasoning = {"type": "reasoning", "id": "think", "summary": [], "content": []}
            notify("item/started", {**base, "item": reasoning})
            notify("item/completed", {**base, "item": {**reasoning,
                                                      "summary": ["First", "", "Second"]}})
            empty = {"type": "reasoning", "id": "silent", "summary": [], "content": []}
            notify("item/completed", {**base, "item": empty})
        if scenario == "structured":
            answer = os.environ["ANSWER"]
            if answer == "DEEP":  # deeper than the C stack of the parser
                answer = '{"a":' + "[" * 2000000 + "]" * 2000000 + "}"
            item = {"type": "agentMessage", "id": "s", "text": answer,
                    "phase": "final_answer", "memoryCitation": None}
            notify("item/completed", {**base, "item": item})
        if scenario == "approval":
            args = {**base, "itemId": "cmd", "reason": None}
            request("item/commandExecution/requestApproval", args, 105)
        if scenario == "requests":
            for i, name in enumerate(os.environ["REQUEST_METHODS"].split(",")):
                request(name, {**base, "itemId": "req"}, 200+i)
        if scenario == "items":
            for kind in ("commandExecution", "plan", "contextCompaction"):
                item = {"type": kind, "id": kind + "-1", "status": "inProgress"}
                if kind == "commandExecution":
                    item = {**item, "command": "ls", "cwd": "/work", "commandActions": []}
                notify("item/started", {**base, "item": item})
                notify("item/completed", {**base, "item": {**item, "status": "completed"}})
            for status in ("failed", "declined"):
                item = {"type": "fileChange", "id": status + "-1", "status": "inProgress",
                        "changes": []}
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
        failure = ({"message": "secret failure", "additionalDetails": None,
                    "codexErrorInfo": json.loads(os.environ.get("ERROR_INFO", "null"))}
                   if status == "failed" else None)
        turn = {"id": "turn-1", "status": status, "items": [], "error": failure,
                "durationMs": 7}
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
