import shlex
import stat
import sys
from pathlib import Path

from draive.codex._directories import Directories

_SCRIPT = """\
import json, os, signal, subprocess, sys, time
scenario = os.environ.get("SCENARIO", "echo")
def log(value):
    with open(os.environ["LOG"], "a") as f:
        f.write(value + "\\n")
if scenario in ("ordered", "interruptible"):
    def terminated(*args):
        log("SIGTERM")
        sys.exit(1)
    signal.signal(signal.SIGTERM, terminated)
    print(json.dumps({"ready": True}), flush=True)
    if os.environ.get("COMPLETED"):
        done = {"id": "turn", "status": "completed"}
        print(json.dumps({"method": "turn/completed", "params": {"turn": done}}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("method") == "turn/interrupt" and scenario == "interruptible":
            log("interrupt")
            turn = {"id": message["params"]["turnId"], "status": "interrupted"}
            print(json.dumps({"method": "turn/completed", "params": {"turn": turn}}), flush=True)
    log("EOF")
    sys.exit(0)
if scenario == "orphaning":
    # a command detaches a process into a session of its own, interrupting the turn stops the
    # command and so orphans what it detached
    descriptor = os.open(os.environ["CHILD"], os.O_WRONLY | os.O_NONBLOCK)
    detached = os.environ["CHILD"] + ".pid"
    sleeper = f"import os, time; open({detached!r}, 'w').write(str(os.getpid())); time.sleep(300)"
    detaching = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c',"
                 f" {sleeper!r}], pass_fds=({descriptor},), start_new_session=True);"
                 " time.sleep(300)")
    command = subprocess.Popen([sys.executable, "-c", detaching], pass_fds=(descriptor,))
    os.close(descriptor)
    while not (os.path.exists(detached) and open(detached).read()):
        time.sleep(0.01)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("method") == "turn/interrupt":
            command.kill()
            command.wait()
            log("interrupt")
            turn = {"id": message["params"]["turnId"], "status": "interrupted"}
            print(json.dumps({"method": "turn/completed", "params": {"turn": turn}}), flush=True)
    log("EOF")
    sys.exit(0)
if scenario == "closed":
    os.close(1)  # the output ends, the process lives on and listens
    for line in sys.stdin:
        if json.loads(line).get("method") == "turn/interrupt":
            log("interrupt")
    log("EOF")
    sys.exit(0)
if scenario in ("hang", "detached"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    descriptor = os.open(os.environ["CHILD"], os.O_WRONLY | os.O_NONBLOCK)
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                     pass_fds=(descriptor,), start_new_session=scenario == "detached")
    os.close(descriptor)
    print(json.dumps({"ready": True}), flush=True)
    while True:
        time.sleep(1)
if scenario == "stderr":
    sys.stdin.readline()
    sys.stderr.write("x" * 9000 + " SECRET-VALUE tail-marker\\n")
    sys.stderr.flush()
    sys.exit(3)
if scenario == "inherited":
    # a command which inherited the output keeps it open after the app-server exited
    command = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                               start_new_session=True)
    with open(os.environ["CHILD"] + ".pid", "w") as file:
        file.write(str(command.pid))
    sys.exit(3)
if scenario == "crash":
    sys.stderr.write("secret stderr")
    sys.exit(3)
if scenario == "malformed":
    print("secret invalid", flush=True)
    sys.exit(0)
if scenario == "nonobject":
    print("[]", flush=True)
    sys.exit(0)
if scenario == "nested":
    # deeper than the 64 MiB stack macOS allows at most (make raises it there) lets the parser reach
    print('{"a":' * 2000000 + "1" + "}" * 2000000, flush=True)
    sys.exit(0)
if scenario == "large":
    print(json.dumps({"data": "x" * 10000}), flush=True)
    sys.exit(0)
if scenario == "flood":
    sys.stderr.write("e" * 1000000)
    sys.stderr.flush()
for line in sys.stdin:
    if scenario == "plain":
        print(json.dumps({"input": json.loads(line)}), flush=True)
        continue
    print(json.dumps({"input": json.loads(line), "arguments": sys.argv[1:],
                      "environment": dict(os.environ), "directory": os.getcwd()}), flush=True)
"""


def write_fake_codex(directory: Path) -> str:
    script = directory / "fake_codex.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    executable = directory / "codex"
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    return str(executable)


def directories_in(path: Path) -> Directories:
    return Directories(
        workspace=str(path),
        home=str(path / "home"),
        config=str(path / "config"),
        temporary=str(path / "tmp"),
        shell_home=str(path / "shell-home"),
        shell_temporary=str(path / "shell-tmp"),
    )
