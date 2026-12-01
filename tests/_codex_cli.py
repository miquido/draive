import shlex
import stat
import sys
from pathlib import Path

_SCRIPT = """\
import json, os, signal, subprocess, sys, time
scenario = os.environ.get("SCENARIO", "echo")
if scenario == "hang":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    with open(os.environ["CHILD"], "w") as file:
        file.write(str(child.pid))
    print(json.dumps({"ready": True}), flush=True)
    while True:
        time.sleep(1)
if scenario == "crash":
    sys.stderr.write("secret stderr")
    sys.exit(3)
if scenario == "malformed":
    print("secret invalid", flush=True)
    sys.exit(0)
if scenario == "nonobject":
    print("[]", flush=True)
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
    script.write_text(_SCRIPT)
    executable = directory / "codex"
    executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    return str(executable)
