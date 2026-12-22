import os
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

TOOLCHAINS_ENABLED = os.environ.get("DRAIVE_TOOLCHAINS_SMOKE") == "1"
HOME = Path.home()

# every command runs within the working directory and prints what the tests look for, the
# tools are the ones installed on the machine - a test is skipped when its tool is not

CURL = "curl -sS --fail https://api.github.com/zen"

GH_USER = "gh api user -q .login"
GH_REPO = "gh repo view cli/cli --json name"
GH = f'login=$({GH_USER}) && test -n "$login" && echo gh-login-found && {GH_REPO}'

GIT = (
    "git clone CLONE_FLAGS https://github.com/octocat/Hello-World.git hello && "
    "git -C hello log -1 --format=%an"
)

NPM = (
    "npm init -y >/dev/null && npm install is-number >/dev/null && "
    "node -e \"console.log('is-number', require('is-number')(5))\""
)

UV = (
    "uv venv >/dev/null && uv pip install six >/dev/null && "
    ".venv/bin/python -c \"import six; print('six', six.__version__)\""
)

PIP = (
    "python3 -m venv venv && venv/bin/pip install -q six && "
    "venv/bin/python -c \"import six; print('six', six.__version__)\""
)

CARGO = """cargo new NEW_FLAGS hello >/dev/null 2>&1 && cd hello &&
cargo add itoa >/dev/null 2>&1 &&
printf '%s\\n' 'fn main() {' '    let mut buffer = itoa::Buffer::new();' \\
  '    println!("itoa {}", buffer.format(12345u32));' '}' > src/main.rs &&
cargo run -q"""

GO = """mkdir app && cd app && go mod init example.com/app >/dev/null 2>&1 &&
printf '%s\\n' 'package main' 'import (' '"fmt"' '"github.com/google/uuid"' ')' 'func main() {' \\
  'fmt.Println("uuid", len(uuid.NewString()))' '}' > main.go &&
go get github.com/google/uuid >/dev/null 2>&1 && go run ."""

CLANG = """printf '%s\\n' '#include <stdio.h>' \\
  'int main(void) { puts("clang hello"); return 0; }' > hello.c &&
clang hello.c -o hello && ./hello"""

SWIFT = """mkdir -p pkg/Sources/hello && cd pkg &&
printf '%s\\n' '// swift-tools-version:5.9' 'import PackageDescription' \\
  'let package = Package(name: "hello", targets: [.executableTarget(name: "hello")])' \\
  > Package.swift &&
echo 'print("swift hello")' > Sources/hello/main.swift &&
swift build -q SWIFT_FLAGS && .build/debug/hello"""

GLAB = "glab api user"

SERVER = """python3 -m http.server PORT --bind 127.0.0.1 >/dev/null 2>&1 &
server=$!
result=1
for _ in $(seq 50); do
  curl --noproxy '*' -sf http://127.0.0.1:PORT/hello.txt && result=0 && break
  sleep 0.2
done
kill $server 2>/dev/null
exit $result"""

# a script of playwright, within quotes of the shell - it holds no single quote of its own. The
# proxy of the Claude Code sandbox is given to the browser explicitly, which ignores the environment
# and takes the credentials apart from the address. Nothing of it is printed, and a single process
# browser serves one page only and may crash on shutdown after its work is done.
PLAYWRIGHT_SCRIPT = (
    'const { chromium } = require("playwright");',
    "const [mode, port] = process.argv.slice(2);",
    "let proxy;",
    "const hidden = [];",
    "if (process.env.HTTPS_PROXY) {",
    "  const u = new URL(process.env.HTTPS_PROXY);",
    "  proxy = {",
    "    server: `${u.protocol}//${u.host}`,",
    "    username: decodeURIComponent(u.username),",
    "    password: decodeURIComponent(u.password),",
    '    bypass: "127.0.0.1,localhost",',
    "  };",
    "  hidden.push(process.env.HTTPS_PROXY, u.username, u.password, proxy.password);",
    "}",
    "const clean = (text) => hidden.reduce(",
    '  (rest, value) => (value ? rest.split(value).join("***") : rest), String(text));',
    "const targets = [[`local`, `http://127.0.0.1:${port}/index.html`]];",
    'if (mode === "single") targets.push([`remote`, `https://example.com`]);',
    "(async () => {",
    "  let browser;",
    "  try {",
    '    const args = mode === "single" ? ["--single-process"] : [];',
    "    browser = await chromium.launch({ headless: true, args, proxy });",
    "    const page = await browser.newPage();",
    "    for (const [name, url] of targets) {",
    "      await page.goto(url, { timeout: 30000 });",
    "      const png = await page.screenshot({ path: `${name}.png` });",
    "      console.log(`${name} title=${await page.title()} png=${png.length}`);",
    "    }",
    "  } catch (error) {",
    "    console.log(`failed ${clean(error.message)}`);",
    "    process.exitCode = 1;",
    "  }",
    "  if (browser) {",
    "    const closed = browser.close().catch(() => {});",
    "    await Promise.race([closed, new Promise((resolve) => setTimeout(resolve, 10000))]);",
    "  }",
    "  process.exit(process.exitCode ?? 0);",
    "})();",
)

PAGE = "<html><head><title>Draive local page</title></head><body>hello</body></html>"

EXPECTED = {
    "curl": "",
    "gh_user": "",
    "gh": "gh-login-found",
    "gh_repo": '"name":"cli"',
    "git": "Octocat",
    "npm": "is-number true",
    "uv": "six 1.",
    "pip": "six 1.",
    "cargo": "itoa 12345",
    "go": "uuid 36",
    "clang": "clang hello",
    "swift": "swift hello",
    "glab": '"username"',
    "server": "served",
}


def playwright_command(mode: str, port: int, /) -> str:
    # the script and the page are written by the command itself, the local server of the page is
    # started within it and stopped after the script, which ends with its own status
    lines = " ".join(f"'{line}'" for line in PLAYWRIGHT_SCRIPT)
    return f"""printf '%s\\n' {lines} > shot.js
printf '%s\\n' '{PAGE}' > index.html
python3 -m http.server {port} --bind 127.0.0.1 >/dev/null 2>&1 &
server=$!
for _ in $(seq 50); do
  curl --noproxy '*' -sf http://127.0.0.1:{port}/index.html >/dev/null && break
  sleep 0.2
done
node shot.js {mode} {port}
result=$?
kill $server 2>/dev/null
exit $result"""


def assert_screenshots(output: str, status: str, *, remote: bool = True) -> None:
    assert status == "0", output
    pages = (("local", "Draive local page"), ("remote", "Example Domain"))
    for name, title in pages if remote else pages[:1]:
        found = re.search(rf"^{name} title={title} png=(\d+)$", output, re.MULTILINE)
        assert found is not None, output
        assert int(found.group(1)) > 0, output


# what the chromium of playwright says when its normal mode is refused by the sandbox of macOS,
# on Linux it works
CHROMIUM_REFUSED = "Permission denied (1100)"
CHROMIUM_NORMAL_WORKS = sys.platform != "darwin"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Secret(str):
    """A credential which never shows in the failures of the tests."""

    def __repr__(self) -> str:
        return "<secret>"


def assert_no_leak(secrets: Sequence[str], *texts: str) -> None:
    # first of the assertions of a test - the explanation of a failed `in` prints the haystack, and
    # a message with the output prints it before anything else is checked
    leaked = any(secret in text for secret in secrets if secret for text in texts)
    assert not leaked, "a credential leaked into the output or the requests of the model"


def redact(text: str, *secrets: str) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def host_directory(binary: str) -> str:
    # the directory of a tool on the host, for the minimal search path of the commands
    found = shutil.which(binary)
    if found is None:
        pytest.skip(f"{binary} is not installed")
    return str(Path(found).parent)


def install_directories(binary: str) -> tuple[str, str]:
    # where a tool is found on the search path and where it is installed, which differ when the
    # former holds a link, as the directory of Homebrew does
    directory = host_directory(binary)
    return directory, str((Path(directory) / binary).resolve().parent)


def require(*binaries: str) -> None:
    for binary in binaries:
        if shutil.which(binary) is None and not Path(binary).exists():
            pytest.skip(f"{binary} is not installed")


def playwright() -> tuple[str, str]:
    # the global installation of playwright and the cache of its browsers, resolved on the host
    require("node", "npm")
    modules = _output("npm", "root", "-g")
    if modules is None or not (Path(modules) / "playwright").is_dir():
        pytest.skip("playwright is not installed globally")
    cache = (
        HOME / "Library" / "Caches" / "ms-playwright"
        if sys.platform == "darwin"
        else HOME / ".cache" / "ms-playwright"
    )
    if not any(cache.glob("chromium_headless_shell-*")):
        pytest.skip("the headless chromium of playwright is not installed")
    return modules, str(cache)


def darwin_temp_dir() -> str:
    if sys.platform != "darwin":
        pytest.skip("the per-user temporary directory is a macOS one")
    # the per-user directory of macOS, where the tools of the developers keep their caches
    directory = _output("getconf", "DARWIN_USER_TEMP_DIR")
    if directory is None:
        pytest.skip("the per-user temporary directory is unknown")
    return directory.rstrip("/")


def _output(*command: str) -> str | None:
    try:
        found = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except OSError, subprocess.TimeoutExpired:
        return None
    return found.stdout.strip() if found.returncode == 0 and found.stdout.strip() else None


def gh_token() -> Secret:
    require("gh")
    token = _output("gh", "auth", "token")
    if token is None:
        pytest.skip("gh is not logged in")
    return Secret(token)


def gitlab_host() -> str:
    host = os.environ.get("DRAIVE_TOOLCHAINS_GITLAB_HOST")
    if not host:
        pytest.skip("glab runs need DRAIVE_TOOLCHAINS_GITLAB_HOST")
    return host


def glab_token(host: str) -> Secret:
    require("glab")
    status = subprocess.run(
        ["glab", "auth", "status", "--hostname", host],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if status.returncode != 0:
        pytest.skip(f"glab is not logged in for {host}")
    token = _output("glab", "config", "get", "token", "--host", host)
    if token is None:
        pytest.skip(f"glab has no token for {host}")
    return Secret(token)
