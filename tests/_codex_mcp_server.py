import json
import os
import sys
from typing import Any


def main() -> None:
    if len(sys.argv) > 1:  # the tests inspect the environment the server was started with
        with open(sys.argv[1], "w") as environment:
            json.dump(dict(os.environ), environment)

    for line in sys.stdin:
        message = json.loads(line)
        method = message.get("method")
        result: dict[str, Any]
        if method == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "smoke", "version": "1"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "ping",
                        "description": "Answer pong.",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            }
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": "pong"}]}
        elif "id" in message:
            result = {}
        else:
            continue
        sys.stdout.write(
            json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
