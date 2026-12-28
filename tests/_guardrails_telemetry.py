"""Records and logs made by guardrails checks."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest
from haiway import ctx


class Telemetry:
    def __init__(self) -> None:
        self.records: list[tuple[str, Mapping[str, Any]]] = []
        self.logs: list[tuple[str, Sequence[Any], Mapping[str, Any]]] = []

    def recording(self, level: str) -> Callable[..., None]:
        def record(**kwargs: Any) -> None:
            self.records.append((level, kwargs))

        return record

    def logging(self, level: str) -> Callable[..., None]:
        def log(*args: Any, **kwargs: Any) -> None:
            self.logs.append((level, args, kwargs))

        return log

    def verdicts(self) -> list[Mapping[str, Any]]:
        return [
            record["attributes"]
            for _, record in self.records
            if record.get("metric") == "guardrails.verdicts"
        ]

    def outcomes(self) -> list[str]:
        return [verdict["guardrails.outcome"] for verdict in self.verdicts()]


def installed(monkeypatch: pytest.MonkeyPatch) -> Telemetry:
    """Collect what the context records and logs instead of passing it on."""
    telemetry = Telemetry()
    for level in ("debug", "info", "warning", "error"):
        monkeypatch.setattr(ctx, f"record_{level}", telemetry.recording(level))
        monkeypatch.setattr(ctx, f"log_{level}", telemetry.logging(level))

    return telemetry
