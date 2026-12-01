from collections.abc import Mapping
from typing import Any, Final, cast

from draive.codex.types import CodexProtocolError

CATALOG_FILE: Final[str] = "draive-models.json"


def minimal_catalog(catalog: Mapping[str, Any], *, patching: bool) -> Mapping[str, Any]:
    # Model metadata outranks feature flags: code mode, experimental tools and
    # apply_patch are enabled per model, so they are removed from every entry.
    models: object = catalog.get("models")
    if not isinstance(models, list):
        raise CodexProtocolError("Invalid Codex model catalog")
    entries: list[Mapping[str, Any]] = []
    for model in cast(list[object], models):
        if not isinstance(model, dict):
            raise CodexProtocolError("Invalid Codex model catalog")
        entry: dict[str, Any] = {
            **cast(dict[str, Any], model),
            "tool_mode": "direct",
            "experimental_supported_tools": [],
        }
        if not patching:
            entry["apply_patch_tool_type"] = None
        entries.append(entry)
    return {**catalog, "models": entries}
