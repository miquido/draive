from collections.abc import Mapping
from typing import Any, Final

from draive.codex._wire import ModelCatalog, parsed
from draive.codex.types import CodexProtocolError

CATALOG_FILE: Final[str] = "draive-models.json"


def minimal_catalog(catalog: Mapping[str, Any], *, patching: bool) -> Mapping[str, Any]:
    # Model metadata outranks feature flags: code mode, experimental tools and
    # apply_patch are enabled per model, so they are removed from every entry.
    # Only the shape is validated, everything else of the catalog is passed on as it is.
    if (validated := parsed(ModelCatalog, catalog)) is None:
        raise CodexProtocolError("Invalid Codex model catalog")
    entries: list[Mapping[str, Any]] = []
    for model in validated.models:
        entry: dict[str, Any] = {
            **model,
            "tool_mode": "direct",
            "experimental_supported_tools": [],
        }
        if not patching:
            entry["apply_patch_tool_type"] = None
        entries.append(entry)
    return {**catalog, "models": entries}
