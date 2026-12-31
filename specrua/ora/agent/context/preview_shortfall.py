# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
# Copyright contributors to the Robot Harness Runtime project.
"""What an externalized preview is missing, stated in the record itself."""

from __future__ import annotations

from typing import Any, Mapping


def _preview_shortfall(
    content: str, preview: str, value: Any,
) -> dict[str, Any]:
    """Say what the preview is missing, so a reader knows to open the pointer.

    ``preview_truncated`` is false when the whole content fit, and false when a
    ToolSurface's own bounded summary replaced the slice -- that summary is
    complete for what it covers, and ``preview_is_summary`` says the reader is
    looking at a summary rather than the result. ``item_counts`` reports the
    length of every top-level list in the original, so a reader counts what
    exists instead of what survived the cut.
    """

    total = len(content.encode("utf-8"))
    kept = len(preview.encode("utf-8"))
    summarized = bool(preview) and preview != content[:len(preview)]
    shortfall: dict[str, Any] = {
        "preview_truncated": (not summarized) and kept < total,
        "preview_bytes": kept,
        "result_bytes": total,
    }
    if summarized:
        shortfall["preview_is_summary"] = True
    if isinstance(value, Mapping):
        counts = {
            key: len(item) for key, item in value.items()
            if isinstance(item, list)
        }
        if counts:
            shortfall["item_counts"] = counts
    return shortfall
