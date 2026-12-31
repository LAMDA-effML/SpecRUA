# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""One spelling per tool on a surface that opts in.

The mapping in agent/tools/tool_names.py applies to surfaces declaring
canonical_tool_names_v1. Rewriting at composition time preserves the hashes
of the source catalogs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

CANONICAL_TOOL_NAMES_CAPABILITY = "canonical_tool_names_v1"


def canonical_tool_name(name: str) -> str:
    from specrua.ora.agent.tools.tool_names import canonical

    return canonical(name)


def canonicalise_component(value: Any, *, nested: bool) -> dict[str, Any]:
    """Rewrite a resolved component's tool-name keys to the canonical spelling.

    A description layer keys its tools one level down, under ``replace`` and its
    siblings; a schema or result layer keys them at the top. Both are rewritten
    here rather than in the files because two of the layers a live profile binds
    are frozen catalogs it hash-references, so their bytes cannot change -- and
    editing the editable ones instead would leave the rule with an exception
    that only shows up on whichever backend happens to bind a frozen layer.
    """

    if not isinstance(value, Mapping):
        return value
    if nested:
        return {
            str(operation): (
                {canonical_tool_name(str(name)): text for name, text in entries.items()}
                if isinstance(entries, Mapping) else entries
            )
            for operation, entries in value.items()
        }
    return {canonical_tool_name(str(name)): entry for name, entry in value.items()}


def canonicalise_prose(value: Any) -> Any:
    """Rewrite tool names inside model-visible text, not only in the keys.

    Tool descriptions and input schemas must refer to the same names the
    surface advertises.

    The names are matched whole, and every one of them is a tool this surface
    declares, so there is no prose in which the string means something else.
    """

    from specrua.ora.agent.tools.tool_names import DOTTED_TOOL_NAMES

    if isinstance(value, str):
        for dotted, canonical_name in DOTTED_TOOL_NAMES.items():
            value = re.sub(rf"(?<![\w.]){re.escape(dotted)}(?![\w])", canonical_name, value)
        return value
    if isinstance(value, Mapping):
        return {key: canonicalise_prose(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonicalise_prose(item) for item in value]
    return value
