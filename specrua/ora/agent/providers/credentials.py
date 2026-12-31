# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Keep the actor key outside child process environments and saved run data."""

from contextvars import ContextVar
from typing import Any, Mapping, Sequence

actor_key = ContextVar("actor_key", default=None)


def redact_credentials(value: Any, keys: Sequence[str]) -> Any:
    if isinstance(value, str):
        for key in sorted(keys, key=len, reverse=True):
            if key:
                value = value.replace(key, '[REDACTED]')
        return value
    if isinstance(value, Mapping):
        return {name: redact_credentials(item, keys) for name, item in value.items()}
    if isinstance(value, list):
        return [redact_credentials(item, keys) for item in value]
    return value
