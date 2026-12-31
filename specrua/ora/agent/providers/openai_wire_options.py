# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Request options for DeepSeek and the local vLLM worker.

The wire adapter applies the same reasoning field, tool schema and sampling
settings to outgoing requests and their recorded copies."""

from __future__ import annotations

import copy
import functools
from typing import Any, Callable, Mapping

#: Closed values of a profile's ``tool_strictness``.
TOOL_STRICTNESS_MODES = frozenset({"explicit_false"})
#: Wire names of streamed and replayed reasoning. The DeepSeek API uses
#: ``reasoning_content``; vLLM streams ``reasoning`` and reads only ``reasoning``
#: back from assistant history, so a self-hosted model would otherwise never
#: record its thinking and every replayed tool turn reached the chat template
#: with empty thinking. Canonical messages and traces keep ``reasoning_content``.
REASONING_FIELDS = frozenset({"reasoning_content", "reasoning"})
#: Closed keys of a profile's ``request_options`` (see the module docstring).
REQUEST_OPTION_FIELDS = frozenset({
    "temperature", "top_p", "top_k", "presence_penalty", "chat_template_kwargs",
    "parallel_tool_calls",
})


def _json_value(value: Any) -> bool:
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, (int, float)):
        return value == value and value not in {float("inf"), float("-inf")}
    if isinstance(value, list):
        return all(_json_value(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _json_value(item) for key, item in value.items())
    return False


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_request_options(value: Any) -> dict[str, Any] | None:
    """Return a copy of valid profile ``request_options``; raise ``ValueError`` otherwise."""

    if value is None:
        return None
    if not isinstance(value, Mapping) or not value:
        raise ValueError("request_options must be a non-empty mapping")
    unknown = sorted(set(value) - REQUEST_OPTION_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request_options fields: {unknown}")
    if not _json_value(value):
        raise ValueError("request_options must hold finite JSON values")
    if "parallel_tool_calls" in value and not isinstance(value["parallel_tool_calls"], bool):
        raise ValueError("request_options.parallel_tool_calls must be boolean")
    if "temperature" in value and not (_number(value["temperature"]) and 0 <= value["temperature"] <= 2):
        raise ValueError("request_options.temperature must be a number in 0..2")
    if "top_p" in value and not (_number(value["top_p"]) and 0 < value["top_p"] <= 1):
        raise ValueError("request_options.top_p must be a number in (0, 1]")
    if "presence_penalty" in value and not (_number(value["presence_penalty"]) and -2 <= value["presence_penalty"] <= 2):
        raise ValueError("request_options.presence_penalty must be a number in -2..2")
    top_k = value.get("top_k")
    if "top_k" in value and not (isinstance(top_k, int) and not isinstance(top_k, bool)
                                 and (top_k == -1 or top_k >= 1)):
        raise ValueError("request_options.top_k must be -1 or a positive integer")
    if "chat_template_kwargs" in value:
        options = value["chat_template_kwargs"]
        if not isinstance(options, Mapping) or not options:
            raise ValueError("request_options.chat_template_kwargs must be a non-empty mapping")
    return copy.deepcopy(dict(value))


def project_tool_strictness(
    tools: Any, tool_strictness: str | None,
) -> Any:
    """Return the wire tools with ``strict`` stated on every function tool."""

    if tool_strictness is None:
        return tools
    if tool_strictness not in TOOL_STRICTNESS_MODES:
        raise ValueError(f"unsupported tool_strictness: {tool_strictness}")
    if not isinstance(tools, list):
        return tools
    projected = []
    for tool in tools:
        if isinstance(tool, Mapping) and isinstance(tool.get("function"), Mapping):
            tool = {**copy.deepcopy(dict(tool)), "function": {**tool["function"], "strict": False}}
        projected.append(tool)
    return projected


def project_wire_body(
    body: dict[str, Any], *, tool_strictness: str | None, reasoning_field: str = "reasoning_content",
    request_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the profile-owned wire options to an assembled Chat Completions body.

    "No tools" is an absent field on this wire: vLLM rejects ``"tools": []``
    with HTTP 400, which the preflight continuity-resume probe sends.
    """

    if reasoning_field not in REASONING_FIELDS:
        raise ValueError(f"unsupported reasoning_field: {reasoning_field}")
    options = validate_request_options(request_options) or {}
    collisions = sorted(set(options) & set(body))
    if collisions:
        raise ValueError(f"request_options collide with request fields: {collisions}")
    body.update(options)
    if body.get("tools") == []:
        body.pop("tools")
        if body.get("tool_choice") is None:
            body.pop("tool_choice", None)
    if "tools" in body:
        body["tools"] = project_tool_strictness(body["tools"], tool_strictness)
    if reasoning_field != "reasoning_content":
        for message in body.get("messages", []):
            if isinstance(message, dict) and "reasoning_content" in message:
                message[reasoning_field] = message.pop("reasoning_content")
    return body


class profile_bound:  # noqa: N801 - used as a decorator, like staticmethod
    """A wire projection read from the class is static; read from a provider it is bound to its options."""

    def __init__(self, function: Callable[..., dict[str, Any]]) -> None:
        self.function = function
        functools.update_wrapper(self, function)

    def __get__(self, instance: Any, owner: type | None = None) -> Callable[..., dict[str, Any]]:
        if instance is None:
            return self.function
        return functools.partial(
            self.function,
            output_token_parameter=instance.output_token_parameter,
            tool_strictness=instance.tool_strictness,
            reasoning_field=instance.reasoning_field,
            request_options=instance.request_options,
        )


def checkpoint_request_options(*, model: str) -> dict[str, Any]:
    """Provider-owned settings for short, tool-free checkpoint calls.

    JSON mode and low reasoning are supported by these DeepSeek bindings.
    Do not infer support from the OpenAI-compatible transport alone.
    Ordinary policy requests never consult this hook.
    """
    if model == "deepseek-flash":
        return {
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }
    return {}


def nonnegative_count(value: Any) -> int | None:
    """A reported token count, or None when absent, boolean or negative."""

    return value if type(value) is int and value >= 0 else None


def normalize_usage(value: Any) -> dict[str, Any] | None:
    """Chat Completions usage in the Harness's provider-neutral usage shape."""
    if not isinstance(value, Mapping):
        return None
    details = value.get("prompt_tokens_details")
    details = details if isinstance(details, Mapping) else {}
    completion_details = value.get("completion_tokens_details")
    completion_details = completion_details if isinstance(completion_details, Mapping) else {}
    total = nonnegative_count(value.get("prompt_tokens"))
    hit = nonnegative_count(value.get("prompt_cache_hit_tokens"))
    cached = nonnegative_count(details.get("cached_tokens"))
    miss = nonnegative_count(value.get("prompt_cache_miss_tokens"))
    invalid_cache = any(
        raw is not None and nonnegative_count(raw) is None
        for raw in (value.get("prompt_cache_hit_tokens"), value.get("prompt_cache_miss_tokens"),
                    details.get("cached_tokens"))
    )
    if hit is None:
        hit = cached
    if hit is None and total is not None and miss is not None:
        hit = total - miss
    if hit is not None and (
        total is None or not 0 <= hit <= total or (cached is not None and cached != hit)
        or (miss is not None and hit + miss != total)
    ):
        hit = None
    output = nonnegative_count(value.get("completion_tokens"))
    if total is None and output is None:
        return None
    combined = nonnegative_count(value.get("total_tokens"))
    if invalid_cache or (combined is not None and total is not None and output is not None
                         and combined != total + output):
        hit = None
    return {
        "input_tokens": total, "output_tokens": output,
        "cached_input_tokens": hit, "cache_read_input_tokens": hit,
        "reasoning_output_tokens": nonnegative_count(completion_details.get("reasoning_tokens")),
        "total_tokens": combined,
        "cache_read_status": "reported" if hit is not None else "missing",
        "cache_creation_input_tokens": None, "cache_creation_status": "missing",
    }


__all__ = [
    "REQUEST_OPTION_FIELDS", "TOOL_STRICTNESS_MODES", "validate_request_options", "checkpoint_request_options", "nonnegative_count",
    "normalize_usage", "profile_bound", "project_tool_strictness",
]
