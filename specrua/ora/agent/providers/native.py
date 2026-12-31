# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Chat Completions transport for the actor and the local worker."""

from __future__ import annotations


import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from specrua.ora.agent.contracts import PolicySessionError

from .openai_wire_options import (
    REASONING_FIELDS, TOOL_STRICTNESS_MODES, checkpoint_request_options, normalize_usage, profile_bound, project_wire_body, validate_request_options,
)
from .stream_failures import http_status_failure, stream_failure_after_content
from specrua.ora.agent.evidence.trajectory import canonical_bytes
from specrua.ora.agent.providers.continuation import (
    PROVIDER_CONTINUATION_MESSAGE_KEY,
    ProviderContinuationState,
)
from specrua.ora.agent.providers.attempts import (
    credential_echo_failure, partial_credential_echo, record_attempt_failure,
)
from specrua.ora.agent.providers.tool_names import (
    openai_tool_names, project_openai_tool_names,
)
from specrua.ora.agent.providers.recovery import (
    RECOVERY_POLICY, RecoveryWindow, ProviderRecoveryDeadline, bounded_request, local_request,
    transient_transport,
)


_DATA_URL = re.compile(r"^data:([^;,]+);base64,(.*)$", re.DOTALL)
_OPENAI_CONTINUATION_KIND = "openai_chat_reasoning_content_v1"


def _retryable_transport_error(exc: Exception) -> bool:
    return transient_transport(exc)


def _reject_truncated_tools(
    message: Mapping[str, Any], *, provider_stop_reason: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject the entire capped tool turn, preserving its wire as evidence.

    Even syntactically complete arguments cannot turn an output-limit stop into
    a completed proposal. Do not replay reasoning signed against discarded
    tools or synthesize a signature for the edited assistant message.
    """
    calls = message["tool_calls"]
    rejected = []
    for index, call in enumerate(calls):
        function = call.get("function", {})
        fragment = function.get("arguments", "")
        rejected.append({"index": index, "tool_call_id": call.get("id"),
            "tool_name": function.get("name"), "fragment_chars": len(fragment),
            "fragment_sha256": hashlib.sha256(fragment.encode("utf-8")).hexdigest(),
            "reason": "provider_output_limit"})
    return {"role": "assistant", "content": message.get("content", "")}, {
        "code": "truncated_tool_call", "provider_stop_reason": provider_stop_reason,
        "rejected_tool_blocks": rejected, "discarded_tool_block_count": len(calls),
        "policy_outcome": "continue_same_observation", "world_state_changed": False,
    }


def _record_provider_failure(exc: Exception, attempts: int) -> None:
    # Bounded metadata only: exception messages can contain endpoint/credential
    # details. The loop records this alongside the already sealed request ID.
    setattr(exc, "provider_failure", {
        "exception_type": type(exc).__name__,
        "cause_type": type(exc.__cause__).__name__ if exc.__cause__ else None,
        "attempts": attempts,
        "response_started": bool(getattr(exc, "response_started", False)),
    })


def _echo_failure(cause: Exception, attempts: int) -> PolicySessionError:
    failure = credential_echo_failure(cause)
    _record_provider_failure(failure, attempts)
    return failure


class ProviderClosed(PolicySessionError):
    """A closed adapter refuses to start or retry a request.

    ``close()`` is how an operator interrupt reaches an in-flight turn: the
    Supervisor's stop handler closes the PolicySession, which closes its
    provider from another thread. A transport error raised by that close is
    the stop itself, not a transient fault, so no retry may follow it and no
    new request may start after it.
    """

    retryable = False

    def __init__(self) -> None:
        super().__init__("native provider is closed; no request was sent")


@dataclass
class OpenAICompatibleProvider:
    """Small direct Chat Completions adapter with bounded safe retries."""

    base_url: str
    api_key: str
    timeout_seconds: float = 900.0
    max_retries: int = 2
    preflight_probe: bool = field(default=False, repr=False, kw_only=True)
    recovery_policy: str = field(default="legacy_v1", kw_only=True)
    recovery_window_s: float | None = field(default=None, kw_only=True)
    request_deadline_monotonic: float | None = field(default=None, repr=False, kw_only=True)
    attempt_observer: Callable[[Mapping[str, Any]], None] | None = field(default=None, repr=False, kw_only=True)
    before_attempt: Callable[[], None] | None = field(default=None, repr=False, kw_only=True)
    client: Any = None
    _owns_client: bool = field(default=False, init=False)
    closed: bool = field(default=False, init=False)
    protocol: str = field(default="openai_chat_completions", init=False)
    output_token_parameter: str = field(default="max_tokens", kw_only=True)
    # Optional non-secret session ID, restricted to HTTPS or loopback HTTP.
    session_affinity_id: str | None = field(default=None, kw_only=True)
    # Profile-owned "strict" statement on function tools (openai_wire_options).
    tool_strictness: str | None = field(default=None, kw_only=True)
    reasoning_field: str = field(default="reasoning_content", kw_only=True)  # vLLM: "reasoning"
    # Sampling and chat template options are validated in openai_wire_options.
    request_options: Mapping[str, Any] | None = field(default=None, kw_only=True)
    stream_observer: Callable[[Mapping[str, Any]], None] | None = field(default=None, repr=False, kw_only=True)

    preserve_json_order: bool = field(default=False, kw_only=True)

    checkpoint_request_options = staticmethod(checkpoint_request_options)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        from specrua.models import check_endpoint
        check_endpoint(self.base_url, self.api_key)
        if not self.base_url:
            raise PolicySessionError("native provider base URL and API key are required")
        if self.output_token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise PolicySessionError("unsupported OpenAI output token parameter")
        if self.tool_strictness not in {None, *TOOL_STRICTNESS_MODES} or self.reasoning_field not in REASONING_FIELDS:
            raise PolicySessionError("unsupported OpenAI tool_strictness or reasoning_field")
        try:
            self.request_options = validate_request_options(self.request_options)
        except ValueError as exc:
            raise PolicySessionError(f"unsupported OpenAI request_options: {exc}") from exc
        if self.session_affinity_id is not None:
            if not re.fullmatch(r"[A-Za-z0-9:._-]{1,200}", self.session_affinity_id):
                raise PolicySessionError("invalid provider session-affinity identity")
            endpoint = urlsplit(self.base_url)
            if endpoint.scheme != "https" and (
                endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}
            ):
                raise PolicySessionError(
                    "provider session affinity requires HTTPS or loopback HTTP"
                )
        if self.client is None and self.api_key:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - dependency gate
                raise PolicySessionError("httpx is required for native_api policies") from exc
            self.client = httpx.Client(trust_env=True, timeout=httpx.Timeout(
                self.timeout_seconds, connect=min(10.0, self.timeout_seconds),
            ))
            self._owns_client = True

    def request_bytes(self, body: Mapping[str, Any]) -> bytes:
        # Schema property order affects guided decoding; actor serialization stays canonical.
        return (json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if self.preserve_json_order else canonical_bytes(body))

    def _request_once(self, body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float | None]:
        if not self.api_key:
            return local_request(self, body)
        raw_events: list[dict[str, Any]] = []
        first_event_at: float | None = None
        headers = {
            "authorization": f"Bearer {self.api_key}",
            "content-type": "application/json",
        }
        if self.session_affinity_id is not None:
            headers["x-session-id"] = self.session_affinity_id
        response = self.client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=headers,
            content=self.request_bytes(body),
        )
        with response as stream:
            if stream.status_code >= 400:
                detail = stream.read().decode("utf-8", errors="replace")[-4000:]
                detail = detail.replace(self.api_key, "[REDACTED]")
                raise http_status_failure(stream.status_code, detail, base_url=self.base_url)
            if body.get("stream") is False:
                value = json.loads(stream.read())
                if not isinstance(value, Mapping):
                    raise PolicySessionError("native provider returned non-object JSON")
                return [dict(value)], 0.0
            try:
                announced_event: str | None = None
                finish_received = False
                for line in stream.iter_lines():
                    if not line:
                        continue
                    text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)
                    if text.startswith(":"):
                        continue
                    if text.startswith("event:"):
                        if announced_event is not None:
                            raise PolicySessionError(
                                "native provider SSE event lacks its data payload"
                            )
                        announced_event = text[6:].strip()
                        if not announced_event:
                            raise PolicySessionError(
                                "native provider SSE event name is empty"
                            )
                        continue
                    if not text.startswith("data:"):
                        raise PolicySessionError(
                            "native provider returned malformed SSE framing"
                        )
                    data = text[5:].strip()
                    if data == "[DONE]":
                        announced_event = None
                        break
                    try:
                        parsed = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise PolicySessionError("native provider returned malformed SSE JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise PolicySessionError("native provider SSE item must be an object")
                    if (
                        announced_event is not None
                        and parsed.get("type") != announced_event
                    ):
                        raise PolicySessionError(
                            "native provider SSE event name does not match its payload"
                        )
                    announced_event = None
                    if first_event_at is None:
                        first_event_at = time.monotonic()
                    raw_events.append(dict(parsed))
                    if self.stream_observer is not None:
                        from .recovery import observe_stream_event
                        observe_stream_event(self, parsed)
                    choices = parsed.get("choices")
                    if isinstance(choices, list):
                        finish_received |= any(
                            isinstance(choice, Mapping)
                            and isinstance(choice.get("finish_reason"), str)
                            for choice in choices
                        )
                if announced_event is not None:
                    raise PolicySessionError(
                        "native provider SSE ended before an announced event payload"
                    )
                if not finish_received:
                    raise EOFError("native provider stream ended before completion status")
            except Exception as exc:
                if raw_events:
                    failure = stream_failure_after_content(exc)
                    failure.partial_events = raw_events
                    if self.api_key and self.api_key in json.dumps(raw_events, ensure_ascii=False):
                        failure.retryable = False
                    raise failure from exc
                raise
        return raw_events, first_event_at

    @profile_bound
    def prepare_request(
        request: Mapping[str, Any], *, output_token_parameter: str = "max_tokens",
        tool_strictness: str | None = None, reasoning_field: str = "reasoning_content",
        request_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the exact Chat Completions wire body (a provider's own options when bound)."""

        forbidden = sorted(set(request) & {
            "input", "instructions", "system", "thinking", "output_config",
            "input_schema",
        })
        if forbidden:
            raise PolicySessionError(
                "Unsupported Chat Completions request fields: "
                + ", ".join(forbidden)
            )
        messages = request.get("messages")
        model = request.get("model")
        if not isinstance(messages, list) or not isinstance(model, str) or not model:
            raise PolicySessionError("OpenAI request lacks messages or model")
        body = copy.deepcopy(dict(request))
        replayed: list[dict[str, Any]] = []
        for raw_message in messages:
            if not isinstance(raw_message, Mapping):
                raise PolicySessionError("OpenAI request message must be an object")
            message = copy.deepcopy(dict(raw_message))
            raw_state = message.pop(PROVIDER_CONTINUATION_MESSAGE_KEY, None)
            if raw_state is None:
                if {"reasoning_content", "reasoning"} & set(message):
                    raise PolicySessionError(
                        "unsigned OpenAI reasoning_content cannot enter replay history"
                    )
                replayed.append(message)
                continue
            if message.get("role") != "assistant" or not isinstance(raw_state, Mapping):
                raise PolicySessionError("OpenAI continuation is not bound to an assistant")
            state = ProviderContinuationState.from_mapping(raw_state)
            state.validate_binding(
                message=raw_message,
                provider_protocol="openai_chat_completions",
                model=model,
            )
            if state.native_kind != _OPENAI_CONTINUATION_KIND:
                raise PolicySessionError("unsupported OpenAI continuation native kind")
            if set(state.native_payload) != {"reasoning_content"}:
                raise PolicySessionError("OpenAI continuation payload is not canonical")
            reasoning = state.native_payload.get("reasoning_content")
            # An explicitly returned empty string is a valid signed payload:
            # some compatible providers use it for zero-reasoning tool turns.
            # Preserve it exactly; missing/non-string payloads remain invalid.
            if not isinstance(reasoning, str):
                raise PolicySessionError("OpenAI continuation lacks reasoning_content")
            message["reasoning_content"] = reasoning
            replayed.append(message)
        body["messages"] = replayed
        project_openai_tool_names(body, openai_tool_names(request))
        try:
            project_wire_body(body, tool_strictness=tool_strictness, reasoning_field=reasoning_field,
                              request_options=request_options)
        except ValueError as exc:
            raise PolicySessionError(str(exc)) from exc
        if output_token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise PolicySessionError("unsupported OpenAI output token parameter")
        if output_token_parameter == "max_completion_tokens" and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        return body

    def complete(
        self, *, request: Mapping[str, Any], model_call_id: str
    ) -> dict[str, Any]:
        started_unix = time.time()
        started_mono = time.monotonic()
        window = RecoveryWindow.for_provider(self)
        body = self.prepare_request(request)  # the recorded wire request, exactly
        tool_names_by_alias = openai_tool_names(request)
        saw_content = False
        raw_events: list[dict[str, Any]] = []
        first_event_at: float | None = None
        attempts = 0
        while True:
            if self.closed:
                closed = ProviderClosed()
                _record_provider_failure(closed, attempts)
                raise closed
            # Admission belongs to each transport attempt, including internal retries.
            if self.before_attempt is not None:
                self.before_attempt()
            attempts += 1
            attempt_started, attempt_mono = time.time(), time.monotonic()
            try:
                raw_events, first_event_at = (bounded_request(self, body, window)
                    if window is not None else self._request_once(body))
                break
            except Exception as exc:
                _record_provider_failure(exc, attempts)
                echoed = partial_credential_echo(exc, (self.api_key,))
                if window is not None:
                    delay = window.transport_delay(exc, attempts)
                    partial = getattr(exc, "partial_events", [])
                    if self.closed or echoed:
                        delay = None
                    record_attempt_failure(self, exc, body=body, model_call_id=model_call_id,
                        attempt=attempts, credential_index=0, next_index=0 if delay is not None else None,
                        started=attempt_started, started_monotonic=attempt_mono,
                        retry_delay=delay or 0, events=partial, phase="transport")
                    if echoed:
                        raise _echo_failure(exc, attempts) from exc
                    if delay is None:
                        raise
                    try:
                        window.pause(delay)
                    except ProviderRecoveryDeadline as deadline:
                        _record_provider_failure(deadline, attempts)
                        raise deadline from exc
                    continue
                retryable = bool(getattr(exc, "retryable", False))
                if not retryable:
                    retryable = _retryable_transport_error(exc)
                partial = getattr(exc, "partial_events", [])
                will_retry = (
                    not self.closed
                    and not self.preflight_probe and not saw_content and retryable
                    and attempts < self.max_retries + 1 and not echoed
                )
                delay = min(2 ** (attempts - 1), 4) if will_retry else 0
                record_attempt_failure(self, exc, body=body, model_call_id=model_call_id,
                    attempt=attempts, credential_index=0,
                    next_index=0 if will_retry else None,
                    started=attempt_started, started_monotonic=attempt_mono,
                    retry_delay=delay, events=partial, phase="transport")
                if echoed:
                    raise _echo_failure(exc, attempts) from exc
                if not will_retry:
                    raise
                time.sleep(delay)

        try:
            content: list[str] = []
            reasoning: list[str] = []
            calls: dict[int, dict[str, Any]] = {}
            usage: dict[str, Any] | None = None
            finish_reason: str | None = None
            finish_seen = False
            for event in raw_events:
                normalized = normalize_usage(event.get("usage"))
                if normalized is not None:
                    usage = normalized
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                if len(choices) != 1 or not isinstance(choices[0], Mapping):
                    raise PolicySessionError(
                        "native provider must return exactly one response choice"
                    )
                if finish_seen:
                    # A final usage chunk may include an empty choice.
                    if (normalized is not None and body.get("stream") is not False
                            and choices[0].get("delta") == {}
                            and choices[0].get("finish_reason") is None):
                        continue
                    raise PolicySessionError(
                        "native provider returned response content after completion"
                    )
                choice = choices[0]
                finish = choice.get("finish_reason")
                if isinstance(finish, str):
                    finish_reason = finish
                    finish_seen = True
                delta = choice.get("delta") if body.get("stream") is not False else choice.get("message")
                if not isinstance(delta, Mapping):
                    continue
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                    saw_content = True
                if isinstance(delta.get(self.reasoning_field), str):
                    reasoning.append(delta[self.reasoning_field])
                    saw_content = True
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for raw in tool_calls:
                        if not isinstance(raw, Mapping):
                            continue
                        index = raw.get("index", len(calls))
                        index = index if isinstance(index, int) else len(calls)
                        current = calls.setdefault(index, {
                            "id": None,
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                        if isinstance(raw.get("id"), str):
                            current["id"] = raw["id"]
                        function = raw.get("function")
                        if isinstance(function, Mapping):
                            if isinstance(function.get("name"), str):
                                current["function"]["name"] += function["name"]
                            if isinstance(function.get("arguments"), str):
                                current["function"]["arguments"] += function["arguments"]
                        saw_content = True
            if self.api_key and self.api_key in json.dumps(raw_events, ensure_ascii=False):
                raise PolicySessionError("native provider echoed credential material; response was discarded")
            normalized_calls = []
            for index, call in sorted(calls.items()):
                if not call.get("id"):
                    call["id"] = f"{model_call_id}-tool-{index:02d}"
                name = call["function"]["name"]
                call["function"]["name"] = tool_names_by_alias.get(name, name)
                normalized_calls.append(call)
            if finish_reason is None:
                incomplete = PolicySessionError(
                    "native provider response has no completion status; request was not retried"
                )
                setattr(incomplete, "retryable", False)
                raise incomplete
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content),
            }
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            if normalized_calls:
                message["tool_calls"] = normalized_calls
            output_rejection = None
            if finish_reason == "length" and normalized_calls:
                message, output_rejection = _reject_truncated_tools(
                    message, provider_stop_reason="length")
                finish_reason = "invalid_tool_input"
            elif reasoning:
                continuation = ProviderContinuationState.create(
                    provider_protocol="openai_chat_completions",
                    model=str(body.get("model", "")),
                    native_kind=_OPENAI_CONTINUATION_KIND,
                    native_payload={"reasoning_content": "".join(reasoning)},
                    canonical_message=message,
                )
                message[PROVIDER_CONTINUATION_MESSAGE_KEY] = continuation.to_dict()
        except PolicySessionError as exc:
            setattr(exc, "response_started", bool(raw_events))
            _record_provider_failure(exc, attempts)
            if window is not None:
                record_attempt_failure(self, exc, body=body, model_call_id=model_call_id,
                    attempt=attempts, credential_index=0, next_index=None,
                    started=attempt_started, started_monotonic=attempt_mono,
                    retry_delay=0, events=raw_events, phase="parse")
            raise
        if window is not None and window.remaining() <= 0:
            error = ProviderRecoveryDeadline(raw_events)
            _record_provider_failure(error, attempts)
            raise error
        finished = time.time()
        return {
            "message": message,
            "usage": usage,
            "finish_reason": finish_reason,
            **({"output_rejection": output_rejection} if output_rejection is not None else {}),
            "raw_events": raw_events,
            "model_call_id": model_call_id,
            "started_unix_s": started_unix,
            "finished_unix_s": finished,
            "ttft_s": None if first_event_at is None else round(max(0., first_event_at - started_mono), 6),
            "attempts": attempts,
        }

    def close(self) -> None:
        self.closed = True
        if self._owns_client:
            self.client.close()


def build_native_provider(
    provider: str, *, base_url: str, api_key: str, timeout_seconds: float = 900.0,
    auth_scheme: str | None = None, continuation_replay: str = "exact_v1",
    session_affinity_id: str | None = None,
    recovery_policy: str = "legacy_v1",
    recovery_window_s: float | None = None,
    output_token_parameter: str | None = None,
    tool_strictness: str | None = None,
    reasoning_field: str | None = None,
    request_options: Mapping[str, Any] | None = None,
) -> OpenAICompatibleProvider:
    """Construct the explicit RunSpec-selected native provider."""

    if recovery_policy not in {"legacy_v1", RECOVERY_POLICY}:
        raise PolicySessionError("unsupported native provider recovery policy")
    if recovery_window_s is not None and recovery_policy == "legacy_v1":
        raise PolicySessionError("recovery_window_s requires the same-credential deadline recovery policy")
    if provider == "openai_compatible":
        if auth_scheme not in {None, "bearer"}:
            raise PolicySessionError("OpenAI-compatible providers require bearer auth")
        arguments: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "timeout_seconds": timeout_seconds,
        }
        if recovery_policy != "legacy_v1":
            arguments["recovery_policy"] = recovery_policy
        if recovery_window_s is not None:
            arguments["recovery_window_s"] = float(recovery_window_s)
        if output_token_parameter is not None:
            arguments["output_token_parameter"] = output_token_parameter
        if tool_strictness is not None:
            arguments["tool_strictness"] = tool_strictness
        if reasoning_field is not None:
            arguments["reasoning_field"] = reasoning_field
        if request_options is not None:
            arguments["request_options"] = request_options
        if session_affinity_id is not None:
            arguments["session_affinity_id"] = session_affinity_id
        return OpenAICompatibleProvider(**arguments)
    raise PolicySessionError("Only DeepSeek and local Qwen are supported")
