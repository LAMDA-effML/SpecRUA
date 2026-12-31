# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
# Copyright contributors to the Robot Harness Runtime project.
"""Classify stream interruption and distinguish partial content from completed replies."""

from __future__ import annotations

import json
from typing import Mapping
from urllib.parse import urlsplit

from specrua.ora.agent.contracts import PolicySessionError


STREAM_BREAK_RETRIES = 3


# Only a recognized interrupted local stream can make HTTP 408 retryable.
GATEWAY_UPSTREAM_STREAM_BREAK = "stream disconnected before completion"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def gateway_upstream_stream_break(status: int, detail: str, base_url: str) -> bool:
    """Recognize a local HTTP 408 only when error.message reports a broken stream."""

    if status != 408 or urlsplit(base_url).hostname not in _LOOPBACK_HOSTS:
        return False
    try:
        error = json.loads(detail).get("error")
    except (ValueError, AttributeError, RecursionError):
        return False
    message = error.get("message") if isinstance(error, Mapping) else None
    return isinstance(message, str) and GATEWAY_UPSTREAM_STREAM_BREAK in message


def http_status_failure(status: int, detail: str, *, base_url: str) -> PolicySessionError:
    """Classify HTTP errors for retries of the same request.

    HTTP 429 and 5xx are transient. A recognized local stream interruption
    also counts against the stream retry limit.
    """

    failure = PolicySessionError(f"native provider HTTP {status}: {detail}".strip())
    failure.http_status = status
    failure.upstream_stream_break = gateway_upstream_stream_break(status, detail, base_url)
    failure.retryable = status == 429 or 500 <= status < 600 or failure.upstream_stream_break
    return failure


def is_stream_break(exc: BaseException) -> bool:
    """Count partial responses and explicitly reported stream interruptions."""

    return bool(getattr(exc, "response_started", False) or getattr(exc, "partial_events", None)
                or getattr(exc, "upstream_stream_break", False) is True)


def stream_failure_after_content(cause: BaseException) -> PolicySessionError:
    """Carry a broken stream's verdict past the wrapper that reports it.

    ``transient_transport`` would have admitted the bare fault -- a
    ``RemoteProtocolError`` is an ``httpx.TransportError`` -- but it inspects
    the exception it is handed, and the wrapper is not one. So the wrapper has
    to carry the verdict rather than replace it.

    Asking again is sound because nothing was committed. The partial events are
    scanned for credentials and recorded as transport evidence; they never
    reach the policy, so a second answer replaces nothing. The sibling path in
    ``recovery.py`` already retries a transport worker that died mid-response
    with its partials attached, and this is the same fault one layer down.

    A stream the adapter itself rejected -- malformed framing, an announced
    event without its payload, non-object JSON -- stays fatal. That is not a
    transport fault, and asking the same question again would get the same
    malformed answer.
    """

    from .recovery import transient_transport

    retryable = transient_transport(cause)
    # The text is fixed before the retry decision, so it names the class, not
    # an outcome: the terminal attempt of an exhausted budget raises it too.
    failure = PolicySessionError(
        "native provider stream failed after response content; "
        + ("retryable transport fault" if retryable else "not retried")
    )
    setattr(failure, "retryable", retryable)
    setattr(failure, "response_started", True)
    return failure


__all__ = [
    "GATEWAY_UPSTREAM_STREAM_BREAK", "STREAM_BREAK_RETRIES", "gateway_upstream_stream_break",
    "http_status_failure", "is_stream_break", "stream_failure_after_content",
]
