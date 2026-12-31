# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Typed failures of target references, the artifact store and model services.

These ValueError subclasses distinguish bad arguments, storage failures and
service errors. The target_refusals and service_refusals modules map them
to policy error codes.
"""

from __future__ import annotations

from typing import Any


class TargetRefMalformed(ValueError):
    """The value is not a ``target-`` reference at all."""


class TargetRefUnknown(ValueError):
    """A well-formed reference that no segmented target in this run carries."""


class ArtifactIntegrityError(ValueError):
    """A Harness-written artifact is missing, malformed or outside its root."""

    code = "artifact_integrity_fault"


class ArtifactHashMismatch(ArtifactIntegrityError):
    """A Harness-written artifact no longer matches its recorded hash."""

    code = "artifact_hash_mismatch"


class TargetInsufficient(ValueError):
    """The target's own pixels or depth cannot support the requested proposal.

    Deterministic for one ``target_ref``: the same reference on the same
    observation fails the same way, so only a different reference can succeed.
    """


#: ``transient``: the service did not answer (connection, timeout, 5xx).
#: ``permanent``: it answered as a different or misconfigured service (instance,
#: model or adapter identity drift, a malformed or unready health record); no
#: later call in this episode can match the bound identity again.
#: ``request``: it refused the request content with a 4xx status.
SERVICE_FAILURES = ("transient", "permanent", "request")


class ModelServiceError(ValueError):
    """One model-service call failed, with the class of failure and its detail."""

    def __init__(
        self, message: str, *, service: str, failure: str,
        status: int | None = None, detail: Any = None,
    ) -> None:
        if failure not in SERVICE_FAILURES:
            raise ValueError(f"unknown model-service failure class: {failure}")
        super().__init__(message)
        self.service = service
        self.failure = failure
        self.status = status
        self.detail = detail


def service_identity_drift(message: str, *, service: str) -> ModelServiceError:
    """A bound service answered with another identity or an unready health record."""

    return ModelServiceError(message, service=service, failure="permanent")


def http_failure(exc: Exception, *, service: str, what: str) -> ModelServiceError:
    """Classify one httpx failure, keeping the service's own ``detail`` text.

    The HTTP status line omits details such as the refused field in a 422 body.
    """

    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    detail = None
    if response is not None:
        try:
            body = response.json()
        except Exception:  # noqa: BLE001 - any undecodable body keeps detail None
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
    failure = (
        "request" if isinstance(status, int) and 400 <= status < 500 else "transient"
    )
    text = f"{service} {what} failed"
    if isinstance(status, int):
        text += f" with HTTP {status}"
    if detail is not None:
        text += f": {detail}"
    elif not isinstance(status, int):
        text += f": {type(exc).__name__}"
    return ModelServiceError(
        text, service=service, failure=failure,
        status=status if isinstance(status, int) else None, detail=detail,
    )


__all__ = [
    "ArtifactHashMismatch", "ArtifactIntegrityError", "ModelServiceError",
    "SERVICE_FAILURES", "TargetInsufficient", "TargetRefMalformed",
    "TargetRefUnknown", "http_failure", "service_identity_drift",
]
