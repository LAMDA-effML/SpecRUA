# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Start local perception services and check their readiness."""

from __future__ import annotations

import errno
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


SERVICE_START_TIMEOUT_S = 900


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def _identity_state(record: Mapping[str, Any]) -> str:
    from specrua.ora.agent.model_services.process import service_process_identity_state

    return service_process_identity_state(record)


def _record(state: Path, name: str) -> dict[str, Any] | None:
    try:
        record = json.loads((state / f"{name}.json").read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _unowned(name: str, url: str, record: dict[str, Any] | None, pid: Any = None) -> tuple[str, str] | None:
    """``(kind, text)`` when the service holding ``url`` is not usable as this checkout's, else ``None``.

    ``kind`` is ``foreign`` (no matching record: on a shared host, another
    user's services) or ``uninspectable``: this checkout recorded the live PID,
    but it was started from another container or user namespace, so its
    identity cannot be confirmed from here.
    """
    from specrua.ora.agent.model_services.process import IDENTITY_MATCHES, IDENTITY_UNINSPECTABLE, uninspectable_message

    if record is not None and (pid is None or record.get("pid") == pid):
        state = _identity_state(record)
        if state == IDENTITY_MATCHES:
            return None
        if state == IDENTITY_UNINSPECTABLE:
            return "uninspectable", (f"{name} at {url} was started by this checkout's model-services, not by "
                                     f"another user: {uninspectable_message(record)}")
    return "foreign", f"{name} at {url}"


def foreign_listeners(state: Path, health: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Ready listeners this checkout's ``model-services`` did not start, or cannot confirm it started."""
    from specrua.ora.agent.model_services.operator import endpoints

    urls = endpoints()
    found = (_unowned(name, urls[name], _record(state, name), item.get("health", {}).get("pid"))
             for name, item in health.items())
    return [item for item in found if item]


FOREIGN_SERVICES_HINT = ("answers but was not started from this checkout (another user's services?); set free "
                         "ports with B2_SAM_PORT / B2_GRASP_PORT in .env, or stop them")


def refusal(unowned: Sequence[tuple[str, str]]) -> str:
    """One refusal for ``foreign_listeners``-style entries; the free-ports remedy is named once."""
    foreign = [text for kind, text in unowned if kind == "foreign"]
    parts = [text for kind, text in unowned if kind != "foreign"]
    if foreign:
        parts.insert(0, f"{', '.join(foreign)} {FOREIGN_SERVICES_HINT}")
    elif parts:
        parts.append("or set free ports with B2_SAM_PORT / B2_GRASP_PORT in .env")
    return "; ".join(parts)


def _port_in_use(port: int) -> bool:
    from specrua.ora.agent.model_services.operator import check_port

    try:
        check_port(port)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return True
        raise
    return False


def check_service_ports() -> None:
    """Refuse, before any qualification, service ports another process holds.

    ``ensure_services`` runs after the one-time qualification, which can take
    most of an hour; on a shared host the default ports may belong to another
    user. A ready listener must be this checkout's (``foreign_listeners``); an
    occupied port that does not answer yet must belong to a live service this
    checkout started. Read-only: nothing is started or stopped.
    """
    from specrua.ora.agent.model_services import operator
    from .model_services_cli import state_directory

    state = state_directory(None)
    health = operator.health()
    ready = {name: item for name, item in health.items() if item.get("ready") is True}
    foreign = foreign_listeners(state, ready)
    urls = operator.endpoints()
    for name in health:
        if name in ready or not _port_in_use(int(urls[name].rsplit(":", 1)[1])):
            continue
        found = _unowned(name, urls[name], _record(state, name))
        if found:
            foreign.append(found)
    if foreign:
        raise RuntimeError(refusal(foreign))


def _startup_error(name: str, item: Mapping[str, Any], state: Path) -> RuntimeError:
    log = Path(item.get("log") or state)
    message = f"{name} (pid {item['pid']}) exited during startup"
    # Only surface known validation failures, never arbitrary child output.
    if item["status"] == "starting":
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                tail = stream.read(4096).decode(errors="replace")
            for reason in ("model source has tracked modifications", "model source revision drift",
                           "model source is not a readable Git checkout", "model artifact hash drift",
                           "required model artifact is unavailable"):
                if f"RuntimeError: {reason}:" in tail:
                    message += f" ({reason})"
                    break
        except OSError:
            pass
    return RuntimeError(f"{message}. See {log}")


def ensure_services(*, stream=None, timeout_s: float = SERVICE_START_TIMEOUT_S, poll_s: float = 5.0) -> Path:
    """Ready SAM3/Contact-GraspNet services and a readiness report for them; return the report."""
    from specrua.ora.agent.model_services import operator
    from specrua.ora.agent.model_services.process import process_alive
    from . import paths
    from .model_services_cli import state_directory

    output = stream or sys.stderr
    state = state_directory(None)
    health = operator.health()
    if not all(item.get("ready") is True for item in health.values()):
        print("Starting the SAM3 and Contact-GraspNet services (~3 min, SAM3 warmup ~70 s) ...",
              file=output, flush=True)
        try:
            started = operator.lifecycle("start", root=paths.PROJECT_ROOT, state=state)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            urls = ", ".join(operator.endpoints().values())
            raise RuntimeError(f"another process already listens on {urls} (another user's services?); set free "
                               "ports with B2_SAM_PORT / B2_GRASP_PORT in .env and rerun") from exc
        logs = [item["log"] for item in started.values() if item.get("log")]
        begin = time.monotonic()
        while True:
            health = operator.health()
            for name, item in started.items():
                if not process_alive(item["pid"]):
                    raise _startup_error(name, item, state)
            if all(item.get("ready") is True for item in health.values()):
                break
            elapsed = time.monotonic() - begin
            if elapsed > timeout_s:
                raise RuntimeError(f"services not ready after {_clock(elapsed)}; see {', '.join(logs) or state}")
            waiting = ", ".join(name for name, item in health.items() if item.get("ready") is not True)
            print(f"  waiting for {waiting}: {_clock(elapsed)} elapsed", file=output, flush=True)
            time.sleep(poll_s)
    foreign = foreign_listeners(state, health)
    if foreign:
        # A health check alone would bind another tenant's services to this run.
        raise RuntimeError(refusal(foreign))
    directory = state / "qualification"
    report = operator.qualify(directory)
    print(f"Services ready; readiness report {report}", file=output, flush=True)
    return report
