# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""The shared ``wait`` action on the RoboTwin sparse v3 motion-transaction route."""

from __future__ import annotations

from copy import deepcopy
import time
from typing import Any, Mapping

from specrua.ora.contracts.wait import WAIT_PHYSICS_STEPS_PER_TICK, wait_receipt_block

WAIT_CONTROLLER = "robotwin_hold_current_drive_targets"
HOLD_BACKEND = "hold_current_drive_targets"


def is_wait(payload: Mapping[str, Any]) -> bool:
    return payload.get("schema") == "ora-motion-action.v3" and payload.get("action") == "wait"


def hold_current_targets(session: Any, state: Any) -> None:
    """Step the scene ``ticks`` x 10 times without writing a target."""
    ticks = int(state.arguments["ticks"])
    environment = state.environment
    state.execution_attempted = True
    steps, terminal = 0, False
    for _ in range(ticks * WAIT_PHYSICS_STEPS_PER_TICK):
        environment.scene.step()
        steps += 1
        if session._after_physics_step(environment, action=state.action, phase="wait"):
            terminal = True
            break
    state.executed = steps > 0
    state.wait = wait_receipt_block(
        ticks_requested=ticks, physics_steps=steps, tick_unit="ten_physics_steps",
        tick_period_s=float(environment.scene.get_timestep()) * WAIT_PHYSICS_STEPS_PER_TICK,
        terminated_early=terminal and steps < ticks * WAIT_PHYSICS_STEPS_PER_TICK,
    )
    session.replay_recorder.record(
        action_sequence=session.action_sequence, action=state.action, controller=WAIT_CONTROLLER,
        arrays={}, physics_steps=steps, replayable=False,
        metadata={"reason": "hold_without_new_drive_targets", "ticks_requested": ticks},
    )
    state.replay_recorded = True


def execute_wait(session: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Admit, hold, classify and persist one wait with the session's own sparse helpers."""
    from specrua.ora.contracts import validate_runtime_action
    from .session import RoboTwinLiveError, _SparseMotionState, _atomic_json, _file_hash

    environment = session._require_environment()
    if session.is_terminal:
        raise RoboTwinLiveError("episode is already terminal")
    action = validate_runtime_action(payload)
    if not session._uses_motion_transaction_profile():
        raise RoboTwinLiveError("wait requires the motion transaction control profile")
    receipt_path = session.output_root / "receipts" / f"action-{session.action_sequence:04d}.json"
    if receipt_path.exists():
        raise RoboTwinLiveError(f"refusing to overwrite receipt: {receipt_path}")
    state = _SparseMotionState(
        action=action, receipt_path=receipt_path, started=time.time(), environment=environment,
        grip_center_profile=session._uses_grip_center_profile(), arguments=action["arguments"],
        targets={}, target_arms=(),
    )
    state.wait = None
    session._route_motion_strategy(state)
    session._begin_sparse_decision(state.environment)
    if session.operator_execution_video:
        session._capture_operator_execution_frame(action=action, phase="action_start", control_step_index=None)
    try:
        hold_current_targets(session, state)
    except Exception as exc:
        session._classify_sparse_exception(state, exc)
    session._combine_blocked_recovery_prefix(state)
    session._persist_motion_artifacts(state)
    session._settle_and_classify(state)
    record = session._compose_sparse_receipt(state)
    receipt = deepcopy(record["receipt"])
    if state.wait is not None:
        receipt["wait"] = state.wait
    if "motion_backend" in receipt:
        receipt["motion_backend"] = HOLD_BACKEND
    _atomic_json(receipt_path, receipt)
    record = {"path": record["path"], "sha256": _file_hash(receipt_path), "receipt": receipt}
    session.last_receipt = record
    return record


__all__ = ["HOLD_BACKEND", "WAIT_CONTROLLER", "execute_wait", "hold_current_targets", "is_wait"]
