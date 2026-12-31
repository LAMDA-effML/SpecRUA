# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Classify one dispatched stage action: did it do what it was sent to do?

Closed-skill sequences (``action_executor._execute_skill_sequence``) classify
every stage through here, so one rule decides what an arrival is.
"""

from __future__ import annotations

from typing import Any, Mapping

from specrua.ora.contracts import TARGET_STATE_ACTION_SCHEMA

from .action_executor import _ARRIVAL_CHECKED_ACTIONS, _motion_reached, _record


def classify_stage_action(
    record: dict[str, Any], stage_action: Mapping[str, Any], stage_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Record pose arrival and gripper execution status."""

    pose_stage = stage_action["action"] in _ARRIVAL_CHECKED_ACTIONS or (
        stage_action["schema"] == TARGET_STATE_ACTION_SCHEMA
        and "pose" in stage_action["arguments"]
    )
    if pose_stage:
        reached, residual = _motion_reached(stage_receipt)
        record["pose_residual"] = residual
        record["measurements"].extend([{"quantity": "endpoint_residual", "value": residual}])
        if not reached:
            record["status"] = "not_reached"
            record["reason"] = str(
                residual.get("reason") or "endpoint_residual_exceeded"
            )
    elif stage_action["action"] == "set_gripper":
        execution = _record(stage_receipt)
        if "execution_status" in execution and execution["execution_status"] != "executed":
            record.update(status="unavailable", reason=str(
                execution.get("failure_code") or execution["execution_status"]
            ))
    return record
