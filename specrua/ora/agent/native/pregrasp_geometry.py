# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Deterministic arithmetic over the actor's current public grasp evidence."""
import copy
import json
import re

from specrua.ora.agent.tools.compute import handle
from .action_preparation import observation

EXPRESSIONS = """current = Rotation.from_quat(current_q).as_matrix()
local_approach = current.T @ np.array(current_approach)
local_closing = current.T @ np.array(current_closing)
rotations = Rotation.from_quat(candidate_q).as_matrix()
approach = rotations @ local_approach
closing = rotations @ local_closing
delta = np.array(contact) - np.array(pregrasp)
axial = np.sum(delta * approach, axis=1)
residual = np.linalg.norm(delta - axial[:,None] * approach, axis=1)
finger_axis_start = np.array(contact) + extent[0] * approach
finger_axis_end = np.array(contact) + extent[1] * approach
"""
OUTPUTS = ["approach", "closing", "delta", "residual", "finger_axis_start", "finger_axis_end"]
LIMIT = ("Derived arithmetic from current public poses and reference finger geometry, "
         "not a new measurement. Axial endpoints describe the reference centerline only, "
         "not the finger volume, current aperture, path clearance or grasp success.")


def enrich(source, wire):
    data = json.loads(source["messages"][1]["content"])
    actual = observation(wire)["current_actual"]
    effector = actual["public_robot_facts"]["end_effectors"][data["arm"]]
    manual = wire["messages"][1]
    if manual["role"] not in {"user", "system"} or not isinstance(manual.get("content"), str):
        raise ValueError("missing_current_public_geometry_manual")
    section = manual["content"].partition("## Gripper semantics\n")[2].split("\n## ", 1)[0]
    matches = re.findall(r"At reference finger qpos (\[[^\]]+\]) m, finger collision extent "
                         r"along local approach from the controlled point is (\[[^\]]+\]) mm\.", section)
    # Multiple arms may share the same reference bounds; differing bounds abstain.
    references = {(tuple(json.loads(q)), tuple(json.loads(bounds))) for q, bounds in matches}
    if len(references) != 1:
        raise ValueError("missing_or_ambiguous_public_reference_extent")
    qpos, bounds = references.pop()
    if len(bounds) != 2 or bounds[0] > bounds[1]:
        raise ValueError("invalid_reference_extent")
    candidates = data["candidates"]
    values = dict(current_q=effector["pose_xyz_xyzw"][3:],
        current_approach=effector["axes"]["approach_world"],
        current_closing=effector["axes"]["closing_world"],
        candidate_q=[c["contact_pose"]["orientation_xyzw"] for c in candidates],
        contact=[c["contact_pose"]["position_m"] for c in candidates],
        pregrasp=[c["pregrasp_pose"]["position_m"] for c in candidates],
        extent=[x / 1000 for x in bounds])
    arguments = dict(expressions=EXPRESSIONS, outputs=OUTPUTS,
        bindings=[dict(name=k, value=v, **{"from": "Current public observation, native grasp_plan or public geometry manual."})
                  for k, v in values.items()])
    result = handle(arguments)
    numbers = {item["name"]: item["value"] for item in result["outputs"]}
    if max(numbers["residual"]) > 1e-5:
        raise ValueError("native_approach_and_contact_disagree")
    for index, candidate in enumerate(candidates):
        candidate["derived_geometry"] = dict(
            approach_world=numbers["approach"][index], closing_world=numbers["closing"][index],
            pregrasp_to_contact_world_m=numbers["delta"][index],
            reference_finger_axis_endpoints_world_m=[numbers["finger_axis_start"][index], numbers["finger_axis_end"][index]],
            reference_finger_qpos_m=list(qpos), reference_axial_extent_mm=list(bounds))
    source = copy.deepcopy(source)
    data["geometry_scope"] = LIMIT
    source["messages"][1]["content"] = json.dumps(data, ensure_ascii=False)
    source["messages"][0]["content"] += "\nDerived geometry was computed from the supplied public inputs. It does not validate the physical assumptions.\n"
    return source, dict(arguments=arguments, result=result, scope=LIMIT)
