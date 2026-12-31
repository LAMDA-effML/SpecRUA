# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Independent checks for a conditional placement using only the Actor's public evidence."""
import math
import re

import numpy as np

from specrua.ora.agent.tools.grounding_preview import VALID_DEPTH_M, _world_points
from specrua.ora.agent.tools.overhead_view import _matrix
from .robotwin_placement_geometry import appearance, clipped, words

def color_conflict(label, rgb):
    """Veto contradictory solid colors, not secondary details such as a red lid."""
    match = re.match(r"^(red|green|blue|yellow) (block|cube|bottle|mat)\b", label, re.I)
    if not match:
        return False
    r, g, b = rgb
    if match[1].lower() == "yellow":
        return min(r, g) < 1.25 * b or min(r, g) < .6 * max(r, g)
    i = ["red", "green", "blue"].index(match[1].lower())
    return max(rgb) >= 60 and rgb[i] < .8 * max(rgb)


def phase(info):
    """A contradiction invalidates a role. An unsuitable phase only disables the geometry."""
    query, destination, task = info["query"], info["destination"], info["task"].lower()
    conflict = "placement_source_color_conflict" if query and color_conflict(query, info["prior_rgb"]) else None
    color = re.match(r"^(red|green|blue|yellow) ([a-z]+)\b", query)
    if color:
        named = re.findall(r"\b(red|green|blue|yellow) " + re.escape(color[2]) + r"\b", task)
        if named and color[1] not in named:
            conflict = conflict or "placement_task_color_conflict"
    if conflict:
        info.update(held_unconfirmed=True, held_reason=conflict)
    if (info["relation"] == "on" and "stack" in task and words(query)[-1:] == words(destination)[-1:]
            and not re.search(r"\b(on|onto|above|atop|under|below|bottom|first)\b", task)):
        raise ValueError("placement_stack_order_unspecified")
    if destination in {"stack", "table", "floor", "ground", "surface"} or re.search(r"\b(hang|insert)\b", task):
        return "no_explicit_translation_target"
    if re.search(r"\b(re-?level|re-?grasp|re-?grip|put (?:it )?back|set (?:it )?back)\b", info.get("rationale") or "", re.I):
        return "intermediate_recovery"
    lift = info.get("lift_probe") or {}
    a, b = lift.get("jaw_before_lift_m"), lift.get("jaw_after_lift_m")
    if a is not None and b is not None and a - b > .015 and b < .6 * a:
        return "jaw_collapsed_during_lift"
    return None


def chroma_match(rgb, info, candidate, gap, ratio):
    prior = info["prior_rgb"]
    a, b = np.sum(prior), np.sum(rgb)
    return (candidate["backend_score"] >= .55 and gap <= .035 and .65 <= ratio <= 1.55
            and min(a, b) >= 80 and .55 <= b/a <= 1.65
            and np.max(np.abs(prior/a - rgb/b)) <= .05
            and math.dist(candidate["localization"]["center_xyz_m"], info["prior_center"]) >= .012)


def duplicate(frame, runtime, read, a, b):
    first, second = a["localization"], b["localization"]
    if math.dist(first["center_xyz_m"], second["center_xyz_m"]) > .008:
        return False
    scales = [math.dist(x["aabb_min_xyz_m"], x["aabb_max_xyz_m"]) for x in (first, second)]
    if min(scales) < .8 * max(scales):
        return False
    x, y = [frame.target_mask(runtime, dict(read, candidates=[c])) for c in (a, b)]
    return np.count_nonzero(x & y) >= .75 * np.count_nonzero(x | y)


class ReceiverUnresolved(ValueError):
    """A healthy measurement did not resolve the support."""


def select_receiver(frame, runtime, reads, moving, alternatives, info):
    """Compare independent instances, excluding only the actual held mask."""
    held = frame.target_mask(runtime, dict(reads[0], candidates=[moving])) if moving else None
    viable = []
    for c in sorted(alternatives, key=lambda v: -v["backend_score"]):
        loc = c["localization"]
        mask = frame.target_mask(runtime, dict(reads[1], candidates=[c]))
        if moving is None and math.dist(loc["center_xyz_m"], info["tcp"]) < .05:
            continue
        if (held is not None and np.count_nonzero(mask & held) >= .65 * min(mask.sum(), held.sum())
                and math.dist(loc["center_xyz_m"], moving["localization"]["center_xyz_m"]) < .03):
            continue
        if any(duplicate(frame, runtime, reads[1], c, other) for other in viable):
            continue
        viable.append(c)
    prior = info["prior_receiver_center"]
    if prior is not None:
        viable = [c for c in viable if math.dist(c["localization"]["center_xyz_m"], prior) <= .04]
    if not viable:
        raise ReceiverUnresolved("destination_no_distinct_match")
    choice = viable[0]
    best = choice["backend_score"]
    if len(viable) > 1:
        other = viable[1]["backend_score"]
        if (best < .50 or best - other < .30 or best < 1.6 * other or
                re.search(r"\b(left|right|first|second|other|nearest|farthest)\b", info["destination"])):
            if not best >= .50:
                raise ReceiverUnresolved("destination_competing_instances")
            reason = "destination_competing_instances"
        else:
            reason = "score_separation"
    else:
        # A past-frame center narrows the search but cannot certify a weak fresh mask.
        if best < .50 and (prior is None or best < .10):
            raise ReceiverUnresolved("destination_weak_without_confirmation")
        reason = "prior_center" if prior is not None else "distinct_instance"
    if not choice["backend_score"] >= .50:
        raise ReceiverUnresolved("receiver_below_packet_threshold")
    rgb, _ = appearance(frame, runtime, reads[1], choice)
    if color_conflict(info["destination"], rgb):
        raise ValueError("destination_color_conflict")
    if reason == "destination_competing_instances":
        return viable, reason
    return [choice], ("relocalized" if reads[1].get("transfer") else reason)


def packet_candidates(frame, runtime, read, choices, moving, info):
    """Keep at most two independent masks on the same current camera."""
    from .robotwin_measurement import touches_edge

    anchor = moving["localization"]["center_xyz_m"] if moving else info["tcp"]
    selected = []
    for index, c in enumerate(choices):
        # A rejected leader cannot make its runner-up a unique receiver.
        if index and not selected:
            break
        loc = c["localization"]
        center = loc["center_xyz_m"]
        if (not c["backend_score"] >= (.35 if index else .50) or clipped(read, c)
                or not loc["inlier_point_count"] >= 24 or not loc["primary_component_fraction"] >= .65
                or not math.dist(center, anchor) >= .05):
            continue
        mask = frame.target_mask(runtime, dict(read, candidates=[c]))
        if touches_edge(mask) or (selected and (
                math.dist(center, selected[0]["localization"]["center_xyz_m"]) < .04
                or np.array_equal(mask, selected[0]["mask"]))):
            continue
        if index:
            rgb, _ = appearance(frame, runtime, read, c)
            if color_conflict(info["destination"], rgb):
                continue
        selected.append(dict(c, mask=mask, label=f"[{len(selected)}]"))
        if len(selected) == 2:
            break
    if not selected:
        raise ReceiverUnresolved("unreliable_receiver")
    return selected


def partial_reason(info, held_read, moving, receiver, witness, state, *, local=False):
    if clipped(held_read, moving):
        return "held_mask_clipped"
    if re.search(r"\b(?:angled|inclined|slanted|rack|phonestand|holder)\b", info["destination"]):
        return "nonplanar_support"
    loc = moving["localization"]
    if not witness and loc["primary_component_fraction"] < (.65 if local else .75):
        return "fragmented_held_mask"
    if info["relation"] in ("on", "inside"):
        # A lift and a changed visible face can move the apparent center substantially.
        # Skip the derived pose if the disagreement is large relative to the support.
        translation = (info.get("lift_probe") or {}).get("measured_tcp_translation_m")
        if translation and info.get("source_midpoint") is not None:
            predicted = np.add(info["source_midpoint"], translation)
        elif info.get("local_offset") is not None:
            pose = _matrix(state["proprioception"]["end_effectors"][info["arm"]]["pose_xyz_xyzw"])
            predicted = pose[:3, 3] + info["local_offset"] @ pose[:3, :3].T
        else:
            return None
        center = midpoint(loc)
        target = receiver["localization"]
        widths = np.subtract(target["aabb_max_xyz_m"], target["aabb_min_xyz_m"])
        error = math.dist(center[:2], predicted[:2])
        if (error > .025 or (moving["backend_score"] < .10 and error > .012)
                or any(abs(center[i] - predicted[i]) > max(.015, .35 * widths[i]) for i in (0, 1))):
            return "uncertain_held_offset"
    return None


def midpoint(loc):
    return (np.asarray(loc["aabb_min_xyz_m"]) + loc["aabb_max_xyz_m"]) / 2


def corroborate_surface(runtime, snapshot, frame, read, info):
    """Recover split depth components only with independent, co-located wrist RGB-D support."""
    lift = info.get("lift_probe") or {}
    motion = lift.get("measured_tcp_translation_m")
    old, new = lift.get("jaw_before_lift_m"), lift.get("jaw_after_lift_m")
    size, color = info["prior_size"], np.asarray(info["prior_rgb"], dtype=float)
    camera = info["arm"] + "_camera"
    mount = snapshot[2]["cameras"].get(camera, {})
    if (not motion or old is None or new is None or min(old, new) < .008 or abs(old - new) > .004
            or not .015 <= motion[2] <= .10 or size > .15 or color.sum() < 80 or color.max() < .8 * color.sum()
            or mount.get("mount") != info["arm"] + "_wrist" or mount.get("calibration_dynamic") is not True):
        return None
    from scipy.spatial import cKDTree

    predicted = np.add(info["prior_center"], motion)
    chroma = color / color.sum()

    def points(view, mask):
        y, x = np.nonzero(mask & np.isfinite(view.depth) & (view.depth > VALID_DEPTH_M[0]) & (view.depth < VALID_DEPTH_M[1]))
        rgb = view.rgb[y, x].astype(float)
        total = rgb.sum(axis=1)
        same = (total >= 70) & (np.max(np.abs(rgb / np.maximum(total[:, None], 1) - chroma), axis=1) <= .09)
        xyz = _world_points(view.depth, y[same], x[same], view.intrinsic, view.camera_to_world)
        return xyz[np.linalg.norm(xyz - predicted, axis=1) <= .85 * size]

    matches = []
    for candidate in read["candidates"]:
        if candidate["backend_score"] < .55 or clipped(read, candidate):
            continue
        loc = candidate["localization"]
        if loc.get("status") != "localized" or loc.get("frame") != "world":
            continue
        mask = frame.target_mask(runtime, dict(read, candidates=[candidate]))
        xyz = points(frame, mask)
        if len(xyz) >= max(40, .4 * mask.sum()):
            matches.append((candidate, xyz))
    if len(matches) != 1:
        return None
    candidate, main = matches[0]
    wrist = type(frame).read(runtime, snapshot, camera, fixed_only=False)
    extra = points(wrist, np.ones_like(wrist.depth, dtype=bool))
    if len(extra) < 40:
        return None
    near = cKDTree(extra).query(main, workers=1)[0] <= .008
    if near.sum() < max(24, .25 * len(main)):
        return None
    # The moving camera only corroborates. All placement coordinates remain in the fixed view.
    lo, hi = np.percentile(main, [2, 98], axis=0)
    center = (lo + hi) / 2
    ratio = float(np.linalg.norm(hi - lo) / size)
    gap = np.linalg.norm(np.maximum(0, np.maximum(lo - info["tcp"], info["tcp"] - hi)))
    if (gap > .035 or not .65 <= ratio <= 1.5 or (hi-lo).min() < .25*size
            or np.linalg.norm(center[:2] - predicted[:2]) > .25*size
            or any(math.dist(center, peer) <= .012 for peer in info["prior_peers"])):
        return None
    loc = dict(candidate["localization"], center_xyz_m=center.tolist(), aabb_min_xyz_m=lo.tolist(),
               aabb_max_xyz_m=hi.tolist(), extent_xyz_m=(hi-lo).tolist())
    proof = dict(camera=camera, fixed_points=len(main), wrist_points=len(extra), near_points=int(near.sum()),
                 visible_bounds_m=[lo.tolist(), hi.tolist()])
    return dict(candidate, localization=loc), proof, ratio
