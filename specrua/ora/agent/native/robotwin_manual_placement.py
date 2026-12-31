# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Track a single manual close through an optional settle and one verified lift."""
import math
import time

import numpy as np

from specrua.ora.agent.tools.overhead_view import _matrix

from .after_work_live import _placement_window
from .placement_transfer import Frame, fixed_camera
from .robotwin_placement_geometry import MEASUREMENT_ERRORS, placement_relation, select_state
from .robotwin_placement_roles import deliver, phrase, resolve, start
from .robotwin_skill_draft import public_results
from .tool_arguments import _arguments


def effector(state, arm):
    return state["proprioception"]["end_effectors"][arm]


def binding(reads, requested, tcp, arm):
    """Without an explicit reference, require one spatially distinct object at the fingers."""
    matches = []
    for name, body in reversed(reads):
        if name not in ("vision_ground", "vision_segment"):
            continue
        for candidate in body.get("candidates", ()):
            ref = candidate.get("target_ref")
            loc = candidate.get("localization") or {}
            if (not ref or loc.get("frame") != "world"
                    or loc.get("status") != "localized" or not loc.get("aabb_min_xyz_m")):
                continue
            lo, hi = np.asarray(loc["aabb_min_xyz_m"]), np.asarray(loc["aabb_max_xyz_m"])
            gap = np.linalg.norm(np.maximum(np.maximum(lo - tcp, tcp - hi), 0))
            if gap <= .045 and np.all(lo <= hi):
                matches.append((body, candidate, loc["center_xyz_m"]))
    if not matches:
        return None, None
    if requested:
        matches = [m for m in matches if m[1]["target_ref"] == requested]
    else:
        # The last same-arm plan may distinguish several overlapping public masks.
        plan = next((b for n, b in reversed(reads) if n == "grasp_plan" and b.get("success") is True
                     and b.get("arm") == arm and b.get("candidates")), None)
        if plan:
            planned = [m for m in matches if m[1]["target_ref"] == plan.get("target_ref")
                       and m[0]["observation_id"] == plan.get("observation_id")]
            if planned:
                matches = planned
    if not matches or any(math.dist(row[2], matches[0][2]) > .025 for row in matches[1:]):
        raise ValueError("manual_target_missing_or_ambiguous")
    return matches[0][:2]


def prepare_manual(workers, session, turn, args):
    targets = args.get("targets") or {}
    if len(targets) != 1:
        return None
    arm, command = next(iter(targets.items()))
    if arm not in ("left", "right") or command != "close":
        return None
    state, _, runtime = select_state(session.gateway.runtime, turn.step)
    hand = effector(state, arm)
    if (state["observation"]["id"] != turn.current_observation_id or state["task_instruction"] != session.bound_task_instruction
            or hand["gripper_command_target"] == "close" or not hand["gripper_opening_m"] > .003):
        return None
    pose = _matrix(hand["pose_xyz_xyzw"])
    reads = list(public_results(session.messages))
    body, target = binding(reads, args.get("target_ref"), pose[:3, 3], arm)
    if body is None:
        # No speculative query or worker until the same arm actually lifts.
        manual = ManualGrasp(session, turn, arm, hand, pose, None, None, None)
        return dict(manual=manual, held_unconfirmed=True, job=None, action_id=session.last_action_id,
                    target_ref=None, camera=None, observation_id=turn.current_observation_id)
    oid = body["observation_id"]
    # A skill can consume several simulation frames. Observation numbers are not policy steps.
    source_step = next((obs["step"] for msg in reversed(session.messages)
                        if (obs := msg.get("_observation")) and obs.get("observation_id") == oid), None)
    if type(source_step) is not int or not 0 <= source_step <= turn.step:
        raise ValueError("manual_target_source_unknown")
    _, source, _ = select_state(runtime, source_step)
    frame = Frame.read(runtime, source, body["camera"], fixed_only=False)
    points, colors = frame.points(runtime, dict(body, candidates=[target]))
    if not np.min(np.linalg.norm(points - pose[:3, 3], axis=1)) <= .05:
        raise ValueError("manual_target_outside_gripper")
    manual = ManualGrasp(session, turn, arm, hand, pose, points, colors, target["localization"]["center_xyz_m"])
    # Only the source frame can supply aliases for this mask.
    reads = [(name, b) for name, b in reads if b.get("observation_id") == oid]
    return start(workers, session, turn, reads, body, target, arm, None, manual=manual)


class ManualGrasp:
    def __init__(self, session, turn, arm, hand, pose, points, colors, center):
        self.arm, self.pose, self.center = arm, pose, center
        self.initial_opening = hand["gripper_opening_m"]
        self.points, self.colors = points, colors
        self.task = session.bound_task_instruction
        self.waited = False
        self.closed_pose = None
        self.opening = None
        self.started = time.monotonic()
        self.motion_s = {}
        self.decision_s = 0.
        self.bind(session, turn, "set_gripper")

    @property
    def deadline(self):
        return self.started + self.decision_s + sum(self.motion_s.values())

    def bind(self, session, turn, action):
        self.action = action
        self.action_id = session.last_action_id
        self.observation_id = turn.current_observation_id
        self.next_step = turn.step + 1
        self.bridge = None

    def follow(self, session, turn, reply):
        if (not self.bridge or self.next_step != turn.step or self.task != session.bound_task_instruction
                or self.bridge[0] != turn.current_observation_id or not reply or len(reply.calls) != 1):
            return False
        name, args = _arguments(reply.calls[0])
        if name != session.last_action_public_name:
            return False
        if name == "wait_ticks" and not self.waited:
            action = "wait"
            self.waited = True
        elif name in ("move_pose", "move_to") and list(args.get("targets") or {}) == [self.arm]:
            action = "move_pose"
        else:
            return False
        # Count the Actor decision between consecutive physical actions once.
        self.decision_s += max(0., time.monotonic() - self.bridge[1])
        self.bind(session, turn, action)
        return True

    def check_transition(self, session, turn, *, min_lift=.02):
        state, snapshot, runtime = select_state(session.gateway.runtime, turn.step)
        action = state.get("previous_public_action") or {}
        raw = state.get("previous_execution_receipt") or {}
        receipt = raw.get("receipt", raw)
        moving = self.action == "move_pose"
        if (turn.step != self.next_step or state["task_instruction"] != self.task
                or self.task != session.bound_task_instruction or self.bridge
                or self.observation_id == turn.current_observation_id
                or state["observation"]["id"] != turn.current_observation_id
                or action.get("observation_id") != self.observation_id
                or not self.action_id or session.last_action_id != self.action_id
                or action.get("action_id") != self.action_id or receipt.get("action_id") != self.action_id
                or action.get("action") != self.action or receipt.get("action") != self.action
                or receipt.get("consumed") is not True or receipt.get("failure_code")
                or receipt.get("execution_status") != ("reached" if moving else "executed")
                or receipt.get("target_arms") != ([] if self.action == "wait" else [self.arm])):
            raise ValueError("manual_transition_mismatch")
        targets = action["arguments"].get("targets", {})
        if self.action == "set_gripper" and targets != {self.arm: "close"}:
            raise ValueError("manual_close_mismatch")
        hand = effector(state, self.arm)
        pose, opening = _matrix(hand["pose_xyz_xyzw"]), hand["gripper_opening_m"]
        if (not np.isfinite(pose).all() or hand["gripper_command_target"] != "close"
                or not .003 < opening < self.initial_opening - .002
                or (self.opening is not None and abs(self.opening - opening) > .012)):
            raise ValueError("manual_empty_or_changed_grip")
        if moving:
            z = self.closed_pose[2, 3]
            if (list(targets) != [self.arm] or targets[self.arm]["position_m"][2] < z + min_lift
                    or pose[2, 3] < z + min_lift):
                raise ValueError("manual_not_a_lift")
        else:
            if np.linalg.norm(pose[:3, 3] - self.pose[:3, 3]) > .015:
                raise ValueError("manual_gripper_drift")
            if self.action == "set_gripper":
                self.closed_pose, self.opening = pose, opening
        # Charge physical time for each bound root action, never its raw simulation wall time.
        self.motion_s[self.action] = _placement_window(session, time.monotonic(), 0.)["delta_sim_time_s"]
        return pose, snapshot, runtime

    def verify_motion(self, pose, snapshot, runtime, source_camera):
        """Compare the same public target surface under moving and stationary hypotheses."""
        cameras = snapshot[2]["cameras"]
        fixed = [name for name in ("head_camera", "front_camera")
                 if name in cameras and fixed_camera(name, cameras[name])]
        if not fixed:
            raise ValueError("no_current_fixed_camera")
        if self.points is None:
            return fixed[0], None, None, None
        carried = (self.points - self.pose[:3, 3]) @ self.pose[:3, :3] @ pose[:3, :3].T + pose[:3, 3]
        # A wrist view has a fresh calibration. It can corroborate identity, never supply placement coordinates.
        views = fixed + ([source_camera] if source_camera in cameras and source_camera not in fixed else [])
        for camera in views:
            frame = Frame.read(runtime, snapshot, camera, fixed_only=camera in fixed)
            moving = frame.agreement(carried, self.colors, .018)
            stationary = frame.agreement(self.points, self.colors, .018)
            if moving >= .15 and moving - stationary >= .08 and moving * len(carried) >= 12:
                return camera if camera in fixed else fixed[0], camera, moving, stationary
        return fixed[0], None, None, None

    def advance(self, workers, session, turn, record):
        try:
            pose, snapshot, runtime = self.check_transition(session, turn, min_lift=.015)
            if self.action != "move_pose":
                self.bridge = turn.current_observation_id, time.monotonic()
                workers.placement = record
                workers._event(session, turn, "robotwin_manual_placement_pending", action_id=self.action_id,
                               close_action_id=record["action_id"], arm=self.arm, target_ref=record["target_ref"])
                return None
            camera, view, moving_score, static_score = self.verify_motion(
                pose, snapshot, runtime, record["camera"])
        except MEASUREMENT_ERRORS:
            workers.drop(record)
            raise
        job = record["job"]
        event = "robotwin_manual_placement_verified" if view else "robotwin_manual_target_motion_unconfirmed"
        workers._event(session, turn, event, close_action_id=record["action_id"],
                       lift_action_id=self.action_id, arm=self.arm, target_ref=record["target_ref"],
                       worker_call_id=job["prepared"][3] if job else None, motion_s=self.motion_s,
                       decision_s=self.decision_s, window_s=self.deadline - self.started,
                       moving_agreement=moving_score, stationary_agreement=static_score, motion_camera=view)
        if record.get("held_unconfirmed"):
            from .robotwin_placement_evidence import phase
            relation, destination = placement_relation(self.task)
            dest = phrase(destination)
            if not dest or "or" in dest.split():
                raise ValueError("no_unambiguous_placement")
            info = dict(original_ref=None, arm=self.arm, camera=camera, query="", task=self.task,
                        relation=relation, destination=dest, prior_receiver_center=None,
                        tcp=pose[:3, 3].tolist(), observation=turn.current_observation_id, step=turn.step,
                        receiver_packet=True, held_unconfirmed=True, held_reason="manual_target_missing")
            info["geometry_skip"] = phase(info)
            return info
        result = workers.result(session, turn, job, deadline=self.deadline)
        roles = resolve(record, result)
        if not roles:
            raise ValueError("no_unambiguous_placement")
        moving, relation, dest, _ = roles
        size = np.linalg.norm(np.percentile(self.points, 95, axis=0) - np.percentile(self.points, 5, axis=0))
        if not math.isfinite(size) or size <= .003:
            raise ValueError("insufficient_visible_scale")
        info = dict(original_ref=record["target_ref"], candidate_id=None, arm=self.arm, camera=camera,
                    query=moving, destination=dest, relation=relation,
                    prior_rgb=np.median(self.colors, axis=0), prior_size=float(size), prior_center=self.center,
                    prior_peers=[], prior_receiver_center=None,
                    tcp=pose[:3, 3].tolist(), observation=turn.current_observation_id, step=turn.step, task=self.task)
        if not view:
            info["held_unconfirmed"] = True
        record["verification"] = dict(lift_action_id=self.action_id, lift_m=float(pose[2, 3] - self.closed_pose[2, 3]),
                                      moving_agreement=moving_score, stationary_agreement=static_score,
                                      motion_camera=view, camera=camera)
        return deliver(session, record, info, roles)
