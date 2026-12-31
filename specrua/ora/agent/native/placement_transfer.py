# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Suppress a delivered placement measurement while public RGB-D supports the same transfer."""
import copy
from dataclasses import dataclass
import time

import numpy as np
from PIL import Image

from specrua.ora.agent.context.projection import _provider_message
from specrua.ora.agent.tools.grasp import load_segmented_target, validate_segmented_target_source
from specrua.ora.agent.tools.grounding_preview import _calibration, _world_points
from specrua.ora.agent.tools.overhead_view import _matrix
from specrua.ora.agent.tools.tool_errors import ToolError
from .action_preparation import observation
from .placement_binding import data, validate_measurements
from .placement_pregrasp import ObservationPlacementPregrasp, PlacementPregrasp
from .placement_roles import normalize


VISUAL_REVIEW = """Use the attached actual BEFORE observation to review the two roles as you
prepare them during FIRST. Preserve the original phase and role-selection rules. Set
visible_transfer to true only for an unambiguous visible moving object and distinct
physical destination for immediate carry/placement when the proposed visible-center
calculation could help. Set it false for ambiguous instances, receptacles that must
move or open, occlusions, obstacles, rotation, insertion, recovery, or an operation
of none. A false value requests normal fresh AFTER review if placement is prepared.
Do not infer a successful action, attachment or future measurements from this image."""
FRAME_ERRORS = (ValueError, KeyError, IndexError, OSError, TypeError, ToolError)


def fixed_camera(name, record):
    dynamic = record.get('calibration_dynamic')
    if name == 'agentview':
        return dynamic is not True
    return record.get('mount') == 'fixed_world' and dynamic is False


@dataclass
class Frame:
    observation_id: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    camera_to_world: np.ndarray
    paths: tuple

    @classmethod
    def read(cls, runtime, snapshot, camera, *, fixed_only=True):
        control, root, obs = snapshot
        record, rgb_path, depth_path, calibration_path = runtime._camera(root, obs, camera)
        if fixed_only and not fixed_camera(camera, record):
            raise ValueError('camera_not_fixed')
        intrinsic, camera_to_world = _calibration(calibration_path)
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.int16)
        depth = np.load(depth_path, allow_pickle=False)
        if rgb.shape[:2] != depth.shape:
            raise ValueError('unaligned_rgbd')
        return cls(control['observation_id'], rgb, depth, intrinsic, camera_to_world,
                   (rgb_path, depth_path, calibration_path))

    def target_mask(self, runtime, read):
        if read['observation_id'] != self.observation_id:
            raise ValueError('grounding_frame_mismatch')
        target = read['candidates'][0]['target_ref']
        manifest, mask_path, _ = load_segmented_target(artifact_root=runtime.artifact_root, target_ref=target)
        rgb, depth, calibration = self.paths
        validate_segmented_target_source(manifest, observation_id=self.observation_id,
                                         rgb_path=rgb, depth_path=depth, calibration_path=calibration)
        mask = np.load(mask_path, allow_pickle=False)
        if mask.shape != self.depth.shape or mask.dtype.kind not in 'bui':
            raise ValueError('unaligned_target_mask')
        return mask.astype(bool, copy=False)

    def points(self, runtime, read):
        valid = self.target_mask(runtime, read) & np.isfinite(self.depth) & (self.depth > 0)
        rows, cols = np.nonzero(valid)
        if len(rows) < 24:
            raise ValueError('insufficient_visible_surface')
        # Cover the whole visible mask, including its outline, without another detector call.
        keep = np.linspace(0, len(rows)-1, min(len(rows), 160), dtype=int)
        rows, cols = rows[keep], cols[keep]
        return (_world_points(self.depth, rows, cols, self.intrinsic, self.camera_to_world),
                self.rgb[rows, cols])

    def agreement(self, points, colours, depth_tolerance):
        camera = (points - self.camera_to_world[:3, 3]) @ self.camera_to_world[:3, :3]
        z = camera[:, 2]
        if not np.isfinite(camera).all() or np.any(z <= 0):
            return 0.0
        projected = camera @ self.intrinsic.T
        u, v = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int).T
        valid = (u >= 0) & (v >= 0) & (u < self.depth.shape[1]) & (v < self.depth.shape[0])
        u, v = u[valid], v[valid]
        ok = (np.abs(self.depth[v, u] - z[valid]) <= depth_tolerance) & (
            np.max(np.abs(self.rgb[v, u] - colours[valid]), axis=1) <= 36)
        return float(np.count_nonzero(ok) / len(points))


def key_for(source, plan):
    return (data(source)['resolved_active_arm'], normalize(plan['moving_object']),
            normalize(plan['destination']), plan['camera'])


def tool_pose(after, arm):
    return _matrix(after['current_actual']['public_robot_facts']['end_effectors'][arm]['pose_xyz_xyzw'])


class TransferPlacement(PlacementPregrasp):
    def __init__(self, config):
        super().__init__(config)
        self.memo = None
        self.before_review = None
        self.last_checked = None

    def _start(self, session, turn, projected, role, instruction, call_id=None):
        if role == 'action_task':
            self.before_review = None
            try:
                snapshot = session.tools._current()
                pin_started = time.monotonic()
                if snapshot[0].get('policy_state', {}).get('step') != turn.step:
                    raise ValueError('before_observation_step_changed')
                visible = turn.observation.get('_causal_observation', {}).get('cameras', ())
                frames = {}
                # The worker chooses its view during motion, after inputs/current has advanced.
                for camera, record in snapshot[2]['cameras'].items():
                    if not fixed_camera(camera, record) or (camera != 'agentview' and camera not in visible):
                        continue
                    try:
                        frame = Frame.read(session.tools, snapshot, camera)
                    except FRAME_ERRORS:
                        continue
                    frame.rgb.setflags(write=False)
                    frame.depth.setflags(write=False)
                    frames[camera] = frame
                if frames:
                    poses = {arm:_matrix(effector['pose_xyz_xyzw']) for arm, effector in
                             snapshot[2]['proprioception']['end_effectors'].items()}
                    self.before_review = (frames, poses)
                    self._event(session, turn, 'placement_before_frame_pinned', observation_id=snapshot[0]['observation_id'],
                                pin_elapsed_s=time.monotonic()-pin_started)
                    projected = copy.deepcopy(projected)
                    projected['messages'][0]['content'] += '\n' + VISUAL_REVIEW
                    projected['messages'].append(_provider_message(turn.observation))
                    params = projected['tools'][0]['function']['parameters']
                    params['properties']['visible_transfer'] = {'type':'boolean'}
                    params['required'].append('visible_transfer')
            except FRAME_ERRORS:
                self.before_review = None
        return super()._start(session, turn, projected, role, instruction, call_id)

    def parse_work(self, reply, source):
        name, args = super().parse_work(reply, source)
        args = dict(args)
        source['reviewed_visible_transfer'] = args.pop('visible_transfer', False) is True
        return name, args

    def forget(self, session, turn, reason, **details):
        if self.memo is not None:
            self._event(session, turn, 'placement_transfer_invalidated', reason=reason,
                        delivery_step=self.memo['step'], source_delivery=self.memo['event'], **details)
        self.memo = None

    def before_project(self, session, turn, attempts):
        if self.memo is not None and self.last_checked != turn.step:
            after = observation(dict(messages=session.messages))
            effect = after.get('last_action_effect') or {}
            strength = ((effect.get('detail') or {}).get('verification') or {}).get('strength')
            arm = self.memo['key'][0]
            ends = (after.get('current_actual') or {}).get('public_robot_facts', {}).get('end_effectors', {})
            grip = ends.get(arm, {}).get('gripper', {})
            if (turn.terminal_lifecycle or not self.matches_outcome(after) or
                    strength == 'strong_negative' or grip.get('command_target') != 'close'
                    or effect.get('action') in ('set_gripper', 'grasp_execute')
                    or getattr(session, 'last_action_public_name', None) in ('set_gripper', 'grasp_execute')
                    or self.last_checked != turn.step-1):
                self.forget(session, turn, 'grasp_or_receipt_changed')
            else:
                self.check_surfaces(session, turn, after)
        self.last_checked = turn.step
        super().before_project(session, turn, attempts)

    def check_surfaces(self, session, turn, after):
        memo = self.memo
        key = memo['key']
        try:
            frame = Frame.read(session.tools, session.tools._current(), key[3])
            if not np.allclose(frame.camera_to_world, memo['calibration'], atol=1e-6, rtol=0):
                self.forget(session, turn, 'camera_pose_changed')
                return
            pose = tool_pose(after, key[0])
            moving = memo['moving_local'] @ pose[:3, :3].T + pose[:3, 3]
            held = frame.agreement(moving, memo['moving_rgb'], 0.018)
            receiver = frame.agreement(*memo['receiver'], 0.012)
        except FRAME_ERRORS:
            self.forget(session, turn, 'current_rgbd_unavailable')
            return
        evidence = dict(moving_agreement=held, receiver_agreement=receiver)
        if held < .52 or receiver < .65:
            self.forget(session, turn, 'moving_deviation_or_occlusion' if held < .52 else
                        'receiver_deviation_or_occlusion', **evidence)
            return
        memo['checked_step'] = turn.step
        memo['agreement'] = evidence

    def skip_delivered(self, session, turn, source, plan, after):
        memo = self.memo
        if memo is None or memo['checked_step'] != turn.step:
            return False
        if memo['key'] != key_for(source, plan):
            self.forget(session, turn, 'roles_arm_or_camera_changed')
            return False
        self._event(session, turn, 'placement_transfer_suppressed', roles=plan, delivery_step=memo['step'],
                    source_delivery=memo['event'], **memo['agreement'])
        return True

    def review_delivery(self, session, turn, source, plan, after, reads, review):
        self.measured = None
        try:
            runtime = session.tools
            current = Frame.read(runtime, runtime._current(), plan['camera'])
            moving, receiver = (current.points(runtime, read) for read in reads)
            validate_measurements(reads)
            self.measured = (moving, receiver, current.camera_to_world)
            if (source.get('reviewed_visible_transfer') and self.before_review is not None
                    and not self.incomplete_evidence(after) and not self.config.get('placement_review_selection')):
                frames, poses = self.before_review
                before = frames[plan['camera']]
                arm = key_for(source, plan)[0]
                before_pose = poses[arm]
                after_pose = tool_pose(after, arm)
                points, rgb = moving
                local = (points - after_pose[:3, 3]) @ after_pose[:3, :3]
                expected_before = local @ before_pose[:3, :3].T + before_pose[:3, 3]
                carried = before.agreement(expected_before, rgb, .018)
                stability = before.agreement(*receiver, .012)
                if (stability >= .78 and carried >= .52 and
                        np.allclose(before.camera_to_world, current.camera_to_world, atol=1e-6, rtol=0)):
                    self._event(session, turn, 'placement_review_in_motion', receiver_agreement=stability,
                                moving_agreement=carried, source_observation=before.observation_id, actual_observation=current.observation_id)
                    return {'deliver': True}
        except FRAME_ERRORS:
            pass
        started = time.monotonic()
        decision = self.ask(session, turn, review, 'action_work')[3]
        self._event(session, turn, 'placement_review_after_motion', elapsed_s=time.monotonic()-started)
        return decision

    def remember_delivery(self, session, turn, source, plan, after, event_id):
        if self.measured is None:
            return
        key = key_for(source, plan)
        pose = tool_pose(after, key[0])
        (points, rgb), receiver, calibration = self.measured
        self.memo = dict(key=key, step=turn.step, event=event_id, moving_rgb=rgb, receiver=receiver,
                         checked_step=turn.step, agreement={}, calibration=calibration,
                         moving_local=(points - pose[:3, 3]) @ pose[:3, :3])


class ObservationTransferPlacement(ObservationPlacementPregrasp, TransferPlacement):
    """Run observation hooks before the action hooks on the same actor."""
