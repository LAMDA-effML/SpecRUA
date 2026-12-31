# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare observations and tool arguments from public evidence."""

import json

from scipy.spatial.transform import Rotation

from specrua.ora.contracts import compile_enhanced_move_pose
from specrua.ora.agent.context.round_static_facts import restore
from specrua.ora.agent.tools.motion_arguments import arm_target
from specrua.ora.agent.tools.world_axes import quaternion_from_world_axes



PHYSICAL = {'move_to', 'move_pose', 'set_gripper', 'rotate_pitch', 'rotate_wrist', 'grasp_execute', 'recover_pose', 'wait_ticks'}


READS = {'vision_ground', 'vision_segment', 'geometry_query', 'compute', 'grasp_plan', 'align_plan', 'mark_point'}


def generation_schema(value, *, multiline_compute=False):
    if isinstance(value,dict):
        result={k:generation_schema(v, multiline_compute=multiline_compute) for k,v in value.items() if k!='uniqueItems'}
        props=result.get('properties',{})
        if multiline_compute and props.get('expressions',{}).get('type') == 'string':
            # Resident xgrammar rejects escaped newlines with string length bounds.
            # Native validation still enforces the original bounds.
            for key in ('minLength','maxLength'):props['expressions'].pop(key,None)
        if 'position_mode' in props and 'orientation_mode' in props:
            order=['position_mode','position_m','translation_m','position_frame','orientation_mode','orientation_xyzw',
                   'rotation_axis','rotation_angle_deg','orientation_frame','approach_world','jaw_line_world','interaction']
            result['properties']={k:props[k] for k in order if k in props}
            result['properties'].update({k:v for k,v in props.items() if k not in result['properties']})
        return result
    if isinstance(value,list):return [generation_schema(v, multiline_compute=multiline_compute) for v in value]
    return value


def observation(wire):
    static = {}
    for message in wire['messages']:
        content = message.get('content')
        blocks = content if isinstance(content, list) else [{'text':content}]
        for block in blocks:
            try:
                value = json.loads(block.get('text') or '')
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and 'round_static_facts' in value:
                record = value['round_static_facts']
                if 'current_actual' in record:
                    static[record['round']] = record['current_actual']
    for message in reversed(wire['messages']):
        if message['role'] != 'user' or not isinstance(message.get('content'), list):
            continue
        for block in message['content']:
            if block.get('type') != 'text':
                continue
            try:
                value = json.loads(block['text'])
            except (ValueError, KeyError):
                continue
            if isinstance(value, dict) and 'current_actual' in value:
                current = value['current_actual']
                slot = current.get('static_facts', {}).get('round_slot')
                if slot is not None:
                    if slot not in static:
                        raise ValueError('Missing current round static facts')
                    value['current_actual'] = restore(current, static[slot])
                return value
    raise ValueError('No public observation')


def arguments(call):
    a = call['arguments']
    return json.loads(a) if isinstance(a, str) else a


def poses(call, obs):
    name = call['name']
    if name not in {'move_pose', 'move_to'}:
        raise ValueError('Unsupported pose primitive')
    a = arguments(call)
    facts = obs['current_actual']['public_robot_facts']['end_effectors']
    targets = a.get('targets', {next(iter(facts)): a})
    out = {}
    for arm, target in targets.items():
        fact = facts[arm]
        current = fact['pose_xyz_xyzw']
        if name == 'move_to':
            request = {'position': {'mode':'absolute', 'position_m':target['position_m']},
                       'orientation': {'mode':'hold_current'}}
        else:
            request = arm_target(target, arm=arm)
            request = {k:v for k,v in request.items() if k != 'interaction'}
            o = request.get('orientation', {})
            if o.get('mode') == 'world_axes':
                rotation = Rotation.from_quat(current[3:])
                local = {k: rotation.inv().apply(fact['axes'][v]).tolist()
                         for k,v in [('approach','approach_world'), ('closing','closing_world')]}
                request = {**request, 'orientation': {'mode':'absolute_quaternion',
                    'quaternion_xyzw':quaternion_from_world_axes(o['approach_world'], o['jaw_line_world'],
                                                                  local_axes=local, arm=arm)}}
        out[arm] = compile_enhanced_move_pose(request, current_pose_xyz_xyzw=current,
                                             controlled_point='end_effector')['target_pose_xyz_xyzw']
    return out


def failure_signals(value, path='receipt'):
    # Inspect the executed action, not rejected planner candidates or strategy names.
    receipt = value.get('receipt', value)
    found = []
    status = receipt.get('execution_status')
    if status and status.lower() not in {'reached', 'executed', 'success', 'succeeded', 'completed'}:
        found.append(path+'.execution_status='+status)
    if receipt.get('failure_code'):
        found.append(path+'.failure_code='+str(receipt['failure_code']))
    endpoint = receipt.get('endpoint_contract') or {}
    if endpoint.get('within_tolerance') is False:
        found.append(path+'.endpoint_contract.within_tolerance=false')
    if endpoint.get('convergence_status') in {'not_reached', 'failed', 'blocked', 'budget_exhausted'}:
        found.append(path+'.endpoint_contract.convergence_status='+endpoint['convergence_status'])
    # Closing on an object can normally stall a gripper; that alone is not recovery.
    for i, stage in enumerate(receipt.get('stage_receipts', [])):
        if isinstance(stage, dict) and isinstance(stage.get('receipt'), dict):
            found.extend(failure_signals(stage['receipt'], path+f'.stage[{i}]'))
    return found
