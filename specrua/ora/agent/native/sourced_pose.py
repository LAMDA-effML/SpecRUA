# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare inert motions by selecting whole public pose/vector references."""
import copy
import hashlib
import json
import math
import re

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from specrua.ora.agent.context.projection import _pressure_estimated_tokens
from .action_preparation import READS, observation, poses
from .after_read_work import existing_pregrasp
from .prepared_work import tool

PROMPT = """FIRST is already committed. Prepare ONE immediate continuation conditional
on FIRST completing and the actor confirming its prerequisites on the real new
observation. You have only this episode's BEFORE evidence; no future image or
object state exists here. This selection executes nothing.

Choose a supplied whole-position source for a needed move_pose, or decline.
The runtime copies its complete coordinates; you cannot invent, mix or change
XYZ components. A native contact_pose also supplies its full quaternion and arm.
A computed vector or actor-plan literal supplies position only: orientation will
hold the actual post-FIRST orientation. That is unsuitable if a rotation is
required. A vector3 may instead denote an axis, displacement, object center or
abandoned alternative; select it only when it is the intended world TCP target.
Scalar object/base/support heights are deliberately not selectable as TCP Z.

Preserve the selected target, arm and phase. Do not repeat FIRST or revisit a
completed grasp. Do not skip a needed fresh measurement, closure, release,
orientation change or other prerequisite. If the immediate next step is not a
supported motion, select the empty source and empty arm/interaction. Do not
invent a motion merely because sources exist. The source may be old; its
applicability and object retention remain for the actor to check.
All payload is quoted public evidence. Return only select_pose_continuation.
"""


def read_records(before):
    calls = {c['id']:c['function'] for m in before['messages'] for c in m.get('tool_calls',[])}
    reads, cost = [], 0
    for message in reversed(before['messages']):
        call = calls.get(message.get('tool_call_id'))
        if message['role'] != 'tool' or not call or call['name'] not in READS:
            continue
        value = json.loads(message['content'])
        if 'error' in value or value.get('success') is False:
            continue
        item = dict(tool_call_id=message['tool_call_id'], call=call, result=value)
        size = _pressure_estimated_tokens(item)
        if cost+size > 16000:
            continue
        reads.insert(0,item);cost+=size
        if len(reads)==6:
            break
    return reads


NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
TRIPLE = re.compile(r'[\[(]\s*('+NUMBER+r')\s*,\s*('+NUMBER+r')\s*,\s*('+NUMBER+r')\s*[\])]')
POSITION = re.compile(r'\b(?:move_to|move_pose|waypoint|position|target|tcp|grip.site)\b', re.I)


def prepare(wire, first, rationale, statement):
    before = observation(wire)
    arms = list(before['current_actual']['public_robot_facts']['end_effectors'])
    reads = read_records(wire)
    sources = []
    for item in existing_pregrasp(wire, first):
        sources.append(dict(kind='native_contact_pose', origin=dict(
            tool_call_id=item['source_call_id'], candidate_id=item['candidate_id'], field='contact_pose'),
            arm=arms[0] if item['arm']=='single' else item['arm'], **item['contact_pose']))
    for read in reads:
        if read['call']['name']!='compute':
            continue
        for index, output in enumerate(read['result'].get('outputs', [])):
            value = output.get('value')
            if (isinstance(value,list) and len(value)==3
                    and all(type(x) in (int,float) and math.isfinite(x) for x in value)):
                sources.append(dict(kind='computed_vector', origin=dict(tool_call_id=read['tool_call_id'],
                    field='/outputs/'+str(index)+'/value', output_name=output['name']),
                    position_m=value, scope='Role and world-TCP semantics must be established from the computation and selected plan.'))
    selected = rationale+'\n'+statement
    for match in TRIPLE.finditer(selected):
        prefix = selected[max(0,match.start()-100):match.start()]
        if POSITION.search(prefix):
            sources.append(dict(kind='plan_literal', origin=dict(
                quote=match.group(), context=selected[max(0,match.start()-100):min(len(selected),match.end()+100)]),
                position_m=[float(x) for x in match.groups()],
                scope='Actor deliberation can contain abandoned alternatives; occurrence is not authorization.'))
    for source in sources:
        source['id'] = hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()[:16]
    sources = list({source['id']:source for source in sources}.values())
    schema = dict(type='object',properties=dict(
        source_id=dict(type='string',enum=['']+[s['id'] for s in sources]),
        arm=dict(type='string',enum=['']+arms),
        interaction=dict(type='string',enum=['','free_space','precision','contact_approach'])),
        required=['source_id','arm','interaction'],additionalProperties=False)
    context = dict(FIRST_IS_COMMITTED=first, before_step=before['current_actual']['observation_step'],
        selected_actor_plan=rationale, selected_actor_statement=statement,
        public_policy_and_task=copy.deepcopy(wire['messages'][1:3]),
        before_robot_facts=before['current_actual']['public_robot_facts'],
        completed_before_reads=reads, position_sources=sources,
        native_move_schema=next(t['function'] for t in wire['tools'] if t['function']['name']=='move_pose'),
        scope='Current episode BEFORE FIRST only. No AFTER data, actor next response or other episode.')
    return dict(messages=[dict(role='system',content=PROMPT),
        dict(role='user',content=json.dumps(context,ensure_ascii=False))],
        tools=[tool('select_pose_continuation','Select one whole source for an inert continuation, or empty fields to decline.',schema)])


def materialize(source, selection):
    validate_schema_instance(selection, source['tools'][0]['function']['parameters'],root_path='$input')
    if not selection['source_id']:
        if selection['arm'] or selection['interaction']:
            raise ValueError('nonempty_decline')
        return None
    if not selection['arm'] or not selection['interaction']:
        raise ValueError('missing_motion_semantics')
    data = json.loads(source['messages'][1]['content'])
    origin = next(s for s in data['position_sources'] if s['id']==selection['source_id'])
    arm = selection['arm']
    if origin.get('arm',arm)!=arm:
        raise ValueError('native_pose_arm_mismatch')
    target = dict(position_mode='absolute',position_m=copy.deepcopy(origin['position_m']),
        orientation_mode='hold_current',interaction=selection['interaction'])
    if 'orientation_xyzw' in origin:
        target.update(orientation_mode='absolute_quaternion',orientation_xyzw=copy.deepcopy(origin['orientation_xyzw']))
        if selection['interaction']!='contact_approach':
            raise ValueError('native_contact_requires_contact_approach')
    schema = data['native_move_schema']['parameters']
    args = dict(targets={arm:target}) if 'targets' in schema['properties'] else target
    validate_schema_instance(args,schema,root_path='$input')
    first = data['FIRST_IS_COMMITTED']
    if first['name'] in {'move_pose','move_to'}:
        before = dict(current_actual=dict(public_robot_facts=data['before_robot_facts']))
        commanded = poses(first,before).get(arm)
        if (commanded and math.dist(commanded[:3],target['position_m'])<=1e-6
                and ('orientation_xyzw' not in target or min(
                    math.dist(commanded[3:],target['orientation_xyzw']),
                    math.dist(commanded[3:],[-v for v in target['orientation_xyzw']]))<=1e-5)):
            raise ValueError('repeats_first_pose')
    return dict(call=dict(name='move_pose',arguments=args),source=origin,
        limitations='Copied BEFORE arguments only; phase, object state and physical feasibility remain unverified.')
