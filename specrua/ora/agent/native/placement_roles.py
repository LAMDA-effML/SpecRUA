# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare a conditional placement calculation from public object roles, not field aliases."""
import copy
import json

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from specrua.ora.agent.native.action_preparation import failure_signals
from specrua.ora.agent.native.prepared_work import require_complete_read, tool
from specrua.ora.agent.native.semantic_after import excerpt

PROMPT = """FIRST has already been selected and will execute. Prepare work for AFTER
FIRST, not another proposal to execute FIRST. You have only the public BEFORE
prefix. Choose placement_geometry only if the selected plan will carry/place a
held object after FIRST; ordinary attachment verification may precede use of
the calculation. Choose none for inspection-only, grasp approach, button press,
release/retraction, or a phase unrelated to placement. Do not start a new strategy.

Choose the moving held object and its destination, using exact short phrases
quoted from the task, selected plan or previous object queries. Do not add new
properties such as 'held', 'center', 'upright' or 'base'. Quote the current plan
that motivates preparing placement. There are no coordinates or formulas to write.

The runtime will ground both objects on the real AFTER frame. It computes
destination-center minus moving-object-center in XY, and destination visible
upper Z minus moving-object visible lower Z. It adds each displacement to the
actual TCP. These are conditional geometric candidates, not physical contacts
or proof that the object is held. Actor still checks identity, attachment,
visible bounds and clearance. No physical action executes from your response.
Return none when these measurements would not support the selected next phase.
"""


def normalize(text):
    return ' '.join(text.casefold().split())


def prepare(original):
    old = json.loads(original['messages'][1]['content'])
    sources = old['before_sources']; first = old['FIRST_IS_COMMITTED']
    args = json.loads(first['arguments']) if isinstance(first['arguments'], str) else first['arguments']
    robot = sources['before_robot']; arms = list(robot['end_effectors'])
    arm = args.get('arm')
    targets = args.get('targets', {})
    if not arm and len(targets) == 1 and next(iter(targets)) in arms:
        arm = next(iter(targets))
    if not arm and args.get('candidate_id'):
        matches = [v.get('arm') for k, v in sources.items() if k.startswith('before_read:')
                   and any(c.get('candidate_id') == args['candidate_id'] for c in v.get('candidates', []))]
        arm = matches[0] if len(matches) == 1 else None
    if not arm and len(arms) == 1:
        arm = arms[0]
    task = old['public_policy_and_task'][-1]['content']
    selected = excerpt(old['selected_plan'], old.get('selected_statement', ''))
    payload = dict(FIRST_IS_COMMITTED=first, before_step=old['before_step'], selected_plan=selected,
                   public_task=task, historical_query_strings=old['historical_query_strings'],
                   resolved_active_arm=arm, before_grippers={k: v['gripper'] for k, v in robot['end_effectors'].items()})
    camera = copy.deepcopy(old['native_ground']['parameters']['properties']['camera'])
    props = dict(operation=dict(type='string', enum=['none', 'placement_geometry']),
                 moving_object=dict(type='string', maxLength=120),
                 destination=dict(type='string', maxLength=120), camera=camera,
                 basis_quote=dict(type='string', maxLength=500))
    schema = dict(type='object', properties=props, required=list(props), additionalProperties=False)
    return {**original, 'messages':[dict(role='system', content=PROMPT),
            dict(role='user', content=json.dumps(payload, ensure_ascii=False))],
            'tools':[tool('prepare_placement_roles', 'Prepare conditional held-object placement geometry, or decline.', schema)],
            'tool_choice':dict(type='function', function=dict(name='prepare_placement_roles'))}


def validate(source, plan):
    validate_schema_instance(plan, source['tools'][0]['function']['parameters'], root_path='$input')
    if plan['operation'] == 'none':
        return
    data = json.loads(source['messages'][1]['content'])
    if not data['resolved_active_arm']:
        raise ValueError('unknown_active_arm')
    selected = ' '.join(p['text'] for p in data['selected_plan'])
    texts = [data['public_task'], selected, *data['historical_query_strings']]
    for key in ('moving_object', 'destination'):
        text = normalize(plan[key])
        if len(text) < 3 or not any(text in normalize(s) for s in texts):
            raise ValueError('unquoted_object_role:' + key)
    if normalize(plan['moving_object']) == normalize(plan['destination']):
        raise ValueError('same_object_roles')
    if not plan['basis_quote'] or normalize(plan['basis_quote']) not in normalize(selected):
        raise ValueError('unbound_selected_plan_quote')


def queries(plan):
    return [dict(camera=plan['camera'], text=plan[k], max_candidates=1) for k in ('moving_object', 'destination')]


def incomplete_failure(effect):
    return (failure_signals(effect) and effect.get('failure_code') in {
        'planner_failed', 'controller_timeout', 'blocked', 'endpoint_residual_exceeded', 'contact_stop'})


def calculation(source, plan, after, reads, *, allow_incomplete=False):
    validate(source, plan)
    if plan['operation'] == 'none':
        return None
    data = json.loads(source['messages'][1]['content'])
    effect = after.get('last_action_effect', {})
    if (after.get('terminal_lifecycle') or after['current_actual']['observation_step'] != data['before_step'] + 1
            or not ((effect.get('status') in {'reached', 'executed', 'completed', 'success', 'succeeded'}
                     and not failure_signals(effect)) or (allow_incomplete and incomplete_failure(effect)))):
        raise ValueError('FIRST_not_confirmed_completed')
    robot = after['current_actual']['public_robot_facts']; expected = queries(plan)
    if len(reads) != 2:
        raise ValueError('missing_measurement')
    locations = []
    for read, query in zip(reads, expected):
        require_complete_read(read)
        if (read.get('observation_id') != robot['observation_id'] or read.get('camera') != query['camera']
                or read.get('text') != query['text'] or len(read.get('candidates', [])) != 1):
            raise ValueError('unbound_measurement')
        locations.append(read['candidates'][0]['localization'])
    moving, target = locations
    values = dict(moving=moving['center_xyz_m'], destination=target['center_xyz_m'],
                  bottom=moving['aabb_min_xyz_m'][2], top=target['aabb_max_xyz_m'][2],
                  control=robot['end_effectors'][data['resolved_active_arm']]['pose_xyz_xyzw'][:3])
    return dict(bindings=[dict(name=k, value=v) for k, v in values.items()],
                expressions='delta_xy = (destination - moving) * [1, 1, 0]; apparent_gap_z = bottom - top; aligned_tcp = control + delta_xy; apparent_contact_tcp = aligned_tcp - [0, 0, apparent_gap_z]',
                outputs=['delta_xy', 'apparent_gap_z', 'aligned_tcp', 'apparent_contact_tcp'])
