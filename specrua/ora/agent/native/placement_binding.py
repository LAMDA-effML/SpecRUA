# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Bind phase and measured object locality without claiming attachment or identity."""
import copy
import json
import math
import re

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from specrua.ora.agent.native.placement_roles import prepare as role_source, validate as validate_roles


def data(source):
    return json.loads(source['messages'][1]['content'])


def admit_before(source):
    before=data(source);first=before['FIRST_IS_COMMITTED']
    arm=before['resolved_active_arm'];grip=before['before_grippers'].get(arm,{})
    if not arm or first['name']=='set_gripper' or (first['name']!='grasp_execute' and grip.get('command_target')!='close'):
        raise ValueError('not_a_closed_gripper_motion_or_committed_grasp')


def prepare(original):
    source=role_source(original);admit_before(source);payload=data(source)
    selected=[entry for entry in payload['selected_plan'] if entry['text'].strip()]
    if not selected:raise ValueError('no_selected_plan')
    payload['selected_plan']=selected
    source['messages'][1]['content']=json.dumps(payload,ensure_ascii=False)
    params=source['tools'][0]['function']['parameters']
    params['properties'].pop('basis_quote');params['properties']['basis_index']=dict(type='integer',enum=list(range(len(selected))))
    params['required']=[k for k in params['required'] if k!='basis_quote']+['basis_index']
    source['messages'][0]['content']=source['messages'][0]['content'].replace('Quote the current plan\nthat motivates preparing placement.', 'Select basis_index of the selected_plan entry that motivates preparing placement; do not copy a quote.')
    return source


def bind(source, plan):
    validate_schema_instance(plan,source['tools'][0]['function']['parameters'],root_path='$input')
    source=copy.deepcopy(source);plan=copy.deepcopy(plan)
    selected=data(source)['selected_plan'][plan.pop('basis_index')]['text']
    plan['basis_quote']=selected[:500]
    params=source['tools'][0]['function']['parameters'];params['properties'].pop('basis_index')
    params['properties']['basis_quote']=dict(type='string',maxLength=500)
    params['required']=[k for k in params['required'] if k!='basis_index']+['basis_quote']
    validate_roles(source,plan)
    return source,plan


def admit(source, after):
    arm=data(source)['resolved_active_arm']
    grip=after['current_actual']['public_robot_facts']['end_effectors'][arm]['gripper']
    effect=after.get('last_action_effect') or {}
    strength=((effect.get('detail') or {}).get('verification') or {}).get('strength')
    if grip.get('command_target')!='close' or strength=='strong_negative':
        raise ValueError('open_gripper_or_public_negative_grasp_evidence')


def select_moving(source, after, read):
    """A conservative scale-relative proximity screen; never an attachment proof."""
    arm=data(source)['resolved_active_arm']
    control=after['current_actual']['public_robot_facts']['end_effectors'][arm]['pose_xyz_xyzw'][:3]
    selected=[]
    for candidate in read.get('candidates',[]):
        loc=candidate.get('localization',{})
        if loc.get('frame')!='world' or loc.get('status')!='localized':continue
        lo=loc.get('aabb_min_xyz_m',[]);hi=loc.get('aabb_max_xyz_m',[])
        if len(lo)!=3 or len(hi)!=3 or not all(math.isfinite(x) for x in [*lo,*hi,*control]) or any(a>b for a,b in zip(lo,hi)):continue
        gap=math.sqrt(sum(max(a-x,0,x-b)**2 for a,b,x in zip(lo,hi,control)))
        diagonal=math.dist(lo,hi)
        if 0<diagonal and gap<=diagonal:selected.append((candidate,gap,diagonal))
    if len(selected)!=1:raise ValueError('no_unique_gripper_local_candidate')
    candidate,gap,diagonal=selected[0]
    return {**read,'candidates':[candidate],'candidate_selection':dict(
        native_candidate_count=len(read['candidates']),selected_target_ref=candidate['target_ref'],
        rule='tcp_to_visible_aabb_gap_not_greater_than_visible_diagonal',gap_m=gap,visible_diagonal_m=diagonal,
        limitation='Locality screen only; not identity, attachment, complete object bounds or physical-axis verification.')}


def validate(source, plan):
    bind(source, plan)


def require_placement_goal(wire, first):
    from .action_preparation import observation
    # The literal public objective excludes generic instructions and examples.
    objective = wire['messages'][2]['content'].split('\n\n', 1)[0]
    if not re.search(r'\b(?:place|put|set|stack|insert|load|drop)\b[^.!?\n]*\b(?:on|onto|in|into)\b', objective, re.I):
        raise ValueError('no_explicit_placement_relation_in_public_objective')
    effect = observation(wire).get('last_action_effect') or {}
    strength = ((effect.get('detail') or {}).get('verification') or {}).get('strength')
    if first['name'] != 'grasp_execute' and strength == 'strong_negative':
        raise ValueError('public_previous_grasp_negative_before_nonacquisition')


def nearby_moving(source, after, read):
    candidates = []
    for candidate in read.get('candidates', []):
        try:
            select_moving(source, after, {**read, 'candidates': [candidate]})
        except ValueError:
            continue
        candidates.append(candidate)
    if not candidates:
        raise ValueError('no_gripper_local_candidate')
    return {**read, 'candidates': candidates}


def validate_measurements(reads):
    """Reject incomplete extents or likely duplicate masks; this does not prove identity."""
    locations = []
    for read in reads:
        candidate = read['candidates'][0]
        evidence = read.get('perception_evidence', {}).get('targets', [])
        if any(e['target_ref'] == candidate['target_ref'] and e.get('mask_touches_image_boundary') is True
               for e in evidence):
            raise ValueError('placement_mask_clipped_by_frame')
        locations.append(candidate['localization'])
    a, b = locations
    lo, hi = 'aabb_min_xyz_m', 'aabb_max_xyz_m'
    overlap = math.prod(max(0, min(x, y) - max(p, q))
                        for x, y, p, q in zip(a[hi], b[hi], a[lo], b[lo]))
    union = sum(math.prod(y - x for x, y in zip(v[lo], v[hi])) for v in locations) - overlap
    if union > 0 and overlap / union >= 0.9:
        raise ValueError('placement_roles_have_nearly_identical_visible_extents')


LIFT_TIMING_PROMPT = """Timing clarification: evaluate the phase AFTER the already committed FIRST.
If the public objective explicitly places an object on/in a destination and the
selected plan lifts a closed grasp to check retention before carrying it,
prepare conditional moving-object/destination geometry for the subsequent carry.
The retention check is not a request for a new grasp or a reason by itself to
return none. Preparing measurements does not establish attachment; actual
receipt/geometry checks and the actor still decide whether they can be used.
Continue to decline explicit failed-grasp recovery, regrasp, inspection-only,
release/retraction and non-placement objectives. Do not invent a later strategy.
"""

def clarify_lift_timing(source):
    """Clarify conditional work only for an explicitly selected retention-test lift."""
    payload = data(source)
    text = " ".join(entry["text"] for entry in payload["selected_plan"])
    if (payload["FIRST_IS_COMMITTED"]["name"] in {"move_pose", "move_to", "grasp_execute"}
            and re.search(r"\blift(?:ing)?\b", text, re.I)
            and re.search(r"\b(?:retention|verify|verifying|check|test)\b", text, re.I)):
        source["messages"][0]["content"] += "\n" + LIFT_TIMING_PROMPT


BEFORE_CALCULATIONS = """Completed BEFORE calculations below are quoted actor evidence, not current
measurements or authorization. The selected plan overrides abandoned alternatives.
Use them to identify what is already known and which geometric basis the actor
chose. Do not replace that basis merely because another center is available.
The runtime_xy_basis names the fixed calculation; this interface cannot change
it. Decline if that calculation cannot supply the selected missing quantity.
Prepare fresh work only for a still-missing quantity needed AFTER FIRST. If the
next target is already determined and normal post-action observations suffice,
choose none. Old object offsets may change during FIRST; never treat them as
proof of retention, current geometry, clearance or a successful action.
"""


def preserve_calculations(source, wire, *, footprint=False):
    from .measurement_task import current_reads
    from .prepared_work import require_complete_read
    context = current_reads(wire)
    calls = {c["id"]: c["function"] for item in context for c in item.get("calls", [])}
    computations = []
    for item in context:
        call = calls.get(item.get("tool_call_id"))
        result = item.get("result", {})
        if not call or call["name"] != "compute" or not result.get("outputs"):
            continue
        try:
            require_complete_read(result)
        except ValueError:
            continue
        entry = dict(tool_call_id=item["tool_call_id"], call=call, result=result)
        if len(json.dumps(entry, ensure_ascii=False)) <= 4000:
            computations.append(entry)
    if not computations:
        return
    payload = data(source)
    payload["completed_before_calculations"] = computations[-2:]
    payload["runtime_xy_basis"] = ("footprint_center_xyz_m XY when both selected AFTER candidates provide finite 3D footprints; otherwise center_xyz_m XY"
                                   if footprint else "center_xyz_m")
    payload["calculation_scope"] = "Completed in before_step, before FIRST; not measurements of the actual AFTER state."
    source["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
    source["messages"][0]["content"] += "\n" + BEFORE_CALCULATIONS
