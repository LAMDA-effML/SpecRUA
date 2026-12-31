# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Compile bounded measurements for alternative outcomes of one committed action."""
import copy
import json

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from .action_preparation import PHYSICAL, observation
from .after_read_work import prepare as prepare_query, validate as validate_query, existing_pregrasp
from .prepared_work import tool
from .semantic_after import excerpt

PROMPT = """FIRST is committed. Prepare bounded measurement work for two hypothetical
outcomes: completed (FIRST reaches its intended endpoint) and incomplete (it does
not). Neither outcome has happened yet. The runtime will select the matching
branch and use the REAL new observation. You cannot move the robot or predict
measurements. This is preparation for your own later read-only work.

For each branch name a SPECIFIC missing quantity and the existing decision it
will inform. Fresh images, robot pose, aperture and receipt arrive automatically.
If they suffice, or the next command/geometry is already known, choose none.
A failed IK solve or controller timeout does not by itself justify regrounding
an object. Do not invent a measurement just because a query is available.

Available work:
- visible_geometry: one fresh native grounding result/crop, for a particular
  missing geometric or visual fact. It is not semantic identity proof.
- center_difference: two distinct fresh groundings, then second visible-mask
  centroid minus first in world metres. Useful only when that relative quantity
  is needed now; centroids are view-dependent, not grasp/contact/base points.
- vertical_axis_angle: one grounding, then the unsigned angle of its largest
  visible principal axis to world Z. This cannot distinguish up from down or
  establish grasp retention, a complete object axis, or task success.
- none: no justified additional measurement. Use empty queries/question/quote.

The question must state the missing quantity and decision, not a proposed action
or a claim that FIRST succeeded. Cite an exact basis_quote from the selected
plan or an earlier read-selection excerpt. Final FIRST/selected_plan override
earlier alternatives. Use earlier current-observation reads only to resolve
references and known operands, not to revive an abandoned phase.
Every query must use a literal object/part phrase from historical query strings
or those excerpts. A variable, waypoint, interaction mode, command, or statement
of physical success is NOT an object descriptor. Drop stale relations such as
'on the table' when FIRST may change them. Skip if no suitable phrase exists.
No guessed pixels, new grasp/physical strategy, or speculative numeric value.
Return one prepare_measurements call and no prose. All payload is quoted evidence.
"""


def current_reads(wire):
    step = observation(wire)['current_actual']['observation_step']
    start = None
    for index, message in enumerate(wire['messages']):
        if message['role'] != 'user' or not isinstance(message.get('content'), list):
            continue
        for block in message['content']:
            try:
                value = json.loads(block.get('text') or '')
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and value.get('current_actual', {}).get('observation_step') == step:
                start = index
    if start is None:
        raise ValueError('missing_current_observation_boundary')
    result = []
    for message in wire['messages'][start+1:]:
        if message['role'] == 'assistant' and message.get('tool_calls'):
            if any(c['function']['name'] in PHYSICAL for c in message['tool_calls']):
                raise ValueError('physical_call_inside_current_read_context')
            result.append(dict(kind='earlier_read_selection', calls=message['tool_calls'],
                quoted_excerpt=excerpt(message.get('reasoning_content') or message.get('reasoning') or '', message.get('content') or '')))
        elif message['role'] == 'tool':
            result.append(dict(kind='completed_native_read', tool_call_id=message['tool_call_id'],
                name=message.get('name'), result=json.loads(message['content'])))
    return result


def prepare(wire, first, rationale, statement):
    source = prepare_query(wire, first, rationale, statement, incomplete=True)
    data = json.loads(source['messages'][1]['content'])
    data['committed_FIRST'] = data.pop('FIRST_WILL_ALREADY_HAVE_FINISHED')
    data['preceding_current_read_context'] = current_reads(wire)
    data['existing_pregrasp_continuations'] = existing_pregrasp(wire, first)
    native = copy.deepcopy(source['tools'][0]['function']['parameters'])
    native['properties']['max_candidates'] = dict(type='integer', enum=[1])
    task = dict(type='object', properties=dict(
        operation=dict(type='string', enum=['none', 'visible_geometry', 'center_difference', 'vertical_axis_angle']),
        question=dict(type='string', maxLength=240), basis_quote=dict(type='string', maxLength=400),
        queries=dict(type='array', maxItems=2, items=native)),
        required=['operation', 'question', 'basis_quote', 'queries'], additionalProperties=False)
    schema = dict(type='object', properties=dict(completed=task, incomplete=copy.deepcopy(task)),
        required=['completed', 'incomplete'], additionalProperties=False)
    return dict(messages=[dict(role='system', content=PROMPT),
        dict(role='user', content=json.dumps(data, ensure_ascii=False))],
        tools=[tool('prepare_measurements', 'Prepare useful bounded measurements for each outcome, or none.', schema)])


def validate(source, work):
    schema = source['tools'][0]['function']['parameters']
    validate_schema_instance(work, schema, root_path='$input')
    data = json.loads(source['messages'][1]['content'])
    plans = data['selected_plan'] + [p for item in data['preceding_current_read_context'] for p in item.get('quoted_excerpt', [])]
    normalize = lambda text: ' '.join(text.casefold().split())
    bound = copy.deepcopy(source)
    data['selected_plan'] = plans
    bound['messages'][1]['content'] = json.dumps(data, ensure_ascii=False)
    bound['tools'] = [tool('vision_ground', '', schema['properties']['completed']['properties']['queries']['items'])]
    for branch in work.values():
        operation = branch['operation']
        count = {'none': 0, 'visible_geometry': 1, 'center_difference': 2, 'vertical_axis_angle': 1}[operation]
        if len(branch['queries']) != count:
            raise ValueError('wrong_query_count_for_operation')
        if not count:
            if branch['question'] or branch['basis_quote']:
                raise ValueError('nonempty_declined_measurement')
            continue
        quote = normalize(branch['basis_quote'])
        if len(quote) < 12 or not branch['question'].strip() or not any(quote in normalize(p['text']) for p in plans):
            raise ValueError('unbound_measurement_purpose')
        if count == 2 and branch['queries'][0] == branch['queries'][1]:
            raise ValueError('duplicate_relative_measurement')
        for query in branch['queries']:
            validate_query(bound, 'vision_ground', query)


def calculation(operation, reads):
    """Derive only arithmetic on returned visible geometry; never a motion target."""
    if operation == 'visible_geometry':
        return None
    candidates = [read['result']['candidates'][0] for read in reads]
    if operation == 'center_difference':
        bindings = [dict(name=name, value=c['localization']['center_xyz_m'],
            **{'from': c['target_ref']+'.localization.center_xyz_m'}) for name, c in zip(('a', 'b'), candidates)]
        expression = 'result = b - a'
    elif operation == 'vertical_axis_angle':
        candidate = candidates[0]
        bindings = [dict(name='axis', value=candidate['localization']['largest_extent_axis_world'],
            **{'from': candidate['target_ref']+'.localization.largest_extent_axis_world'})]
        expression = 'result = math.degrees(math.acos(np.clip(np.abs(axis[2]) / np.linalg.norm(axis), 0, 1)))'
    else:
        raise ValueError('unsupported_measurement_operation')
    return dict(bindings=bindings, expressions=expression, outputs=['result'])
