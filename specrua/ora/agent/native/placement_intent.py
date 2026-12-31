# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare conditional AFTER-FIRST intent; keep speculative abstracts worker-only."""
import copy
import json

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from .grasp_provenance import selected_grasp
from .plan_context import augment

PROMPT = """FIRST is already selected and will execute. Prepare conditional measurements
for the actor's immediate next phase after FIRST, using only this public prefix.
First state the current intent in one short sentence, then classify its phase
and receiver, then choose whether to prepare the fixed placement calculation.
Do not derive the immediate intent merely by copying the overall task objective.

actor_decision_quotes contains chronological excerpts leading to FIRST. A final
coordinate-only command inherits the purpose of the preceding read/calculation
decision unless a later quote explicitly changes that purpose. Select the quote
index that best identifies the actual current phase. The grasp provenance names
a selected target, not proof of identity or attachment. Other mentioned objects
may be obstacles. Do not replace the currently manipulated object or intermediate
goal with the task's later goal.

The fixed calculation aligns moving-object and receiver centers in XY, and
compares moving visible lower Z with receiver visible upper Z. It is useful only
for placement relative to an actual localized physical receiver. Absolute set-down
positions, directions, open regions and clearing an obstacle are not receivers
for this calculation. A simple lift/retention check followed by carrying to a
known receiver can prepare conditional geometry; evidence still must confirm
retention later. Rotation, regrasp and unresolved recovery may require different
work first. Return none if this fixed calculation does not support that phase.

Emit immediate_intent and phase before object roles. Use placement_geometry only
with phase placement or retention_before_placement AND receiver_kind
physical_receiver_to_remeasure. All other combinations must return none.
For placement, moving_object/destination must still be exact short phrases from
the original public_task, selected_plan or historical_query_strings, without
inventing properties. phase_quote_index refers to actor_decision_quotes;
basis_index still refers to selected_plan. Do not output coordinates or formulas.
No actor settings or actions change. The runtime remeasures on the real AFTER
frame and retains all receipt, attachment, geometry and schema checks.

Temporal clarification: describe FIRST's purpose in first_intent.
Then, assuming FIRST completes as commanded, describe the NEXT decision/work
in immediate_intent and phase. They must not merely repeat FIRST.
Transport toward or above a named receiving object belongs to the placement
sequence; once FIRST finishes, that physical receiver can be remeasured for
alignment/descent. It does not become a free-space destination just because
the commanded TCP is above it. A pure outward carry/holding goal has no receiver.
A temporary set-down for regrasp or clearing an obstacle must preserve that
intermediate intent instead of switching to the task's later receiving object.
The receiver only needs to be identified by the current plan; its actual
coordinates, attachment and geometry will be freshly checked AFTER FIRST.
There is no claim that predicted completion has occurred.
"""
FIELDS = ('first_intent', 'immediate_intent', 'phase', 'receiver_kind', 'phase_quote_index')
PHASES = ['placement', 'retention_before_placement', 'temporary_set_down', 'obstacle_clearing',
          'holding_or_transport_without_receiver', 'regrasp_or_recovery', 'uncertain']
RECEIVERS = ['physical_receiver_to_remeasure', 'absolute_set_down_location', 'direction_or_region', 'none_or_unknown']


def prepare(source, wire, first):
    source, _ = augment(source, wire)
    data = json.loads(source['messages'][1]['content'])
    anchor = selected_grasp(wire, first, data['resolved_active_arm'])
    if anchor['status'] == 'bound':
        data['actor_grasp_selection_provenance'] = {k: anchor[k] for k in
            ['selection_call', 'first_is_committed_grasp', 'arm', 'target_ref', 'query',
             'source_camera', 'selected_candidate', 'grasp_selection_context', 'scope']}
    quotes = []
    for read in data.get('preceding_read_decisions', []):
        quotes.extend(dict(text=e['text'], source='preceding_read_decision', calls=read['calls'])
                      for e in read['quoted_excerpt'])
    quotes.extend(dict(text=e['text'], source='selected_plan', basis_index=i)
                  for i, e in enumerate(data['selected_plan']))
    data['actor_decision_quotes'] = quotes
    source['messages'][1]['content'] = json.dumps(data, ensure_ascii=False)
    source['messages'][0]['content'] = PROMPT
    schema = source['tools'][0]['function']['parameters']
    props = dict(first_intent=dict(type='string', maxLength=200,
        description='Purpose of the already committed FIRST; not the next decision.'),
        immediate_intent=dict(type='string', maxLength=240,
            description='Conditional NEXT decision/work after FIRST completes; do not restate FIRST.'),
        phase=dict(type='string', enum=PHASES,
            description='Phase requiring work AFTER FIRST has completed, preserving intermediate goals.'),
        receiver_kind=dict(type='string', enum=RECEIVERS,
            description='Known receiving object in the current plan, even if still needing fresh localization after FIRST.'),
        phase_quote_index=dict(type='integer', enum=list(range(len(quotes)))))
    schema['properties'] = {**props, **schema['properties']}
    schema['required'] = [*props, *schema['required']]
    return source


def bind(source, plan):
    validate_schema_instance(plan, source['tools'][0]['function']['parameters'], root_path='$input')
    source, plan = copy.deepcopy(source), copy.deepcopy(plan)
    # Phase classification can withhold work, never authorize an action or bypass native checks.
    if (plan['phase'] not in {'placement', 'retention_before_placement'}
            or plan['receiver_kind'] != 'physical_receiver_to_remeasure'):
        plan['operation'] = 'none'
    schema = source['tools'][0]['function']['parameters']
    for key in FIELDS:
        plan.pop(key)
        schema['properties'].pop(key)
        schema['required'].remove(key)
    return source, plan
