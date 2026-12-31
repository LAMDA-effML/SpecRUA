# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Measure and verify placement evidence after a committed action."""
import copy
from dataclasses import replace
import json
import time
import uuid

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.context.projection import _provider_message
from specrua.ora.agent.tools.tool_errors import ToolError
from .action_preparation import arguments, failure_signals, observation
from .bound_calculation import prepare as prepare_sources
from .placement_roles import prepare, validate, queries, calculation, incomplete_failure
from .prepared_work import FINISH, PreparedWork, require_complete_read
from .turn_state import worker_budget_available

REVIEW = """FIRST has actually finished. Inspect the real current images, receipt,
selected BEFORE plan and two fresh native measurements. The moving_object role
must refer to the object the actor intends to carry/place, and destination to a
visible physical placement target, not a relative phrase or historical location.
Deliver only if both candidates are relevant to the selected immediate phase.
Decline wrong objects, inspection/regrasp/rotation phases that still precede
placement, or measurements whose visible center/bounds cannot inform placement.
An ordinary attachment check may still precede using conditional geometry.
Do not assert attachment, identity, physical bottom/top, clearance or success.
No action executes. Return finish_after_work(deliver=true/false), without prose.
"""
GUIDANCE = ('Background work prepared before the completed action measured these current-frame objects '
            'and ran the shown native calculation. Reuse relevant values without repeating unchanged work. '
            'Center alignment and apparent_contact_tcp are conditional geometric candidates; visible-mask '
            'centers/bounds are not verified axes, physical bottoms or contacts. Check the actual scene, '
            'attachment and clearance. Preserve your selected phase; no acknowledgment is needed.')


class PlacementWork(PreparedWork):
    def retain_object_evidence(self, session, turn, source_event_id):
        measurements = self.config.get("placement_object_measurement_handoff", False)
        if not (measurements or self.config.get("placement_retention_handoff", False)):
            return
        if measurements:
            from .placement_measurements import project
        else:
            from .placement_retention import project
        event = "placement_object_measurement_handoff" if measurements else "placement_retention_handoff"
        try:
            messages, changed = (project(session.messages, turn.step, object_only=True) if measurements
                                 else project(session.messages, turn.step))
        except (ValueError, KeyError, TypeError, StopIteration) as exc:
            # Keep the original delivered packet if this presentation is unavailable.
            self._event(session, turn, event, changed=False,
                        source_event_id=source_event_id, reason=str(exc))
            return
        session.messages[:] = messages
        self._event(session, turn, event, changed=changed,
                    source_event_id=source_event_id,
                    actor_evidence="object_measurement" if changed else "original_packet")

    def execute_native(self, session, turn, attempts, view, reply, name, args):
        from .tool_loop import _run_tool_batch
        if name not in {'vision_ground', 'compute'} or session.gateway.classify_effect(name, args) != 'read_only':
            raise ValueError('unsupported_native_read')
        schema = next(t['function']['parameters'] for t in session.tool_schemas if t['function']['name'] == name)
        validate_schema_instance(args, schema, root_path='$input')
        event = self._event(session, turn, 'placement_native_call', source='code_bound_worker_roles', name=name, arguments=args)
        call = dict(id='placement-'+uuid.uuid4().hex, type='function', function=dict(name=name, arguments=json.dumps(args)))
        assistant = dict(role='assistant', content='Background worker native query or calculation.', tool_calls=[call],
                         _source_event_ids=[event['event_id']])
        view.messages[:] = [assistant]
        native = replace(reply, calls=[call], assistant=assistant, response_event=event, usage=None)
        _run_tool_batch(view, turn, native, attempts)
        values = [json.loads(m['content']) for m in view.messages if m['role'] == 'tool']
        if len(values) != 1:
            raise ValueError('missing_native_read')
        require_complete_read(values[0])
        # These calls are code-owned evidence, not a model's signed continuation.
        return values[0], copy.deepcopy(view.messages)

    def prepare_work(self, prior, manifest):
        if self.config.get('placement_goal_guard'):
            from .placement_binding import require_placement_goal
            require_placement_goal(prior[0], prior[1])
        first = arguments(prior[1])
        if prior[1]['name'] == 'set_gripper' and ('open' == first.get('action') or 'open' in first.get('targets', {}).values()):
            raise ValueError('FIRST_releases_object')
        prepare_roles = prepare
        if self.config.get('placement_bound_evidence'):
            from .placement_binding import prepare as prepare_roles
        source = prepare_roles(prepare_sources(*prior))
        if self.config.get("placement_before_calculations"):
            from .placement_binding import preserve_calculations
            preserve_calculations(source, prior[0], footprint=self.config.get("placement_footprint_alignment", False))
        if self.config.get("placement_after_first_intent"):
            from .placement_intent import prepare as prepare_intent
            source = prepare_intent(source, prior[0], prior[1])
        if self.config.get("placement_lift_timing"):
            from .placement_binding import clarify_lift_timing
            clarify_lift_timing(source)
        source['manifest'] = copy.deepcopy(manifest)
        source['manifest'].update(projection_transitions=[], epoch_transition=None)
        source['manifest'].pop('context_condensation', None)
        return source

    def incomplete_evidence(self, after):
        effect = after.get('last_action_effect') or {}
        if self.config.get('placement_allow_incomplete') and incomplete_failure(effect):
            return dict(incomplete_first=dict(status=effect.get('status'), failure_code=effect['failure_code'],
                scope='Reassess this incomplete FIRST using actual measurements; do not assume its intended endpoint or advance its planned success phase.'))
        return {}

    def matches_outcome(self, after):
        effect = after.get('last_action_effect') or {}
        return ((effect.get('status') in {'reached', 'executed', 'completed', 'success', 'succeeded'}
                 and not failure_signals(effect)) or bool(self.incomplete_evidence(after)))

    def complete_work(self, session, turn, attempts, source, started, compiled=None, overlap=False):
        after = observation(dict(messages=session.messages)); reads = []; messages = []
        condition = self.incomplete_evidence(after)
        try:
            if not worker_budget_available(session, turn, calls=2 if compiled is None else 1):
                raise ValueError("placement_worker_call_budget")
            view, reply, _, plan = compiled or self.ask(session, turn, source, 'action_task')
            if self.config.get("placement_after_first_intent"):
                from .placement_intent import bind as bind_intent
                self._event(session, turn, 'prepared_intent_classified', work=plan)
                source, plan = bind_intent(source, plan)
            bounded = self.config.get('placement_bound_evidence')
            choose_instance = self.config.get('placement_review_selection')
            if bounded:
                from .placement_binding import admit, bind, nearby_moving, select_moving
                source, plan = bind(source, plan)
                if self.config.get("placement_negative_grasp_recovery"):
                    from .negative_grasp import applies, complete
                    if applies(source, after, plan):
                        return complete(self, session, turn, attempts, source, after, plan, view, reply, started, overlap, reads)
                admit(source, after)
            validate(source, plan)
            if plan['operation'] == 'none':
                raise ValueError('no_placement_work')
            self._event(session, turn, 'prepared_work_compiled', work=plan, actual_action_overlap=overlap)
            guarded_transfer = self.config.get('placement_transfer_guard')
            if guarded_transfer and self.skip_delivered(session, turn, source, plan, after):
                return
            planned_queries = queries(plan)
            if bounded:
                planned_queries[0]['max_candidates'] = 3
            for index, query in enumerate(planned_queries):
                value, history = self.execute_native(session, turn, attempts, view, reply, 'vision_ground', query)
                if bounded and index == 0:
                    selector = nearby_moving if choose_instance else select_moving
                    value = selector(source, after, value)
                reads.append(value); messages.extend(history)
            review = {**source, 'messages':copy.deepcopy(source['messages']), 'tools':[FINISH]}
            review['messages'][0]['content'] = REVIEW
            if condition:
                review['messages'][0]['content'] = REVIEW.replace(
                    'FIRST has actually finished.', 'FIRST returned an incomplete receipt.')
                review['messages'][0]['content'] += ('\nFIRST did not reach its intended outcome. '
                    'Relevant fresh geometry may reassess that same attempted placement. '
                    'Decline if it cannot help reassess FIRST; do not assume its endpoint or authorize its planned success phase.')
                review['messages'].append(dict(role='user', content=json.dumps(condition)))
            review['messages'].append(dict(role='user', content=json.dumps(dict(prepared_roles=plan, actual_after=after))))
            review['messages'].append(_provider_message(turn.observation))
            review['messages'].extend(messages)
            if choose_instance:
                review['tools'] = [copy.deepcopy(FINISH)]
                schema = review['tools'][0]['function']['parameters']
                schema['properties']['moving_target_ref'] = dict(type='string', enum=[
                    '', *[c['target_ref'] for c in reads[0]['candidates']]])
                schema['required'].append('moving_target_ref')
                review['messages'].append(dict(role='user', content=json.dumps(dict(
                    moving_candidates=[c['target_ref'] for c in reads[0]['candidates']],
                    destination_target=reads[1]['candidates'][0]['target_ref'],
                    instruction='Select the intended moving object among these nearby candidates; ordering is not a ranking guarantee. Proximity is not identity or attachment proof. Return its moving_target_ref only when delivery is relevant; otherwise deliver=false and an empty reference.'))))
            elif bounded:
                review['messages'].append(dict(role='user', content=json.dumps(dict(
                    selected_targets=[r['candidates'][0]['target_ref'] for r in reads],
                    instruction='Review only these selected candidates. Other candidates are not used in the calculation. Proximity does not establish identity or attachment.'))))
            if guarded_transfer:
                decision = self.review_delivery(session, turn, source, plan, after, reads, review)
            else:
                _, _, _, decision = self.ask(session, turn, review, 'action_work')
            if not decision['deliver']:
                raise ValueError('worker_rejected_current_phase_or_measurements')
            if choose_instance:
                selected = {**reads[0], 'candidates': [c for c in reads[0]['candidates']
                            if c['target_ref'] == decision['moving_target_ref']]}
                reads[0] = select_moving(source, after, selected)
            if self.config.get('placement_measurement_guard'):
                from .placement_binding import validate_measurements
                validate_measurements(reads)
            args = calculation(source, plan, after, reads, allow_incomplete=bool(condition))
            basis = {}
            if self.config.get('placement_footprint_alignment'):
                from .placement_footprint import align
                args, basis = align(args, reads)
            result, history = self.execute_native(session, turn, attempts, view, reply, 'compute', args)
            messages.extend(history)
            explanation = {}
            if self.config.get('placement_derivation_summary'):
                from .placement_derivation import describe
                summary = describe(dict(computation=dict(call=dict(arguments=args), result=result), **basis))
                if summary is not None:
                    explanation['derivation_summary'] = summary
            event = self._event(session, turn, 'prepared_work_delivered', package=dict(
                kind='CONDITIONAL_PLACEMENT_GEOMETRY', observation_step=turn.step, roles=plan,
                reads=reads, computation=dict(arguments=args, result=result),
                review='untrusted_worker_relevance_not_physical_verification', **basis, **explanation, **condition),
                elapsed_s=time.monotonic()-started, actual_action_overlap=overlap)
            # Keep completed worker evidence distinct from actor decisions.
            packet = dict(roles=plan, observation_step=turn.step,
                reads=[dict(call=dict(name='vision_ground', arguments=q), result=r) for q, r in zip(planned_queries, reads)],
                computation=dict(call=dict(name='compute', arguments=args), result=result), **basis, **explanation, **condition)
            guidance = GUIDANCE.replace('completed action', 'attempted action') if condition else GUIDANCE
            delivery = [dict(role='user', content=guidance+'\n'+json.dumps(packet, ensure_ascii=False),
                _source_event_ids=[event['event_id']])]
            delivery.extend(m for m in messages if m['role']=='user')
            if self.config.get('placement_worker_transcript'):
                from .placement_transcript import project
                try:
                    delivery, _ = project(delivery, turn.step, source_event_id=event['event_id'])
                except (ValueError, KeyError, TypeError) as exc:
                    self._event(session, turn, 'prepared_work_transcript_fallback', reason=str(exc),
                                source_delivery_event_id=event['event_id'])
                else:
                    self._event(session, turn, 'prepared_work_transcript', source_delivery_event_id=event['event_id'],
                                call_ids=[m['tool_calls'][0]['id'] for m in delivery if m['role']=='assistant'])
            session.messages.extend(delivery)
            if guarded_transfer:
                self.remember_delivery(session, turn, source, plan, after, event['event_id'])
            self.retain_object_evidence(session, turn, event['event_id'])
        except (ValueError, KeyError, TypeError, StopIteration, ToolError, ToolSurfaceError) as exc:
            self._event(session, turn, 'prepared_work_discarded', reason=str(exc), completed_reads=reads,
                        elapsed_s=time.monotonic()-started, actual_action_overlap=overlap)
