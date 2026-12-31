# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Trace only the actor's existing grasp selection in the supplied BEFORE history."""
import json

from specrua.ora.agent.native.action_preparation import arguments
from specrua.ora.agent.native.semantic_after import excerpt


def selected_grasp(wire, first, arm):
    calls = {c['id']:(index, message, c['function']) for index,message in enumerate(wire['messages'])
             for c in message.get('tool_calls', [])}
    results = {}
    for message in wire['messages']:
        if message['role']=='tool' and message.get('tool_call_id') in calls:
            try:
                value = json.loads(message['content'])
            except (ValueError,TypeError):
                continue
            if not isinstance(value,dict) or value.get('error') or value.get('success') is False:
                continue
            results[message['tool_call_id']] = value
    plans = {}
    targets = {}
    for call_id,value in results.items():
        index,message,call = calls[call_id]
        if call['name']=='grasp_plan':
            for candidate in value.get('candidates', []):
                plans[candidate['candidate_id']] = (call_id,value,candidate)
        elif call['name'] in {'vision_ground','vision_segment'}:
            for candidate in value.get('candidates', []):
                targets[candidate['target_ref']] = (call_id,value,candidate)

    def select(call_id, call, message, *, committed=False):
        args = arguments(call)
        plan = plans.get(args.get('candidate_id')) if call['name']=='grasp_execute' else None
        selected_arm = plan[1].get('arm') if plan else args.get('arm')
        commands = args.get('targets', {})
        if commands and arm not in commands:
            return None
        if selected_arm and selected_arm not in {arm,'single'}:
            return None
        if call['name']=='set_gripper':
            command = commands.get(arm,args.get('action'))
            if command=='open':
                return dict(status='open_boundary')
            if command!='close':
                return None
        target_ref = plan[1].get('target_ref') if plan else args.get('target_ref')
        if not target_ref or target_ref not in targets:
            return dict(status='selected_grasp_source_unavailable',selection_call_id=call_id)
        query_id,read,candidate = targets[target_ref]
        query_call = calls[query_id][2]
        # A later query containing a reused reference cannot justify an earlier selection.
        if call_id is not None and calls[query_id][0]>=calls[call_id][0]:
            return dict(status='nonpreceding_target_source')
        planning_id = plan[0] if plan else None
        if planning_id and calls[query_id][0]>=calls[planning_id][0]:
            return dict(status='nonpreceding_planning_source')
        if planning_id and call_id and calls[planning_id][0]>=calls[call_id][0]:
            return dict(status='nonpreceding_grasp_plan')
        planning_message = calls[planning_id][1] if planning_id else message
        return dict(status='bound',selection_call_id=call_id,selection_call=call,
            first_is_committed_grasp=committed,arm=arm,target_ref=target_ref,
            query_call_id=query_id,query=query_call,
            source_observation_id=read.get('observation_id'),source_camera=read.get('camera'),
            selected_candidate={k:candidate[k] for k in ['target_ref','candidate_id','bbox_xyxy'] if k in candidate},
            grasp_planning_call_id=planning_id,
            grasp_selection_context=excerpt(planning_message.get('reasoning_content') or planning_message.get('reasoning') or '',planning_message.get('content') or ''),
            candidate_preview=next((p for p in read.get('candidate_previews',[]) if p.get('target_ref')==target_ref),None),
            scope='Past actor-selected target provenance only; not attachment, identity ground truth, current geometry or authorization. FIRST/latest plan and real AFTER evidence still govern use.')

    if first['name']=='grasp_execute':
        return select(None,first,{},committed=True) or dict(status='different_arm')
    for call_id,(index,message,call) in reversed(list(calls.items())):
        if call_id not in results or call['name'] not in {'grasp_execute','set_gripper'}:
            continue
        value = select(call_id,call,message)
        if value is not None:
            return value
    return dict(status='no_grasp_selection_in_visible_history')
