# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare and verify worker calls against native tool schemas."""

import copy
import hashlib
import json
import uuid

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from .action_preparation import generation_schema
from .committed_action import CommittedAction
from .tool_arguments import _arguments

def tool(name, description, schema):
    return dict(type='function', function=dict(name=name, description=description, parameters=schema))


def require_complete_read(value):
    # A valid calculation cannot repair an incomplete measurement dependency.
    if ('error' in value or value.get('ok') is False or value.get('success') is False
            or value.get('failed_count', 0)
            or value.get('status') in {'error', 'failed', 'invalid', 'rejected', 'partial', 'pending'}):
        raise ValueError('failed_or_partial_worker_read')


FINISH = tool('finish_after_work', 'Deliver the completed relevant native results, or discard this work.',
    dict(type='object', properties=dict(deliver=dict(type='boolean')), required=['deliver'], additionalProperties=False))


class PreparedWork(CommittedAction):
    def __init__(self, config):
        super().__init__({**config, 'committed_native': False, 'drafts': 1,
            'request_options': {**config.get('request_options', {}), 'parallel_tool_calls': False}})
        self.image_namespace = uuid.uuid4().hex

    def ask(self, session, turn, source, role):
        # Limit only the generation grammar; validate returned arguments against native schemas.
        wire_source = {**source, 'messages': copy.deepcopy(source['messages']),
            'tools': generation_schema(source['tools'])}
        for entry in wire_source['tools']:
            if entry['function']['name'] == 'compute':
                params = entry['function']['parameters']
                params['properties']['expressions'].update(
                    description='One assignment to result, e.g. result = [x1-x0, y1-y0]. Put operands in bindings; no other assignments, comments or statements.',
                    pattern=r'^result\s*=[^=;#\n\r]+$')
                params['properties']['outputs'] = dict(type='array', minItems=1, maxItems=1,
                    items=dict(type='string', enum=['result']))
                params['required'] = list(dict.fromkeys([*params['required'], 'outputs']))
        # Isolate vLLM image caches from earlier rejected requests; preserve image bytes.
        for message in wire_source['messages']:
            content = message.get('content')
            for part in content if isinstance(content, list) else []:
                if part.get('type') == 'image_url':
                    digest = hashlib.sha256(json.dumps(part['image_url'], sort_keys=True).encode()).hexdigest()
                    part['uuid'] = self.image_namespace + '-' + digest
        job = self._start(session, turn, wire_source, role, '')
        reply = self._take(session, job)
        if reply is None or reply.output_rejection or reply.finish_reason == 'length' or len(reply.calls) != 1:
            raise ValueError('missing_single_complete_worker_call')
        name, args = _arguments(reply.calls[0])
        schema = next(t['function']['parameters'] for t in source['tools'] if t['function']['name'] == name)
        validate_schema_instance(args, schema, root_path='$input')
        return job['prepared'][0], reply, name, args
