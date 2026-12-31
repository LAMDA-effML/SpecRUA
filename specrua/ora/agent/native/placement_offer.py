# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Offer already completed current-frame placement evidence without inserting its contents."""
import copy
import json

from .placement_packet import omit_packet

NAME = 'get_prepared_placement'
TOOL = dict(type='function', function=dict(name=NAME,
    description='Read the already completed action-prepared evidence for this observation. Optional: use it only if useful to the selected next step. Runs no new query or action.',
    parameters=dict(type='object', properties={}, required=[], additionalProperties=False)))

def project(messages, step, *, taken=False):
    clean, _ = omit_packet(messages, step)
    index = next(i for i, m in enumerate(messages)
        if isinstance(m.get('content'), str)
        and m['content'].startswith('Background work prepared before')
        and json.loads(m['content'].split('\n', 1)[1])['observation_step'] == step)
    packet = json.loads(messages[index]['content'].split('\n', 1)[1])
    images = copy.deepcopy(messages[index + 1:index + 1 + len(packet['reads'])])
    if not taken:
        roles = {k: packet['roles'][k] for k in ['moving_object', 'destination']}
        note = ('Optional action-prepared evidence is available for '
            + json.dumps(roles, ensure_ascii=False)
            + '. It contains current-frame native measurements and their conditional placement calculation. '
              'Call get_prepared_placement only if those results help your selected next step; otherwise continue normally. '
              'Availability does not establish identity, attachment, clearance or success.')
        clean.insert(index, {**messages[index], 'content': note})
    return clean, packet, images
