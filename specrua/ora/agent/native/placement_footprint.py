"""Optional current-frame footprint XY alignment; preserve vertical geometry."""
from copy import deepcopy
import math


def align(arguments, reads):
    centers = [r['candidates'][0]['localization'].get('footprint_center_xyz_m') for r in reads]
    if len(centers) != 2 or not all(
            isinstance(v, list) and len(v) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in v) for v in centers):
        return arguments, {}
    arguments = deepcopy(arguments)
    bindings = {v['name']: v for v in arguments['bindings']}
    for name, center in zip(('moving', 'destination'), centers):
        bindings[name]['value'][:2] = center[:2]
    basis = dict(
        field='native current-frame footprint_center_xyz_m XY for both moving and destination',
        sources=[dict(role=role, target_ref=read['candidates'][0]['target_ref'], xy_m=center[:2])
                 for role, read, center in zip(('moving', 'destination'), reads, centers)],
        limits='Visible horizontal footprint estimates, not verified object axes or full boundaries. All Z inputs, attachment and clearance conditions are unchanged.')
    return arguments, {'xy_alignment_basis': basis}
