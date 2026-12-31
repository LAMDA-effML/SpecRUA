"""Describe only the arithmetic already completed in a placement packet."""
import math


def describe(packet):
    try:
        computation = packet['computation']
        values = {x['name']: x['value'] for x in computation['call']['arguments']['bindings']}
        result = {x['name']: x['value'] for x in computation['result']['outputs']}
        moving, destination, control = (values[k] for k in ['moving', 'destination', 'control'])
        bottom, top = (values[k] for k in ['bottom', 'top'])
        delta = [destination[i]-moving[i] for i in range(2)]
        aligned = [control[0]+delta[0], control[1]+delta[1], control[2]]
        contact = [*aligned[:2], control[2]-bottom+top]
        expected = {'delta_xy': [*delta, 0], 'aligned_tcp': aligned,
                    'apparent_contact_tcp': contact, 'apparent_gap_z': bottom-top}
        for key, value in expected.items():
            actual = result[key]
            left, right = (value, actual) if isinstance(value, list) else ([value], [actual])
            if len(left) != len(right) or any(not math.isfinite(a) or not math.isfinite(b)
                    or not math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7) for a, b in zip(left, right)):
                return None
        offset = control[2]-bottom
        fmt = lambda x: format(x, '.9g')
        xy = 'footprint' if packet.get('xy_alignment_basis') else 'visible-point'
        return (f"Current-frame derivation, using the completed calculation: the measured lower visible "
                f"bound is {fmt(abs(offset))} m {'below' if offset >= 0 else 'above'} the TCP. "
                f"Keeping that offset, matching the receiver upper visible bound at z={fmt(top)} m "
                f"gives TCP.z={fmt(control[2])}-({fmt(bottom)})+({fmt(top)})={fmt(contact[2])} m. "
                f"The {xy} XY references differ by [{fmt(delta[0])}, {fmt(delta[1])}] m; applying "
                f"that translation to the current TCP gives XY=[{fmt(aligned[0])}, {fmt(aligned[1])}] m. "
                "These are already-computed conditional values. Their use still requires the same retained "
                "object and orientation, correct object association and usable visible bounds. "
                "Clearance, physical contact and grasp attachment are not established.")
    except (KeyError, TypeError, ValueError, IndexError):
        return None
