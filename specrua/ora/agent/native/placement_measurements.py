"""Project completed action-prepared work to its unchanged native measurements."""
import copy
import json

from .placement_offer import project as offer_packet


def project(messages, step, *, object_only=False):
    clean, packet, images = offer_packet(messages, step)
    if len(packet["reads"]) != 2 or len(images) != 2:
        raise ValueError("measurement handoff requires the two original placement reads")
    count = 1 if object_only else 2
    keys = ["moving_object", "camera", "basis_quote"]
    if not object_only:
        keys.append("destination")
    evidence = dict(kind="NATIVE_MEASUREMENTS_AFTER_ACTION", observation_step=step,
        query_roles={k: packet["roles"][k] for k in keys}, reads=packet["reads"][:count],
        scope="Current-frame query results from action-prepared work. Query descriptions are hypotheses; "
              "identity, attachment and successful placement are not established.")
    index = next(i for i, m in enumerate(clean) if isinstance(m.get("content"), str)
        and m["content"].startswith("Optional action-prepared evidence is available"))
    clean[index] = {**clean[index], "content": "Action-prepared native measurements:\n"
                    + json.dumps(evidence, ensure_ascii=False)}
    # Preserve the selected original read images without adding a suggested motion.
    clean[index + 1:index + 1] = copy.deepcopy(images[:count])
    return clean, True
