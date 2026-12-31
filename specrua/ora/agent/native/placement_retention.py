"""Keep current object evidence when the committed move explicitly tests retention."""
import copy
import json
import re

from .action_preparation import PHYSICAL
from .placement_offer import project as offer_packet


def project(messages, step):
    clean, packet, images = offer_packet(messages, step)
    quote = packet["roles"].get("basis_quote", "")
    commands = next(([c["function"] for c in m.get("tool_calls", [])
        if c["function"]["name"] in PHYSICAL] for m in reversed(messages)
        if any(c["function"]["name"] in PHYSICAL for c in m.get("tool_calls", []))), [])
    if not (len(commands) == 1 and commands[0]["name"] in {"move_pose", "move_to", "grasp_execute"}
            and re.search(r"\blift(?:ing)?\b", quote, re.I)
            and re.search(r"\b(?:retention|verify|verifying|check|test)\b", quote, re.I)):
        return messages, False
    if len(packet["reads"]) != 2 or len(images) != 2:
        raise ValueError("retention handoff requires the two original placement reads")
    index = next(i for i, m in enumerate(clean) if isinstance(m.get("content"), str)
        and m["content"].startswith("Optional action-prepared evidence is available"))
    evidence = dict(kind="OBJECT_MEASUREMENT_AFTER_RETENTION_LIFT", observation_step=step,
        basis_quote=quote, query_description=packet["roles"]["moving_object"], read=packet["reads"][0],
        scope="Current-frame object-query evidence after the committed lift. Candidate identity, attachment and grip stability remain unverified; compare with the actual observation and receipt.")
    # Preserve the original object read and its native image, without a placement suggestion.
    clean[index] = {**clean[index], "content": "Action-prepared object measurement:\n" + json.dumps(evidence, ensure_ascii=False)}
    clean.insert(index + 1, copy.deepcopy(images[0]))
    return clean, True
