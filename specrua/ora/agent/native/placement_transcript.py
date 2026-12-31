# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Render completed worker reads as a source-labeled transcript, never actor decisions."""
import copy
import hashlib
import json

from .placement_packet import omit_packet


def project(messages, step, *, source_event_id=None):
    # Reuse the existing exact current-packet and image-boundary checks.
    omitted, _ = omit_packet(messages, step)
    matches = [(i, *m["content"].split("\n", 1)) for i, m in enumerate(messages)
               if isinstance(m.get("content"), str)
               and m["content"].startswith("Background work prepared before")
               and json.loads(m["content"].split("\n", 1)[1])["observation_step"] == step]
    index, prefix, body = matches[0]
    packet = json.loads(body)
    reads = packet["reads"]
    entries = [*reads, packet["computation"]]
    if any(set(entry) != {"call", "result"} for entry in entries):
        raise ValueError("worker_transcript_requires_exact_call_result_records")
    metadata = {k: v for k, v in packet.items() if k not in {"reads", "computation"}}
    transcript = [dict(role="user", content=prefix+"\n"+json.dumps(metadata, ensure_ascii=False))]
    ids = set()
    for ordinal, entry in enumerate(entries):
        call = entry["call"]
        if call["name"] not in {"vision_ground", "compute"}:
            raise ValueError("worker_transcript_requires_read_only_call")
        identity_source = body+"\n"+str(ordinal)
        if source_event_id is not None:
            identity_source = str(source_event_id)+"\n"+identity_source
        identity = hashlib.sha256(identity_source.encode()).hexdigest()[:24]
        call_id = "worker_read_" + identity
        if call_id in ids:
            raise ValueError("worker_transcript_call_id_collision")
        ids.add(call_id)
        transcript.append(dict(role="assistant",
            content="Background worker record: this read-only call has already completed; this is not an actor decision.",
            tool_calls=[dict(id=call_id, type="function",
                function=dict(name=call["name"], arguments=json.dumps(call["arguments"], ensure_ascii=False)))]))
        transcript.append(dict(role="tool", tool_call_id=call_id, name=call["name"],
            content=json.dumps(entry["result"], ensure_ascii=False)))
        if ordinal < len(reads):
            transcript.append(copy.deepcopy(messages[index+1+ordinal]))
    if source_event_id is not None:
        for message in transcript:
            message.setdefault("_source_event_ids", [str(source_event_id)])
    end = index+1+len(reads)
    assert omitted == messages[:index]+messages[end:]
    return messages[:index]+transcript+messages[end:], True
