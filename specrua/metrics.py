"""Episode costs from official usage, native call timing and measured physics."""

import json
import math


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


LOG = "native/motion-timing.jsonl"
SCHEMA = "ora.action-motion-timing.v1"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inner(receipt):
    return receipt.get("receipt", receipt)


def receipt_tree(receipts):
    parents = {}

    def visit(record, parent):
        body = inner(record)
        aid = body["action_id"]
        require(isinstance(aid, str) and aid and aid not in parents, "duplicate_action_id")
        parents[aid] = parent
        for stage in (*body.get("stage_receipts", []), *body.get("phase_receipts", [])):
            if stage.get("receipt"):
                visit(stage["receipt"], aid)

    for receipt in receipts:
        visit(receipt, None)
    return parents


def requests(events):
    actions = [e["action"] for e in events if e["type"] == "action_submitted"]
    receipts = [e["record"] for e in events if e["type"] == "motion_receipt"]
    require(
        [a["action_id"] for a in actions] == [inner(r)["action_id"] for r in receipts],
        "unpaired_motion_receipts",
    )
    return actions, receipts


def totals(log, receipts):
    require(log.is_file(), "motion_log_missing")
    rows = list(jsonl(log))
    by_id = {r["action_id"]: r for r in rows}
    parents = receipt_tree(receipts)
    require(
        len(rows) == len(by_id) and {k: r["parent_action_id"] for k, r in by_id.items()} == parents,
        "motion_action_coverage",
    )
    roots = [r for r in rows if r["parent_action_id"] is None]
    require(
        [r["action_id"] for r in roots] == [inner(r)["action_id"] for r in receipts], "motion_action_order"
    )
    previous = 0
    for row in rows:
        require(row["schema"] == SCHEMA and row["timing_status"] == "measured", "motion_timing_incomplete")
        parts = row["segments"]
        steps, ns, sim, last = 0, 0, 0.0, 0
        for s in parts:
            start, end = s["first_step_start_ns"], s["last_step_end_ns"]
            count, physical = s["physics_steps"], s["delta_sim_time_s"]
            require(
                type(start) is int
                and type(end) is int
                and last <= start < end
                and type(count) is int
                and count > 0
                and math.isfinite(physical)
                and physical > 0
                and s["motion_span_wall_s"] == (end - start) / 1e9,
                "invalid_motion_segment",
            )
            steps += count
            ns += end - start
            sim += physical
            last = end
        first = parts[0]["first_step_start_ns"] if parts else None
        require(
            (row["first_step_start_ns"], row["last_step_end_ns"]) == (first, last if parts else None)
            and row["physics_steps"] == steps
            and math.isclose(row["delta_sim_time_s"], sim, abs_tol=1e-9)
            and row["motion_span_wall_s"] == ns / 1e9
            and math.isfinite(row["action_wall_s"])
            and ns / 1e9 <= row["action_wall_s"],
            "invalid_motion_totals",
        )
        aid = row["action_id"]
        children = [r for r in rows if r["parent_action_id"] == aid]
        inherited = [p for c in children for p in c["segments"]]
        require([p for p in parts if p["owner_action_id"] != aid] == inherited, "motion_parent_coverage")
        if row["parent_action_id"] is None and parts:
            require(first >= previous, "overlapping_root_motion")
            previous = last
    wall = math.fsum(r["motion_span_wall_s"] for r in roots)
    sim = math.fsum(r["delta_sim_time_s"] for r in roots)
    return dict(
        motion_root_actions=len(roots),
        motion_physics_steps=sum(r["physics_steps"] for r in roots),
        motion_span_wall_s=wall,
        motion_sim_time_s=sim,
        motion_correction_s=sim - wall,
    )


def placement_wait_delta(window, shift, grace):
    """Replace only the part of the future wait attributable to worker readiness."""
    gate = window["gate_monotonic_s"]
    deadline = window["deadline_monotonic_s"]
    finish = window["worker_finished_monotonic_s"]

    def timestamp(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    anchor = window.get("motion_end_monotonic_s", gate)
    require(
        timestamp(anchor)
        and timestamp(gate)
        and anchor <= gate
        and type(deadline) in (int, float)
        and math.isfinite(deadline)
        and deadline == anchor + shift + grace,
        "placement_deadline_mismatch",
    )
    require(
        timestamp(finish) or (finish is None and str(window.get("reason", "")).startswith("TimeoutError:")),
        "placement_worker_finish_missing",
    )
    if "future_wait_start_monotonic_s" not in window and "future_wait_end_monotonic_s" not in window:
        # A worker already ready on both clocks adds no wait.
        require(
            shift == 0 or (finish is not None and finish <= min(gate, gate + shift)),
            "placement_wait_edges_missing",
        )
        return 0.0
    start, end = window["future_wait_start_monotonic_s"], window["future_wait_end_monotonic_s"]
    require(timestamp(start) and timestamp(end) and gate <= start <= end, "placement_wait_edges_invalid")
    cutoff = deadline if finish is None else min(finish, deadline)
    # Preserve parsing, scheduler wake-up and review time outside the readiness interval.
    actual = max(0.0, min(cutoff, end) - start)
    physical = max(0.0, cutoff - (start + shift))
    return physical - actual


def placement_waits(events, roots, grace):
    require(
        type(grace) in (int, float) and math.isfinite(grace) and grace >= 0, "invalid_placement_wait_grace"
    )
    deltas = {}
    for event in events:
        if event["type"] not in ("committed_work_ready", "prepared_work_discarded"):
            continue
        window = event["payload"]
        if (
            event["type"] == "prepared_work_discarded"
            and "action_id" not in window
            and "gate_monotonic_s" not in window
        ):
            continue  # An ineligible transition or a discard outside the preparation gate.
        aid = window["action_id"]
        require(aid in roots and aid not in deltas, "placement_wait_root_mismatch")
        physical, wall, *edges = roots[aid]
        if "motion_end_monotonic_s" in window:
            require(
                edges and type(edges[0]) is int and window["motion_end_monotonic_s"] == edges[0] / 1e9,
                "placement_motion_end_mismatch",
            )
        require(
            (window["delta_sim_time_s"], window["motion_span_wall_s"]) == (physical, wall),
            "placement_wait_clock_mismatch",
        )
        deltas[aid] = placement_wait_delta(window, physical - wall, grace)
    return math.fsum(deltas.values())


def call_roles(events, plan):
    roles = {}
    for e in events:
        p = e.get("payload", {})
        role = (
            p.get("collaboration_role")
            if e["type"] == "context_projected"
            else (p.get("role") if e["type"] == "spec_job_finished" else None)
        )
        if role:
            roles[e.get("model_call_id")] = role
        if e["type"] == "auto_worker_started":
            roles[p.get("worker_call_id")] = "worker"
            roles[p.get("actor_call_id")] = "actor"
    for e in events:
        if e["type"] == "provider_request":
            roles.setdefault(
                e.get("model_call_id"),
                "actor"
                if e.get("payload", {}).get("model") == plan.get("policy", {}).get("model")
                else "unknown_auxiliary",
            )
    roles.pop(None, None)
    return roles


def zero_actor_transport_retries(request, replies, failures):
    if len(replies) != 1:
        return 0
    reply = replies[0]
    request_id = request.get("event_id")
    wire_sha = (request.get("artifact_ref") or {}).get("sha256")
    successful = reply.get("payload", {})
    if (
        not request_id
        or not wire_sha
        or not isinstance(successful.get("finish_reason"), str)
        or successful.get("attempts") != len(failures) + 1
    ):
        return 0

    # The native adapter retries the same wire body within one provider call.
    chain = [request, *failures, reply]
    order = [e.get("seq") for e in chain]
    if (
        any(type(n) is not int for n in order)
        or any(a >= b for a, b in zip(order, order[1:]))
        or any(e.get("causal_parent_id") != request_id for e in chain[1:])
    ):
        return 0
    attempts = [e.get("payload", {}) for e in failures]
    if any(
        p.get("schema") != "ora.provider-attempt-failure.v1"
        or p.get("model_call_id") != request.get("model_call_id")
        or p.get("attempt") != index
        or p.get("request_sha256") != wire_sha
        or p.get("retry_scheduled") is not True
        for index, p in enumerate(attempts, 1)
    ):
        return 0
    return sum(
        p.get("phase") == "transport"
        and type(p.get("partial_event_count")) is int
        and p["partial_event_count"] == 0
        and p.get("tool_execution_started") is False
        and p.get("upstream_stream_break") is not True
        for p in attempts
    )


def usage_metrics(events, plan, *, zero_actor_transport=True):
    roles = call_roles(events, plan)
    requests, responses, failures = {}, {}, {}
    early_execution_or_error = set()
    for e in events:
        key = e.get("model_call_id")
        if e["type"] == "provider_request":
            requests[key] = e
        elif e["type"] == "provider_response":
            responses.setdefault(key, []).append(e)
        elif e["type"] == "provider_attempt_failed":
            failures.setdefault(key, []).append(e)
        elif e["type"] in ("tool_result", "action_proposed", "provider_error") and key not in responses:
            early_execution_or_error.add(key)
    result = {}
    for role in ("actor", "worker", "unknown_auxiliary"):
        ids = {
            key
            for key in requests
            if (
                roles.get(key, "unknown_auxiliary") == "actor"
                if role == "actor"
                else roles.get(key, "unknown_auxiliary") == "unknown_auxiliary"
                if role == "unknown_auxiliary"
                else roles.get(key, "unknown_auxiliary") not in ("actor", "unknown_auxiliary")
            )
        }
        uses = [(e.get("payload", {}).get("usage") or {}) for key in ids for e in responses.get(key, [])]
        absent = sum(key not in responses for key in ids)
        failed = sum(len(failures.get(key, [])) for key in ids)
        uncertain_retries = sum(len(failures.get(key, [])) for key in ids if key in responses)
        zero = 0
        if role == "actor" and zero_actor_transport:
            zero = sum(
                zero_actor_transport_retries(requests[key], responses.get(key, []), failures[key])
                for key in (ids & failures.keys()) - early_execution_or_error
            )
        value = dict(
            requests=len(ids),
            responses=len(uses),
            requests_without_response=absent,
            failed_attempts_without_usage=failed - zero,
        )
        if role == "actor" and zero_actor_transport:
            value["zero_token_transport_retries"] = zero
        for field in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            known = [u[field] for u in uses if type(u.get(field)) is int and u[field] >= 0]
            missing = len(uses) - len(known) + absent + uncertain_retries - zero
            value[field] = sum(known) if not missing else None
            value["observed_" + field] = sum(known) if known or not ids else None
            value[field + "_missing"] = missing
        result[role] = value
    return result


def provider_time(root, events, plan):
    roles = call_roles(events, plan)
    ids = [
        e["model_call_id"]
        for e in events
        if e["type"] == "provider_request" and roles.get(e["model_call_id"]) == "actor"
    ]
    session = json.loads((root / "native/agent-session.json").read_text())
    calls = [c for c in session["calls"] if c["turn_id"] in ids]
    require(
        ids and len(ids) == len(set(ids)) and sorted(c["turn_id"] for c in calls) == sorted(ids),
        "actor_call_timing_incomplete",
    )
    last = 0
    for c in sorted(calls, key=lambda c: c["started_unix_s"]):
        start, end, elapsed = (c[k] for k in ("started_unix_s", "finished_unix_s", "latency_s"))
        require(
            last <= start + 1e-6 and end >= start and elapsed >= 0 and abs(end - start - elapsed) <= 1e-5,
            "actor_call_timing_invalid",
        )
        last = end
    return sum(c["latency_s"] for c in calls)


def summarize(root, plan, result, evaluation):
    wall = result["wall_duration_s"]
    summary = dict(
        state=result["state"],
        official_success=result["official_success"],
        evaluation=evaluation["status"],
        actions=result["decisions"],
        wall_duration_s=wall,
        ideal_theoretical_latency_s=None,
    )
    try:
        events = list(jsonl(root / "agent-events.jsonl"))
        usage = usage_metrics(events, plan)
        for role in ("actor", "worker"):
            values = usage[role]
            total, hit = values["input_tokens"], values["cache_read_input_tokens"]
            summary[role] = dict(
                input_tokens=total,
                output_tokens=values["output_tokens"],
                cache_hit_tokens=hit,
                cache_miss_tokens=total - hit if None not in (total, hit) and 0 <= hit <= total else None,
            )
        # A cancelled worker may never receive the final usage chunk.
        worker = usage["worker"]
        summary["worker"].update(
            requests=worker["requests"],
            requests_without_response=worker["requests_without_response"],
            failed_attempts_without_usage=worker["failed_attempts_without_usage"],
            usage_complete=worker["input_tokens"] is not None and worker["output_tokens"] is not None,
            observed_input_tokens=worker["observed_input_tokens"],
            observed_output_tokens=worker["observed_output_tokens"],
            input_tokens_missing=worker["input_tokens_missing"],
            output_tokens_missing=worker["output_tokens_missing"],
        )
        require(evaluation["status"] == "valid", "episode_not_valid")
        actor = summary["actor"]
        require(
            None not in actor.values()
            and not usage["unknown_auxiliary"]["requests"]
            and usage["actor"]["requests"] == usage["actor"]["responses"]
            and not usage["actor"]["failed_attempts_without_usage"],
            "actor_usage_incomplete",
        )
        api = provider_time(root, events, plan)
        require(math.isfinite(wall) and 0 <= api <= wall + 1e-5, "invalid_wall_duration")
        _, receipts = requests(list(jsonl(root / "events.jsonl")))
        motion = totals(root / LOG, receipts)["motion_correction_s"]
        config = plan["policy"]["speculation"]
        wait = 0.0
        if config["action_enabled"]:
            roots = {
                r["action_id"]: (
                    r["delta_sim_time_s"],
                    r["motion_span_wall_s"],
                    r["last_step_end_ns"] if r["physics_steps"] else r.get("action_end_monotonic_ns"),
                )
                for r in jsonl(root / LOG)
                if r["parent_action_id"] is None
            }
            wait = placement_waits(
                jsonl(root / "agent-events.jsonl"), roots, config["after_work_wait_ms"] / 1000
            )
        summary.update(actor_provider_s=api, motion_correction_s=motion, placement_wait_correction_s=wait)
        summary["ideal_theoretical_latency_s"] = (
            max(0.0, wall - api)
            + actor["cache_miss_tokens"] / 8440.21
            + actor["output_tokens"] / 180
            + motion
            + wait
        )
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        summary["latency_issue"] = str(exc)
    return summary
