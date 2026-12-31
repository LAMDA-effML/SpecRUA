# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""RoboTwin expert qualification for one local episode."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from specrua.ora.environment.benchmarks.robotwin import TASKS, evaluation_protocol

#: The vendored install the Runtime loads (vendored_install.INSTALL_REVISION);
#: accepted seeds are bound to it, as the scenes evaluation loads are.
REQUIRED_REVISION = "058911c9b0a803439c7c439a668d17d4b5166167"
SEED_MANIFEST_SCHEMA = "ora.robotwin-evaluation-seed-manifest.v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_admission(manifest, *, task, seed, task_config, revision):
    """Verify the selected seed, expert result, benchmark revision and manifest digest."""
    accepted = manifest.get("accepted_seeds", [])
    if manifest.get("schema") == SEED_MANIFEST_SCHEMA:
        record = (manifest.get("seeds") or {}).get(str(seed)) or {}
        digest_valid = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}) == manifest.get(
            "manifest_sha256"
        )
        passed = (
            manifest.get("task") == task
            and manifest.get("task_config") == task_config
            and manifest.get("robotwin_revision") == revision
            and digest_valid
            and seed in accepted
            and record.get("reset_predicate_false") is True
            and record.get("oracle_success") is True
        )
        return passed, {
            "schema": manifest.get("schema"),
            "task": manifest.get("task"),
            "task_config": manifest.get("task_config"),
            "expected_task_config": task_config,
            "robotwin_revision": manifest.get("robotwin_revision"),
            "expected_revision": revision,
            "manifest_sha256_valid": digest_valid,
            "accepted": seed in accepted,
            "seed": record,
        }
    return False, {"reason": "unknown qualification schema"}


def qualify(task, seed, destination, *, max_attempts=None):
    """Admit only a seed verified in a fresh official expert run."""
    if task not in TASKS:
        raise ValueError(f"Unknown RoboTwin task {task!r}")
    root = Path(os.environ["ROBOTWIN_ROOT"]).resolve()
    start = seed if seed is not None else evaluation_protocol()["start_requested_seed"]
    if max_attempts is not None and (seed is not None or type(max_attempts) is not int or max_attempts < 1):
        raise ValueError("Specify a positive candidate limit only for automatic seed selection")
    attempts = 1 if seed is not None else (max_attempts or 50)
    limit = start + attempts
    destination.mkdir(parents=True, exist_ok=False)
    command = [
        os.environ["ROBOTWIN_PYTHON"],
        "-m",
        "specrua.ora.environment.backends.robotwin.qualification",
        "--robotwin-root",
        str(root),
        "--output-root",
        str(destination),
        "--tasks",
        task,
        "--task-config",
        "demo_randomized",
        "--scene-mode",
        "evaluation",
        "--required-revision",
        REQUIRED_REVISION,
        "--accepted-per-task",
        "1",
        "--start-requested-seed",
        str(start),
        "--max-requested-seeds",
        str(limit),
        "--stability-steps",
        "250",
    ]
    log_path = destination / "expert.log"
    with log_path.open("w") as log:
        run = subprocess.run(
            command,
            cwd=root,
            timeout=2400,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        )
    if run.returncode:
        status = destination / task / "status.json"
        state = json.loads(status.read_text()).get("state") if status.is_file() else None
        if run.returncode == 2 and state == "failed":
            if seed is not None:
                raise RuntimeError(f"RoboTwin expert rejected seed {seed} for {task}. See {log_path}")
            raise RuntimeError(
                f"No qualified seed for {task} in {attempts} attempts. Increase --max-seed-attempts. See {log_path}"
            )
        raise RuntimeError(f"RoboTwin qualification failed ({state or run.returncode}). See {log_path}")
    ledger = destination / task / "seed-ledger.jsonl"
    for line in ledger.read_text().splitlines():
        row = json.loads(line)
        selected = row["requested_seed"]
        if not row.get("accepted") or not start <= selected < limit:
            continue
        expert = row["expert"]
        record = {
            "reset_predicate_false": row["reset_official_predicate"] is False,
            "oracle_success": bool(expert["plan_success"] and expert["post_play_official_predicate"]),
            "terminal_stability_steps": row["stability"]["checks"],
        }
        doc = {
            "schema": SEED_MANIFEST_SCHEMA,
            "task": task,
            "task_config": "demo_randomized",
            "robotwin_revision": REQUIRED_REVISION,
            "accepted_seeds": [selected],
            "instruction": row["instruction"],
            "seeds": {str(selected): record},
            "ledger_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
        }
        doc["manifest_sha256"] = digest(doc)
        manifest = destination / "manifest.json"
        manifest.write_text(json.dumps(doc))
        return selected, manifest
    raise RuntimeError(f"RoboTwin reported success without a matching seed. See {ledger}")
