# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Build one benchmark episode using the published task and runtime contracts."""

import json
from pathlib import Path

from specrua.ora.environment.benchmarks.libero_pro import CORE_SUITES, OFFICIAL_CORE_INIT_STATES
from specrua.ora.environment.benchmarks.libero_pro_language import core_task_language
from specrua.ora.environment.benchmarks.robotwin import TASKS

from .paths import PROJECT_ROOT
from .run_spec_inputs import (
    SPEC_SCHEMA,
    bind_service_environment,
    default_instance,
    provider_policy,
    service_prerequisite,
)
from .robotwin_evaluation import seed_admission


def validate_task(env, task):
    if env == "robotwin":
        if task not in TASKS:
            raise ValueError(f"Unknown RoboTwin task {task!r}")
        return
    suite, number = task.split("/")
    if env != "libero_pro" or suite not in CORE_SUITES or not number.isdecimal():
        raise ValueError(f"Use SUITE/INDEX with one of {list(CORE_SUITES)}")
    core_task_language(suite, int(number))


def episode_spec(env, task, seed, report, manifest):
    validate_task(env, task)
    runtime = dict(kind=env, required_host="local", resource_profile=env)
    if env == "robotwin":
        config = "demo_randomized"
        revision = default_instance(env)[1]["runtime"]["required_revision"]
        doc = json.loads(manifest.read_text())
        passed, _ = seed_admission(doc, task=task, seed=seed, task_config=config, revision=revision)
        if not passed:
            raise ValueError("The expert did not qualify this RoboTwin episode")
        instruction = doc["instruction"]
        runtime.update(task=task, task_config=config, task_instruction_source="episode_name")
        qualification = {
            "required": True,
            "manifest": manifest.resolve().relative_to(PROJECT_ROOT).as_posix(),
        }
    else:
        if not 0 <= seed < OFFICIAL_CORE_INIT_STATES:
            raise ValueError("Invalid LIBERO-Pro initial state")
        suite, number = task.split("/")
        task = f"{suite}-t{int(number):02d}"
        instruction = core_task_language(suite, int(number))
        runtime.update(suite=suite, task_id=int(number), expected_task_language=instruction)
        qualification = {"required": False}
    return {
        "schema": SPEC_SCHEMA,
        "experiment": env,
        "config": f"{task}-s{seed}",
        "output_workspace": f"outputs/{env}",
        "milestone": "ROBOTWIN" if env == "robotwin" else "LIBERO-PRO",
        "task": task,
        "task_instruction": instruction,
        "seed": seed,
        "evidence_tier": "behavioral",
        "policy": provider_policy(env),
        "runtime": runtime,
        "budgets": {
            "max_robot_decisions": 80,
            "max_model_calls": 400,
            "max_sim_steps": 10000,
            "wall_time_s": 3600,
        },
        "qualification": qualification,
        "prerequisite": service_prerequisite(report, env),
    }


def compose(spec, *, output: Path):
    bind_service_environment(spec)
    output.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
