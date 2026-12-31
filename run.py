"""Run exactly one local SpecRUA episode."""

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack

from specrua.models import DEEPSEEK
from specrua.policy import MODES
from specrua.services import exclusive_run, perception, qwen_server, select_devices

ROOT = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["libero_pro", "robotwin"], required=True)
    parser.add_argument("--task", required=True, help="LIBERO-Pro suite/index or RoboTwin task name")
    parser.add_argument("--mode", choices=MODES, default="full")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=int, help="LIBERO-Pro initial state or one RoboTwin expert candidate")
    selection.add_argument(
        "--max-seed-attempts", type=int, help="RoboTwin candidate limit for automatic selection (default 50)"
    )
    args = parser.parse_args()
    if args.seed is not None and (args.seed < 0 or args.env == "libero_pro" and args.seed >= 50):
        parser.error("Seed must be nonnegative and below 50 for LIBERO-Pro")
    if args.max_seed_attempts is not None and (args.env != "robotwin" or args.max_seed_attempts < 1):
        parser.error("--max-seed-attempts requires RoboTwin and a positive integer")
    return args


def environment():
    from specrua.ora.orchestrator.ora_env_file import read
    from specrua.ora.orchestrator.ora_gpu_recipes import add_library_path

    # Never inherit another checkout's hosts, output store, or provider catalog.
    for name in list(os.environ):
        if name.startswith(("ORA_", "SPECRUA_", "DEEPSEEK_")):
            del os.environ[name]
    for name, value in read(ROOT / ".env").items():
        if name.startswith(("B2_", "CUROBO_", "ROBOTWIN_", "LIBERO_PRO_", "QWEN_")) or name in {
            "ORA_GPU_PREFIX",
            "MUJOCO_GL",
            "PYOPENGL_PLATFORM",
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
        }:
            os.environ.setdefault(name, value)
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, (os.environ.get(name), "localhost", "127.0.0.1")))
    if prefix := os.environ.get("ORA_GPU_PREFIX"):
        add_library_path(os.environ, Path(prefix))
    os.environ.update(
        ORA_EXECUTION_HOST="local", DEEPSEEK_BASE_URL=DEEPSEEK, DEEPSEEK_MODEL_ID="deepseek-flash"
    )


def build_spec(args, report, seed, manifest):
    from specrua.ora.orchestrator import benchmark_spec as benchmark

    spec = benchmark.episode_spec(args.env, args.task, seed, report, manifest)
    spec["policy"]["speculation"] = {"env": args.env, "mode": args.mode}
    return spec


def save(root, name, value):
    (root / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def execute(root, spec, key, launch_sha256):
    from specrua.ora.orchestrator.benchmark_spec import compose
    from specrua.ora.orchestrator.coordinator import run_episode
    from specrua.ora.orchestrator.preflight import run_preflight
    from specrua.ora.orchestrator.spec import resolve_run_spec, validate_run_plan

    compose(spec, output=root / "spec.json")
    plan = resolve_run_spec(spec)
    validate_run_plan(plan)
    if plan["source"]["sha256"] != launch_sha256:
        raise RuntimeError("Source changed during service setup")

    save(root, "plan.json", plan)
    from specrua.ora.agent.providers.credentials import actor_key

    token = actor_key.set(key)
    try:
        preflight = run_preflight(plan)
        save(root, "preflight.json", preflight)
        if not preflight["passed"]:
            failed = [c["check"] for c in preflight["checks"] if not c["passed"]]
            raise RuntimeError(f"Preflight failed {failed}. See {root / 'preflight.json'}")
        save(root, "launch.json", {"run_id": root.name, "plan_sha256": plan["plan_sha256"]})
        result = run_episode(run_root=root, plan=plan, run_id=root.name)
    finally:
        actor_key.reset(token)
    return plan, result


def finish(root, plan, result):
    from specrua.ora.orchestrator.evaluation import evaluate, seal
    from specrua.metrics import summarize

    evaluation = evaluate(root)
    summary = summarize(root, plan, result, evaluation)
    save(root, "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if evaluation["status"] in {"valid", "incomplete"}:
        seal(root, mode="landing")
    return 0 if evaluation["status"] == "valid" else 1


def main():
    args = arguments()
    key = os.environ.pop("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Export DEEPSEEK_API_KEY before running an episode")
    os.chdir(ROOT)
    environment()
    from specrua.ora.orchestrator.benchmark_spec import validate_task
    from specrua.ora.orchestrator.spec_source import source_sha256

    validate_task(args.env, args.task)
    launch_sha256 = source_sha256(ROOT)
    outputs = ROOT / "outputs"
    with exclusive_run(outputs), tempfile.TemporaryDirectory(prefix="specrua-") as scratch:
        gpu = select_devices(args.env, args.mode)
        root = outputs / args.env / "runs" / secrets.token_hex(8)
        root.mkdir(parents=True)
        print(f"Episode output: {root}", flush=True)
        os.environ["TMPDIR"] = tempfile.tempdir = scratch
        with ExitStack() as services:
            manifest = None
            if args.env == "robotwin":
                from specrua.ora.orchestrator.robotwin_evaluation import qualify

                seed, manifest = qualify(
                    args.task, args.seed, root / "expert", max_attempts=args.max_seed_attempts
                )
            else:
                seed = args.seed if args.seed is not None else secrets.randbelow(50)
            if gpu is not None:
                services.enter_context(qwen_server(gpu, root))
            report = services.enter_context(perception())
            spec = build_spec(args, report, seed, manifest)
            plan, result = execute(root, spec, key, launch_sha256)
        return finish(root, plan, result)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
