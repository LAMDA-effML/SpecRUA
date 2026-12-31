"""One episode on a pair of local GPUs. No service is shared across runs."""

import fcntl
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

from .models import LOCAL, QWEN


def select_devices(env, mode):
    """Select the simulator device and return the worker device if required."""
    needs_worker = mode != "baseline"
    cards = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")]
    if any(not card.isdecimal() for card in cards) or len({int(c) for c in cards}) != len(cards):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain distinct numeric GPU IDs")
    if len(cards) != 2 and (needs_worker or len(cards) != 1):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to two GPU IDs in Qwen,simulation order")
    sim = cards[-1]
    qwen = cards[0] if needs_worker else None
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    free = dict(line.split(", ") for line in rows.splitlines())
    for device, minimum in ((sim, 32768), (qwen, 76800)):
        if device is not None and int(free.get(device, 0)) < minimum:
            raise RuntimeError(f"GPU {device} unavailable or below {minimum} MiB free")
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=sim, B2_SAM_GPU=sim, B2_GRASP_GPU=sim
    )
    return qwen


@contextmanager
def qwen_server(gpu, directory):
    from .ora.agent.model_services.operator import check_port

    port = httpx.URL(LOCAL).port
    check_port(port)
    command = [
        os.environ.get("QWEN_PYTHON", sys.executable),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        os.environ.get("QWEN_MODEL", QWEN),
        "--served-model-name",
        QWEN,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.92",
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--enable-auto-tool-choice",
        "--limit-mm-per-prompt",
        '{"image":64,"video":0}',
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
    ]
    if not os.environ.get("QWEN_MODEL"):
        command.extend(["--revision", "95a723d08a9490559dae23d0cff1d9466213d989"])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    env.pop("VLLM_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    log_path = directory / "qwen.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        deadline = time.monotonic() + 1200
        with httpx.Client(trust_env=False, timeout=2) as client:
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    reply = client.get(f"{LOCAL}/models")
                    if reply.is_success and QWEN in {item["id"] for item in reply.json()["data"]}:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError(f"Qwen did not become ready. See {log_path}")
        yield
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


@contextmanager
def perception():
    from specrua.ora.agent.model_services import operator
    from specrua.ora.orchestrator import paths
    from specrua.ora.orchestrator.model_services_cli import state_directory
    from specrua.ora.orchestrator.ora_run_services import check_service_ports, ensure_services

    check_service_ports()
    if any(v.get("ready") for v in operator.health().values()):
        raise RuntimeError("Perception ports already occupied")
    try:
        yield ensure_services()
    finally:
        operator.lifecycle("stop", root=paths.PROJECT_ROOT, state=state_directory(None))


@contextmanager
def exclusive_run(outputs):
    outputs.mkdir(exist_ok=True)
    with (outputs / ".episode.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another episode is already running in this checkout") from None
        yield
