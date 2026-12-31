# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Bind the episode's simulator and perception to the selected local GPU."""

import hashlib
import json
import os

RESOURCE_BINDING_SCHEMA = "ora.execution-resource-binding.v1"


class ExecutionResourceError(ValueError):
    """The selected runtime cannot use the assigned local GPU."""


def require_registered_host(host_id):
    if host_id != "local":
        raise ExecutionResourceError("Only local simulation is supported")
    return host_id


def resolve_execution_resource(profile_id, *, runtime_kind, required_host):
    require_registered_host(required_host)
    if profile_id != runtime_kind or runtime_kind not in ("libero_pro", "robotwin"):
        raise ExecutionResourceError("Unknown simulator profile")
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.isdecimal():
        raise ExecutionResourceError("Select one GPU for simulation")
    environment = {"CUDA_VISIBLE_DEVICES": device}
    if runtime_kind == "libero_pro":
        environment["MUJOCO_EGL_DEVICE_ID"] = device
    binding = dict(
        schema=RESOURCE_BINDING_SCHEMA,
        profile_id=runtime_kind,
        host_id=required_host,
        runtime_kind=runtime_kind,
        resource_class=runtime_kind + "_sim",
        slot_id="local",
        worker_environment=environment,
        source="specrua/ora/orchestrator/resources.py",
        minimum_free_memory_mib=2048 if runtime_kind == "libero_pro" else 20480,
    )
    payload = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    return {**binding, "profile_sha256": hashlib.sha256(payload).hexdigest()}
