# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Resolve the actor policy, local runtime and task into a content-addressed run plan."""

from __future__ import annotations

from specrua.ora.orchestrator.spec_values import (
    RunSpecError,
    json_sha256,
    file_sha256,
    _mapping,
    _stable_id,
    _resource,
)

import copy
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import yaml

from .paths import PROJECT_ROOT, resolve_workspace_root
from specrua.ora.agent.composition.environment_context import (
    EnvironmentContextError,
)
from .spec_composition import bind_policy_context, compose_policy
from .spec_native_policy import resolve_native_policy
from .spec_policy import resolve_policy_surface
from .spec_runtime import (
    resolve_budgets,
    resolve_runtime,
    resolve_session,
)
from .spec_source import bind_policy_identity, source_sha256, valid_plan_identity


SCHEMA = "ora.run-spec.v1"
PLAN_SCHEMA = "ora.run-plan.v1"
EVIDENCE_TIERS = {"diagnostic", "infrastructure", "behavioral"}


def validate_run_plan(
    plan: Mapping[str, Any],
    *,
    run_root: Path | None = None,
    admission: str = "live",
) -> dict[str, Any]:
    """Verify one persisted RunPlan's complete content-addressed identity."""

    if not isinstance(plan, Mapping) or plan.get("schema") != PLAN_SCHEMA:
        raise RunSpecError("persisted RunPlan schema is invalid")
    if "operator_control" in plan:
        raise RunSpecError("Interactive guidance is not supported in benchmark episodes")
    if not valid_plan_identity(plan):
        raise RunSpecError("persisted RunPlan source identity is invalid")
    portable = {
        str(key): copy.deepcopy(value)
        for key, value in plan.items()
        if key not in {"plan_sha256", "plan_id", "confirmation_code"}
    }
    expected_hash = json_sha256(portable)
    expected_id = f"{plan.get('experiment')}-{str(plan.get('milestone', '')).lower()}-{expected_hash[:12]}"
    if plan.get("plan_sha256") != expected_hash:
        raise RunSpecError("persisted RunPlan hash does not match its content")
    if plan.get("plan_id") != expected_id:
        raise RunSpecError("persisted RunPlan id does not match its content")
    if plan.get("confirmation_code") != expected_hash[-6:]:
        raise RunSpecError("persisted RunPlan confirmation code is invalid")
    return copy.deepcopy(dict(plan))


def _generated_resource(
    root: Path,
    experiment: str,
    value: Any,
    label: str,
) -> tuple[dict[str, Any], Path]:
    """Bind a generated resource in the episode output directory."""

    if not isinstance(value, str) or not value:
        raise RunSpecError(f"{label} must be a project-relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:2] != ("outputs", experiment):
        raise RunSpecError(f"{label} must remain under outputs/{experiment}")
    workspace_root = resolve_workspace_root(root)
    path = (workspace_root / relative).resolve()
    experiment_root = (workspace_root / "outputs" / experiment).resolve()
    if not path.is_file() or path.is_symlink() or not path.is_relative_to(experiment_root):
        raise RunSpecError(f"{label} is unavailable: {value}")
    return (
        {
            "path": relative.as_posix(),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        },
        path,
    )


def load_run_spec(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise RunSpecError(f"RunSpec is unavailable: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RunSpecError(f"cannot load RunSpec: {exc}") from exc
    if not isinstance(value, dict):
        raise RunSpecError("RunSpec root must be an object")
    return value


class _Episode(NamedTuple):
    """The validated episode fields of a RunSpec."""

    experiment: str
    config: str
    milestone: str
    task: str
    task_instruction: str
    seed: int
    evidence_tier: str
    output_workspace: str


def resolve_run_spec(spec: Mapping[str, Any], *, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate one RunSpec and bind it into a content-addressed RunPlan.

    Sections resolve in this fixed order, each raising the first error it
    finds, so a RunSpec with several invalid fields always reports the same
    one. The policy and runtime sections default and normalize shallow copies
    of ``spec["policy"]`` and ``spec["runtime"]``.
    """

    root = root.resolve()
    if spec.get("schema") != SCHEMA:
        raise RunSpecError(f"RunSpec schema must be {SCHEMA}")
    if "operator_control" in spec:
        raise RunSpecError("Interactive guidance is not supported in benchmark episodes")
    spec = _expand_defaults(spec, root=root)
    episode = _resolve_episode(spec)

    policy, surface, profile_id = resolve_policy_surface(spec)
    resolve_native_policy(policy, surface, spec.get("runtime"))
    _refuse_memory(policy)
    runtime, surface = resolve_runtime(
        spec,
        policy,
        surface,
        task=episode.task,
        seed=episode.seed,
        task_instruction=episode.task_instruction,
        root=root,
    )
    budgets = resolve_budgets(spec, policy, runtime)
    session = resolve_session(spec, policy, runtime, surface, seed=episode.seed)

    policy_context = bind_policy_context(
        spec,
        policy,
        runtime,
        surface,
        profile_id=profile_id,
        root=root,
    )
    composition = compose_policy(policy, surface, policy_context, root=root)
    qualification = _resolve_qualification(spec, episode.experiment, root=root)

    portable = {
        "schema": PLAN_SCHEMA,
        "experiment": episode.experiment,
        "config": episode.config,
        "milestone": episode.milestone,
        "task": episode.task,
        "task_instruction": episode.task_instruction.strip(),
        "seed": episode.seed,
        "evidence_tier": episode.evidence_tier,
        "output_workspace": episode.output_workspace,
        "policy": policy,
        "runtime": runtime,
        "budgets": budgets,
        "policy_context": policy_context,
        "policy_composition": composition,
        "qualification": qualification,
        "prerequisite": spec.get("prerequisite"),
        "source": {"sha256": source_sha256(root)},
    }
    if session is not None:
        portable["session"] = session
    portable["policy_identity"] = bind_policy_identity(portable, root=root)
    return _seal_plan(portable, episode)


def _expand_defaults(spec: Mapping[str, Any], *, root: Path) -> Mapping[str, Any]:
    """Apply the maintained Native defaults to ``spec``."""

    from .defaults import expand_native_defaults

    try:
        spec = expand_native_defaults(spec, root=root)
    except (ValueError, OSError, EnvironmentContextError) as exc:
        raise RunSpecError(str(exc)) from exc
    return spec


def _resolve_episode(spec: Mapping[str, Any]) -> _Episode:
    experiment = _stable_id(spec.get("experiment"), "experiment")
    config = _stable_id(spec.get("config"), "config")
    milestone = _stable_id(spec.get("milestone"), "milestone")
    task = _stable_id(spec.get("task"), "task")
    task_instruction = spec.get("task_instruction")
    if not isinstance(task_instruction, str) or not task_instruction.strip():
        raise RunSpecError("task_instruction must be non-empty")
    seed = spec.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise RunSpecError("seed must be a non-negative integer")
    evidence_tier = spec.get("evidence_tier")
    if evidence_tier not in EVIDENCE_TIERS:
        raise RunSpecError(f"unsupported evidence_tier: {evidence_tier}")
    output_workspace = spec.get("output_workspace")
    expected_workspace = (Path("outputs") / experiment).as_posix()
    if output_workspace != expected_workspace:
        raise RunSpecError(f"output_workspace must be {expected_workspace}")
    return _Episode(
        experiment,
        config,
        milestone,
        task,
        task_instruction,
        seed,
        evidence_tier,
        output_workspace,
    )


def _refuse_memory(policy: dict[str, Any]) -> None:
    """Resolve the only Memory selection: ``memory_policy: disabled``.

    The field stays in every plan (baselines pin it); Task Memory is not part
    of this tree, so a binding or management block is refused.
    """

    policy.setdefault("memory_policy", "disabled")
    if policy["memory_policy"] != "disabled":
        raise RunSpecError("policy.memory_policy must be disabled")
    for field in ("memory_binding", "memory_management"):
        if field in policy:
            raise RunSpecError(f"policy.{field} is not supported")


def _resolve_qualification(
    spec: Mapping[str, Any],
    experiment: str,
    *,
    root: Path,
) -> dict[str, Any]:
    """Bind a required qualification manifest, tracked or generated."""

    qualification = dict(_mapping(spec.get("qualification", {}), "qualification"))
    qualification.setdefault("required", False)
    if not isinstance(qualification["required"], bool):
        raise RunSpecError("qualification.required must be boolean")
    if qualification["required"]:
        raw_manifest = qualification.get("manifest")
        relative_manifest = Path(raw_manifest) if isinstance(raw_manifest, str) else None
        if relative_manifest is not None and relative_manifest.parts[:2] == ("outputs", experiment):
            qualification["manifest"], _manifest_path = _generated_resource(
                root, experiment, raw_manifest, "qualification.manifest"
            )
        else:
            qualification["manifest"] = _resource(root, raw_manifest, "qualification.manifest")
    return qualification


def _seal_plan(portable: dict[str, Any], episode: _Episode) -> dict[str, Any]:
    """Add the plan hash, ID and confirmation."""
    plan_hash = json_sha256(portable)
    return {
        **portable,
        "plan_sha256": plan_hash,
        "plan_id": f"{episode.experiment}-{episode.milestone.lower()}-{plan_hash[:12]}",
        "confirmation_code": plan_hash[-6:],
    }
