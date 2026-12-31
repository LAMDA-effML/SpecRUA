# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Describe the tools and typed context supplied to the native actor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from specrua.ora.agent.context.projector import build_context_policy
from specrua.ora.agent.memory.artifacts import LOSSLESS_CONTEXT_RETENTION
from specrua.ora.agent.native.constants import NATIVE_CAUSAL_SLOTS
from specrua.ora.agent.tools.robot import tool_definitions
from specrua.ora.agent.composition import resolve_tool_surface
from specrua.ora.environment import (
    ENVIRONMENT_SESSION_SCHEMA, ENVIRONMENT_STATUS_SCHEMA, RPC_SCHEMA,
)
from specrua.ora.orchestrator.paths import WORKSPACE_ROOT

from .context_manifest_slots import _native_slots_v3_manifest


SCHEMA = "ora.context-manifest.v1"


def context_placeholder(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Build a context preview from the plan without starting a session."""
    policy = plan["policy"]
    tools = policy.get("tool_allowlist", ["robot.submit_action"])
    main_camera = str(plan["runtime"].get("main_camera", "head_camera"))
    full = {
        "schema": "ora.context.v1",
        "preview": True,
        "observation_fresh": True,
        "main_camera": main_camera,
        "main_image": f"inputs/current/{main_camera}/rgb-thumbnail.png",
        "proprioception": "<current EEF, gripper and compact joints>",
        "previous_execution": "<previous public motion receipt or null>",
        "remaining_budget": {
            "robot_decisions": plan["budgets"]["max_robot_decisions"],
            "model_calls": plan["budgets"]["max_model_calls"],
            "wall_time_s": plan["budgets"]["wall_time_s"],
        },
        "runtime_notice": None,
        "policy_state": {
            "step": 0,
            "path": "policy-state/steps/step-0000.json",
            "sha256": "<snapshot-file-sha256>",
            "state_sha256": "<canonical-state-sha256>",
        },
        "manual": "contract/robot-manual.md" if "robot.read_manual" in tools else None,
        "task": "contract/task.md",
        "forbidden_modalities_absent": [
            "actor_state", "contact", "expert_program", "object_gt_pose",
            "segmentation", "success_predicate", "task_source",
        ],
    }
    return build_context_policy(
        policy.get("context_projection", "current_observation_v1")
    ).project(full)


@dataclass(frozen=True)
class _AdvertisedTools:
    """The resolved ToolSurface and the exact definitions the policy sees."""

    allowed: list[Any]
    surface_config: Any
    surface_profile: Any
    resolved_surface: Any
    definitions: list[dict[str, Any]]


def build_context_manifest(
    plan: Mapping[str, Any],
    *,
    compiled_policy: Mapping[str, Path],
    context: Mapping[str, Any],
    run_id: str | None = None,
    public_history: Sequence[str] = (),
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Record the exact tool and context layout of an episode."""

    policy = plan["policy"]
    tools = _advertised_tools(plan, policy, compiled_policy)
    common = _common_sections(plan, policy, tools, run_id=run_id)
    if policy["kind"] != "native_api" or policy.get("context_composition") not in NATIVE_CAUSAL_SLOTS:
        raise ValueError("Expected native policy with typed context")
    return _native_slots_v3_manifest(
        common, plan, policy, compiled_policy, context, tools.definitions,
        surface_capabilities=tuple(getattr(tools.resolved_surface, "capabilities", ()) or ()),
    )


def _advertised_tools(
    plan: Mapping[str, Any], policy: Mapping[str, Any],
    compiled_policy: Mapping[str, Path],
) -> _AdvertisedTools:
    """Resolve the ToolSurface and label each advertised tool's state effect."""

    allowed = list(policy.get("tool_allowlist", ["robot.submit_action"]))
    surface_config = policy.get("tool_surface", {})
    surface_profile = (
        surface_config.get("profile", "robot_runtime_v1")
        if isinstance(surface_config, Mapping) else "robot_runtime_v1"
    )
    surface_overrides = (
        surface_config.get("component_overrides", {})
        if isinstance(surface_config, Mapping) else {}
    )
    resolved_surface = resolve_tool_surface(
        surface_profile, component_overrides=surface_overrides,
    )
    mutations = set(resolved_surface.mutation_tools)
    lifecycle = set(resolved_surface.lifecycle_tools)
    planned_definitions = plan.get("policy_composition", {}).get(
        "tool_surface", {}
    ).get("definitions")
    exact_definitions = (
        planned_definitions
        if isinstance(planned_definitions, list)
        else tool_definitions(
            allowed, manual_path=compiled_policy.get("tool_manual"),
            profile_id=surface_profile,
            component_overrides=surface_overrides,
        )
    )
    definitions = []
    for definition in exact_definitions:
        definitions.append({
            **definition,
            "state_effect": (
                "state_changing_terminal_for_observation"
                if definition["name"] in mutations
                else "policy_lifecycle" if definition["name"] in lifecycle
                else "read_only"
            ),
        })
    return _AdvertisedTools(
        allowed=allowed,
        surface_config=surface_config,
        surface_profile=surface_profile,
        resolved_surface=resolved_surface,
        definitions=definitions,
    )


def _common_sections(
    plan: Mapping[str, Any], policy: Mapping[str, Any], tools: _AdvertisedTools,
    *, run_id: str | None,
) -> dict[str, Any]:
    """The manifest sections every policy kind shares, in their fixed order."""

    allowed = tools.allowed
    common = {
        "schema": SCHEMA,
        "run_id": run_id,
        "plan_id": plan["plan_id"],
        "plan_sha256": plan["plan_sha256"],
        "experiment": plan["experiment"],
        "config": plan["config"],
        "planner": _planner_section(policy),
        "environment": _environment_section(plan),
        "policy_context": plan["policy_context"],
        "policy_composition": plan.get("policy_composition"),
        "tool_surface": _tool_surface_section(policy, tools),
        "state_system": {
            "schema": "ora.policy-state.v1",
            "manifest_schema": "ora.policy-state-manifest.v1",
            "manifest_path": "policy-state/manifest.json",
            "step_template": "policy-state/steps/step-NNNN.json",
            "single_writer": "trusted supervisor",
            "historical_policy_access": "observation.dump_state" in allowed,
        },
        "context_bundle_system": {
            "schema": "ora.context-bundle.v1",
            "path_template": "context-bundles/call-NNNN.json",
            "transcript_linkage": "agent-transcript.jsonl",
        },
        "audit_system": _audit_system_section(),
        "agent_session_system": _agent_session_section(policy),
        "workspace_surface": {
            "root": "sandbox/workspace",
            "project_instructions": "AGENTS.md",
            "episode_prefix_evidence": "contract/episode-prefix.md",
            "manual": "contract/robot-manual.md" if "robot.read_manual" in allowed else None,
            "task": "contract/task.md",
            "current_context": "inputs/current-context.json",
            "current_observation": "inputs/current/",
            "writable_scratch": "scratch/",
            "runtime_capabilities": "contract/runtime-capabilities.json",
            "execution_cwd": "scratch/",
        },
    }
    if "context_retention" in policy:
        common["planner"]["context_retention"] = policy["context_retention"]
        common["agent_session_system"]["context_retention"] = policy[
            "context_retention"
        ]
    if "context_management" in policy:
        common["planner"]["context_management"] = policy["context_management"]
        common["agent_session_system"]["context_management"] = policy[
            "context_management"
        ]
    return common


def _planner_section(policy: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": policy["kind"],
        "provider": policy["provider"],
        "provider_profile": policy.get("provider_profile"),
        "endpoint": policy.get("endpoint"),
        "model": policy["model"],
        "reasoning_effort": policy["reasoning_effort"],
        "stream": policy.get("stream"),
        "supports_images": policy.get("supports_images"),
        "max_inline_images_per_request": policy.get(
            "max_inline_images_per_request"
        ),
        "agent_session_backend": policy.get("agent_session_backend"),
        "context_rollover_policy": policy.get("context_rollover_policy"),
        "context_projection": policy.get("context_projection"),
        "context_profile": policy.get("context_profile"),
        "context_window_tokens": policy.get("context_window_tokens"),
        "max_output_tokens": policy.get("max_output_tokens"),
        "summary_policy": policy.get("summary_policy"),
    }


def _environment_section(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "session_contract": ENVIRONMENT_SESSION_SCHEMA,
        "backend": plan["runtime"]["kind"],
        "transport": plan["runtime"].get("transport", "in_process_direct"),
        "process_isolated": plan["runtime"].get("transport") == "local_rpc",
        "runtime_python_env": plan["runtime"].get("python_env"),
        "transport_protocol": (
            RPC_SCHEMA if plan["runtime"].get("transport") == "local_rpc" else None
        ),
        "session_evidence": (
            "native/environment-session.json"
            if plan["runtime"].get("transport") == "local_rpc"
            else None
        ),
        "exclusive_writer": True,
        "public_observation_schema": "ora-observation.v1",
        "state_change_boundary": "execute(action)",
        "official_verdict_owner": "environment",
        "status_contract": ENVIRONMENT_STATUS_SCHEMA,
        "status_policy": plan["runtime"].get(
            "environment_signal_policy", "lifecycle_only"
        ),
        "status_visibility": "control_only",
        "policy_forbidden_inputs": [
            "actor_state", "contact", "expert_program", "object_gt_pose",
            "segmentation", "success_predicate", "task_source",
        ],
    }


def _tool_surface_section(
    policy: Mapping[str, Any], tools: _AdvertisedTools,
) -> dict[str, Any]:
    surface_config = tools.surface_config
    resolved_surface = tools.resolved_surface
    return {
        "profile": tools.surface_profile,
        "composition_sha256": surface_config.get("composition_sha256")
        if isinstance(surface_config, Mapping) else None,
        "protocol": "trusted_direct",
        "advertised_in_order": tools.definitions,
        "state_changing_tools": list(resolved_surface.mutation_tools),
        "lifecycle_tools": list(resolved_surface.lifecycle_tools),
        **({
            "observation_tools": list(resolved_surface.observation_tools),
            "call_effect_profile": resolved_surface.call_effect_profile,
            "effect_classification": "per_call_arguments",
        } if policy.get("context_composition") in NATIVE_CAUSAL_SLOTS else {}),
        "only_state_changing_tool": (
            resolved_surface.mutation_tools[0]
            if len(resolved_surface.mutation_tools) == 1 else None
        ),
        "policy_state_reader": (
            "observation.dump_state"
            if "observation.dump_state" in tools.allowed else None
        ),
    }


def _audit_system_section() -> dict[str, Any]:
    return {
        "runtime_metrics": "runtime-metrics.json",
        "context_audit": "context-audit.json",
    }


def _agent_session_section(policy: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": (
            "ora.native-policy-session.v1"
            if policy["kind"] == "native_api"
            else "ora.agent-session.v2"
        ),
        "path": "native/agent-session.json",
        "backend": policy.get("agent_session_backend"),
        "rollover_policy": policy.get("context_rollover_policy"),
        "logical_session_persistent": policy.get("context_rollover_policy") == "native_only",
    }
