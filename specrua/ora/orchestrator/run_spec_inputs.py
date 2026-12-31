# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Bind the actor and the local perception readiness report."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from specrua.ora.agent.composition.baseline import load_native_baseline
from specrua.ora.orchestrator.paths import PROJECT_ROOT

SPEC_SCHEMA = "ora.run-spec.v1"
#: Resident services and the tool-client variables that must name the bound endpoint.
SERVICE_VARIABLES = (("segmentation", "ORA_SEGMENTATION_URL"), ("grasp_proposals", "ORA_GRASP_URL"))
#: How the backends are named in prose and refusals.
ENVIRONMENT_NAMES = {"robotwin": "RoboTwin", "libero_pro": "LIBERO-Pro"}


def default_instance(
    environment: str, root: Path = PROJECT_ROOT, baseline: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The default catalog (or the registered ``baseline``) and its instance for ``environment``; refused when it has none."""
    catalog = load_native_baseline(root) if baseline is None else load_native_baseline(root, baseline)
    instance = catalog["instances"].get(environment)
    if instance is None:
        name = ENVIRONMENT_NAMES.get(environment, environment)
        raise ValueError(
            f"the {'default ' if baseline is None else ''}baseline {catalog['id']} has no {name} instance"
        )
    return catalog, instance


def provider_policy(env):
    from specrua.models import DEEPSEEK

    effort = "high" if env == "robotwin" else "low"
    return dict(
        kind="native_api",
        provider="openai_compatible",
        provider_profile=f"deepseek_flash_openai_{effort}_16k_v1",
        model="deepseek-flash",
        reasoning_effort=effort,
        stream=True,
        timeout_s=60,
        provider_recovery_window_s=180,
        supports_images=True,
        endpoint=DEEPSEEK,
        endpoint_transport="https_v1",
        auth_scheme="bearer",
        proxy_env=[],
        model_env="DEEPSEEK_MODEL_ID",
        base_url_env="DEEPSEEK_BASE_URL",
        api_key_env="DEEPSEEK_API_KEY",
        context_window_tokens=1048576,
        max_output_tokens=16384,
        provider_qualification_schema="ora.native-provider-probe.v1",
        provider_qualification_version=1,
    )


def service_prerequisite(
    report: Path, environment: str, *, root: Path = PROJECT_ROOT, baseline: str | None = None
) -> dict[str, Any]:
    """Bind a readiness report to the ``environment`` surface.

    The surface is the default baseline's, or that of the registered ``baseline``
    the RunSpec selects (``policy.baseline``). Launch preflight requires the
    binding to name the surface the plan resolves.

    ``operator.binding`` refuses a report that is older than 24 hours, failed,
    from another service adapter or for other endpoints than the configured
    ones (``B2_SAM_PORT``/``B2_GRASP_PORT``); its error is raised unchanged.
    """
    from specrua.ora.agent.composition import resolve_tool_surface
    from specrua.ora.agent.model_services import operator as services

    catalog, instance = default_instance(environment, root, baseline)
    profile = instance["tool_surface"]
    binding = services.binding(Path(report), profile, catalog["required_service_capabilities"])
    missing = set(binding["capability_scope"]) - set(resolve_tool_surface(profile).capabilities)
    if missing:
        name = ENVIRONMENT_NAMES.get(environment, environment)
        raise ValueError(
            f"the selected {name} surface lacks qualified service capabilities: {sorted(missing)}"
        )
    return binding


def bind_service_environment(spec: Mapping[str, Any]) -> None:
    """Point the tool clients at the endpoints the bound readiness report names.

    A conflicting value is an error rather than something to overwrite: an
    operator who set it meant something by it. A spec without a bound service
    set needs nothing here; preflight binds and checks it.
    """
    services = (spec.get("prerequisite") or {}).get("services")
    if not isinstance(services, Mapping):
        return
    for name, variable in SERVICE_VARIABLES:
        endpoint = services[name]["endpoint"]
        if os.environ.get(variable, endpoint) != endpoint:
            raise RuntimeError(
                f"{variable} conflicts with the bound resident service "
                f"({os.environ[variable]} against {endpoint})"
            )
        os.environ[variable] = endpoint
