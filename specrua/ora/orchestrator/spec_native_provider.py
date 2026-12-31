# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Admit only the official DeepSeek actor and the benchmark effort preset."""

from .run_spec_inputs import provider_policy
from .spec_values import RunSpecError


def resolve_native_provider_protocol(policy, runtime_spec):
    expected = provider_policy(runtime_spec["kind"])
    for name, value in expected.items():
        if policy.get(name) != value:
            raise RunSpecError(f"Unexpected actor setting {name}")
    if policy.get("provider_continuation_replay") != "exact_v1":
        raise RunSpecError("The actor requires exact continuation replay")
    if policy.get("provider_recovery") != "same_credential_deadline_v1":
        raise RunSpecError("The actor requires single-credential recovery")


def resolve_native_provider_endpoint(policy):
    from specrua.models import DEEPSEEK

    if policy.get("endpoint") != DEEPSEEK:
        raise RunSpecError("Unsupported actor endpoint")
