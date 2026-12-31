# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Resolve the two supported policy switches from the public mode name."""

from specrua.policy import policy


def resolve_speculation(value):
    return policy(value["env"], value["mode"]) if value else None
