# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Registered tool profiles and the root directory for their manifests."""

from __future__ import annotations

from pathlib import Path


PROFILE_ROOT = Path(__file__).resolve().parents[2] / "policy" / "tool_surfaces"
PROFILE_CATALOG = {
    # The default generation of each backend (direct_v4). Each is its v1 base
    # manifest plus the later capability layers, with the published-limits
    # layers last.
    "robotwin_toolchain_b2_closed_noservo_v2": PROFILE_ROOT / "toolchain_b2_noservo_v1" / "robotwin_toolchain_b2_closed_noservo_v2-manifest.json",
    # The LIBERO default: direct_v2 plus the overhead footprint localization.
    "libero_placement_direct_overhead_v1": PROFILE_ROOT / "explicit_motion_v3" / "libero_placement_direct_overhead_v1-manifest.json",
}
