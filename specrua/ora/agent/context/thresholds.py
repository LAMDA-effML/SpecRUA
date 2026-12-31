# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
# Copyright contributors to the Robot Harness Runtime project.
"""Where each context layer answers for the model it is bound to.

L4 uses a share of the usable input window with trigger_estimated_tokens as
a floor. It may also externalize media when the inline image limit is reached.
L5 summarizes a closed episode at the provider input watermark. Versions 4
and 5 include a window ratio. Version 6 uses episode_checkpoint_trigger_tokens
alone and requires the L4 floor to fall below this absolute threshold.
"""

from __future__ import annotations

from typing import Any, Mapping

from .management import WINDOW_SCALED_EPISODE_TRIGGER_SCHEMAS

#: The share of usable input at which L4 externalizes, recovered from the
#: absolute ``trigger_estimated_tokens`` every baseline carries: 48000 against
#: the 197952 usable tokens of the 200K window it was chosen for. Keeping the
#: share rather than the count is what makes the layer mean the same thing on a
#: model with a different window.
ESTIMATE_PRESSURE_WINDOW_SHARE = 48_000 / (200_000 - 2_048)

#: ``resolved_episode_checkpoint_trigger_formula`` in projection evidence.
ABSOLUTE_EPISODE_TRIGGER_FORMULA = "absolute_tokens"
WINDOW_SCALED_EPISODE_TRIGGER_FORMULA = (
    "max(absolute_tokens, int(hard_input_tokens * ratio))"
)


def estimate_pressure_trigger(
    management: Mapping[str, Any], hard_input_tokens: int,
) -> int:
    """Where L4 externalizes losslessly.

    The absolute count stays as a floor, so a 200K binding keeps exactly the
    behaviour its figure was picked for and nothing changes there; the share
    governs above it. Below about 620K of usable input this sits below
    :func:`episode_checkpoint_trigger`; above it the image trigger, not this
    one, keeps L4 ahead of L5 (see the module docstring).
    """

    return max(
        int(management["trigger_estimated_tokens"]),
        int(hard_input_tokens * ESTIMATE_PRESSURE_WINDOW_SHARE),
    )


def episode_checkpoint_trigger(
    management: Mapping[str, Any], hard_input_tokens: int,
) -> int:
    """Where L5 closes an Episode: absolute from v6, window-scaled in v4/v5."""

    tokens = int(management["episode_checkpoint_trigger_tokens"])
    if management.get("schema") in WINDOW_SCALED_EPISODE_TRIGGER_SCHEMAS:
        return max(
            tokens,
            int(
                hard_input_tokens
                * float(management["episode_checkpoint_trigger_ratio"])
            ),
        )
    return tokens


def episode_checkpoint_trigger_formula(management: Mapping[str, Any]) -> str:
    """The formula :func:`episode_checkpoint_trigger` applied, for evidence."""

    if management.get("schema") in WINDOW_SCALED_EPISODE_TRIGGER_SCHEMAS:
        return WINDOW_SCALED_EPISODE_TRIGGER_FORMULA
    return ABSOLUTE_EPISODE_TRIGGER_FORMULA


__all__ = [
    "ABSOLUTE_EPISODE_TRIGGER_FORMULA",
    "ESTIMATE_PRESSURE_WINDOW_SHARE",
    "WINDOW_SCALED_EPISODE_TRIGGER_FORMULA",
    "episode_checkpoint_trigger",
    "episode_checkpoint_trigger_formula",
    "estimate_pressure_trigger",
]
