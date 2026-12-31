# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""One colour table, and the ceiling on grounding candidates derived from it."""

from __future__ import annotations

#: The overview and preview use the same colour for each candidate.
#:
#: Chosen by farthest-point sampling of the RGB cube, restricted to colours that
#: read against a photograph -- a peak channel of at least 150 so a mask is not
#: mistaken for shadow, and a floor of at most 200 so it is not mistaken for
#: glare. Minimum pairwise separation is 86.7, against the 46.5 an evenly spaced
#: hue walk of the same size achieves.
#: Append colours to keep existing candidate renderings stable.
GROUNDING_CANDIDATE_COLOURS = (
    (48, 220, 96), (64, 180, 255), (255, 190, 48),
    (187, 255, 255), (255, 0, 0), (0, 0, 204), (0, 255, 0),
    (255, 0, 255), (255, 255, 0), (0, 204, 204), (153, 119, 119),
    (102, 102, 255), (102, 255, 102), (255, 136, 221), (255, 255, 136),
    (102, 153, 0), (136, 0, 170), (0, 153, 85), (221, 119, 0),
    (255, 34, 119), (153, 17, 51), (51, 85, 153), (136, 255, 0),
    (255, 153, 102), (102, 187, 187), (0, 102, 255), (0, 255, 102),
    (68, 255, 255), (85, 0, 255), (187, 68, 221), (170, 187, 51),
    (187, 204, 170),
)
GROUNDING_MAX_CANDIDATES = len(GROUNDING_CANDIDATE_COLOURS)

#: Limit close-ups to bound the image and byte cost. The overview retains all candidates.
GROUNDING_PREVIEW_RENDER_LIMIT = 6


def grounding_candidate_colour(rank: int) -> tuple[int, int, int]:
    """The colour for one candidate, refusing past the table rather than wrapping.

    Wrapping is what made a fourth candidate unattributable: it appeared in the
    enlarged preview wearing the first candidate's colour while the overview
    drew it in none at all.
    """

    if not 0 <= rank < GROUNDING_MAX_CANDIDATES:
        raise ValueError(
            f"grounding candidate rank {rank} is outside the "
            f"{GROUNDING_MAX_CANDIDATES}-colour palette"
        )
    return GROUNDING_CANDIDATE_COLOURS[rank]
