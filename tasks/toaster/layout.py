"""Numbered toaster layouts, and the sampler that perturbs them.

The numbered scenes stay the registered truth: every real clip's anchors
were solved against them.  What changed is that a scene no longer has to *be*
one of them.  ``sample_scene`` moves the objects off their anchor, the
replay's own anchor warp follows them with no new data and no new solve, and
``layout_id_for_scene`` still reports which anchor the result belongs to.

The perturbation window is measured, not assumed: single-axis shifts of +-16 mm
keep 94 percent of replays passing, +-24 mm keep 81 percent, and the feasible
region is speckled rather than a ball - layout0 ``task0`` fails at -24 and -16
on the container's x, passes at -8 and 0, fails at +8, passes at +16 and +24.
So there is no safe radius to declare and every sample has to be replayed and
scored before it becomes data.  Evidence:
``artifacts/tasks/toaster/202608272230_video_review_defects/perturb.py``.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Mapping, Sequence

from tasks.assets.toaster.model import ToasterScene

LAYOUT_IDS = (0, 1, 2, 3, 4)
DEFAULT_LAYOUT_ID = 0

OBJECTS = ("toaster", "container")

# The window ``perturb.py`` measured, per axis and per object.  It is a starting
# point for a sampler, not a guarantee for any one sample.
MAX_OBJECT_SHIFT_M = 0.016

# The widest sample this module can produce is 32 mm from its anchor, so the
# tolerance has to clear that.  The closest pair is layout2 and layout4 at 47 mm
# - they are the same scene with the toaster pushed 47 mm left partway through
# collection - and nearest-anchor still tells them apart for every legal sample:
# their container and their toaster ``y`` are identical, so only the toaster's
# ``x`` decides, and a +-16 mm draw cannot reach that pair's 23.5 mm midpoint.
LAYOUT_MATCH_TOLERANCE_M = 0.050

# Image order supplied for the physical 450 x 450 mm perforated work surface.
# +X points right and +Y points away from the robot (toward the image top).
#
# The placements are registered against the toaster_v21 real dataset rather
# than eyeballed from the reference photographs.  Each real grasp frame is pushed
# through the simulator's own SO101 model, which puts the bread's mid-plane
# between the jaw pads; a least-squares fit over those constraints gives the
# object translation, and a replay grid search resolves the residual millimetres.
# Evidence: artifacts/tasks/toaster/202608261241_real_sim_layout_gap/
# (fit_scene.py, grid_sweep.py, eval_matrix.py).  Replaying raw real joint
# trajectories lands 37/75 transfers here versus 3/75 with the earlier
# hand-placed coordinates.
TOASTER_LAYOUTS: Mapping[int, ToasterScene] = MappingProxyType(
    {
        0: ToasterScene(
            toaster_center_xy_m=(0.124, 0.331),
            bread_box_center_m=(-0.116, 0.270, 0.005),
        ),
        1: ToasterScene(
            toaster_center_xy_m=(0.070, 0.342),
            bread_box_center_m=(-0.128, 0.165, 0.005),
        ),
        2: ToasterScene(
            toaster_center_xy_m=(0.075, 0.330),
            bread_box_center_m=(0.166, 0.144, 0.005),
        ),
        3: ToasterScene(
            toaster_center_xy_m=(-0.045, 0.327),
            bread_box_center_m=(0.140, 0.243, 0.005),
        ),
        # Episodes 000172-000220: the operator pushed the toaster 47 mm left
        # partway through layout2's block and left the containers alone, so
        # this is layout2's container with a moved toaster, not a new photo.
        # Solving every episode's own grasp frames splits the block cleanly at
        # 000172 (ACTION_SPEC 1.1); the same estimator reproduces layout2's
        # registered x to 0.1 mm on the episodes before the step.
        4: ToasterScene(
            toaster_center_xy_m=(0.028, 0.330),
            bread_box_center_m=(0.166, 0.144, 0.005),
        ),
    }
)


def scene_for_layout(layout_id: int) -> ToasterScene:
    """Return the immutable scene matching an attached-image layout number."""

    if isinstance(layout_id, bool):
        raise KeyError(f"unknown toaster layout {layout_id!r}")
    try:
        return TOASTER_LAYOUTS[layout_id]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown toaster layout {layout_id!r}") from error


def shifted_scene(
    layout_id: int,
    *,
    toaster_shift_m: tuple[float, float] = (0.0, 0.0),
    container_shift_m: tuple[float, float] = (0.0, 0.0),
) -> ToasterScene:
    """One numbered layout with its two objects translated in the table plane.

    Translation only.  ``retarget`` warps the tool by the object offset and by
    the azimuth change that offset implies, and carries no object rotation at
    all, so a turned object is not compensated: 4 degrees already drops the pass
    rate to 81 percent and 8 degrees to 63.  Adding rotation means teaching the
    warp about it first, which invalidates every clip's calibration.
    """

    base = scene_for_layout(layout_id)
    return ToasterScene(
        toaster_center_xy_m=(
            base.toaster_center_xy_m[0] + float(toaster_shift_m[0]),
            base.toaster_center_xy_m[1] + float(toaster_shift_m[1]),
        ),
        toaster_yaw_rad=base.toaster_yaw_rad,
        bread_box_center_m=(
            base.bread_box_center_m[0] + float(container_shift_m[0]),
            base.bread_box_center_m[1] + float(container_shift_m[1]),
            base.bread_box_center_m[2],
        ),
        bread_box_yaw_rad=base.bread_box_yaw_rad,
    )


def sample_scene(
    layout_id: int,
    rng,
    *,
    max_shift_m: float = MAX_OBJECT_SHIFT_M,
    objects: Sequence[str] = OBJECTS,
) -> tuple[ToasterScene, dict[str, tuple[float, float]]]:
    """Draw one perturbed scene, and report the shift it used.

    The shift is reported because it belongs in the dataset next to the episode:
    a sample that passes is spatial coverage, and knowing how far it sits from
    its anchor is what makes the coverage measurable.
    """

    unknown = [name for name in objects if name not in OBJECTS]
    if unknown:
        raise ValueError(f"unknown toaster scene objects {unknown!r}")
    if max_shift_m < 0.0:
        raise ValueError("max_shift_m must not be negative")

    shifts = {
        name: (
            (
                float(rng.uniform(-max_shift_m, max_shift_m)),
                float(rng.uniform(-max_shift_m, max_shift_m)),
            )
            if name in objects
            else (0.0, 0.0)
        )
        for name in OBJECTS
    }
    scene = shifted_scene(
        layout_id,
        toaster_shift_m=shifts["toaster"],
        container_shift_m=shifts["container"],
    )
    return scene, shifts


def _distance_m(left: ToasterScene, right: ToasterScene) -> float:
    parts = (
        left.toaster_center_xy_m[0] - right.toaster_center_xy_m[0],
        left.toaster_center_xy_m[1] - right.toaster_center_xy_m[1],
        left.bread_box_center_m[0] - right.bread_box_center_m[0],
        left.bread_box_center_m[1] - right.bread_box_center_m[1],
    )
    return math.sqrt(sum(value * value for value in parts))


def layout_id_for_scene(
    scene: ToasterScene, *, tolerance_m: float = LAYOUT_MATCH_TOLERANCE_M
) -> int:
    """Return the numbered layout ``scene`` belongs to; reject untracked scenes.

    A sampled scene is still its anchor's layout - that is what picks its clip
    and names its S2 case - so the match is nearest-anchor inside a tolerance
    rather than equality.  Yaw is not perturbed and so is required to match.
    """

    candidates = [
        (_distance_m(scene, candidate), layout_id)
        for layout_id, candidate in TOASTER_LAYOUTS.items()
        if scene.toaster_yaw_rad == candidate.toaster_yaw_rad
        and scene.bread_box_yaw_rad == candidate.bread_box_yaw_rad
        and scene.bread_box_center_m[2] == candidate.bread_box_center_m[2]
    ]
    if not candidates:
        raise KeyError("toaster scene is not one of the numbered layouts")
    distance, layout_id = min(candidates)
    if distance > tolerance_m:
        raise KeyError(
            "toaster scene is not one of the numbered layouts: nearest is "
            f"layout{layout_id} at {distance * 1000.0:.1f} mm, over the "
            f"{tolerance_m * 1000.0:.0f} mm tolerance"
        )
    return layout_id


__all__ = [
    "DEFAULT_LAYOUT_ID",
    "LAYOUT_IDS",
    "LAYOUT_MATCH_TOLERANCE_M",
    "MAX_OBJECT_SHIFT_M",
    "OBJECTS",
    "TOASTER_LAYOUTS",
    "layout_id_for_scene",
    "sample_scene",
    "scene_for_layout",
    "shifted_scene",
]
