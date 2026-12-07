# Tabletop Boxes & Blocks Assets

[English](README.md) | [中文](README.zh-CN.md)

This directory packages the three sorting boxes and three manipulation blocks originally exported in millimeters (`scale="0.001 0.001 0.001"` at runtime). Raw STLs are used for visual meshes, while physics collision uses exact geometric primitives so concave box interiors are not sealed by convex hulls.

## Asset Inventory

| Asset | Outer Dimensions / AABB (mm) | Collision Primitives |
| --- | --- | --- |
| Large box | `300×200×60`, opening `280×180` | Floor plate + 4 walls |
| Medium box | `200×200×60`, opening `180×180` | Floor plate + 4 walls |
| Small box | `100×100×60`, opening `80×80` | Floor plate + 4 walls |
| Cube | `30×30×30` | 1 box primitive |
| Cuboid | `30×50×30` | 1 box primitive |
| L-block | `60×80×30`, leg width `20` | 2 box primitives |

Original STL filenames carry `hole`, which is retained visually without hole-insertion task mechanics. Masses reflect calibrated simulation values recorded in `manifest.json`. Block contact parameters use `friction="1 0.05 0.0001"` (rolling friction lowered from `0.1` to `0.0001` so blocks settle naturally after tilted release rather than locking unphysically).

## Geometric Boundary & Containment Semantics

The small box has an `80×80 mm` top opening while the L-block bounding box spans `60×80 mm`, leaving zero longitudinal margin when axis-aligned (and exceeding `80 mm` projected span under any non-zero yaw or inner corner fillets). Full AABB containment is therefore retained only as a diagnostic metric.

Authoritative box containment samples solid points across the object's collision primitives: an object counts as placed inside a target box when its COM lies over the box opening, at least `50%` of its sampled volume projects inside the inner opening, it is supported by the target box through a contact chain, it is released from the robot arm, and it has no tabletop contact. This naturally accommodates tilted L-blocks, rim resting, and multi-block stacking.

## Shared Tabletop Frame

All boxes and blocks are mounted by task `environment.py` builders onto the shared `450×450 mm` tabletop (`tasks/common/scene_base.py`) with top surface `z = 0`, without introducing task-private ground planes or coordinate frames.

## Baseline Verification

Verified under MuJoCo compilation, 1 s physics settle, and multi-camera rendering:

- All box/block combinations compile cleanly;
- Maximum block center drift and lowest-point error after 1 s settle are `< 1 µm`;
- Maximum initial resting contact penetration is `~0.019 mm`;
- Wrist and third-person cameras render valid `640×480×3` RGB frames.

## License

Released under the repository's [Apache-2.0 License](../../../LICENSE).
