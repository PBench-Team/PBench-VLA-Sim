# Toaster Assets

[English](README.md) | [中文](README.zh-CN.md)

This directory packages 15 binary STL parts exported from the Onshape `toaster_assembly_v9.step` assembly (`Z-up`, meters, Medium resolution, runtime `scale="1 1 1"`).

`raw/` stores the renamed watertight source meshes, while [`manifest.json`](manifest.json) pins original part names, SHA-256 digests, bounding boxes, and coordinate frames. Because single convex hulls would seal hollow slots and cavities, the two bread containers plus `base_plate`, `toaster_body`, `top_cover`, `bread_slot_guide`, `button_frame`, and `slider_rail` are decomposed offline via CoACD 1.0.11 (`collision_spec.json` → `collision/`), so runtime simulation loads precomputed convex parts without requiring CoACD.

- **Bread containers**: Decomposed with a `1 mm` concavity threshold and fixed seed (76 convex hulls each), verified against `16³` interior cavity occupancy grids with zero false positives or false negatives.
- **Toaster body & slot guides**: Decomposed with per-part tolerances (`0.4 mm` threshold and up to 256 hulls on `bread_slot_guide`) and hard `52×36×37 mm` clearance gates covering the 20°-tilted resting slice pose so no convex hull encroaches into empty slot space. Slot target volumes use non-colliding MuJoCo sites, while bread slices, button faces, and the slider handle use exact geometric primitives. Per-part decomposition parameters and checksums are pinned in `collision_spec.json` and `collision/manifest.json`.

Offline regeneration command (not needed at simulation runtime):

```bash
uv run --extra collision-assets \
  python tools/generate_convex_collision.py \
  tasks/assets/toaster/collision_spec.json --force
```

## Vertical Alignment (`+30 mm` Upper Assembly Offset)

`toaster_body.stl` incorporates the `+30 mm` raised housing (`z = -24..86 mm` in part coordinates). At runtime the upper assembly (housing, top cover, slots, buttons, rocker, slider, and bread slices) is translated `+30 mm` along `+Z` while `base_plate` remains on the tabletop `z = 0`, placing the top of the toaster at `z = 141 mm` and matching physical `toaster.step` print dimensions (`base_plate 0..16`, `body 6..116`, `rail 51..115`, `slider shoe 67..99`, `slots 94..136 mm`).

## Filament Colors

Materials are generated directly from the Bambu PLA filament hex codes encoded in the CAD part names:

| Parts | Filament | Hex |
| --- | --- | --- |
| Base plate, slot guides, slider rail, black button | Black 10101 | `#000000` |
| Toaster body, bread slices | Yellow 10400 | `#F4EE2A` |
| Top cover | Dark Blue 10601 | `#0A2989` |
| Slider handle & shoe, button frame, rocker, bread containers | Gray 10103 | `#8E9089` |
| White button | White 10100 | `#FFFFFF` |

## Frame Recovery & Mechanism Kinematics

- **Coordinate frames**: Housing, bread slices, slider rail/handle, and internal rocker share the toaster assembly frame. The two buttons are exported in local part coordinates and translated by `(-0.014, -0.0655, 0.070) m` (white) and `(-0.036, -0.0655, 0.070) m` (black) to center inside the `x = ±36 mm` button-frame apertures (`8 mm` protrusion when released). `bread_box_part_1/2` share an interlocking dual-compartment frame (`2.921 mm` X-AABB overlap) moved rigidly as a single container unit rotated 90° CCW, while keeping separate child body names for `front` / `rear` task semantics.
- **Rocker switch**: Hinged about `Z` at `(0, -0.030, 0.070) m`; rotating the rocker from `0` to `0.160 rad` drives an `8 mm` opposing slide stroke across the coupled black (left) and white (right) buttons.
- **Slider stroke (`13.85 mm`)**: The left gray handle and slider shoe travel vertically along `Z` inside the fixed black rail's inner pocket (`z = 60.10..105.95 mm` pocket vs `z = 67.00..99.00 mm` shoe = `13.85 mm` stroke). Because the CAD exports the slider at mid-stroke, runtime shifts the slider up by `SLIDER_HOME_LIFT_M = 6.95 mm` to its upper home stop with joint range `[-0.01385, 0] m`.

## License

Released under the repository's [Apache-2.0 License](../../../LICENSE).
