# Microwave Assets

[English](README.md) | [中文](README.zh-CN.md)

This directory packages the meter-unit AP242 Edition 2 `microwave.step` assembly export: 9 microwave part STLs plus `tiramisu.stl`. SHA-256 digests, bounding boxes, volumes, and triangle counts for every runtime mesh are pinned in [`manifest.json`](manifest.json).

## Coordinate Frame & Assembly Alignment

The 9 part STLs are transformed from local part coordinates into the root STEP assembly frame via STEP occurrence transforms before writing to `raw/` (including the 45° rotation and assembly translation that place the lever knob's long arm at the upper-right in its right-stop pose). Runtime materials use calibrated Bambu PLA filament hex colors rather than raw STEP RGB approximations: body/left-side/top in Bambu Green `#00AE42`, drawer in Orange `#FF6A13`, door in Red `#C12E1F`, knob and tiramisu in Yellow `#F4EE2A`, limit block in Cyan `#0086D6`, and backplate/knob-backing in Black `#000000`. `tiramisu.stl` is centered at its own AABB origin in meters.

- Assembly front faces `-Y`; up is `+Z`.
- Local assembly AABB is approximately `202.0 × 192.0 × 130.0 mm`.
- Fixed world root position: `(0.05643297, 0.436, 0.07752311) m` at the rear-right of the table (`11 mm` clearance from the backplate to the rear table edge, lowest point resting on `z = 0`, knob pivot centered at world `x = 0`, calibrated against real-robot `microwave_v21` replay under series compliance).
- Drawer slides along `-Y` over a `0–110 mm` stroke.
- Door hinges about `+Z` at the front-right corner over `0–150°`.
- Knob hinges about `+Y`: right stop `q = 0°`, left stop `q = -90°`, vertical midpoint `q = -45°` (symmetric `0–45°` angle relative to `+Z`).

## Tiramisu Prop

The tiramisu visual mesh spans approximately `35.3 × 35.3 × 22.7 mm`. Physics collision uses a matching box primitive (`15 g` mass) placed initially at `(-0.120, 0.220, 0.011851) m` on the front-left tabletop clear of the door and drawer sweep.

## Convex Collision Decomposition

`body`, `back`, `top`, `left`, `knob_bg`, `limit_block`, `drawer`, `door`, and `lever_knob` are decomposed offline with CoACD 1.0.11 into 533 convex hulls (`collision/`), while visual meshes disable collision. Protected cavity sampling across the main chamber, drawer interior, and door window verifies zero false-positive or false-negative occupancy. Regeneration command:

```bash
uv run --extra collision-assets python tools/generate_convex_collision.py \
  tasks/assets/microwave/collision_spec.json --force
```

## License

Released under the repository's [Apache-2.0 License](../../../LICENSE).
