"""Visualise the SO101 gripper visual mesh vs. its grasp-collision geom set.

Renders three offscreen PNGs (visual-only, collision-only, overlay) plus prints a
table of every condim=6 grasp geom (shape / half-size / local position) for the
fixed finger (``gripper`` body) and moving finger (``moving_jaw_so101_v1`` body).

Headless friendly: forces ``MUJOCO_GL=egl`` if no GL backend is set.

    uv run --package so101-nexus-mujoco python \
        data_collection/diagnostics/visualize_gripper_collisions.py \
        --out-dir /tmp/gripper_viz
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

# group ids used by so101_new_calib.xml defaults
G_VISUAL = 2          # class="visual"
G_COLLISION = 3       # class="collision" + class="collision_gripper" (primitives)
G_COLLISION_MESH = 4  # class="collision_gripper_mesh" (split convex meshes)

_SHAPE = {
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}


def _default_model_path() -> Path:
    here = Path(__file__).resolve()
    # .../so101-nexus/data_collection/diagnostics/this.py
    root = here.parents[2]
    return (
        root
        / "packages/so101-nexus-core/src/so101_nexus_core/assets/SO101/so101_new_calib.xml"
    )


def _print_finger_table(model: mujoco.MjModel, body_name: str) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    print(f"\n=== {body_name}  (grasp geoms: condim=6) ===")
    print(f"{'name':<22}{'shape':<9}{'half-size (m)':<26}{'local pos (m)':<24}{'condim'}")
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] != body_id:
            continue
        if model.geom_contype[gid] == 0 or model.geom_condim[gid] != 6:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "<unnamed>"
        shape = _SHAPE.get(model.geom_type[gid], str(model.geom_type[gid]))
        size = model.geom_size[gid]
        pos = model.geom_pos[gid]
        size_s = " ".join(f"{v:+.4f}" for v in size)
        pos_s = " ".join(f"{v:+.4f}" for v in pos)
        print(f"{name:<22}{shape:<9}{size_s:<26}{pos_s:<24}{model.geom_condim[gid]}")


CONVEX_HULL = {"on": False}  # toggled by --convex-hull; shows the hull used for mesh collision


def _opt_for_groups(groups: set[int]) -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    for g in range(len(opt.geomgroup)):
        opt.geomgroup[g] = 1 if g in groups else 0
    if CONVEX_HULL["on"]:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 1
    return opt


def _render(model, data, cam, groups: set[int], width: int, height: int) -> np.ndarray:
    opt = _opt_for_groups(groups)
    with mujoco.Renderer(model, height=height, width=width) as r:
        r.update_scene(data, camera=cam, scene_option=opt)
        return r.render()


def _render_depth(model, data, cam, groups: set[int], width: int, height: int) -> np.ndarray:
    opt = _opt_for_groups(groups)
    with mujoco.Renderer(model, height=height, width=width) as r:
        r.enable_depth_rendering()
        r.update_scene(data, camera=cam, scene_option=opt)
        depth = r.render().copy()
        r.disable_depth_rendering()
    return depth


def _coverage(model, data, cam, width, height, tol: float):
    """Per-pixel: is the visual surface backed by a collision geom along the ray?

    Compares a visual-only depth map against a collision-only depth map.
    Returns (rgb overlay, stats dict).
    """
    dv = _render_depth(model, data, cam, {G_VISUAL}, width, height)
    dc = _render_depth(model, data, cam, {G_COLLISION, G_COLLISION_MESH}, width, height)
    far = max(float(dv.max()), float(dc.max()))
    bg = far - 1e-4
    vis = dv < bg          # ray hits a visual surface
    col = dc < bg          # ray hits a collision surface

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    # collision at/in front of the visual surface (within tol behind) -> covered
    covered = vis & col & (dc <= dv + tol)
    # collision present but recessed deeper than tol behind the visual shell
    recessed = vis & col & (dc > dv + tol)
    # visual surface with no collision anywhere along the ray
    uncovered = vis & ~col

    rgb[covered] = (60, 200, 60)      # green
    rgb[recessed] = (235, 170, 40)    # orange
    rgb[uncovered] = (220, 40, 40)    # red

    n = int(vis.sum())
    stats = {
        "visual_px": n,
        "covered_pct": 100.0 * covered.sum() / max(n, 1),
        "recessed_pct": 100.0 * recessed.sum() / max(n, 1),
        "uncovered_pct": 100.0 * uncovered.sum() / max(n, 1),
        "tol_mm": tol * 1e3,
    }
    return rgb, stats


def _save_png(path: Path, rgb: np.ndarray) -> None:
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    except ModuleNotFoundError:
        # Minimal PPM fallback if Pillow is unavailable.
        path = path.with_suffix(".ppm")
        with open(path, "wb") as f:
            f.write(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode())
            f.write(rgb.tobytes())
    print(f"  wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=_default_model_path())
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gripper_viz"))
    ap.add_argument("--gripper-open", type=float, default=0.6,
                    help="gripper joint angle (rad); larger = more open jaws")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--azimuth", type=float, default=130.0)
    ap.add_argument("--elevation", type=float, default=-15.0)
    ap.add_argument("--distance", type=float, default=0.16)
    ap.add_argument("--cover-tol", type=float, default=0.003,
                    help="depth tolerance (m) for 'collision backs the visual surface'")
    ap.add_argument("--multiview", action="store_true",
                    help="render coverage + overlay from a ring of angles")
    ap.add_argument("--convex-hull", action="store_true",
                    help="draw mesh collision geoms as the convex hull actually used for contact")
    ap.add_argument("--distinguish", action="store_true",
                    help="recolour visual (grey) vs collision (red prim / blue mesh) in one frame")
    args = ap.parse_args()
    CONVEX_HULL["on"] = args.convex_hull

    # MjSpec lets us enlarge the offscreen framebuffer (default 640x480).
    spec = mujoco.MjSpec.from_file(str(args.model))
    spec.visual.global_.offwidth = args.width
    spec.visual.global_.offheight = args.height
    model = spec.compile()
    data = mujoco.MjData(model)

    gjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    if gjid >= 0:
        data.qpos[model.jnt_qposadr[gjid]] = args.gripper_open
    mujoco.mj_forward(model, data)

    _print_finger_table(model, "gripper")
    _print_finger_table(model, "moving_jaw_so101_v1")

    # Aim a free camera at the centre of the two-finger assembly (midpoint of the
    # fixed gripper body, the moving jaw body, and the fingertip frame) so the
    # whole jaw is framed rather than just the tip.
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    fixed_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    lookat = (
        data.site_xpos[site_id]
        + data.xpos[fixed_bid]
        + data.xpos[moving_bid]
    ) / 3.0
    def make_cam(azimuth: float, elevation: float) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = args.distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        return cam

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nRendering to {args.out_dir} ...")

    if args.distinguish:
        # Recolour so visual vs collision are unmistakable, render two panels with the
        # SAME camera (left = visual only, right = collision only) and stitch them.
        #   visual geoms        -> solid grey  (what you see / what renders)
        #   collision primitive -> red         (box / sphere / capsule)
        #   collision mesh      -> blue, drawn as the convex hull used for contact
        for gid in range(model.ngeom):
            grp = int(model.geom_group[gid])
            model.geom_matid[gid] = -1  # drop material so geom_rgba actually applies
            if grp == G_VISUAL:
                model.geom_rgba[gid] = (0.72, 0.72, 0.72, 1.0)
            elif int(model.geom_contype[gid]) != 0 and grp in (G_COLLISION, G_COLLISION_MESH):
                if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                    model.geom_rgba[gid] = (0.20, 0.45, 1.0, 1.0)   # blue
                else:
                    model.geom_rgba[gid] = (1.0, 0.20, 0.20, 1.0)   # red
        CONVEX_HULL["on"] = True
        cam = make_cam(args.azimuth, args.elevation)
        vis = _render(model, data, cam, {G_VISUAL}, args.width, args.height)
        col = _render(model, data, cam, {G_COLLISION, G_COLLISION_MESH}, args.width, args.height)
        try:
            from PIL import Image, ImageDraw, ImageFont
            try:
                f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
            except OSError:
                f = ImageFont.load_default()

            def panel(arr, title, swatches):
                im = Image.fromarray(arr)
                d = ImageDraw.Draw(im)
                d.text((12, 10), title, fill=(255, 255, 255), font=f)
                for i, (c, t) in enumerate(swatches):
                    y = 46 + i * 32
                    d.rectangle([14, y + 4, 38, y + 24], fill=c)
                    d.text((46, y), t, fill=(235, 235, 235), font=f)
                return im

            a = panel(vis, "VISUAL  (what renders, never collides)",
                      [((184, 184, 184), "grey = visual mesh")])
            b = panel(col, "COLLISION  (what physics uses for contact)",
                      [((255, 60, 60), "red = primitive box/sphere/capsule"),
                       ((70, 130, 255), "blue = mesh, convex hull")])
            gap = 8
            out = Image.new("RGB", (a.width + b.width + gap, a.height), (20, 20, 20))
            out.paste(a, (0, 0))
            out.paste(b, (a.width + gap, 0))
            p = args.out_dir / "gripper_distinguish.png"
            out.save(p)
            print(f"  wrote {p}")
        except ModuleNotFoundError:
            _save_png(args.out_dir / "gripper_distinguish_visual.png", vis)
            _save_png(args.out_dir / "gripper_distinguish_collision.png", col)
        return

    if args.multiview:
        # Ring around the jaw + top + bottom, to confirm red (no-collision) regions
        # only ever fall on non-grasping shell surfaces.
        angle_views = [
            ("front", 180.0, -5.0),
            ("front_hi", 180.0, -45.0),
            ("side_L", 90.0, -10.0),
            ("side_R", 270.0, -10.0),
            ("back", 0.0, -10.0),
            ("top", 180.0, -80.0),
            ("bottom", 180.0, 60.0),
            ("threeq", 140.0, -18.0),
        ]
        print(f"\n{'view':<10}{'az':>6}{'el':>6}{'green%':>9}{'orange%':>9}{'red%':>8}")
        for tag, az, el in angle_views:
            cam = make_cam(az, el)
            overlay = _render(model, data, cam,
                              {G_VISUAL, G_COLLISION, G_COLLISION_MESH},
                              args.width, args.height)
            _save_png(args.out_dir / f"overlay_{tag}.png", overlay)
            cov_rgb, stats = _coverage(model, data, cam, args.width, args.height, args.cover_tol)
            _save_png(args.out_dir / f"coverage_{tag}.png", cov_rgb)
            print(f"{tag:<10}{az:6.0f}{el:6.0f}"
                  f"{stats['covered_pct']:8.1f}%{stats['recessed_pct']:8.1f}%{stats['uncovered_pct']:7.1f}%")
        return

    cam = make_cam(args.azimuth, args.elevation)
    views = {
        "1_visual": {G_VISUAL},
        "2_collision": {G_COLLISION, G_COLLISION_MESH},
        "3_overlay": {G_VISUAL, G_COLLISION, G_COLLISION_MESH},
    }
    for name, groups in views.items():
        rgb = _render(model, data, cam, groups, args.width, args.height)
        _save_png(args.out_dir / f"gripper_{name}.png", rgb)

    cov_rgb, stats = _coverage(model, data, cam, args.width, args.height, args.cover_tol)
    _save_png(args.out_dir / "gripper_4_coverage.png", cov_rgb)
    print(
        "\nCoverage of the visual surface by collision geoms "
        f"(tol {stats['tol_mm']:.0f} mm):\n"
        f"  green  covered (collision at/in front of surface): {stats['covered_pct']:5.1f}%\n"
        f"  orange collision present but recessed >tol behind : {stats['recessed_pct']:5.1f}%\n"
        f"  red    NO collision along the ray                 : {stats['uncovered_pct']:5.1f}%\n"
        f"  (visual pixels analysed: {stats['visual_px']})"
    )


if __name__ == "__main__":
    main()
