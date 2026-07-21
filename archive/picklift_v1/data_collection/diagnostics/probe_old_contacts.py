"""OLD vs NEW gripper: count & classify every cube contact (structural probe).

Tests the claim "old design makes a single contact point". It does not: the
old whole-jaw collision mesh (convex hull, condim=3) also contacts the cube and
embeds deeply; the old grasp detector simply hard-coded the two named pads and
ignored that hull. Static overlap snapshot (mj_forward), so absolute forces are
artefacts of the forced overlap -- the structure (which geoms / condim / count)
is the point. See PIPELINE.md s12.6.

Run from the repo so101-nexus dir:
    MUJOCO_GL=egl uv run --package so101-nexus-mujoco python \\
        data_collection/diagnostics/probe_old_contacts.py
"""
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

# repo root = .../so101-nexus/data_collection/diagnostics/<this file>
ROOT = Path(__file__).resolve().parents[3]
REL = ("so101-nexus/packages/so101-nexus-core/src/so101_nexus_core/"
       "assets/SO101/so101_new_calib.xml")
NEW_XML = ROOT / REL
ASSET_DIR = NEW_XML.parent
OLD_COMMIT = "3359a8a"          # last commit before the Menagerie port (b871054)
CUBE_HALF = 0.0125              # CubeObject default (25 mm cube)
GRIP_J = "gripper"


def _spec(xml_bytes=None, path=None):
    if xml_bytes is not None:
        tmp = ASSET_DIR / "_tmp_probe.xml"
        tmp.write_bytes(xml_bytes)
        try:
            return mujoco.MjSpec.from_file(str(tmp))
        finally:
            tmp.unlink()
    return mujoco.MjSpec.from_file(str(path))


def _gpos(model, data, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    return data.geom_xpos[gid].copy()


def analyse(tag, ref_fixed, ref_moving, *, xml_bytes=None, path=None):
    # pass 1: pick a closing angle whose ref-face gap lets the 25 mm cube overlap
    s0 = _spec(xml_bytes, path)
    m0 = s0.compile()
    d0 = mujoco.MjData(m0)
    jadr = m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, GRIP_J)]
    best = None
    for ang in np.linspace(-0.10, 1.2, 40):
        d0.qpos[:] = 0
        d0.qpos[jadr] = ang
        mujoco.mj_forward(m0, d0)
        pf, pm = _gpos(m0, d0, ref_fixed), _gpos(m0, d0, ref_moving)
        gap = float(np.linalg.norm(pf - pm))
        if 0.012 <= gap <= 0.024:
            score = abs(gap - 0.019)
            if best is None or score < best[0]:
                best = (score, ang, gap, (pf + pm) / 2)
    if best is None:
        d0.qpos[:] = 0
        d0.qpos[jadr] = 1.0
        mujoco.mj_forward(m0, d0)
        pf, pm = _gpos(m0, d0, ref_fixed), _gpos(m0, d0, ref_moving)
        best = (0.0, 1.0, float(np.linalg.norm(pf - pm)), (pf + pm) / 2)
    _, ang, gap, mid = best

    # pass 2: rebuild with a free cube at the midpoint, then snapshot contacts
    s = _spec(xml_bytes, path)
    body = s.worldbody.add_body(name="probe_cube", pos=mid.tolist())
    body.add_freejoint()
    body.add_geom(name="probe_cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[CUBE_HALF] * 3, rgba=[1, 0.2, 0.2, 1],
                  contype=1, conaffinity=1, condim=3)
    m = s.compile()
    d = mujoco.MjData(m)
    jadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, GRIP_J)]
    d.qpos[jadr] = ang
    mujoco.mj_forward(m, d)
    cube_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "probe_cube_geom")

    rows, fbuf = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if cube_gid not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == cube_gid else c.geom1
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other])
        if bname not in ("gripper", "moving_jaw_so101_v1"):
            continue
        mujoco.mj_contactForce(m, d, i, fbuf)
        rows.append(dict(
            geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}",
            body=bname, condim=int(m.geom_condim[other]),
            pen_mm=max(0.0, -c.dist) * 1000, force=abs(float(fbuf[0]))))

    print(f"\n========== {tag} ==========")
    print(f"closing angle={ang:.3f} rad, ref-face gap={gap*1000:.1f} mm, cube=25mm")
    print(f"TOTAL cube-vs-gripper contacts: {len(rows)}")
    print(f"{'geom':<34}{'body':<22}{'condim':>7}{'pen(mm)':>9}{'force(N)':>10}")
    side = {"gripper": 0, "moving_jaw_so101_v1": 0}
    for r in sorted(rows, key=lambda x: (x["body"], -x["force"])):
        side[r["body"]] += 1
        print(f"{r['geom']:<34}{r['body']:<22}{r['condim']:>7}"
              f"{r['pen_mm']:>9.2f}{r['force']:>10.2f}")
    print(f"per-side count: fixed(gripper)={side['gripper']}  "
          f"moving={side['moving_jaw_so101_v1']}")
    return rows


def main():
    old_xml = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", f"{OLD_COMMIT}:{REL}"])
    analyse("OLD design (3359a8a)", "static_finger_pad", "moving_finger_pad",
            xml_bytes=old_xml)
    analyse("NEW design (current)", "fixed_jaw_box4", "moving_jaw_box2",
            path=NEW_XML)


if __name__ == "__main__":
    main()
