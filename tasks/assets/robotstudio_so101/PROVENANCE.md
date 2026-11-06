# Provenance

This directory vendors the `robotstudio_so101` model from MuJoCo Menagerie
(google-deepmind/mujoco_menagerie), originally the SO-101 arm from The Robot
Studio, developed by I2RT Robotics.

- Upstream: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101
- Pinned commit: 4c358ef9d9d7f32ca58b40b490884a0c1726a440
- License: Apache 2.0 (see LICENSE)

## Local modifications

- Removed the upstream `so101.png` render preview to keep the wheel small.
- `so101.xml`: removed the wrist camera's physical intrinsics (sensorsize/focal)
  and set an explicit `fovy="48.5"`, so the simulator's fovy-based FOV
  randomization keeps working (MuJoCo ignores `fovy` when physical intrinsics
  are present). A notice comment near the top of `so101.xml` records this.
  The value 48.5 degrees is the vertical FOV equivalent of the original
  intrinsics: `2 * atan(0.00324 / (2 * 0.0036)) ~= 48.5`.
- `so101.xml`: changed the `gripperframe` site quaternion from `1 0 1 0` to
  `0 0 1 0` (upstream used `1 0 1 0`). The library's convention is that the TCP
  site's local z axis is the gripper "forward" direction (wrist toward
  fingertips); TCP-orientation observations depend on it. (The look-at task
  uses the wrist camera optical axis, not this site.)
  The site position is unchanged from upstream.
- `so101.xml`: changed the yellow structural-plastic materials to white
  (`0.92 0.92 0.92 1`). The black servo materials are unchanged.
- `so101.xml`: named the three gripper collision-mesh geoms
  `fixed_jaw_mesh0`, `moving_jaw_mesh0`, and `moving_jaw_mesh1` for stable
  diagnostics. Their geometry and physical parameters are unchanged.
- `so101.xml`: translated the wrist camera plate collision box `camera_box2`
  and the camera-mount visual mesh by (-3.42, -6.94, +21.27) mm in the
  `camera_mount` frame, preserving their relative pose. The collision box
  moves from `-0.001 0.06 -0.04` to `-0.00442 0.05306 -0.01873`; the visual
  geom moves from `0 -0.000218 0.00095` to `-0.00342 -0.007158 0.02222`.
  Sizes and orientations are unchanged. This is a real-to-sim contact
  correction: replaying real microwave_v21 / toaster_v21 joint trajectories
  put the CAD plate 1-2 cm into the appliances at 50-180 N, while the real
  camera only grazed them. The direction is the panel offset of a mountable
  bracket variant. The `wrist_cam` pose and the `camera_box1` support collision
  remain unchanged. Explicit inertial parameters preserve the original
  MuJoCo 3.5.0 camera-mount mass (0.012 kg), center of mass and inertia, so
  moving the visual geom does not change robot dynamics. Rendered views now
  reflect the translated mount. Evidence:
  `artifacts/tasks/microwave/real2sim/02b_camera_plate/`, `02f_plate_other_tasks/`.
- `so101.xml`: real servo and printed-part limits (real2sim v1, 2026-11-03).
  - Joint `range` and the arm `ctrlrange` are the hard stops where the printed
    parts touch (exact mesh overlap): pan -116.0..+123.5, lift -109.0..+104.5,
    elbow -104.5..+90.5, wrist -106.5..+104.0, gripper -12.0..+119.5 deg.
    wrist_roll has no stop and keeps its range.  The gripper `ctrlrange`
    stays -10..100 deg, which is the 0..100 % command mapping.
  - `sts3215` uses the STS3215-C018 12 V datasheet with the LeRobot P
    coefficient 16: `kp` 19 N m/rad, `kv` 0.7, joint damping 0.6 (stall
    2.94 N m / no-load 4.9 rad/s), `frictionloss` 0.14; armature unchanged.
    The gripper torque limit is 1.47 N m (Max_Torque_Limit 500).  Upstream
    used kp 998.22 / kv 2.731 / frictionloss 0.052, which tracks commands
    almost rigidly.
  - Evidence: real microwave_v21 pos_action replayed two frames late follows
    the measured joints to about 1 deg with no time shift, and passes more
    clips than the old servo driven by the measured joints.
    `artifacts/tasks/microwave/202611031703_kinematic_v1/`,
    `artifacts/tasks/microwave/202611021631_servo_spec_probe/`,
    `artifacts/tasks/microwave/202611021720_review_followup/`.
- `so101.xml`: elbow servo refit (2026-11-04).  `sts3215_elbow` (elbow_flex only)
  uses `kp` 14, `kv` 0.3, `frictionloss` 0.23; joint damping stays 0.6.
  - In slow contact-free real data the elbow lags its command by 6.2 deg per N m
    of gravity torque with no constant offset; the 19/0.7 servo gave 3.8.  The
    other joints keep `sts3215`.
  - Fit on 33 microwave episodes (free-space measured joints only, not task
    success).  Elbow RMSE on held-out microwave 0.71 -> 0.56 deg, on all toaster
    episodes 0.83 -> 0.68 deg; median jaw-height error before drawer hooking
    +3.7 -> +0.3 mm.  `artifacts/tasks/microwave/202611041340_servo_alignment/`,
    `artifacts/tasks/microwave/202611041700_elbow_param_review/`.
- `so101.xml`: series link compliance and tight gripper boxes (2026-11-05).
  - `shoulder_lift_flex`, `elbow_flex_flex`, `wrist_flex_flex` (class
    `link_flex`): passive hinges coaxial with and right after each servo joint,
    so the link sags beyond the encoder.  Stiffness 1 / (0.85 c), c = 6.15 / 5.49
    / 16.22 deg/N m from the wrist-camera pegboard fit; critical damping at the
    reach pose.  `tasks/common/real_joints.py` shifts real commands by the sag at
    the microwave knob, faded out near home.
  - The unnamed fixed-jaw box and `moving_jaw_box1` are shrunk to the vertex
    bounds of the CAD they cover (half-height 18 -> 6 mm, half-width 10 -> 4.8 mm).
  - A-level real replay with the refit layouts: microwave 225 -> 251, toaster
    242 -> 280 in the fit (`artifacts/tasks/toaster_v2/202611051400_series_compliance/`);
    the production rerun gives 248 / 271, the gap being chaotic flips of
    threshold-edge episodes (`artifacts/tasks/toaster_v2/202611052200_compliance_merge/`).
  - The 13-value keyframe of `scene_box.xml` no longer matches `nq`.

The vendored `scene.xml` / `scene_box.xml` are kept for provenance only; the
runtime synthesizes its own scene wrappers and does not load them.
