"""Per-episode motion style of the DESK01 expert (``tasks.common.motion_style``).

分布取自真机遥操数据集 desk01_v21 的分段统计（lognormal 中位数与 σ_log，或正态均值与标准差），
见 ``artifacts/tasks/desk01_v2/202611062055_sim_real_gap/README.md`` §2。
"""

from __future__ import annotations

import numpy as np

from tasks.common.motion_style import MotionStyle, MotionStyleSpec, sample_motion_style

# 与布局 RNG（default_rng(layout_seed)）隔离的独立流。
DESK_MOTION_STYLE_SALT = 0x44534B53

DESK_MOTION_STYLE_SPEC = MotionStyleSpec(
    task="desk01",
    # (median, sigma_log, low, high)；单位 s、m/s、°/s、m。
    lognormal={
        "start_idle_s": (0.85, 0.48, 0.30, 2.0),
        "end_idle_s": (0.50, 0.62, 0.15, 1.5),
        "transit_s": (2.59, 0.39, 1.2, 5.0),
        "descend_s": (0.93, 0.49, 0.40, 2.2),
        "lift_s": (0.42, 0.36, 0.25, 0.9),
        "transport_s": (1.13, 0.32, 0.60, 2.6),
        "descend_place_s": (0.40, 0.57, 0.20, 1.4),
        "release_s": (0.35, 0.25, 0.23, 0.7),
        "retreat_s": (0.75, 0.33, 0.40, 1.3),
        "home_s": (2.73, 0.26, 1.6, 4.4),
        "pause_s": (0.17, 0.48, 0.10, 0.5),
        "transit_eef_m_s": (0.22, 0.27, 0.12, 0.36),
        "descend_eef_m_s": (0.10, 0.23, 0.06, 0.15),
        "lift_eef_m_s": (0.21, 0.25, 0.12, 0.32),
        "transport_eef_m_s": (0.30, 0.22, 0.18, 0.45),
        "descend_place_eef_m_s": (0.19, 0.30, 0.10, 0.32),
        "home_eef_m_s": (0.23, 0.25, 0.14, 0.36),
        "transit_joint_deg_s": (92.0, 0.22, 55.0, 140.0),
        "transport_joint_deg_s": (84.0, 0.24, 50.0, 130.0),
        "home_joint_deg_s": (103.0, 0.19, 70.0, 140.0),
        "carry_rise_m": (0.138, 0.16, 0.10, 0.19),
        "release_rise_m": (0.071, 0.46, 0.025, 0.12),
        "release_open_delta_deg": (29.5, 0.35, 15.0, 60.0),
    },
    # (mean, std, low, high)，单位 °。
    normal={
        "approach_tilt_deg": (22.0, 12.0, 0.0, 45.0),
        "place_tilt_deg": (32.0, 16.0, 0.0, 55.0),
        "open_gripper_deg": (31.0, 7.6, 18.0, 47.0),
        "lift_tilt_deg": (22.0, 12.8, 0.0, 45.0),
    },
    # 抓取前最后一段的水平运动方向（相对 base→物体径向）：向外 / 侧向 / 向内的占比。
    azimuth_classes=(0.60, 0.32, 0.08),
    # 每个物体在这些位置各自按概率停一次（逐物体采样）：移向物块到其上方 3.5 cm 处悬停（transit）、
    # 合爪前（descend，真机这段的停顿在离物块 3 cm 以内）、合爪后抬起前（lift）、放置前在落点上方
    # 2.5 cm 悬停（descend_place）、松爪后撤离前（retreat）；搬运途中不停。
    # 概率 = 1 - (1 - 真机停顿率) / (1 - 结构停顿率)，结构停顿率是试采中没采样到停顿的物体
    # 在该段的 S3 停顿率（pause_attribution.py，v5e）：合爪后从静止起步抬起（0.49）、移向物块
    # （0.19）已超过真机（0.42、0.15），不再采样；合爪前 0.12、撤离前 0.16。
    pause_probability={
        "transit": 0.0,
        "descend": 0.18,
        "lift": 0.0,
        "descend_place": 0.0,
        "retreat": 0.17,
    },
    # 采样值乘以这个系数：S3 把停稳后的慢速段也算进静止，v4e 试采实测 end 中位数 0.79 s，
    # 采样中位数 0.50 s。放置对准段不拉长：按 1 / 0.7 拉长时 descend_place 0.46 / 0.40 s、
    # near_place 0.73 / 0.50 s，松爪段停顿率 0.39 / 0.10（不拉长 0.33 s、0.57 s）。
    duration_scale={"end_idle_s": 0.63},
)


def desk_motion_style(layout_seed: int) -> MotionStyle:
    """The style every planning, rollout and recording of ``layout_seed`` uses."""
    rng = np.random.default_rng([DESK_MOTION_STYLE_SALT, int(layout_seed)])
    return sample_motion_style(rng, DESK_MOTION_STYLE_SPEC)


__all__ = ["DESK_MOTION_STYLE_SALT", "DESK_MOTION_STYLE_SPEC", "desk_motion_style"]
