"""Per-episode motion style of the tic-tac-toe expert (``tasks.common.motion_style``).

分布取自真机遥操数据集 tic_tac_toe_v21 的分段统计（lognormal 中位数与 σ_log，或正态均值与
标准差），见 ``artifacts/tasks/desk01_v2/202611062055_sim_real_gap/README.md`` §2。
"""

from __future__ import annotations

import hashlib

import numpy as np

from tasks.common.motion_style import MotionStyle, MotionStyleSpec, sample_motion_style

TTT_MOTION_STYLE_SPEC = MotionStyleSpec(
    task="tic_tac_toe",
    # (median, sigma_log, low, high)；单位 s、m/s、°/s、m。
    lognormal={
        "start_idle_s": (1.04, 0.42, 0.40, 2.0),
        "end_idle_s": (0.73, 0.45, 0.25, 1.5),
        "transit_s": (3.50, 0.23, 2.0, 5.5),
        "descend_s": (1.17, 0.35, 0.55, 2.2),
        "lift_s": (0.47, 0.29, 0.28, 0.9),
        "transport_s": (1.46, 0.34, 0.75, 2.8),
        "descend_place_s": (0.77, 0.38, 0.40, 1.5),
        "release_s": (0.32, 0.38, 0.23, 0.7),
        "retreat_s": (0.69, 0.35, 0.40, 1.3),
        "home_s": (2.97, 0.22, 1.9, 4.5),
        "pause_s": (0.19, 0.51, 0.10, 0.5),
        "transit_eef_m_s": (0.20, 0.17, 0.14, 0.28),
        "descend_eef_m_s": (0.10, 0.24, 0.06, 0.15),
        "lift_eef_m_s": (0.19, 0.26, 0.11, 0.30),
        "transport_eef_m_s": (0.26, 0.22, 0.16, 0.40),
        "descend_place_eef_m_s": (0.13, 0.20, 0.08, 0.20),
        "home_eef_m_s": (0.29, 0.18, 0.18, 0.40),
        "transit_joint_deg_s": (94.0, 0.19, 60.0, 140.0),
        "transport_joint_deg_s": (79.0, 0.23, 50.0, 125.0),
        "home_joint_deg_s": (110.0, 0.16, 75.0, 140.0),
        "carry_rise_m": (0.120, 0.21, 0.08, 0.17),
        "release_rise_m": (0.041, 0.33, 0.020, 0.070),
        "release_open_delta_deg": (28.0, 0.27, 15.0, 45.0),
    },
    # (mean, std, low, high)，单位 °。
    normal={
        "approach_tilt_deg": (16.0, 8.0, 0.0, 35.0),
        "place_tilt_deg": (35.0, 13.0, 0.0, 55.0),
        "open_gripper_deg": (33.0, 7.0, 18.0, 47.0),
        "lift_tilt_deg": (26.3, 11.9, 0.0, 45.0),
    },
    # 抓取前最后一段的水平运动方向（相对 base→物体径向）：向外 / 侧向 / 向内的占比。
    azimuth_classes=(0.36, 0.55, 0.09),
    # 逐物体停顿概率 = 1 - (1 - 真机停顿率) / (1 - 结构停顿率)，结构停顿率是试采中没采样到
    # 停顿的物体在该段的 S3 停顿率（pause_attribution.py，v5e 45 条）：合爪后从静止起步抬起
    # （0.69）、拉长后的放置对准段（0.29）已超过真机（0.56、0.24），不再采样；合爪前 0.28。
    pause_probability={
        "transit": 0.39,
        "descend": 0.30,
        "lift": 0.0,
        "descend_place": 0.0,
        "retreat": 0.60,
    },
    # 采样值乘以这个系数。起止静止：S3 把起步前、停稳后的慢速段也算进静止，v4e 试采实测
    # 中位数比采样中位数长（start 1.34 / 1.04 s、end 0.89 / 0.73 s）。放置对准段：松爪以
    # STYLE_CHAIN_OVERLAP 接在 lower 上，夹爪在 lower 用掉 70 % 时长时就开张，S3 量到松爪起点为止，
    # 所以按 1 / 0.7 拉长（v4f 0.53 / 0.77 s → v5a 0.71 s）。
    duration_scale={
        "start_idle_s": 0.78,
        "end_idle_s": 0.82,
        "descend_place_s": 1.0 / 0.7,
    },
)


def ttt_motion_style(state_id: str, layout_seed: int) -> MotionStyle:
    """The episode's motion style; independent of the layout RNG and sampling attempt."""
    payload = f"tic-tac-toe-motion-style\0{state_id}\0{layout_seed}".encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return sample_motion_style(np.random.default_rng(seed), TTT_MOTION_STYLE_SPEC)


__all__ = ["TTT_MOTION_STYLE_SPEC", "ttt_motion_style"]
