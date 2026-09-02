from __future__ import annotations

import numpy as np
import pytest

from tools.toaster_export_clips import ExportError, select_transfer_spans


class _Solver:
    def object_xy_m(self, joints_rad: np.ndarray, _location: str):
        return joints_rad[:2]

    def owner_center_m(self, owner: str):
        return np.array([1.0, 1.0]) if owner == "toaster" else np.zeros(2)


WANTED = (
    ("grasp", "front_container"),
    ("release", "toaster_left_slot"),
    ("grasp", "rear_container"),
    ("release", "toaster_right_slot"),
)


def test_exact_carry_count_is_not_rescored() -> None:
    spans = [(10, 20), (30, 40)]
    selected, diagnostics = select_transfer_spans(
        spans, np.zeros((41, 6)), WANTED, _Solver()
    )
    assert selected == spans
    assert diagnostics is None


def test_extra_mechanism_close_is_dropped_by_layout_residual() -> None:
    spans = [(10, 11), (20, 21), (30, 31)]
    joints = np.zeros((32, 6))
    joints[11, :2] = 1.0
    joints[20:22, :2] = 0.5
    joints[31, :2] = 1.0

    selected, diagnostics = select_transfer_spans(spans, joints, WANTED, _Solver())

    assert selected == [spans[0], spans[2]]
    assert diagnostics == {
        "method": "layout_anchor_residual_v1",
        "detected": [[10, 11], [20, 21], [30, 31]],
        "selected": [[10, 11], [30, 31]],
        "rms_error_mm": 0.0,
        "max_error_mm": 0.0,
    }


def test_extra_carry_selection_rejects_a_large_layout_miss() -> None:
    spans = [(10, 11), (20, 21), (30, 31)]
    joints = np.full((32, 6), 0.2)

    with pytest.raises(ExportError, match="best carry subset misses"):
        select_transfer_spans(spans, joints, WANTED, _Solver())
