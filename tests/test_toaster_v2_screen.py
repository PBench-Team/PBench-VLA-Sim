from __future__ import annotations

from tasks.toaster_v2.alignment.screen import (
    MAX_GRASP_MOVED_MM,
    MAX_RIM_N,
    MIN_MECHANISM_DRIVE,
    clip_metrics,
    rank_key,
    reject_reasons,
    screen_summary,
)


def _case(layout: int, task: str, episode: int, success: bool, diagnostics: dict) -> dict:
    return {
        "layout_id": layout,
        "task_id": task,
        "episode": episode,
        "success": success,
        "result": {"replay": {"diagnostics": diagnostics, "success": success}},
    }


def test_a_clean_mechanism_clip_is_accepted() -> None:
    metrics = clip_metrics(
        {
            "mechanism_drive": {"press_switch:black": 0.91},
            "seat_impact": {},
            "grasp_disturbance": {},
            "bystander_contact": {},
            "arm_collision": {},
            "carry_drop": {},
        }
    )
    assert reject_reasons(metrics) == ()
    assert metrics["min_mechanism_drive"] == 0.91


def test_a_sideways_press_is_rejected() -> None:
    metrics = clip_metrics({"mechanism_drive": {"press_switch:white": 0.621}})
    assert "mechanism_drive" in reject_reasons(metrics)
    assert MIN_MECHANISM_DRIVE > 0.621


def test_a_rim_catch_is_rejected_a_graze_is_not() -> None:
    hit = clip_metrics(
        {"seat_impact": {"left->rear_container": {"rim_n": 16.4, "peak_n": 31.0}}}
    )
    graze = clip_metrics(
        {"seat_impact": {"left->rear_container": {"rim_n": 3.5, "peak_n": 1.2}}}
    )
    assert "seat_rim" in reject_reasons(hit)
    assert reject_reasons(graze) == ()
    assert 3.5 < MAX_RIM_N <= 16.4


def test_a_mid_carry_drop_is_rejected() -> None:
    metrics = clip_metrics(
        {
            "carry_drop": {
                "left->rear_container": {"frames_early": 38, "fall_mm": 25.6}
            }
        }
    )
    assert reject_reasons(metrics) == ("carry_drop",)


def test_a_camera_bracket_hit_is_rejected() -> None:
    metrics = clip_metrics(
        {"arm_collision": {"camera_box2->toaster": {"peak_n": 32.5, "frames": 74}}}
    )
    assert reject_reasons(metrics) == ("arm_collision",)


def test_a_shoved_slice_is_rejected_settle_is_not() -> None:
    shove = clip_metrics({"grasp_disturbance": {"left@front_container": {"moved_mm": 19.2}}})
    settle = clip_metrics({"grasp_disturbance": {"left@front_container": {"moved_mm": 4.5}}})
    assert "grasp_disturbance" in reject_reasons(shove)
    assert reject_reasons(settle) == ()
    assert 4.5 < MAX_GRASP_MOVED_MM <= 19.2


def test_ranking_prefers_along_axis_drive_then_a_quiet_rim() -> None:
    better = clip_metrics({"mechanism_drive": {"move_slider:up": 0.93}})
    worse = clip_metrics(
        {
            "mechanism_drive": {"move_slider:up": 0.80},
            "seat_impact": {"left->toaster_right_slot": {"rim_n": 4.0}},
        }
    )
    assert rank_key(better) < rank_key(worse)


def test_screen_summary_collects_completeness_passers_and_flags_dirt() -> None:
    summary = {
        "cases": [
            _case(0, "task2", 40, True, {"mechanism_drive": {"move_slider:down": 0.90}}),
            _case(
                0,
                "task2",
                41,
                True,
                {"arm_collision": {"camera_box2->toaster": {"peak_n": 20.0}}},
            ),
            _case(0, "task2", 42, False, {"mechanism_drive": {"move_slider:down": 0.95}}),
            _case(0, "task2", 99, True, {"mechanism_drive": {"move_slider:down": 0.95}}),
        ]
    }
    report = screen_summary(summary, pool=[(0, "task2", 40), (0, "task2", 41), (0, "task2", 42)])
    assert report["completeness_passed"] == 2
    assert report["collectable"] == 2
    assert report["accepted"] == 1
    assert report["rejected"] == 1
    assert [row["episode"] for row in report["collectable_cases"]] == [40, 41]
    assert report["accepted_cases"][0]["episode"] == 40
    assert report["rejected_cases"][0]["reasons"] == ["arm_collision"]
    cell = next(row for row in report["cells"] if row["layout_id"] == 0 and row["task_id"] == "task2")
    assert cell["completeness_passed"] == 2
    assert cell["collectable"] == 2
    assert cell["accepted"] == 1
    assert cell["collectable_episodes"] == [40, 41]
    assert cell["accepted_episodes"] == [40]
    assert cell["shortfall"] == max(cell["quota"] - 2, 0)
