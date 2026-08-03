from __future__ import annotations

from tasks.desk01 import catalog
from tasks.desk01.web import server


def _raw_catalog() -> list[dict]:
    return [catalog.collapse_scene(scene) for scene in catalog.load_scenes()]


def test_web_classify_enumerate_and_export() -> None:
    d1 = _raw_catalog()[0]
    status, classified = server.classify(
        {
            "boxes": d1["boxes"],
            "blocks": d1["blocks"],
            "targets": d1["tasks"][0]["targets"],
        }
    )
    assert status == 200
    assert set(classified["subtasks"]) >= {"T1", "T2"}
    status, enumerated = server.enumerate(
        {"boxes": d1["boxes"], "blocks": d1["blocks"]}
    )
    assert status == 200 and enumerated["tasks"]
    status, exported = server.export(
        {"scenes": _raw_catalog(), "selection": [{"scene": "D1", "tasks": [0]}]}
    )
    assert status == 200
    assert exported["count"] == 1
    assert len(exported["tasks_jsonl"].splitlines()) == 1
    assert len(exported["scenes_jsonl"].splitlines()) == 1


def test_web_save_uses_injected_catalog_and_sample_is_guided(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "scenes.json"
    monkeypatch.setattr(server, "CATALOG_PATH", path)
    status, payload = server.save({"scenes": _raw_catalog()})
    assert status == 200
    assert [scene["scene_id"] for scene in payload["scenes"]] == ["D1", "D2"]
    status, sampled = server.sample_layout(
        {"scene_id": "D1", "task_index": 0, "layout_seed": 200000}
    )
    assert status == 200
    assert sampled["instance"]["sampling_mode"] == "initial_clearance_guided"

    status, sampled = server.sample_layout(
        {
            "scene_id": "D1",
            "task_index": 0,
            "layout_seed": 400000,
            "sampling_mode": "fixed_boxes",
        }
    )
    assert status == 200
    assert sampled["instance"]["sampling_mode"] == "fixed_boxes"
    assert [box["center_m"] for box in sampled["instance"]["boxes"]] == [
        [-0.06, 0.38, 0.0],
        [0.06, 0.38, 0.0],
    ]
