import json
from types import SimpleNamespace

import pytest
from so101_sim_robot.evaluation import benchmark


def test_worker_failure_writes_incomplete_summary_and_closes(monkeypatch, tmp_path):
    closed = []

    class FailedWorker:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("model failed to load")

        def close(self):
            closed.append(True)

    plugin = SimpleNamespace(
        descriptor=SimpleNamespace(inference_batch_sizes=(1,)),
        build_worker_launch=lambda *args: None,
    )
    prepared = SimpleNamespace(
        plugin=plugin, config={}, checkpoint=tmp_path / "ckpt", gpus=(0,)
    )
    monkeypatch.setattr(benchmark, "load_provider", lambda value: plugin)
    monkeypatch.setattr(
        benchmark, "repository_paths", lambda: SimpleNamespace(source_root=tmp_path)
    )
    monkeypatch.setattr(benchmark, "load_layouts", lambda *args: {})
    monkeypatch.setattr(benchmark, "_selected_rules", lambda *args: {})
    monkeypatch.setattr(benchmark, "prepare_provider", lambda *args: prepared)
    monkeypatch.setattr(benchmark, "WorkerSupervisor", FailedWorker)
    output = tmp_path / "out"
    args = SimpleNamespace(
        suite="pbench_v1",
        provider="lingbot_vla",
        inference_batch_size=1,
        selected_trials=(("1-1", 1),),
        layout_file=tmp_path / "layout.json",
        execute_horizon=8,
        action_ema_alpha=1.0,
        inference_seeds=(42,),
        home_tolerances_rad=(0.04,) * 6,
        max_duration_s=None,
        record_physics=False,
        resume=None,
        output_dir=output,
        response_timeout=60,
    )
    with pytest.raises(RuntimeError, match="model failed"):
        benchmark.run_evaluation(args, {"output_root": str(tmp_path)})
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "incomplete"
    assert summary["official_score"] is None
    assert summary["full_suite_completed"] is False
    assert json.loads((output / "multiseed.json").read_text())["seeds"] == [42]
    assert closed == [True]
