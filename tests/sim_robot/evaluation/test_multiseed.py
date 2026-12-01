from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from so101_sim_robot.cli import parse_args
from so101_sim_robot.evaluation import benchmark
from so101_sim_robot.evaluation.storage import append_jsonl
from so101_sim_robot.pbench.multiseed import (
    build_multiseed_summary,
    multiseed_markdown,
    parse_seeds,
)
from so101_sim_robot.pbench.results import RESULT_SCHEMA
from so101_sim_robot.simulation.video import VIDEO_LAYOUT

LAYOUT_FILE = (
    Path(__file__).resolve().parents[3]
    / "configs/so101-sim-robot/pbench_layouts.template.json"
)
BASE = [
    "benchmark",
    "--suite",
    "pbench_v1",
    "--layout-file",
    "/tmp/pbench.json",
    "--provider",
    "openpi",
    "--checkpoint",
    "/tmp/checkpoint",
    "--egl-device",
    "0",
]


def test_parse_seeds_ranges_and_lists() -> None:
    assert parse_seeds("42-46") == (42, 43, 44, 45, 46)
    assert parse_seeds("7, 3,10-11") == (7, 3, 10, 11)
    for bad in ("", "42,42", "46-42", "a", "-1"):
        with pytest.raises(ValueError):
            parse_seeds(bad)


def test_cli_inference_seeds() -> None:
    assert parse_args(BASE).inference_seeds is None  # resolved to 42-46 at run time
    assert parse_args([*BASE, "--inference-seeds", "42"]).inference_seeds == (42,)
    assert parse_args([*BASE, "--inference-seeds", "1-3"]).inference_seeds == (1, 2, 3)
    for extra in (
        ["--inference-seeds", "1,1"],
        ["--inference-seeds", "-1"],
        ["--inference-seed", "42"],
        ["--seeds", "42"],
    ):
        with pytest.raises(SystemExit):
            parse_args([*BASE, *extra])
    aggregate = parse_args(["aggregate", "/tmp/out", "--inference-seeds", "42-43"])
    assert aggregate.command == "aggregate" and aggregate.inference_seeds == (42, 43)


def test_resolve_seeds(tmp_path: Path) -> None:
    resolve = benchmark._resolve_seeds
    ns = SimpleNamespace
    assert resolve(ns(inference_seeds=None), None) == (42, 43, 44, 45, 46)
    assert resolve(ns(inference_seeds=(7,)), None) == (7,)
    with pytest.raises(FileNotFoundError, match="multiseed.json"):
        resolve(ns(inference_seeds=None), tmp_path)
    (tmp_path / "multiseed.json").write_text(
        json.dumps({"schema": "so101-pbench-multiseed-v1", "seeds": [3, 4]})
    )
    assert resolve(ns(inference_seeds=None), tmp_path) == (3, 4)
    assert resolve(ns(inference_seeds=(3, 4)), tmp_path) == (3, 4)
    with pytest.raises(ValueError, match="does not match"):
        resolve(ns(inference_seeds=(3,)), tmp_path)


def _seed_run(seed: int, scores: dict[str, float], **immutable_extra):
    matrix = {"1-1": {"1": scores["1"], "2": scores["2"], "3": None}}
    total = scores["1"] + scores["2"]
    summary = {
        "schema": "so101-pbench-summary-v1",
        "suite_id": "pbench_v1",
        "provider_id": "openpi",
        "checkpoint": "/ckpt",
        "full_suite_completed": False,
        "selected_score": {"score": total, "out_of": 2},
        "by_task": {"1-1": {"score": total, "out_of": 2}},
        "matrix": matrix,
    }
    config = {
        "immutable": {
            "checkpoint": "/ckpt",
            "layouts_sha256": "abc",
            "control": {"inference_seed": seed, "execute_horizon": 50},
            **immutable_extra,
        }
    }
    return config, summary


def test_build_multiseed_summary_statistics() -> None:
    runs = {
        42: _seed_run(42, {"1": 1.0, "2": 0.0}),
        43: _seed_run(43, {"1": 0.5, "2": 0.5}),
        44: _seed_run(44, {"1": 0.0, "2": 0.0}),
    }
    summary = build_multiseed_summary(runs)
    score = summary["selected_score"]
    assert score["scores"] == [1.0, 1.0, 0.0]
    assert score["mean"] == pytest.approx(2 / 3)
    assert score["sd"] == pytest.approx(0.57735, abs=1e-5)
    assert score["ci95"] == pytest.approx(4.303 * 0.57735 / 3**0.5, abs=1e-4)
    assert summary["official_score"] is None
    assert summary["matrix"]["1-1"]["1"]["scores"] == [1.0, 0.5, 0.0]
    assert summary["matrix"]["1-1"]["3"] is None
    assert summary["runs"]["43"] == {"path": "seed43", "score": 1.0, "out_of": 2}
    text = multiseed_markdown(summary)
    assert "seed42 | seed43 | seed44" in text and "0.667 ± 0.577" in text


def test_build_multiseed_summary_ignores_physics_recording() -> None:
    first = _seed_run(42, {"1": 1.0, "2": 0.0})
    second = _seed_run(43, {"1": 1.0, "2": 0.0})
    second[0]["immutable"]["control"]["record_physics"] = True
    assert build_multiseed_summary({42: first, 43: second})["n_seeds"] == 2


def test_build_multiseed_summary_rejects_mismatched_runs() -> None:
    with pytest.raises(ValueError, match="beyond the inference seed"):
        build_multiseed_summary(
            {
                42: _seed_run(42, {"1": 1.0, "2": 0.0}),
                43: _seed_run(43, {"1": 1.0, "2": 0.0}, layouts_sha256="other"),
            }
        )
    config, summary = _seed_run(43, {"1": 1.0, "2": 0.0})
    with pytest.raises(ValueError, match="different inference_seed"):
        build_multiseed_summary({42: (config, summary)})


class _Supervisor:
    def __init__(self, *args, **kwargs):
        self.metadata = {
            "chunk_size": 50,
            "control_hz": 30,
            "capabilities": {"multiplex_sessions": True, "inference_seed": True},
        }
        self.warmup = {}
        self.process = SimpleNamespace(poll=lambda: None)

    def start(self):
        pass

    def close(self):
        pass


class _Broker:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def close(self):
        pass


def _fake_jobs(executed: list[str], fail_after: int | None = None):
    def run(*, jobs, **_):
        for index, (label, config) in enumerate(jobs):
            if fail_after is not None and index >= fail_after:
                raise RuntimeError("simulated crash")
            executed.append(label)
            output_dir = Path(config["output_dir"])
            video = output_dir / "videos" / f"{config['trial_id']}.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"x")
            seed = config["control"]["inference_seed"]
            append_jsonl(
                output_dir / "results.jsonl",
                {
                    "schema": RESULT_SCHEMA,
                    "trial_id": config["trial_id"],
                    "trial_hash": config["trial_hash"],
                    "task_id": config["task_id"],
                    "round": config["round"],
                    "status": "completed",
                    "score": 1.0 if seed % 2 else 0.5,
                    "success": seed % 2 == 1,
                    "video_layout": VIDEO_LAYOUT,
                    "video_path": f"videos/{config['trial_id']}.mp4",
                },
            )

    return run


def _args(tmp_path: Path, **overrides):
    values = {
        "suite": "pbench_v1",
        "provider": "openpi",
        "inference_batch_size": 1,
        "inference_batch_wait_ms": 2.0,
        "selected_trials": (("1-1", 1), ("1-1", 2)),
        "layout_file": LAYOUT_FILE,
        "execute_horizon": 50,
        "action_ema_alpha": 1.0,
        "inference_seeds": (42, 43),
        "home_tolerances_rad": (0.04,) * 6,
        "max_duration_s": None,
        "record_physics": False,
        "resume": None,
        "output_dir": tmp_path / "out",
        "response_timeout": 60,
        "parallel_trials": 2,
        "egl_device": [0],
        "control_hz": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    plugin = SimpleNamespace(
        descriptor=SimpleNamespace(inference_batch_sizes=(1,)),
        build_worker_launch=lambda *args: None,
    )
    prepared = SimpleNamespace(
        plugin=plugin,
        config={"project_root": str(tmp_path)},
        checkpoint=tmp_path / "ckpt",
        gpus=(0,),
    )
    monkeypatch.setattr(benchmark, "load_provider", lambda value: plugin)
    monkeypatch.setattr(benchmark, "prepare_provider", lambda *args: prepared)
    monkeypatch.setattr(benchmark, "WorkerSupervisor", _Supervisor)
    monkeypatch.setattr(benchmark, "InferenceBroker", _Broker)
    monkeypatch.setattr(benchmark, "build_provenance", lambda *args: {})


def test_multiseed_run_resume_and_aggregate(monkeypatch, tmp_path, fake_runtime):
    executed: list[str] = []
    monkeypatch.setattr(benchmark, "_run_trial_jobs", _fake_jobs(executed, 3))
    with pytest.raises(RuntimeError, match="simulated crash"):
        benchmark.run_evaluation(_args(tmp_path), {"output_root": str(tmp_path)})
    out = tmp_path / "out"
    assert executed == ["seed42/1-1_round1", "seed42/1-1_round2", "seed43/1-1_round1"]
    assert json.loads((out / "summary.json").read_text())["status"] == "incomplete"
    assert json.loads((out / "seed43/summary.json").read_text())["status"] == (
        "incomplete"
    )
    seed43 = json.loads((out / "seed43/config.json").read_text())
    assert seed43["immutable"]["control"]["inference_seed"] == 43

    executed.clear()
    monkeypatch.setattr(benchmark, "_run_trial_jobs", _fake_jobs(executed))
    with pytest.raises(ValueError, match="does not match"):
        benchmark.run_evaluation(
            _args(tmp_path, resume=out, output_dir=None, inference_seeds=(42,)),
            {"output_root": str(tmp_path)},
        )
    benchmark.run_evaluation(
        _args(tmp_path, resume=out, output_dir=None, inference_seeds=None),
        {"output_root": str(tmp_path)},
    )
    assert executed == ["seed43/1-1_round2"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["schema"] == "so101-pbench-multiseed-summary-v1"
    assert summary["seeds"] == [42, 43]
    assert summary["selected_score"]["scores"] == [1.0, 2.0]
    assert "seed42 | seed43" in (out / "summary.md").read_text()
    for seed in (42, 43):
        seed_summary = json.loads((out / f"seed{seed}/summary.json").read_text())
        assert seed_summary["schema"] == "so101-pbench-summary-v1"
    # trial hashes differ between seeds, so seed runs are never reused across seeds
    plans = [
        json.loads((out / f"seed{seed}/pbench_plan.json").read_text())
        for seed in (42, 43)
    ]
    assert (
        plans[0]["selected_trials"][0]["trial_hash"]
        != plans[1]["selected_trials"][0]["trial_hash"]
    )
    # aggregate CLI rebuilds the same top-level summary
    (out / "summary.json").unlink()
    benchmark.write_multiseed_summary(out, (42, 43))
    rebuilt = json.loads((out / "summary.json").read_text())
    assert rebuilt["selected_score"]["scores"] == [1.0, 2.0]


def test_single_seed_uses_the_same_layout(monkeypatch, tmp_path, fake_runtime):
    executed: list[str] = []
    monkeypatch.setattr(benchmark, "_run_trial_jobs", _fake_jobs(executed))
    benchmark.run_evaluation(
        _args(tmp_path, inference_seeds=(7,)), {"output_root": str(tmp_path)}
    )
    out = tmp_path / "out"
    assert executed == ["seed7/1-1_round1", "seed7/1-1_round2"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["seeds"] == [7]
    assert summary["selected_score"]["scores"] == [2.0]
    assert summary["selected_score"]["sd"] is None
    config = json.loads((out / "seed7/config.json").read_text())
    assert config["immutable"]["control"]["inference_seed"] == 7
