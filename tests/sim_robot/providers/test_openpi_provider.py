from __future__ import annotations

import io
import os
import sys
import types
from enum import Enum
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from so101_sim_robot.providers.openpi.spec import OpenPIPlugin
from so101_sim_robot.providers.openpi.worker import OpenPIWorkerAdapter


class FakeModelType(Enum):
    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


class SimSO101Inputs:
    pass


class DeltaActions:
    pass


class AbsoluteActions:
    pass


class SimSO101Outputs:
    pass


class FakePolicy:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, np.ndarray]] = []
        self.batch_calls: list[tuple[int, dict, np.ndarray]] = []
        self.override: np.ndarray | None = None
        self._is_pytorch_model = False
        self._rng = 0
        self._sample_kwargs = {}

    def infer(self, observation, *, noise):
        self.calls.append((observation, np.asarray(noise).copy()))
        actions = self.override if self.override is not None else np.asarray(noise)[:, :6]
        return {"actions": actions, "policy_timing": {"infer_ms": 1.5}}

    def _input_transform(self, observation):
        prompt = observation["prompt"]
        return {
            "state": observation["observation.pos_state"],
            "image": {
                role: observation[f"observation.images.{role}"]
                for role in ("wrist", "left_rear", "right_rear")
            },
            "image_mask": {
                role: np.asarray(True)
                for role in ("wrist", "left_rear", "right_rear")
            },
            "tokenized_prompt": np.asarray(
                [sum(prompt.encode("utf-8"))], dtype=np.int32
            ),
            "tokenized_prompt_mask": np.asarray([True]),
        }

    def _sample_actions(self, rng, observation, *, noise):
        noise = np.asarray(noise)
        self.batch_calls.append((rng, observation, noise.copy()))
        return noise

    def _output_transform(self, output):
        return {"actions": np.asarray(output["actions"])[:, :6]}


class FakeObservation:
    @classmethod
    def from_dict(cls, value):
        return value


class FakeTree:
    @classmethod
    def map(cls, function, *values):
        first = values[0]
        if isinstance(first, dict):
            return {
                key: cls.map(function, *(value[key] for value in values))
                for key in first
            }
        return function(*values)


def _checkpoint(
    root: Path,
    config_name: str = "pi0_sim_so101_desk01_v2",
) -> Path:
    checkpoint = root / f"checkpoints/{config_name}/run/1000"
    checkpoint.mkdir(parents=True)
    (checkpoint / "_CHECKPOINT_METADATA").write_text("{}", encoding="utf-8")
    (checkpoint / "params").mkdir()
    (checkpoint / "params/_METADATA").write_text("{}", encoding="utf-8")
    norm = checkpoint / "assets/desk01_v2/norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_text("{}", encoding="utf-8")
    return checkpoint


def _data_home(root: Path) -> Path:
    data_home = root / "openpi-data"
    tokenizer = data_home / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"tokenizer")
    return data_home


def _raw_config(root: Path, python: Path, data_home: Path) -> dict:
    return {
        "project_root": str(root),
        "python": str(python),
        "checkpoint_roots": [str(root / "checkpoints")],
        "startup_timeout": 1200,
        "options": {
            "config_names": ["pi0_sim_so101_desk01_v2"],
            "data_home": str(data_home),
        },
    }


def _png(value: int) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.full((224, 224, 3), value, dtype=np.uint8)).save(
        stream,
        format="PNG",
    )
    return stream.getvalue()


def _fake_modules(
    root: Path,
    policy: FakePolicy,
    *,
    model_type: FakeModelType = FakeModelType.PI0,
    sim_units: bool = True,
    repo_ids: tuple[str, ...] = ("dataset_d1", "dataset_d2"),
    config_name: str = "pi0_sim_so101_desk01_v2",
    repo_id: str = "desk01_v2",
    valid_transforms: bool = True,
    control_hz: int = 25,
) -> dict[str, types.ModuleType]:
    config_source = root / "config.py"
    policy_source = root / "so101_policy.py"
    config_source.write_text("# config\n", encoding="utf-8")
    policy_source.write_text("# policy\n", encoding="utf-8")

    model_module = types.ModuleType("openpi.models.model")
    model_module.ModelType = FakeModelType
    model_module.Observation = FakeObservation
    models_module = types.ModuleType("openpi.models")
    models_module.__path__ = []
    models_module.model = model_module

    input_transforms = [SimSO101Inputs(), DeltaActions()]
    output_transforms = [AbsoluteActions(), SimSO101Outputs()]
    if not valid_transforms:
        input_transforms = [DeltaActions()]
    data_config = types.SimpleNamespace(
        data_transforms=types.SimpleNamespace(
            inputs=input_transforms,
            outputs=output_transforms,
        )
    )
    train_config = types.SimpleNamespace(
        name=config_name,
        model=types.SimpleNamespace(
            model_type=model_type,
            action_horizon=50,
            action_dim=32,
        ),
        data=types.SimpleNamespace(
            sim_units=sim_units,
            fps=control_hz,
            repo_id=repo_id,
            repo_ids=repo_ids,
            create=lambda assets, model: data_config,
        ),
        assets_dirs=root / "assets",
    )
    config_module = types.ModuleType("openpi.training.config")
    config_module.__file__ = str(config_source)
    config_module.get_config = lambda name: train_config
    training_module = types.ModuleType("openpi.training")
    training_module.__path__ = []
    training_module.config = config_module

    policy_config = types.ModuleType("openpi.policies.policy_config")
    policy_config.create_trained_policy = lambda config, path: policy
    so101_policy = types.ModuleType("openpi.policies.so101_policy")
    so101_policy.__file__ = str(policy_source)
    policies_module = types.ModuleType("openpi.policies")
    policies_module.__path__ = []
    policies_module.policy_config = policy_config
    policies_module.so101_policy = so101_policy

    jax_numpy = types.ModuleType("jax.numpy")
    jax_numpy.float32 = np.float32
    jax_numpy.asarray = np.asarray
    jax_module = types.ModuleType("jax")
    jax_module.__path__ = []
    jax_module.numpy = jax_numpy
    jax_module.tree = FakeTree
    jax_module.random = types.SimpleNamespace(
        key=lambda seed: int(seed),
        split=lambda key: (int(key) + 1, int(key) + 2),
        normal=lambda key, shape, dtype: np.random.default_rng(key)
        .standard_normal(shape)
        .astype(dtype),
    )
    openpi_module = types.ModuleType("openpi")
    openpi_module.__path__ = []
    return {
        "openpi": openpi_module,
        "openpi.models": models_module,
        "openpi.models.model": model_module,
        "openpi.training": training_module,
        "openpi.training.config": config_module,
        "openpi.policies": policies_module,
        "openpi.policies.policy_config": policy_config,
        "openpi.policies.so101_policy": so101_policy,
        "jax": jax_module,
        "jax.numpy": jax_numpy,
    }


def test_openpi_spec_requires_exact_complete_step(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    plugin = OpenPIPlugin()
    config = plugin.validate_config(_raw_config(tmp_path, python, data_home))

    assert config["python"] == str(python)
    assert plugin.validate_checkpoint(config, checkpoint) == checkpoint.resolve()
    launch = plugin.build_worker_launch(config, checkpoint, (7,))
    assert launch.argv[-2:] == ("--config-name", "pi0_sim_so101_desk01_v2")
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "7"
    assert launch.env["OPENPI_DATA_HOME"] == str(data_home.resolve())
    assert launch.startup_timeout == 1200

    with pytest.raises(ValueError, match="numeric-step"):
        plugin.validate_checkpoint(config, checkpoint.parent)
    (checkpoint / "params/_METADATA").unlink()
    with pytest.raises(FileNotFoundError, match="marker"):
        plugin.validate_checkpoint(config, checkpoint)


def test_openpi_spec_disables_xla_autotune_by_default(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    plugin = OpenPIPlugin()
    config = plugin.validate_config(_raw_config(tmp_path, python, data_home))

    with mock.patch.dict("os.environ", clear=False):
        os.environ.pop("XLA_FLAGS", None)
        launch = plugin.build_worker_launch(config, checkpoint, (7,))
    assert launch.env["XLA_FLAGS"] == "--xla_gpu_autotune_level=0"

    # 外部显式设的 XLA_FLAGS 排在后面；XLA 取最后一个同名 flag，仍然能覆盖默认值。
    with mock.patch.dict("os.environ", {"XLA_FLAGS": "--xla_gpu_autotune_level=4"}):
        launch = plugin.build_worker_launch(config, checkpoint, (7,))
    assert launch.env["XLA_FLAGS"] == (
        "--xla_gpu_autotune_level=0 --xla_gpu_autotune_level=4"
    )


def test_openpi_spec_rejects_bad_config(tmp_path: Path) -> None:
    _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    raw = _raw_config(tmp_path, Path(sys.executable), data_home)
    raw["options"]["config_names"] *= 2
    with pytest.raises(ValueError, match="duplicates"):
        OpenPIPlugin().validate_config(raw)
    raw["options"]["config_names"] = ["pi0_sim_so101_desk01_v2"]
    (data_home / "big_vision/paligemma_tokenizer.model").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        OpenPIPlugin().validate_config(raw)


def test_openpi_worker_maps_radians_training_data_and_request_seed(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    policy = FakePolicy()
    adapter = OpenPIWorkerAdapter(checkpoint, "pi0_sim_so101_desk01_v2")
    modules = _fake_modules(tmp_path, policy)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
    ):
        adapter.load()
        observation = {
            "images": {
                role: _png(index * 40)
                for index, role in enumerate(("wrist", "left_rear", "right_rear"))
            },
            "states": {"joint_position": [0.1, -0.2, 0.3, 1.4, 0.5, 0.6]},
            "prompt": "place the blocks",
            "inference_seed": 42,
        }
        first = adapter.infer("control-a", observation)
        second = adapter.infer("control-b", observation)
        observation["inference_seed"] = 43
        third = adapter.infer("control-a", observation)

    assert adapter.metadata["action_spec"]["units"] == "mujoco_radians"
    assert adapter.metadata["adapter_version"] == "openpi-sim-so101-radian-v2"
    assert "batching" not in adapter.metadata
    assert adapter.metadata["control_hz"] == 25
    assert adapter.metadata["chunk_size"] == 50
    assert [
        item["name"] for item in adapter.metadata["training_data"]["datasets"]
    ] == ["dataset_d1", "dataset_d2"]
    assert adapter.metadata["training_data"]["task"] == "desk01_v2"
    assert {
        item["robot_type"] for item in adapter.metadata["training_data"]["datasets"]
    } == {"sim_so101"}
    assert len(adapter.metadata["model_metadata"]["training_config_sha256"]) == 64
    assert first["actions"].shape == (50, 6)
    assert np.array_equal(first["actions"], second["actions"])
    assert not np.array_equal(first["actions"], third["actions"])
    assert policy.calls[0][0]["observation.pos_state"].shape == (6,)
    assert policy.calls[0][0]["observation.images.left_rear"][0, 0, 0] == 40
    assert policy.calls[0][0]["observation.images.wrist"][0, 0, 0] == 0
    assert "inference_batch_size_actual" not in first["timing"]


def test_openpi_worker_declares_50_hz_from_train_config(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    adapter = OpenPIWorkerAdapter(checkpoint, "pi0_sim_so101_desk01_v2")
    modules = _fake_modules(tmp_path, FakePolicy(), control_hz=50)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
    ):
        adapter.load()
    assert adapter.metadata["control_hz"] == 50


def test_openpi_worker_fixed_batch_pads_and_preserves_request_determinism(
    tmp_path: Path,
) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    policy = FakePolicy()
    modules = _fake_modules(tmp_path, policy)

    def observation(seed: int, value: int) -> dict:
        return {
            "images": {
                role: _png(value + index)
                for index, role in enumerate(("wrist", "left_rear", "right_rear"))
            },
            "states": {"joint_position": [value / 100] * 6},
            "prompt": f"place object {value}",
            "inference_seed": seed,
        }

    first_observation = observation(42, 10)
    second_observation = observation(43, 20)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict(
            "os.environ",
            {
                "OPENPI_DATA_HOME": str(data_home),
                "SO101_SIM_INFERENCE_BATCH_SIZE": "4",
            },
        ),
    ):
        adapter = OpenPIWorkerAdapter(checkpoint, "pi0_sim_so101_desk01_v2")
        adapter.load()
        first_batch = adapter.infer_batch(
            [("control-a", first_observation), ("control-b", second_observation)]
        )
        swapped_batch = adapter.infer_batch(
            [("control-b", second_observation), ("control-a", first_observation)]
        )

    assert adapter.metadata["adapter_version"] == "openpi-sim-so101-radian-batch4-v2"
    assert adapter.metadata["batching"] == {
        "mode": "fixed_padded",
        "batch_size": 4,
        "padding": "repeat_last",
    }
    assert policy.batch_calls[0][2].shape == (4, 50, 32)
    assert np.array_equal(policy.batch_calls[0][2][1], policy.batch_calls[0][2][2])
    assert np.array_equal(policy.batch_calls[0][2][2], policy.batch_calls[0][2][3])
    assert np.array_equal(first_batch[0]["actions"], swapped_batch[1]["actions"])
    assert np.array_equal(first_batch[1]["actions"], swapped_batch[0]["actions"])
    assert not np.array_equal(first_batch[0]["actions"], first_batch[1]["actions"])
    assert first_batch[0]["diagnostics"]["session_id"] == "control-a"
    assert first_batch[0]["timing"]["inference_batch_size_actual"] == 2
    assert first_batch[0]["timing"]["inference_batch_size_fixed"] == 4


def test_openpi_worker_declares_tic_tac_toe_single_dataset(tmp_path: Path) -> None:
    config_name = "pi0_sim_so101_tic_tac_toe_full"
    checkpoint = _checkpoint(tmp_path, config_name)
    data_home = _data_home(tmp_path)
    policy = FakePolicy()
    modules = _fake_modules(
        tmp_path,
        policy,
        config_name=config_name,
        repo_id="202608091036_v1_fixed",
        repo_ids=(),
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
    ):
        adapter = OpenPIWorkerAdapter(checkpoint, config_name)
        adapter.load()
    assert adapter.metadata["training_data"] == {
        "task": "tic_tac_toe",
        "data_mix": "202608091036_v1_fixed",
        "datasets": [
            {
                "name": "202608091036_v1_fixed",
                "weight": 1.0,
                "robot_type": "sim_so101",
            }
        ],
    }


@pytest.mark.parametrize(
    "config_name",
    (
        "pi05_pbench_so101_joint_full",
        "pi05_pbench_so101_joint_toaster_full",
    ),
)
def test_openpi_worker_declares_pbench_training_task(
    tmp_path: Path,
    config_name: str,
) -> None:
    checkpoint = _checkpoint(tmp_path, config_name)
    data_home = _data_home(tmp_path)
    modules = _fake_modules(
        tmp_path,
        FakePolicy(),
        model_type=FakeModelType.PI05,
        config_name=config_name,
        repo_id="pbench_so101_joint_full",
        repo_ids=("pbench_so101_joint_full",),
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
    ):
        adapter = OpenPIWorkerAdapter(checkpoint, config_name)
        adapter.load()
    assert adapter.metadata["training_data"]["task"] == "pbench_v1"


def test_openpi_worker_rejects_incompatible_policy_batch_api(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    policy = FakePolicy()
    del policy._rng
    with (
        mock.patch.dict(sys.modules, _fake_modules(tmp_path, policy)),
        mock.patch.dict(
            "os.environ",
            {
                "OPENPI_DATA_HOME": str(data_home),
                "SO101_SIM_INFERENCE_BATCH_SIZE": "2",
            },
        ),
        pytest.raises(RuntimeError, match="missing internal attributes"),
    ):
        OpenPIWorkerAdapter(
            checkpoint, "pi0_sim_so101_desk01_v2"
        ).load()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model_type": FakeModelType.PI0_FAST}, "model type"),
        ({"sim_units": False}, "sim_units"),
        ({"repo_ids": ("dataset", "dataset")}, "repo_ids"),
        ({"valid_transforms": False}, "MuJoCo-radian"),
    ],
)
def test_openpi_worker_rejects_incompatible_train_config(
    tmp_path: Path,
    kwargs: dict,
    message: str,
) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    adapter = OpenPIWorkerAdapter(checkpoint, "pi0_sim_so101_desk01_v2")
    with (
        mock.patch.dict(sys.modules, _fake_modules(tmp_path, FakePolicy(), **kwargs)),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
        pytest.raises(ValueError, match=message),
    ):
        adapter.load()


def test_openpi_worker_rejects_bad_actions_and_seed(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    data_home = _data_home(tmp_path)
    policy = FakePolicy()
    adapter = OpenPIWorkerAdapter(checkpoint, "pi0_sim_so101_desk01_v2")
    modules = _fake_modules(tmp_path, policy)
    observation = {
        "images": {role: _png(0) for role in ("wrist", "left_rear", "right_rear")},
        "states": {"joint_position": [0.0] * 6},
        "prompt": "place the blocks",
        "inference_seed": 1,
    }
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.dict("os.environ", {"OPENPI_DATA_HOME": str(data_home)}),
    ):
        adapter.load()
        policy.override = np.zeros((49, 6), dtype=np.float32)
        with pytest.raises(ValueError, match="expected"):
            adapter.infer("session", observation)
        policy.override = np.zeros((50, 6), dtype=np.float32)
        policy.override[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            adapter.infer("session", observation)
        observation["inference_seed"] = -1
        with pytest.raises(ValueError, match="inference_seed"):
            adapter.infer("session", observation)
