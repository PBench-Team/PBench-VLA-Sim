"""OpenPI simulation checkpoint validation and Worker launch."""

from __future__ import annotations

import os
from pathlib import Path

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import offline_env, validate_base_config

# XLA 默认会为每个 GEMM 现场跑基准挑最快 kernel，挑中哪个受当时的机器负载影响，
# 于是同一份权重在不同进程里会选到不同 kernel，动作差约 1e-4 rad——闭环里足够
# 让轨迹分叉。关掉自动调优换取跨进程逐位一致的推理。
DETERMINISTIC_XLA_FLAGS = "--xla_gpu_autotune_level=0"


def _xla_flags() -> str:
    """默认关掉 autotune；外部显式设的 XLA_FLAGS 排在后面，仍然能覆盖。"""

    inherited = os.environ.get("XLA_FLAGS", "").strip()
    return f"{DETERMINISTIC_XLA_FLAGS} {inherited}".strip()


def _config_name(config: dict, checkpoint: Path) -> str:
    allowed = set(config["options"]["config_names"])
    for root_value in config["checkpoint_roots"]:
        root = Path(root_value).resolve()
        try:
            relative = checkpoint.relative_to(root)
        except ValueError:
            continue
        if (
            len(relative.parts) == 3
            and relative.parts[0] in allowed
            and relative.parts[2].isdigit()
        ):
            return relative.parts[0]
    raise ValueError(
        "OpenPI checkpoint must be an allowed <config>/<run>/<numeric-step> directory: "
        f"{checkpoint}"
    )


def _validate_checkpoint_assets(path: Path) -> None:
    markers = (path / "_CHECKPOINT_METADATA", path / "params" / "_METADATA")
    for marker in markers:
        if not marker.is_file():
            raise FileNotFoundError(f"OpenPI checkpoint marker is missing: {marker}")
    if not any((path / "assets").glob("*/norm_stats.json")):
        raise FileNotFoundError(f"OpenPI checkpoint norm stats are missing: {path / 'assets'}")


class OpenPIPlugin:
    descriptor = ProviderDescriptor(
        id="openpi",
        label="OpenPI π0 / π0.5",
        gpu_counts=(1,),
        inference_batch_sizes=(1, 2, 4),
    )

    def validate_config(self, raw: dict) -> dict:
        config = validate_base_config(raw, self.descriptor.id, {"config_names", "data_home"})
        options = config["options"]
        config_names = options.get("config_names")
        if (
            not isinstance(config_names, list)
            or not config_names
            or any(
                not isinstance(value, str)
                or not value.strip()
                or Path(value).name != value
                for value in config_names
            )
        ):
            raise ValueError("openpi.options.config_names must be a non-empty name list")
        normalized_names = [value.strip() for value in config_names]
        if len(normalized_names) != len(set(normalized_names)):
            raise ValueError("openpi.options.config_names must not contain duplicates")

        data_home_value = str(options.get("data_home") or "").strip()
        data_home = Path(data_home_value).expanduser().resolve()
        tokenizer = data_home / "big_vision" / "paligemma_tokenizer.model"
        if not data_home_value or not data_home.is_dir():
            raise FileNotFoundError(f"OpenPI data_home does not exist: {data_home}")
        if not tokenizer.is_file():
            raise FileNotFoundError(f"OpenPI tokenizer is missing: {tokenizer}")
        options["config_names"] = normalized_names
        options["data_home"] = str(data_home)
        return config

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path:
        path = checkpoint.expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"OpenPI checkpoint directory does not exist: {path}")
        _config_name(config, path)
        _validate_checkpoint_assets(path)
        return path

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch:
        if len(gpus) != 1:
            raise ValueError(f"OpenPI requires one model GPU, got {len(gpus)}")
        config_name = _config_name(config, checkpoint)
        env = offline_env(gpus)
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "OPENPI_DATA_HOME": config["options"]["data_home"],
                "XLA_FLAGS": _xla_flags(),
            }
        )
        return WorkerLaunch(
            argv=(
                config["python"],
                "-m",
                "so101_sim_robot.providers.openpi.worker",
                "--model-path",
                str(checkpoint),
                "--config-name",
                config_name,
            ),
            cwd=config["project_root"],
            env=env,
            startup_timeout=float(config["startup_timeout"]),
        )


PLUGIN = OpenPIPlugin()
