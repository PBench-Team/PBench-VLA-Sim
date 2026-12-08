"""Xiaomi Robotics XR0 checkpoint validation and Worker launch."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import offline_env, validate_base_config

CHECKPOINT_WEIGHT = Path("checkpoint/mp_rank_00_model_states.pt")


class XiaomiPlugin:
    descriptor = ProviderDescriptor(id="xiaomi", label="Xiaomi Robotics XR0", gpu_counts=(1,))

    def validate_config(self, raw: dict) -> dict:
        config = validate_base_config(
            raw,
            self.descriptor.id,
            {"control_mode", "training_task", "qwen_model_path", "use_bf16"},
        )
        options = config["options"]
        mode = options.get("control_mode", "joint")
        if mode not in {"joint", "eef"}:
            raise ValueError("xiaomi.options.control_mode must be joint or eef")
        training_task = options.get("training_task", "desk01")
        if not isinstance(training_task, str) or not training_task.strip():
            raise ValueError("xiaomi.options.training_task must be non-empty")
        qwen_value = options.get("qwen_model_path")
        if not isinstance(qwen_value, str) or not qwen_value.strip():
            raise ValueError("xiaomi.options.qwen_model_path must be a local model directory")
        qwen_path = Path(qwen_value).expanduser().resolve()
        if not qwen_path.is_dir() or not (qwen_path / "config.json").is_file():
            raise FileNotFoundError(f"Xiaomi Qwen model directory is incomplete: {qwen_path}")
        use_bf16 = options.get("use_bf16", True)
        if not isinstance(use_bf16, bool):
            raise ValueError("xiaomi.options.use_bf16 must be a boolean")
        if not use_bf16:
            raise ValueError("xiaomi.options.use_bf16 must be true for the XR0 BF16 model")
        options.update(
            {
                "control_mode": mode,
                "training_task": training_task.strip(),
                "qwen_model_path": str(qwen_path),
                "use_bf16": use_bf16,
            }
        )
        return config

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path:
        path = checkpoint.expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Xiaomi checkpoint directory does not exist: {path}")
        roots = [Path(value).resolve() for value in config["checkpoint_roots"]]
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(f"checkpoint is outside configured roots: {path}")
        config_path = path.parent / "config.py"
        if not config_path.is_file():
            raise FileNotFoundError(f"Xiaomi training config is missing: {config_path}")
        latest = path / "latest"
        if not latest.is_file() or not latest.read_text(encoding="utf-8").strip():
            raise FileNotFoundError(f"Xiaomi DeepSpeed latest marker is missing: {latest}")
        weights = path / CHECKPOINT_WEIGHT
        if not weights.is_file():
            raise FileNotFoundError(f"Xiaomi model weights are missing: {weights}")
        return path

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch:
        if len(gpus) not in self.descriptor.gpu_counts:
            raise ValueError(f"Xiaomi XR0 requires one model GPU, got {len(gpus)}")
        options = config["options"]
        argv = [
            config["python"],
            "-m",
            "so101_sim_robot.providers.xiaomi.worker",
            "--model-path",
            str(checkpoint),
            "--config-path",
            str(checkpoint.parent / "config.py"),
            "--control-mode",
            options["control_mode"],
            "--training-task",
            options["training_task"],
        ]
        if options["use_bf16"]:
            argv.append("--use-bf16")
        env = offline_env(gpus)
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "QWEN3_VL_MODEL": options["qwen_model_path"],
                "MIBOT_VLM_PATH": options["qwen_model_path"],
                "PYTHONPATH": config["project_root"],
                "MPLCONFIGDIR": str(
                    Path(tempfile.gettempdir()) / f"so101-xiaomi-matplotlib-{os.getuid()}"
                ),
            }
        )
        return WorkerLaunch(
            argv=tuple(argv),
            cwd=config["project_root"],
            env=env,
            startup_timeout=float(config["startup_timeout"]),
        )


PLUGIN = XiaomiPlugin()


__all__ = ["CHECKPOINT_WEIGHT", "PLUGIN", "XiaomiPlugin"]
