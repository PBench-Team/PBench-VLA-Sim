"""Dummy hold-pose Provider plugin for PBench smoke tests and custom templates."""

from __future__ import annotations

from pathlib import Path

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import (
    validate_base_config,
    validate_control_hz,
)


class DummyPlugin:
    descriptor = ProviderDescriptor(
        id="dummy",
        label="Dummy Hold-Pose Policy",
        gpu_counts=(0, 1),
        inference_batch_sizes=(1,),
    )

    def validate_config(self, raw: dict) -> dict:
        config = validate_base_config(
            raw,
            self.descriptor.id,
            {"control_hz", "chunk_size"},
        )
        options = config["options"]
        control_hz = validate_control_hz(
            options.get("control_hz", 30),
            context="dummy.options.control_hz",
        )
        chunk_size = options.get("chunk_size", 8)
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("dummy.options.chunk_size must be a positive integer")
        options["control_hz"] = control_hz
        options["chunk_size"] = chunk_size
        return config

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path:
        path = checkpoint.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"dummy checkpoint path does not exist: {path}")
        roots = [Path(value).resolve() for value in config["checkpoint_roots"]]
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(f"checkpoint is outside configured roots: {path}")
        return path

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch:
        if len(gpus) not in self.descriptor.gpu_counts:
            raise ValueError(f"dummy requires 0 or 1 GPU, got {len(gpus)}")
        options = config["options"]
        env = {"PYTHONUNBUFFERED": "1"}
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(value) for value in gpus)
        return WorkerLaunch(
            argv=(
                config["python"],
                "-m",
                "so101_sim_robot.providers.dummy.worker",
                "--model-path",
                str(checkpoint),
                "--control-hz",
                str(options["control_hz"]),
                "--chunk-size",
                str(options["chunk_size"]),
            ),
            cwd=config["project_root"],
            env=env,
            startup_timeout=float(config["startup_timeout"]),
        )


PLUGIN = DummyPlugin()

__all__ = ["DummyPlugin", "PLUGIN"]
