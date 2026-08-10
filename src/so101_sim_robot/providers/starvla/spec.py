"""StarVLA checkpoint validation and Worker launch."""

from __future__ import annotations

from pathlib import Path

from so101_sim_robot.providers.api import ProviderDescriptor, WorkerLaunch
from so101_sim_robot.providers.common import (
    offline_env,
    validate_base_config,
    validate_checkpoint_in_roots,
)


class StarVLAPlugin:
    descriptor = ProviderDescriptor(id="starvla", label="StarVLA", gpu_counts=(1,))

    def validate_config(self, raw: dict) -> dict:
        return validate_base_config(raw, self.descriptor.id, {"unnorm_key", "use_bf16"})

    def validate_checkpoint(self, config: dict, checkpoint: Path) -> Path:
        path = validate_checkpoint_in_roots(checkpoint, config["checkpoint_roots"])
        if path.suffix not in {".pt", ".safetensors"}:
            raise ValueError(f"unsupported StarVLA checkpoint suffix: {path.suffix}")
        return path

    def build_worker_launch(
        self,
        config: dict,
        checkpoint: Path,
        gpus: tuple[int, ...],
    ) -> WorkerLaunch:
        if len(gpus) not in self.descriptor.gpu_counts:
            raise ValueError(f"StarVLA requires one model GPU, got {len(gpus)}")
        options = config["options"]
        argv = [
            config["python"],
            "-m",
            "so101_sim_robot.providers.starvla.worker",
            "--model-path",
            str(checkpoint),
        ]
        if bool(options.get("use_bf16", True)):
            argv.append("--use-bf16")
        if options.get("unnorm_key"):
            argv.extend(["--unnorm-key", str(options["unnorm_key"])])
        return WorkerLaunch(
            argv=tuple(argv),
            cwd=config["project_root"],
            env=offline_env(gpus),
            startup_timeout=float(config["startup_timeout"]),
        )


PLUGIN = StarVLAPlugin()
