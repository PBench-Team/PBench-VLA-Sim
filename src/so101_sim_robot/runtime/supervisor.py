"""Foreground Worker process supervision and cleanup."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import IO

from so101_sim_robot.protocol.contracts import validate_handshake
from so101_sim_robot.providers.api import WorkerLaunch

from .ipc import WorkerConnection, WorkerListener


class WorkerSupervisor:
    def __init__(
        self,
        launch: WorkerLaunch,
        source_root: Path,
        provider_id: str,
        checkpoint: Path,
        log_path: Path,
        response_timeout: float,
        inference_batch_size: int = 1,
    ) -> None:
        self.launch = launch
        self.source_root = source_root.resolve()
        self.provider_id = provider_id
        self.checkpoint = checkpoint.resolve()
        self.log_path = log_path
        self.response_timeout = response_timeout
        self.inference_batch_size = int(inference_batch_size)
        self.listener: WorkerListener | None = None
        self.process: subprocess.Popen | None = None
        self.worker: WorkerConnection | None = None
        self.metadata: dict = {}
        self.warmup: object = None
        self._log_handle: IO[str] | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("a", encoding="utf-8")
        self.listener = WorkerListener()
        env = dict(os.environ)
        env.update(self.launch.env)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(self.source_root) + (
            os.pathsep + existing if existing else ""
        )
        env["SO101_SIM_WORKER_SOCKET"] = str(self.listener.path)
        env["SO101_SIM_WORKER_TOKEN"] = self.listener.token
        env.pop("SO101_SIM_INFERENCE_BATCH_SIZE", None)
        if self.inference_batch_size != 1:
            env["SO101_SIM_INFERENCE_BATCH_SIZE"] = str(self.inference_batch_size)
        self.process = subprocess.Popen(
            list(self.launch.argv),
            cwd=self.launch.cwd,
            env=env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + float(self.launch.startup_timeout)
        try:
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Worker exited during startup: {self.process.returncode}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Worker did not load within {self.launch.startup_timeout:g}s"
                    )
                try:
                    connection, hello = self.listener.accept(min(0.5, remaining))
                    break
                except (socket.timeout, TimeoutError):
                    continue
            metadata = validate_handshake(dict(hello.get("metadata") or {}))
            if metadata["provider_id"] != self.provider_id:
                raise ValueError("Worker Provider does not match selected Provider")
            if Path(metadata["model_path"]).resolve() != self.checkpoint:
                raise ValueError("Worker checkpoint does not match selected checkpoint")
            self.worker = WorkerConnection(connection, self.response_timeout)
            self.metadata = metadata
            self.warmup = hello.get("warmup")
            self.worker.request("ping")
        except Exception:
            self.close()
            raise

    def request(self, message_type: str, payload: dict | None = None) -> dict:
        if self.worker is None:
            raise RuntimeError("Worker is not running")
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Worker process has exited")
        value = dict(payload or {})
        if message_type in {"reset", "infer"}:
            value.setdefault("session_id", "benchmark")
        return self.worker.request(message_type, value)

    def request_batch(self, payloads: list[dict]) -> list[dict]:
        if self.worker is None:
            raise RuntimeError("Worker is not running")
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Worker process has exited")
        return self.worker.request_batch(payloads)

    def close(self) -> None:
        if self.worker is not None:
            try:
                self.worker.request("shutdown")
            except Exception:
                pass
            self.worker.close()
            self.worker = None
        process = self.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
        self.process = None
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def __enter__(self) -> "WorkerSupervisor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
