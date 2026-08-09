"""Private multi-client inference broker for one Provider Worker."""

from __future__ import annotations

import math
import os
import secrets
import socket
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .framing import recv_message, send_message

BROKER_PROTOCOL_VERSION = "so101-sim-broker-v1"


def _compact_error(error: Exception, limit: int = 1000) -> str:
    value = " ".join(str(error or type(error).__name__).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


@dataclass
class _PendingInference:
    payload: dict
    enqueued: float = field(default_factory=time.perf_counter)
    completed: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: Exception | None = None


class InferenceBroker:
    def __init__(
        self,
        supervisor: Any,
        *,
        inference_batch_size: int = 1,
        inference_batch_wait_ms: float = 2.0,
    ) -> None:
        if inference_batch_size not in {1, 2, 4}:
            raise ValueError("broker inference batch size must be 1, 2, or 4")
        if (
            not math.isfinite(inference_batch_wait_ms)
            or inference_batch_wait_ms < 0
        ):
            raise ValueError("broker batch wait must be finite and non-negative")
        self.supervisor = supervisor
        self.inference_batch_size = int(inference_batch_size)
        self.inference_batch_wait_s = float(inference_batch_wait_ms) / 1000.0
        self.directory = Path(tempfile.mkdtemp(prefix="s101sim-broker-", dir="/tmp"))
        os.chmod(self.directory, 0o700)
        self.path = self.directory / "broker.sock"
        self.token = secrets.token_urlsafe(32)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.socket.listen(32)
        self.socket.settimeout(0.2)
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._batch_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._threads_lock = threading.Lock()
        self._forward_lock = threading.Lock()
        self._batch_condition = threading.Condition()
        self._pending: deque[_PendingInference] = deque()
        self.errors: list[str] = []

    def start(self) -> None:
        if self._accept_thread is not None:
            raise RuntimeError("inference broker is already running")
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="so101-inference-broker",
            daemon=True,
        )
        self._accept_thread.start()
        if self.inference_batch_size > 1:
            self._batch_thread = threading.Thread(
                target=self._batch_loop,
                name="so101-inference-batcher",
                daemon=True,
            )
            self._batch_thread.start()

    def _batch_loop(self) -> None:
        while not self._stop.is_set():
            scheduler_ready = time.perf_counter()
            with self._batch_condition:
                while not self._pending and not self._stop.is_set():
                    self._batch_condition.wait()
                    scheduler_ready = time.perf_counter()
                if self._stop.is_set():
                    break
                first = self._pending[0]
                deadline = first.enqueued + self.inference_batch_wait_s
                while (
                    len(self._pending) < self.inference_batch_size
                    and not self._stop.is_set()
                ):
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._batch_condition.wait(timeout=remaining)
                if self._stop.is_set():
                    break
                batch = [
                    self._pending.popleft()
                    for _ in range(
                        min(self.inference_batch_size, len(self._pending))
                    )
                ]
            dispatched = time.perf_counter()
            batch_wait_ms = (
                dispatched - max(scheduler_ready, batch[0].enqueued)
            ) * 1000.0
            arrival_span_ms = (batch[-1].enqueued - batch[0].enqueued) * 1000.0
            try:
                with self._forward_lock:
                    forwarded = time.perf_counter()
                    results = self.supervisor.request_batch(
                        [pending.payload for pending in batch]
                    )
                    worker_ms = (time.perf_counter() - forwarded) * 1000.0
                if len(results) != len(batch):
                    raise RuntimeError("Provider batch result count does not match request")
                for pending, value in zip(batch, results, strict=True):
                    result = dict(value)
                    timing = dict(result.get("timing") or {})
                    timing.update(
                        {
                            "broker_queue_ms": (
                                dispatched - pending.enqueued
                            )
                            * 1000.0,
                            "broker_worker_round_trip_ms": worker_ms,
                            "broker_batch_wait_ms": batch_wait_ms,
                            "broker_batch_arrival_span_ms": arrival_span_ms,
                            "inference_batch_size_actual": len(batch),
                            "inference_batch_size_fixed": self.inference_batch_size,
                        }
                    )
                    result["timing"] = timing
                    pending.result = result
            except Exception as error:
                for pending in batch:
                    pending.error = error
            finally:
                for pending in batch:
                    pending.completed.set()

        error = RuntimeError("inference broker is closing")
        with self._batch_condition:
            pending = list(self._pending)
            self._pending.clear()
        for item in pending:
            item.error = error
            item.completed.set()

    def _infer_batched(self, payload: dict) -> dict:
        pending = _PendingInference(payload)
        with self._batch_condition:
            if self._stop.is_set():
                raise RuntimeError("inference broker is closing")
            self._pending.append(pending)
            self._batch_condition.notify()
        pending.completed.wait()
        if pending.error is not None:
            raise pending.error
        if pending.result is None:
            raise RuntimeError("inference broker returned no batch result")
        return pending.result

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                connection, _ = self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                if not self._stop.is_set():
                    self.errors.append("broker listener closed unexpectedly")
                return
            thread = threading.Thread(
                target=self._serve_client,
                args=(connection,),
                name="so101-inference-client",
                daemon=True,
            )
            with self._threads_lock:
                self._client_threads.append(thread)
            thread.start()

    def _serve_client(self, connection: socket.socket) -> None:
        session_id = ""
        try:
            hello, blobs = recv_message(connection)
            if blobs:
                raise ValueError("broker hello cannot contain blobs")
            session_id = str(hello.get("session_id") or "")
            if (
                hello.get("protocol_version") != BROKER_PROTOCOL_VERSION
                or hello.get("type") != "hello"
                or hello.get("token") != self.token
                or not session_id
            ):
                raise ValueError("invalid broker hello")
            send_message(
                connection,
                {
                    "protocol_version": BROKER_PROTOCOL_VERSION,
                    "type": "hello",
                    "ok": True,
                    "session_id": session_id,
                },
            )
            while not self._stop.is_set():
                try:
                    header, blobs = recv_message(connection)
                except EOFError:
                    return
                request_id = header.get("request_id")
                try:
                    if header.get("protocol_version") != BROKER_PROTOCOL_VERSION:
                        raise ValueError("unsupported broker protocol")
                    if not isinstance(request_id, str) or not request_id:
                        raise ValueError("broker request_id is required")
                    message_type = header.get("type")
                    if message_type == "close":
                        send_message(
                            connection,
                            {
                                "protocol_version": BROKER_PROTOCOL_VERSION,
                                "type": "result",
                                "request_id": request_id,
                                "ok": True,
                                "payload": {"closed": True},
                            },
                        )
                        return
                    if message_type not in {"reset", "infer"}:
                        raise ValueError(f"unsupported broker request: {message_type!r}")
                    payload = dict(header.get("payload") or {})
                    roles = payload.pop("image_roles", [])
                    if roles:
                        payload["images"] = {
                            role: blobs[f"image:{role}"] for role in roles
                        }
                    elif blobs:
                        raise ValueError("broker received unexpected image blobs")
                    payload["session_id"] = session_id
                    if message_type == "infer" and self.inference_batch_size > 1:
                        result = self._infer_batched(payload)
                    else:
                        queued = time.perf_counter()
                        with self._forward_lock:
                            queue_ms = (time.perf_counter() - queued) * 1000.0
                            forwarded = time.perf_counter()
                            result = self.supervisor.request(message_type, payload)
                            worker_ms = (time.perf_counter() - forwarded) * 1000.0
                        result = dict(result)
                        timing = dict(result.get("timing") or {})
                        timing["broker_queue_ms"] = queue_ms
                        timing["broker_worker_round_trip_ms"] = worker_ms
                        result["timing"] = timing
                    send_message(
                        connection,
                        {
                            "protocol_version": BROKER_PROTOCOL_VERSION,
                            "type": "result",
                            "request_id": request_id,
                            "ok": True,
                            "payload": result,
                        },
                    )
                except Exception as error:
                    send_message(
                        connection,
                        {
                            "protocol_version": BROKER_PROTOCOL_VERSION,
                            "type": "error",
                            "request_id": request_id,
                            "ok": False,
                            "error": {
                                "code": type(error).__name__,
                                "message": _compact_error(error),
                            },
                        },
                    )
                    return
        except Exception as error:
            if not self._stop.is_set():
                self.errors.append(f"{session_id or 'unknown'}: {_compact_error(error)}")
        finally:
            try:
                connection.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        with self._batch_condition:
            self._batch_condition.notify_all()
        try:
            self.socket.close()
        except OSError:
            pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2)
            self._accept_thread = None
        if self._batch_thread is not None:
            self._batch_thread.join(timeout=2)
            self._batch_thread = None
        with self._threads_lock:
            threads = list(self._client_threads)
        for thread in threads:
            thread.join(timeout=2)
        try:
            self.path.unlink(missing_ok=True)
            self.directory.rmdir()
        except OSError:
            pass

    def __enter__(self) -> "InferenceBroker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class InferenceBrokerClient:
    def __init__(
        self,
        path: Path,
        token: str,
        session_id: str,
        *,
        timeout: float,
    ) -> None:
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(timeout)
        self.connection.connect(str(path))
        self._closed = False
        send_message(
            self.connection,
            {
                "protocol_version": BROKER_PROTOCOL_VERSION,
                "type": "hello",
                "token": token,
                "session_id": session_id,
            },
        )
        response, blobs = recv_message(self.connection)
        if blobs or response.get("ok") is not True:
            self.connection.close()
            raise RuntimeError("inference broker rejected client")

    def request(self, message_type: str, payload: dict | None = None) -> dict:
        payload = dict(payload or {})
        images = payload.pop("images", {})
        if not isinstance(images, dict):
            raise ValueError("broker request images must be an object")
        roles = list(images)
        if roles:
            payload["image_roles"] = roles
        request_id = uuid.uuid4().hex
        send_message(
            self.connection,
            {
                "protocol_version": BROKER_PROTOCOL_VERSION,
                "type": message_type,
                "request_id": request_id,
                "payload": payload,
            },
            {f"image:{role}": value for role, value in images.items()},
        )
        response, blobs = recv_message(self.connection)
        if blobs or response.get("request_id") != request_id:
            raise RuntimeError("invalid inference broker response")
        if response.get("ok") is not True:
            error = response.get("error") or {}
            raise RuntimeError(str(error.get("message") or error or "broker request failed"))
        return response.get("payload") or {}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.request("close")
        except Exception:
            pass
        try:
            self.connection.close()
        except OSError:
            pass

    def __enter__(self) -> "InferenceBrokerClient":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
