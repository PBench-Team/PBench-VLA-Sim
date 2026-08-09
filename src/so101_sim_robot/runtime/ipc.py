"""Runner side of one private Worker IPC session."""

from __future__ import annotations

import os
import secrets
import socket
import tempfile
import threading
import uuid
from pathlib import Path

from .framing import recv_message, send_message
from .worker import WORKER_PROTOCOL_VERSION


class WorkerListener:
    def __init__(self) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="s101sim-", dir="/tmp"))
        os.chmod(self.directory, 0o700)
        self.path = self.directory / "worker.sock"
        self.token = secrets.token_urlsafe(32)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.socket.listen(1)

    def accept(self, timeout: float) -> tuple[socket.socket, dict]:
        self.socket.settimeout(timeout)
        connection, _ = self.socket.accept()
        header, blobs = recv_message(connection)
        if blobs:
            connection.close()
            raise RuntimeError("worker hello cannot contain blobs")
        if header.get("protocol_version") != WORKER_PROTOCOL_VERSION:
            connection.close()
            raise RuntimeError("worker protocol is incompatible")
        if header.get("type") != "hello" or header.get("token") != self.token:
            connection.close()
            raise RuntimeError("worker hello or session token is invalid")
        return connection, header.get("payload") or {}

    def close(self) -> None:
        self.socket.close()
        try:
            self.path.unlink(missing_ok=True)
            self.directory.rmdir()
        except OSError:
            pass


class WorkerConnection:
    def __init__(self, connection: socket.socket, response_timeout: float) -> None:
        self.connection = connection
        self.connection.settimeout(response_timeout)
        self._lock = threading.Lock()

    def request(self, message_type: str, payload: dict | None = None) -> dict:
        payload = dict(payload or {})
        images = payload.pop("images", {})
        if not isinstance(images, dict):
            raise ValueError("worker infer images must be an object")
        roles = list(images)
        if roles:
            payload["image_roles"] = roles
        blobs = {f"image:{role}": value for role, value in images.items()}
        request_id = uuid.uuid4().hex
        with self._lock:
            send_message(
                self.connection,
                {
                    "protocol_version": WORKER_PROTOCOL_VERSION,
                    "type": message_type,
                    "request_id": request_id,
                    "payload": payload,
                },
                blobs,
            )
            response, response_blobs = recv_message(self.connection)
        if response_blobs:
            raise RuntimeError("worker response cannot contain blobs")
        if response.get("request_id") != request_id:
            raise RuntimeError("worker response request_id does not match")
        if not response.get("ok"):
            error = response.get("error") or {}
            raise RuntimeError(str(error.get("message") or error or "worker request failed"))
        return response.get("payload") or {}

    def request_batch(self, payloads: list[dict]) -> list[dict]:
        if not payloads:
            raise ValueError("worker batch payloads must be non-empty")
        items = []
        blobs = {}
        for index, value in enumerate(payloads):
            payload = dict(value)
            images = payload.pop("images", {})
            if not isinstance(images, dict):
                raise ValueError("worker infer images must be an object")
            roles = list(images)
            if roles:
                payload["image_roles"] = roles
            items.append(payload)
            blobs.update(
                {
                    f"item:{index}:image:{role}": image
                    for role, image in images.items()
                }
            )
        request_id = uuid.uuid4().hex
        with self._lock:
            send_message(
                self.connection,
                {
                    "protocol_version": WORKER_PROTOCOL_VERSION,
                    "type": "infer_batch",
                    "request_id": request_id,
                    "payload": {"items": items},
                },
                blobs,
            )
            response, response_blobs = recv_message(self.connection)
        if response_blobs:
            raise RuntimeError("worker response cannot contain blobs")
        if response.get("request_id") != request_id:
            raise RuntimeError("worker response request_id does not match")
        if not response.get("ok"):
            error = response.get("error") or {}
            raise RuntimeError(str(error.get("message") or error or "worker request failed"))
        payload = response.get("payload") or {}
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or len(results) != len(payloads):
            raise RuntimeError("worker batch response size does not match request")
        return results

    def close(self) -> None:
        try:
            self.connection.close()
        except OSError:
            pass
