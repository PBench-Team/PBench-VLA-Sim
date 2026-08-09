"""Python 3.10-compatible Provider-side request loop."""

import os
import socket
import traceback

from .framing import recv_message, send_message

WORKER_PROTOCOL_VERSION = "so101-sim-worker-v3"


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _jsonable(tolist())
    raise TypeError("value is not JSON serializable: %s" % type(value).__name__)


def _response(request_id, payload):
    return {
        "protocol_version": WORKER_PROTOCOL_VERSION,
        "type": "result",
        "request_id": request_id,
        "ok": True,
        "payload": _jsonable(payload),
    }


def _compact_error(error, limit=1000):
    value = " ".join(str(error or type(error).__name__).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def run_worker(adapter, socket_path=None, token=None):
    socket_path = socket_path or os.environ.get("SO101_SIM_WORKER_SOCKET")
    token = token or os.environ.get("SO101_SIM_WORKER_TOKEN")
    if not socket_path or not token:
        raise RuntimeError("SO101_SIM_WORKER_SOCKET and SO101_SIM_WORKER_TOKEN are required")
    connection = None
    try:
        adapter.load()
        warmup = adapter.warmup()
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.connect(socket_path)
        send_message(
            connection,
            {
                "protocol_version": WORKER_PROTOCOL_VERSION,
                "type": "hello",
                "token": token,
                "payload": {
                    "metadata": _jsonable(adapter.metadata),
                    "warmup": _jsonable(warmup),
                },
            },
        )
        while True:
            header, blobs = recv_message(connection)
            request_id = header.get("request_id")
            try:
                if header.get("protocol_version") != WORKER_PROTOCOL_VERSION:
                    raise ValueError("unsupported worker protocol")
                if not request_id:
                    raise ValueError("worker request_id is required")
                payload = header.get("payload") or {}
                message_type = header.get("type")
                if message_type == "ping":
                    result = {"pong": True}
                elif message_type == "reset":
                    session_id = str(payload.pop("session_id", ""))
                    if not session_id:
                        raise ValueError("worker reset session_id is required")
                    result = adapter.reset(
                        session_id,
                        str(payload.get("episode_id") or ""),
                        str(payload.get("prompt") or ""),
                    )
                elif message_type == "infer":
                    session_id = str(payload.pop("session_id", ""))
                    if not session_id:
                        raise ValueError("worker infer session_id is required")
                    observation = dict(payload)
                    roles = observation.pop("image_roles", [])
                    observation["images"] = {
                        role: blobs["image:%s" % role] for role in roles
                    }
                    result = adapter.infer(session_id, observation)
                elif message_type == "infer_batch":
                    items = payload.get("items")
                    if not isinstance(items, list) or not items:
                        raise ValueError("worker infer_batch items must be non-empty")
                    requests = []
                    for index, item in enumerate(items):
                        if not isinstance(item, dict):
                            raise ValueError("worker infer_batch item must be an object")
                        item = dict(item)
                        session_id = str(item.pop("session_id", ""))
                        if not session_id:
                            raise ValueError("worker infer_batch session_id is required")
                        roles = item.pop("image_roles", [])
                        item["images"] = {
                            role: blobs["item:%d:image:%s" % (index, role)]
                            for role in roles
                        }
                        requests.append((session_id, item))
                    infer_batch = getattr(adapter, "infer_batch", None)
                    if not callable(infer_batch):
                        raise ValueError("Provider does not support infer_batch")
                    result = {"results": infer_batch(requests)}
                elif message_type == "shutdown":
                    send_message(connection, _response(request_id, {"shutdown": True}))
                    break
                else:
                    raise ValueError("unsupported worker request type: %r" % message_type)
                send_message(connection, _response(request_id, result))
            except Exception as error:
                traceback.print_exc()
                send_message(
                    connection,
                    {
                        "protocol_version": WORKER_PROTOCOL_VERSION,
                        "type": "error",
                        "request_id": request_id,
                        "ok": False,
                        "error": {
                            "code": type(error).__name__,
                            "message": _compact_error(error),
                        },
                    },
                )
    finally:
        try:
            adapter.close()
        finally:
            if connection is not None:
                connection.close()
