"""Python 3.10-compatible JSON header plus named binary blob framing."""

import json
import struct

HEADER_PREFIX = struct.Struct("!I")
MAX_HEADER_BYTES = 1024 * 1024
MAX_BLOB_BYTES = 32 * 1024 * 1024
MAX_FRAME_BYTES = 64 * 1024 * 1024


class FramingError(RuntimeError):
    pass


def _read_exact(sock, size):
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("worker IPC connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock, header, blobs=None):
    blobs = blobs or {}
    if not isinstance(header, dict):
        raise TypeError("worker IPC header must be a dict")
    descriptors = []
    ordered = []
    total = 0
    for name, value in blobs.items():
        if not isinstance(name, str) or not name:
            raise TypeError("worker IPC blob names must be non-empty strings")
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("worker IPC blobs must be bytes-like")
        payload = bytes(value)
        if len(payload) > MAX_BLOB_BYTES:
            raise FramingError("worker IPC blob is too large: %s" % name)
        descriptors.append({"name": name, "size": len(payload)})
        ordered.append(payload)
        total += len(payload)
    document = dict(header)
    document["blobs"] = descriptors
    encoded = json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) > MAX_HEADER_BYTES:
        raise FramingError("worker IPC header is too large")
    if len(encoded) + total > MAX_FRAME_BYTES:
        raise FramingError("worker IPC frame is too large")
    sock.sendall(HEADER_PREFIX.pack(len(encoded)))
    sock.sendall(encoded)
    for payload in ordered:
        sock.sendall(payload)


def recv_message(sock):
    raw_size = _read_exact(sock, HEADER_PREFIX.size)
    header_size = HEADER_PREFIX.unpack(raw_size)[0]
    if header_size <= 0 or header_size > MAX_HEADER_BYTES:
        raise FramingError("invalid worker IPC header size: %s" % header_size)
    try:
        header = json.loads(_read_exact(sock, header_size).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise FramingError("invalid worker IPC JSON header: %s" % error) from error
    if not isinstance(header, dict):
        raise FramingError("worker IPC JSON header must be an object")
    descriptors = header.pop("blobs", [])
    if not isinstance(descriptors, list):
        raise FramingError("worker IPC blobs descriptor must be a list")
    blobs = {}
    total = header_size
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            raise FramingError("worker IPC blob descriptor must be an object")
        name = descriptor.get("name")
        size = descriptor.get("size")
        if not isinstance(name, str) or not name or name in blobs:
            raise FramingError("invalid or duplicate worker IPC blob name")
        if not isinstance(size, int) or size < 0 or size > MAX_BLOB_BYTES:
            raise FramingError("invalid worker IPC blob size for %s" % name)
        total += size
        if total > MAX_FRAME_BYTES:
            raise FramingError("worker IPC frame is too large")
        blobs[name] = _read_exact(sock, size)
    return header, blobs
