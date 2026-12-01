"""Messages between HexaShell's simulator server and our policy service (numpy only, no pickle).

The two sides run different Pythons (HexaShell's RoboCasa venv, CPython 3.12; our `dem` conda env,
Python 3.11), so a message is plain data: a JSON header in which every numpy array is replaced by
{"__nd__": key}, plus the arrays as one .npz blob read with allow_pickle=False.

Frame: 8-byte big-endian length of the JSON, the JSON, 8-byte length of the npz, the npz.
"""
from __future__ import annotations

import io
import json
import socket
import struct

import numpy as np

MAX_BYTES = 256 << 20


class WireError(Exception):
    pass


def _pack(value, arrays: dict):
    if isinstance(value, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = value
        return {"__nd__": key}
    if isinstance(value, dict):
        return {str(k): _pack(v, arrays) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pack(v, arrays) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _unpack(value, arrays):
    if isinstance(value, dict):
        if set(value) == {"__nd__"}:
            return arrays[value["__nd__"]]
        return {k: _unpack(v, arrays) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(v, arrays) for v in value]
    return value


def encode(msg: dict) -> bytes:
    arrays: dict = {}
    head = json.dumps(_pack(msg, arrays)).encode()
    buf = io.BytesIO()
    if arrays:
        np.savez(buf, **arrays)
    blob = buf.getvalue()
    return struct.pack(">Q", len(head)) + head + struct.pack(">Q", len(blob)) + blob


def _read(sock: socket.socket, n: int) -> bytes:
    if n > MAX_BYTES:
        raise WireError(f"message of {n} bytes is too big")
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(min(n - len(out), 1 << 20))
        if not chunk:
            raise WireError("connection closed")
        out += chunk
    return bytes(out)


def send(sock: socket.socket, msg: dict) -> None:
    try:
        sock.sendall(encode(msg))
    except OSError as exc:
        raise WireError(str(exc)) from None


def recv(sock: socket.socket) -> dict:
    (n,) = struct.unpack(">Q", _read(sock, 8))
    head = json.loads(_read(sock, n))
    (m,) = struct.unpack(">Q", _read(sock, 8))
    arrays = {}
    if m:
        with np.load(io.BytesIO(_read(sock, m)), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    return _unpack(head, arrays)
