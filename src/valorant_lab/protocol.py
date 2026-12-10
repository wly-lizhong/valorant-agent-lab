from __future__ import annotations
import json
import socket
import time


class RpcClient:
    """Local-only NDJSON RPC; bypasses HTTP proxy variables by using raw sockets."""

    def __init__(self, port: int, timeout: float = 60):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.socket.settimeout(timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = self.socket.makefile("rb")
        self.sequence = 0
        self.measure_timing = False
        self.last_timing = None
        self.allow_binary_rgb = False

    def call(self, command: str, **payload) -> dict:
        self.sequence += 1
        request = {"id": self.sequence, "command": command, **payload}
        started = time.perf_counter() if self.measure_timing else None
        self.socket.sendall(json.dumps(request, allow_nan=False).encode() + b"\n")
        line = self.reader.readline(16 * 1024 * 1024 + 1)
        header_received = time.perf_counter() if self.measure_timing else None
        if not line or not line.endswith(b"\n") or len(line) > 16 * 1024 * 1024:
            raise RuntimeError("Engine response missing, incomplete or oversized")
        data = json.loads(line)
        parsed = time.perf_counter() if self.measure_timing else None
        if data.get("id") != self.sequence:
            raise RuntimeError("RPC response ID mismatch")
        if not data.get("ok"):
            raise RuntimeError("Engine: " + str(data.get("error", "unknown error")))
        count = data.get('binary_rgb_bytes', 0)
        if type(count) is not int or not 0 <= count <= 16 * 1024 * 1024:
            raise RuntimeError('Invalid binary RGB size')
        if count:
            frame = data.get('frame')
            if (not self.allow_binary_rgb or not isinstance(frame, dict)
                    or frame.get('protocol') not in ('csgo-full-v1', 'source-plan-v2', 'sequence-realtime-v1')
                    or frame.get('rgb_transport') != 'raw-bytes-v1'
                    or type(frame.get('width')) is not int or type(frame.get('height')) is not int
                    or frame['width'] <= 0 or frame['height'] <= 0
                    or count != frame['width'] * frame['height'] * 3):
                raise RuntimeError('Unsolicited or mismatched binary RGB frame')
            # BufferedReader preserves bytes already read past the JSON newline.
            # Payload may contain newlines, NULs, or a partial next TCP packet.
            pixels = self.reader.read(count)
            if len(pixels) != count:raise RuntimeError('Incomplete binary RGB frame')
            frame['_rgb_bytes'] = pixels
        received = time.perf_counter() if self.measure_timing else None
        if self.measure_timing:
            self.last_timing = dict(send_wall=started, received_wall=received,
                parsed_wall=time.perf_counter(), header_received_wall=header_received,
                header_parsed_wall=parsed, response_bytes=len(line)+count, binary_rgb_bytes=count)
        return data

    def close(self):
        self.reader.close()
        self.socket.close()
