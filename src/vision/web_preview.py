"""Headless, bounded web preview primitives for the unattended demo.

This module deliberately has no dependency on a web framework.  The camera and
model are owned by the runtime thread; this module only receives immutable
snapshots and serves the most recently encoded JPEG to browser clients.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from src.app.fall import FallDetectionResult
from src.vision.preview import DemoPreview, PreviewConfig, PreviewState
from src.vision.types import PoseResult


logger = logging.getLogger(__name__)
WEB_ASSET_DIRECTORY = Path(__file__).with_name("web")


@dataclass(frozen=True)
class WebPreviewConfig:
    """Validated settings for the local, read-only HTTP preview."""

    host: str = "0.0.0.0"
    port: int = 8080
    jpeg_quality: int = 82
    max_fps: int = 8
    max_clients: int = 4
    frame_stale_seconds: float = 3.0
    render_queue_size: int = 1

    def __post_init__(self) -> None:
        if self.host != "0.0.0.0":
            raise ValueError("DEMO_WEB_HOST must be exactly '0.0.0.0'")
        if not 1024 <= int(self.port) <= 65535:
            raise ValueError("DEMO_WEB_PORT must be an integer in [1024,65535]")
        if not 40 <= int(self.jpeg_quality) <= 95:
            raise ValueError("DEMO_WEB_JPEG_QUALITY must be an integer in [40,95]")
        if not 1 <= int(self.max_fps) <= 30:
            raise ValueError("DEMO_WEB_MAX_FPS must be an integer in [1,30]")
        if not 1 <= int(self.max_clients) <= 16:
            raise ValueError("DEMO_WEB_MAX_CLIENTS must be an integer in [1,16]")
        if not math.isfinite(float(self.frame_stale_seconds)) or not 0.1 <= float(
            self.frame_stale_seconds
        ) <= 60.0:
            raise ValueError("DEMO_WEB_FRAME_STALE_SECONDS must be finite and in [0.1,60]")
        if int(self.render_queue_size) != 1:
            raise ValueError("DEMO_WEB_RENDER_QUEUE_SIZE must be exactly 1")


@dataclass(frozen=True)
class RenderSnapshot:
    """Everything needed to render one inference result without touching hardware."""

    depth: np.ndarray
    sensor_confidence: np.ndarray
    pose: PoseResult
    detection: Optional[FallDetectionResult]
    preview_state: PreviewState
    captured_monotonic: float


@dataclass(frozen=True)
class EncodedFrame:
    sequence: int
    jpeg: bytes
    published_monotonic: float
    captured_monotonic: float


class LatestRenderSlot:
    """A one-item overwrite slot: producer never waits for the renderer."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._snapshot: Optional[RenderSnapshot] = None
        self._version = 0

    def publish(self, snapshot: RenderSnapshot) -> int:
        with self._condition:
            self._snapshot = snapshot
            self._version += 1
            self._condition.notify_all()
            return self._version

    def wait_for_newer(
        self, version: int, timeout: Optional[float] = None
    ) -> tuple[int, Optional[RenderSnapshot]]:
        with self._condition:
            if self._version <= version:
                self._condition.wait_for(lambda: self._version > version, timeout=timeout)
            return self._version, self._snapshot

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()


class LatestFrameHub:
    """A condition-protected latest JPEG with no per-client frame queues."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: Optional[EncodedFrame] = None
        self._sequence = 0

    def publish(self, jpeg: bytes, *, captured_monotonic: Optional[float] = None) -> EncodedFrame:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("JPEG publication requires non-empty bytes")
        now = time.monotonic()
        with self._condition:
            self._sequence += 1
            self._frame = EncodedFrame(
                sequence=self._sequence,
                jpeg=bytes(jpeg),
                published_monotonic=now,
                captured_monotonic=now if captured_monotonic is None else float(captured_monotonic),
            )
            self._condition.notify_all()
            return self._frame

    def latest(self) -> Optional[EncodedFrame]:
        with self._condition:
            return self._frame

    def wait_for_newer(self, sequence: int, timeout: float = 1.0) -> Optional[EncodedFrame]:
        with self._condition:
            if self._frame is None or self._frame.sequence <= sequence:
                self._condition.wait_for(
                    lambda: self._frame is not None and self._frame.sequence > sequence,
                    timeout=timeout,
                )
            return self._frame if self._frame is not None and self._frame.sequence > sequence else None

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


class StatusStore:
    """Thread-safe, whitelist-only status state for the browser API."""

    schema_version = 1

    def __init__(self, *, started_at: Optional[datetime] = None) -> None:
        self._lock = threading.Lock()
        self._started_wall = started_at or datetime.now(timezone.utc)
        self._started_monotonic = time.monotonic()
        self._service_state = "STARTING"
        self._camera_state = "STARTING"
        self._last_frame_monotonic: Optional[float] = None
        self._stream: dict[str, Any] = {"fps": None, "frame_sequence": 0, "render_ms": None}
        self._pose: dict[str, Any] = {
            "backend": None,
            "person_present": False,
            "valid_keypoints": 0,
            "detection_confidence": None,
            "inference_ms": None,
        }
        self._fall: dict[str, Any] = {
            "backend": None,
            "state": "COLLECTING",
            "score": None,
            "threshold": None,
            "threshold_source": None,
            "readiness": 0.0,
            "valid_frame_ratio": None,
            "cooldown_remaining_seconds": 0.0,
            "alert_latched": False,
        }
        self._cloud: dict[str, Any] = {
            "state": "OFFLINE",
            "last_success_monotonic": None,
            "pending_alerts": 0,
            "dropped_alerts": 0,
            "settings_state": "CACHED",
        }

    def set_service_state(self, state: str) -> None:
        with self._lock:
            self._service_state = str(state)

    def update_camera(self, state: str, *, last_frame_monotonic: Optional[float] = None) -> None:
        with self._lock:
            self._camera_state = str(state)
            if last_frame_monotonic is not None:
                self._last_frame_monotonic = float(last_frame_monotonic)

    def update_stream(
        self, *, fps: Any = None, frame_sequence: Any = None, render_ms: Any = None
    ) -> None:
        with self._lock:
            if fps is not None:
                self._stream["fps"] = _finite_or_none(fps)
            if frame_sequence is not None:
                self._stream["frame_sequence"] = max(0, int(frame_sequence))
            if render_ms is not None:
                self._stream["render_ms"] = _finite_or_none(render_ms)

    def update_pose(
        self,
        *,
        backend: Optional[str] = None,
        person_present: Optional[bool] = None,
        valid_keypoints: Any = None,
        detection_confidence: Any = None,
        inference_ms: Any = None,
    ) -> None:
        with self._lock:
            if backend is not None:
                self._pose["backend"] = str(backend)
            if person_present is not None:
                self._pose["person_present"] = bool(person_present)
            if valid_keypoints is not None:
                self._pose["valid_keypoints"] = max(0, int(valid_keypoints))
            if detection_confidence is not None:
                self._pose["detection_confidence"] = _finite_or_none(detection_confidence)
            if inference_ms is not None:
                self._pose["inference_ms"] = _finite_or_none(inference_ms)

    def update_fall(self, **values: Any) -> None:
        allowed = set(self._fall)
        with self._lock:
            for key, value in values.items():
                if key not in allowed:
                    continue
                if key in {"score", "threshold", "readiness", "valid_frame_ratio", "cooldown_remaining_seconds"}:
                    # A no-decision deliberately clears score rather than retaining
                    # the prior value or presenting a misleading numeric zero.
                    self._fall[key] = _finite_or_none(value)
                elif key == "alert_latched":
                    self._fall[key] = bool(value)
                elif value is not None:
                    self._fall[key] = str(value)

    def update_cloud(self, **values: Any) -> None:
        allowed = set(self._cloud)
        with self._lock:
            for key, value in values.items():
                if key not in allowed:
                    continue
                if key in {"pending_alerts", "dropped_alerts"}:
                    self._cloud[key] = max(0, int(value))
                elif key == "last_success_monotonic":
                    self._cloud[key] = _finite_or_none(value)
                elif value is not None:
                    self._cloud[key] = str(value)

    def snapshot(self, *, clients: int = 0) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            last_frame = self._last_frame_monotonic
            last_success = self._cloud["last_success_monotonic"]
            camera_age = None if last_frame is None else max(0.0, (now - last_frame) * 1000.0)
            success_age = (
                None if last_success is None else max(0.0, now - float(last_success))
            )
            return {
                "schema_version": self.schema_version,
                "service": {
                    "state": self._service_state,
                    "started_at": self._started_wall.isoformat().replace("+00:00", "Z"),
                    "uptime_seconds": round(max(0.0, now - self._started_monotonic), 1),
                },
                "camera": {"state": self._camera_state, "last_frame_age_ms": camera_age},
                "stream": {
                    "fps": self._stream["fps"],
                    "frame_sequence": self._stream["frame_sequence"],
                    "render_ms": self._stream["render_ms"],
                    "clients": max(0, int(clients)),
                },
                "pose": dict(self._pose),
                "fall": dict(self._fall),
                "cloud": {
                    "state": self._cloud["state"],
                    "last_success_age_seconds": success_age,
                    "pending_alerts": self._cloud["pending_alerts"],
                    "dropped_alerts": self._cloud["dropped_alerts"],
                    "settings_state": self._cloud["settings_state"],
                },
            }


def make_starting_placeholder_jpeg(quality: int = 82) -> bytes:
    """Create the initial local-only frame shown before the first camera image."""
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    image[:] = (20, 24, 34)
    cv2.rectangle(image, (1, 1), (238, 238), (116, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "LUMISAFE", (55, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(image, "STARTING", (65, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (116, 220, 255), 1, cv2.LINE_AA)
    success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not success:
        raise RuntimeError("failed to encode web preview placeholder")
    return encoded.tobytes()


class RenderWorker:
    """Compose/encode snapshots in one background thread at a bounded cadence."""

    def __init__(
        self,
        slot: LatestRenderSlot,
        frame_hub: LatestFrameHub,
        status: StatusStore,
        preview_config: PreviewConfig,
        web_config: WebPreviewConfig,
        stop_event: threading.Event,
    ) -> None:
        self._slot = slot
        self._frame_hub = frame_hub
        self._status = status
        self._preview = DemoPreview(preview_config)
        self._config = web_config
        self._stop_event = stop_event
        self.fatal_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="lumisafe-render", daemon=True)
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._slot.wake()
        if self._started:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        version = 0
        failures = 0
        minimum_interval = 1.0 / float(self._config.max_fps)
        next_allowed = 0.0
        while not self._stop_event.is_set():
            version, snapshot = self._slot.wait_for_newer(version, timeout=0.5)
            if snapshot is None or self._stop_event.is_set():
                continue
            remaining = next_allowed - time.monotonic()
            if remaining > 0.0 and self._stop_event.wait(remaining):
                break
            # A newer frame that arrived while rate-limited replaces this one.
            newer_version, newer_snapshot = self._slot.wait_for_newer(version, timeout=0.0)
            if newer_version > version and newer_snapshot is not None:
                version, snapshot = newer_version, newer_snapshot
            started = time.monotonic()
            try:
                image = self._preview.compose(
                    snapshot.depth,
                    snapshot.sensor_confidence,
                    snapshot.pose,
                    snapshot.detection,
                    snapshot.preview_state,
                )
                success, encoded = cv2.imencode(
                    ".jpg",
                    image,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(self._config.jpeg_quality)],
                )
                if not success:
                    raise RuntimeError("cv2.imencode returned false")
                frame = self._frame_hub.publish(
                    encoded.tobytes(), captured_monotonic=snapshot.captured_monotonic
                )
                render_ms = (time.monotonic() - started) * 1000.0
                self._status.update_stream(frame_sequence=frame.sequence, render_ms=render_ms)
                failures = 0
                next_allowed = time.monotonic() + minimum_interval
            except Exception as exc:  # compositor errors must not run in inference
                failures += 1
                logger.exception("Web preview render failure %d/5: %s", failures, exc)
                if failures >= 5:
                    self._status.set_service_state("WEB_PREVIEW_FAILED")
                    self.fatal_event.set()
                    return


class _ClientLimiter:
    def __init__(self, maximum: int) -> None:
        self._maximum = maximum
        self._lock = threading.Lock()
        self._count = 0

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    def acquire(self) -> bool:
        with self._lock:
            if self._count >= self._maximum:
                return False
            self._count += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._count = max(0, self._count - 1)


class _DemoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebPreviewServer:
    """Explicit-route HTTP server bound before model and camera initialization."""

    def __init__(self, config: WebPreviewConfig, status: StatusStore, frame_hub: LatestFrameHub) -> None:
        self.config = config
        self.status = status
        self.frame_hub = frame_hub
        self._limiter = _ClientLimiter(config.max_clients)
        handler = self._make_handler()
        # Construction binds synchronously, making port errors fatal before camera ownership.
        self._httpd = _DemoHTTPServer((config.host, config.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="lumisafe-web", daemon=True)
        self._started = False

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._httpd.server_address[:2]
        return str(host), int(port)

    @property
    def clients(self) -> int:
        return self._limiter.count

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def close(self, timeout: float = 3.0) -> None:
        self.frame_hub.wake()
        if self._started:
            self._httpd.shutdown()
            self._thread.join(timeout=timeout)
        self._httpd.server_close()

    def is_ready(self) -> bool:
        if self.status.snapshot(clients=self.clients)["service"]["state"] != "RUNNING":
            return False
        frame = self.frame_hub.latest()
        return bool(frame and time.monotonic() - frame.published_monotonic <= self.config.frame_stale_seconds)

    def _make_handler(self):
        parent = self

        class DemoRequestHandler(BaseHTTPRequestHandler):
            server_version = "LumisafeDemo/1"
            sys_version = ""
            protocol_version = "HTTP/1.1"

            _security_headers = {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'",
            }

            def log_message(self, format: str, *args: Any) -> None:
                logger.info("web %s - %s", self.address_string(), format % args)

            def end_headers(self) -> None:
                self.send_header("Cache-Control", getattr(self, "_cache_control", "no-store"))
                for name, value in self._security_headers.items():
                    self.send_header(name, value)
                super().end_headers()

            def do_GET(self) -> None:
                self._route(head_only=False)

            def do_HEAD(self) -> None:
                self._route(head_only=True)

            def do_POST(self) -> None:
                self._method_not_allowed()

            do_PUT = do_POST
            do_DELETE = do_POST
            do_PATCH = do_POST
            do_OPTIONS = do_POST
            do_TRACE = do_POST
            do_CONNECT = do_POST

            def _method_not_allowed(self) -> None:
                self._send_bytes(HTTPStatus.METHOD_NOT_ALLOWED, b'{"error":"method not allowed"}', "application/json")

            def _route(self, *, head_only: bool) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/":
                    return self._asset("index.html", "text/html; charset=utf-8", head_only)
                if path == "/assets/app.css":
                    return self._asset("app.css", "text/css; charset=utf-8", head_only)
                if path == "/assets/app.js":
                    return self._asset("app.js", "application/javascript; charset=utf-8", head_only)
                if path == "/favicon.svg":
                    return self._asset("favicon.svg", "image/svg+xml", head_only)
                if path == "/api/status":
                    payload = json.dumps(parent.status.snapshot(clients=parent.clients), allow_nan=False, separators=(",", ":")).encode("utf-8")
                    return self._send_bytes(HTTPStatus.OK, payload, "application/json", head_only=head_only)
                if path == "/healthz":
                    return self._send_bytes(HTTPStatus.OK, b'{"status":"ok"}', "application/json", head_only=head_only)
                if path == "/readyz":
                    code = HTTPStatus.OK if parent.is_ready() else HTTPStatus.SERVICE_UNAVAILABLE
                    return self._send_bytes(code, b'{"ready":true}' if code == HTTPStatus.OK else b'{"ready":false}', "application/json", head_only=head_only)
                if path == "/stream.mjpg":
                    return self._stream(head_only)
                self._send_bytes(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json", head_only=head_only)

            def _asset(self, filename: str, content_type: str, head_only: bool) -> None:
                # Filename comes from a fixed map above; no user-controlled paths are resolved.
                try:
                    body = (WEB_ASSET_DIRECTORY / filename).read_bytes()
                except OSError:
                    self._send_bytes(HTTPStatus.NOT_FOUND, b'{"error":"not found"}', "application/json", head_only=head_only)
                    return
                self._send_bytes(HTTPStatus.OK, body, content_type, head_only=head_only)

            def _send_bytes(
                self,
                status: HTTPStatus,
                body: bytes,
                content_type: str,
                *,
                head_only: bool = False,
            ) -> None:
                self.send_response(int(status))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    try:
                        self.wfile.write(body)
                    except (BrokenPipeError, ConnectionResetError, socket.timeout):
                        pass

            def _stream(self, head_only: bool) -> None:
                if not parent._limiter.acquire():
                    self._send_bytes(HTTPStatus.SERVICE_UNAVAILABLE, b'{"error":"stream capacity reached"}', "application/json", head_only=head_only)
                    return
                try:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self._cache_control = "no-store, no-cache, must-revalidate"
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()
                    if head_only:
                        return
                    sequence = 0
                    self.connection.settimeout(5.0)
                    while True:
                        frame = parent.frame_hub.wait_for_newer(sequence, timeout=1.0)
                        if frame is None:
                            continue
                        sequence = frame.sequence
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(frame.jpeg)}\r\n\r\n".encode("ascii")
                            + frame.jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    return
                finally:
                    parent._limiter.release()

        return DemoRequestHandler


__all__ = [
    "EncodedFrame",
    "LatestFrameHub",
    "LatestRenderSlot",
    "RenderSnapshot",
    "RenderWorker",
    "StatusStore",
    "WebPreviewConfig",
    "WebPreviewServer",
    "make_starting_placeholder_jpeg",
]
