"""Unattended, offline-first Lumisafe inference runtime.

Unlike :mod:`main`, this entry point never pairs interactively and never lets
cloud requests share the camera/inference thread.  It is the implementation
behind ``demo.py`` and is intentionally separate so the production command
continues to be ``python main.py``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import fcntl
import logging
import math
import os
from pathlib import Path
import signal
import threading
import time
import uuid
from typing import Callable, Optional

from dotenv import load_dotenv

from main import (
    DEVICE_KEY_FILE,
    ModelInitializationError,
    get_env,
    parse_bool,
    parse_float,
    parse_int,
    resolve_fall_threshold,
)
from src.app.cloud_settings import load_local_settings
from src.app.demo_cloud import DemoCloudCoordinator
from src.app.fall import FallDetector
from src.vision.pose import PoseEstimator, ToFStream
from src.vision.preview import PreviewConfig, PreviewState
from src.vision.web_preview import (
    LatestFrameHub,
    LatestRenderSlot,
    RenderSnapshot,
    RenderWorker,
    StatusStore,
    WebPreviewConfig,
    WebPreviewServer,
    make_starting_placeholder_jpeg,
)


logger = logging.getLogger(__name__)


class DemoConfigurationError(ModelInitializationError):
    """A demo-only setting is invalid and should make systemd retry."""


class DemoRuntimeError(RuntimeError):
    """A fatal local runtime condition requiring a process restart."""


def _raw(name: str, default: str) -> str:
    value = get_env(name, default=default)
    return default if value is None else str(value)


def _strict_bool(name: str, default: bool) -> bool:
    value = _raw(name, "true" if default else "false").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise DemoConfigurationError(f"{name} must be a boolean")


def _strict_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = _raw(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise DemoConfigurationError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise DemoConfigurationError(f"{name} must be in [{minimum},{maximum}]")
    return value


def _strict_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = _raw(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise DemoConfigurationError(f"{name} must be a number") from exc
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise DemoConfigurationError(f"{name} must be finite and in [{minimum},{maximum}]")
    return value


@dataclass(frozen=True)
class DemoInferenceConfig:
    """Frozen constructor contract shared with the existing manual runtime."""

    pose_backend: str
    pose_model_path: str
    pose_device: str
    pose_width_mult: float
    pose_range_mm: float
    pose_detection_confidence: float
    pose_confidence_threshold: float
    pose_min_keypoints: int
    pose_use_softmax: bool
    pose_use_roi: bool
    pose_roi_confidence: int
    pose_roi_depth_min: int
    pose_roi_depth_max: int
    pose_roi_kernel: int
    pose_roi_close: int
    pose_roi_dilate: int
    pose_roi_min_area: int
    pose_threads: int
    pose_med_window: int
    pose_ema: float
    pose_rotate_180: bool
    pose_filter_profile: str
    fall_backend: str
    fall_model_path: str
    fall_model_device: str
    fall_window_seconds: float
    fall_target_fps: float
    fall_sequence_length: int
    fall_threshold: float
    fall_threshold_source: str
    fall_min_keypoints: int
    fall_heatmap_threshold: float
    fall_feature_ema: float
    fall_min_valid_frame_ratio: float
    fall_max_interpolation_gap_seconds: float
    fall_reset_gap_seconds: float
    fall_reset_absence_seconds: float
    fall_cooldown_seconds: float
    preview_config: PreviewConfig
    api_endpoint: str
    ping_interval_seconds: int
    update_settings_interval_seconds: int
    token_refresh_interval: int
    camera_stale_seconds: float
    camera_retry_seconds: float
    alert_queue_size: int
    alert_max_age_seconds: float

    @classmethod
    def from_environment(cls) -> "DemoInferenceConfig":
        # Keep constructor defaults/values aligned with main.run_pose_loop().
        if _strict_bool("PREVIEW_ENABLED", False):
            raise DemoConfigurationError(
                "PREVIEW_ENABLED must be false for the headless system-service web demo"
            )
        pose_min_keypoints = parse_int(_raw("POSE_MIN_KEYPOINTS", "6"), 6)
        fall_window_seconds = parse_float(_raw("FALL_WINDOW_SECONDS", "3"), 3.0)
        fall_target_fps = parse_float(_raw("FALL_TARGET_FPS", "8"), 8.0)
        fall_sequence_default = max(1, int(round(fall_window_seconds * fall_target_fps)))
        threshold = resolve_fall_threshold(default=0.5)
        try:
            preview_config = PreviewConfig(
                window_name=_raw("PREVIEW_WINDOW_NAME", "Lumisafe Fall Demo"),
                scale=parse_int(_raw("PREVIEW_SCALE", "3"), 3),
                depth_min_mm=parse_float(_raw("PREVIEW_DEPTH_MIN_MM", "300"), 300.0),
                depth_max_mm=parse_float(_raw("PREVIEW_DEPTH_MAX_MM", "4000"), 4000.0),
                sensor_confidence_min=parse_int(_raw("PREVIEW_SENSOR_CONFIDENCE_MIN", "30"), 30),
                keypoint_confidence=parse_float(_raw("PREVIEW_KEYPOINT_CONFIDENCE", "0.30"), 0.30),
                alert_hold_seconds=parse_float(_raw("PREVIEW_ALERT_HOLD_SECONDS", "3"), 3.0),
            )
        except ValueError as exc:
            raise DemoConfigurationError(f"Invalid preview composition configuration: {exc}") from exc
        return cls(
            pose_backend=_raw("POSE_BACKEND", "yolo_v9") or "yolo_v9",
            pose_model_path=_raw("POSE_MODEL_PATH", "models/pose/v9_fp32.pt"),
            pose_device=_raw("POSE_DEVICE", "cpu") or "cpu",
            pose_width_mult=parse_float(_raw("POSE_WIDTH_MULT", "1.15"), 1.15),
            pose_range_mm=parse_float(_raw("POSE_RANGE_MM", "4000"), 4000.0),
            pose_detection_confidence=parse_float(_raw("POSE_DETECTION_CONFIDENCE", "0.25"), 0.25),
            pose_confidence_threshold=parse_float(_raw("POSE_CONFIDENCE_THRESHOLD", "0.25"), 0.25),
            pose_min_keypoints=pose_min_keypoints,
            pose_use_softmax=parse_bool(_raw("POSE_USE_SOFTMAX", "false"), False),
            pose_use_roi=parse_bool(_raw("POSE_USE_ROI", "true"), True),
            pose_roi_confidence=parse_int(_raw("POSE_ROI_CONF", "30"), 30),
            pose_roi_depth_min=parse_int(_raw("POSE_ROI_DEPTH_MIN", "300"), 300),
            pose_roi_depth_max=parse_int(_raw("POSE_ROI_DEPTH_MAX", "3000"), 3000),
            pose_roi_kernel=parse_int(_raw("POSE_ROI_KERNEL", "5"), 5),
            pose_roi_close=parse_int(_raw("POSE_ROI_CLOSE", "1"), 1),
            pose_roi_dilate=parse_int(_raw("POSE_ROI_DILATE", "0"), 0),
            pose_roi_min_area=parse_int(_raw("POSE_ROI_MIN_AREA", "200"), 200),
            pose_threads=parse_int(_raw("POSE_THREADS", "4"), 4),
            pose_med_window=parse_int(_raw("POSE_MED_WINDOW", "3"), 3),
            pose_ema=parse_float(_raw("POSE_EMA", "0.2"), 0.2),
            pose_rotate_180=not parse_bool(_raw("POSE_NO_ROTATE", "false"), False),
            pose_filter_profile=_raw("POSE_FILTER_PROFILE", "none") or "none",
            fall_backend=_raw("FALL_BACKEND", "legacy_gru") or "legacy_gru",
            fall_model_path=_raw("FALL_MODEL_PATH", ""),
            fall_model_device=_raw("FALL_MODEL_DEVICE", "auto") or "auto",
            fall_window_seconds=fall_window_seconds,
            fall_target_fps=fall_target_fps,
            fall_sequence_length=parse_int(
                _raw("FALL_SEQUENCE_LENGTH", str(fall_sequence_default)), fall_sequence_default
            ),
            fall_threshold=threshold.value,
            fall_threshold_source=threshold.source,
            fall_min_keypoints=parse_int(
                _raw("FALL_MODEL_MIN_KP", str(pose_min_keypoints)), pose_min_keypoints
            ),
            fall_heatmap_threshold=parse_float(_raw("FALL_MODEL_HEATMAP_THRESH", "0.3"), 0.30),
            fall_feature_ema=parse_float(_raw("FALL_MODEL_EMA", "0.0"), 0.0),
            fall_min_valid_frame_ratio=parse_float(_raw("FALL_MIN_VALID_FRAME_RATIO", "0.70"), 0.70),
            fall_max_interpolation_gap_seconds=parse_float(
                _raw("FALL_MAX_INTERPOLATION_GAP_SECONDS", "0.25"), 0.25
            ),
            fall_reset_gap_seconds=parse_float(_raw("FALL_RESET_GAP_SECONDS", "1.0"), 1.0),
            fall_reset_absence_seconds=parse_float(_raw("FALL_RESET_ABSENCE_SECONDS", "1.0"), 1.0),
            fall_cooldown_seconds=parse_float(_raw("FALL_COOLDOWN_SECONDS", "30"), 30.0),
            preview_config=preview_config,
            api_endpoint=_raw("API_ENDPOINT", ""),
            ping_interval_seconds=parse_int(_raw("PING_INTERVAL_SECONDS", str(60)), 60),
            update_settings_interval_seconds=parse_int(
                _raw("UPDATE_SETTINGS_INTERVAL_SECONDS", str(30)), 30
            ),
            token_refresh_interval=parse_int(_raw("TOKEN_REFRESH_INTERVAL", str(55 * 60)), 55 * 60),
            camera_stale_seconds=_strict_float("DEMO_CAMERA_STALE_SECONDS", 5.0, 0.1, 120.0),
            camera_retry_seconds=_strict_float("DEMO_CAMERA_RETRY_SECONDS", 2.0, 0.1, 60.0),
            alert_queue_size=_strict_int("DEMO_ALERT_QUEUE_SIZE", 8, 1, 64),
            alert_max_age_seconds=_strict_float("DEMO_ALERT_MAX_AGE_SECONDS", 120.0, 1.0, 3600.0),
        )

    @property
    def pose_kwargs(self) -> dict:
        return {
            "backend": self.pose_backend,
            "device": self.pose_device,
            "detection_confidence": self.pose_detection_confidence,
            "width_mult": self.pose_width_mult,
            "range_mm": self.pose_range_mm,
            "use_softmax": self.pose_use_softmax,
            "confidence_threshold": self.pose_confidence_threshold,
            "min_keypoints": self.pose_min_keypoints,
            "use_roi": self.pose_use_roi,
            "roi_confidence": self.pose_roi_confidence,
            "roi_depth_min": self.pose_roi_depth_min,
            "roi_depth_max": self.pose_roi_depth_max,
            "roi_kernel": self.pose_roi_kernel,
            "roi_close": self.pose_roi_close,
            "roi_dilate": self.pose_roi_dilate,
            "roi_min_area": self.pose_roi_min_area,
            "threads": self.pose_threads,
            "med_window": self.pose_med_window,
            "ema": self.pose_ema,
            "filter_profile": self.pose_filter_profile,
        }

    @property
    def fall_kwargs(self) -> dict:
        return {
            "backend": self.fall_backend,
            "window_seconds": self.fall_window_seconds,
            "target_fps": self.fall_target_fps,
            "model_path": self.fall_model_path or None,
            "model_device": self.fall_model_device,
            "threshold": self.fall_threshold,
            "threshold_source": self.fall_threshold_source,
            "min_keypoints": self.fall_min_keypoints,
            "heatmap_threshold": self.fall_heatmap_threshold,
            "feature_ema": self.fall_feature_ema,
            "sequence_length": self.fall_sequence_length,
            "min_valid_frame_ratio": self.fall_min_valid_frame_ratio,
            "max_interpolation_gap_seconds": self.fall_max_interpolation_gap_seconds,
            "reset_gap_seconds": self.fall_reset_gap_seconds,
            "reset_absence_seconds": self.fall_reset_absence_seconds,
        }


def load_web_config() -> WebPreviewConfig:
    if not _strict_bool("DEMO_WEB_ENABLED", True):
        raise DemoConfigurationError("DEMO_WEB_ENABLED=false is incompatible with the boot web demo")
    try:
        return WebPreviewConfig(
            host=_raw("DEMO_WEB_HOST", "0.0.0.0"),
            port=_strict_int("DEMO_WEB_PORT", 8080, 1024, 65535),
            jpeg_quality=_strict_int("DEMO_WEB_JPEG_QUALITY", 82, 40, 95),
            max_fps=_strict_int("DEMO_WEB_MAX_FPS", 8, 1, 30),
            max_clients=_strict_int("DEMO_WEB_MAX_CLIENTS", 4, 1, 16),
            frame_stale_seconds=_strict_float("DEMO_WEB_FRAME_STALE_SECONDS", 3.0, 0.1, 60.0),
            render_queue_size=_strict_int("DEMO_WEB_RENDER_QUEUE_SIZE", 1, 1, 1),
        )
    except ValueError as exc:
        raise DemoConfigurationError(str(exc)) from exc


class RuntimeLock:
    """An advisory duplicate-process lock stored in systemd's runtime directory."""

    def __init__(self, path: Path = Path("/run/lumisafe-demo/demo.lock")) -> None:
        self.path = Path(path)
        self._handle = None

    def acquire(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a+", encoding="utf-8")
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._handle.seek(0)
            self._handle.truncate()
            self._handle.write(str(os.getpid()))
            self._handle.flush()
        except (OSError, BlockingIOError) as exc:
            self.release()
            raise DemoRuntimeError(f"another lumisafe demo process owns {self.path}") from exc

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._handle.close()
            self._handle = None


def _ensure_local_device_id(path: Path = Path(".device")) -> str:
    try:
        existing = path.read_text(encoding="utf-8").strip()
    except OSError:
        existing = ""
    if existing:
        return existing
    value = str(uuid.uuid4())
    path.write_text(value, encoding="utf-8")
    return value


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
        force=True,
    )


def _install_signal_handlers(stop_event: threading.Event) -> Callable[[], None]:
    previous = {}

    def stop(signum, frame) -> None:  # type: ignore[no-untyped-def]
        logger.info("Received signal %s; stopping demo runtime.", signum)
        stop_event.set()

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, stop)

    def restore() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    return restore


def _reset_fall_session(detector: FallDetector) -> None:
    reset = getattr(detector, "reset", None)
    if callable(reset):
        reset("camera reconnect")
        return
    # Compatibility with an older detector while preserving the no-stale-window rule.
    buffer = getattr(detector, "buffer", None)
    if buffer is not None:
        buffer.clear()


def _fall_status(detector: FallDetector, detection, cooldown: float, alert_latched: bool) -> dict:
    metadata = detection.metadata if detection is not None and isinstance(detection.metadata, dict) else {}
    readiness = getattr(detector, "readiness_fraction", 0.0)
    if getattr(detector, "classifier", None) is None:
        state = "DISABLED"
    elif readiness < 1.0 - 1e-9:
        state = "COLLECTING"
    elif detection is None:
        state = "NO_DECISION"
    elif detection.triggered or alert_latched:
        state = "FALL"
    else:
        state = "MONITORING"
    return {
        "backend": getattr(detector, "backend_name", None),
        "state": state,
        "score": None if detection is None else detection.confidence,
        "threshold": getattr(detector, "threshold", None),
        "threshold_source": getattr(detector, "threshold_source", None),
        "readiness": readiness,
        "valid_frame_ratio": metadata.get("valid_frame_ratio"),
        "cooldown_remaining_seconds": cooldown,
        "alert_latched": alert_latched,
    }


def _run_inference_supervisor(
    *,
    config: DemoInferenceConfig,
    estimator: PoseEstimator,
    detector: FallDetector,
    slot: LatestRenderSlot,
    renderer: RenderWorker,
    cloud: DemoCloudCoordinator,
    status: StatusStore,
    stop_event: threading.Event,
    restart_requested: threading.Event,
    stream_factory: Callable[..., ToFStream] = ToFStream,
) -> str:
    """Keep local sensing alive through delayed camera startup and frame stalls."""
    cooldown_until = 0.0
    alert_latched_until = 0.0
    frame_times: deque[float] = deque(maxlen=32)
    while not stop_event.is_set() and not restart_requested.is_set():
        stream: Optional[ToFStream] = None
        try:
            status.update_camera("CAMERA_RECONNECTING")
            stream = stream_factory(range_mm=config.pose_range_mm, rotate_180=config.pose_rotate_180)
            if not stream.open():
                raise RuntimeError("ToF stream did not open")
            _reset_fall_session(detector)
            status.update_camera("WARMING_UP")
            last_valid_frame = time.monotonic()
            while not stop_event.is_set() and not restart_requested.is_set():
                if renderer.fatal_event.is_set():
                    return "renderer_failed"
                depth, confidence = stream.get()
                now_monotonic = time.monotonic()
                if depth is None or confidence is None:
                    if now_monotonic - last_valid_frame >= config.camera_stale_seconds:
                        logger.warning("ToF frame stream stalled; reopening camera.")
                        status.update_camera("CAMERA_RECONNECTING")
                        _reset_fall_session(detector)
                        break
                    stop_event.wait(0.01)
                    continue
                last_valid_frame = now_monotonic
                captured_epoch = time.time()
                pose = estimator.process(
                    depth,
                    confidence,
                    timestamp=captured_epoch,
                    monotonic_timestamp=now_monotonic,
                )
                if pose is None:
                    stop_event.wait(0.01)
                    continue
                detector.add_frame(pose)
                detection = detector.detect()
                now_epoch = time.time()
                cooldown_remaining = max(0.0, cooldown_until - now_epoch)
                if detection is not None and detection.triggered and cooldown_remaining <= 0.0:
                    cloud.submit_alert(detection)
                    cooldown_until = now_epoch + max(0.0, config.fall_cooldown_seconds)
                    cooldown_remaining = max(0.0, cooldown_until - now_epoch)
                    alert_latched_until = max(
                        alert_latched_until, now_monotonic + config.preview_config.alert_hold_seconds
                    )
                alert_latched = now_monotonic < alert_latched_until
                frame_times.append(now_monotonic)
                fps = (
                    (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                    if len(frame_times) > 1 and frame_times[-1] > frame_times[0]
                    else 0.0
                )
                status.set_service_state("RUNNING")
                status.update_camera("STREAMING", last_frame_monotonic=now_monotonic)
                status.update_pose(
                    backend=config.pose_backend,
                    person_present=pose.person_present,
                    valid_keypoints=pose.valid_keypoints,
                    detection_confidence=pose.detection_confidence,
                    inference_ms=pose.inference_ms,
                )
                status.update_fall(**_fall_status(detector, detection, cooldown_remaining, alert_latched))
                status.update_stream(fps=fps)
                # ToFStream owns copied source buffers.  Copies here also prevent an adapter
                # from sharing mutable arrays with the asynchronous compositor.
                slot.publish(
                    RenderSnapshot(
                        depth=depth.copy(),
                        sensor_confidence=confidence.copy(),
                        pose=pose,
                        detection=detection,
                        preview_state=PreviewState(
                            loop_fps=fps,
                            readiness_fraction=detector.readiness_fraction,
                            fall_threshold=detector.threshold,
                            cooldown_remaining_seconds=cooldown_remaining,
                            classifier_enabled=detector.classifier is not None,
                            alert_latched=alert_latched,
                            pose_backend=config.pose_backend,
                            fall_backend=config.fall_backend,
                        ),
                        captured_monotonic=now_monotonic,
                    )
                )
        except Exception as exc:
            if stop_event.is_set() or restart_requested.is_set():
                break
            logger.warning("Camera session failed; retrying locally: %s", exc)
            status.update_camera("CAMERA_RECONNECTING")
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    logger.exception("Error closing ToF stream")
        if not stop_event.is_set() and not restart_requested.is_set():
            stop_event.wait(config.camera_retry_seconds)
    if renderer.fatal_event.is_set():
        return "renderer_failed"
    return "settings_changed" if restart_requested.is_set() else "stopped"


def run_demo(*, lock_path: Path = Path("/run/lumisafe-demo/demo.lock")) -> int:
    """Run the complete boot demo lifecycle and return a process exit code."""
    _configure_logging()
    stop_event = threading.Event()
    restart_requested = threading.Event()
    restore_signals = _install_signal_handlers(stop_event)
    runtime_lock = RuntimeLock(lock_path)
    web: Optional[WebPreviewServer] = None
    renderer: Optional[RenderWorker] = None
    cloud: Optional[DemoCloudCoordinator] = None
    try:
        runtime_lock.acquire()
        root = Path.cwd()
        load_dotenv(root / ".env", override=False)
        # Read the cached object before any model/session construction.  The
        # later frozen config uses the same settings-first resolver as main.py.
        load_local_settings()
        status = StatusStore()
        status.set_service_state("STARTING")
        web_config = load_web_config()
        # Must bind before local model/camera construction.
        frame_hub = LatestFrameHub()
        web = WebPreviewServer(web_config, status, frame_hub)
        placeholder = frame_hub.publish(make_starting_placeholder_jpeg(web_config.jpeg_quality))
        status.update_stream(frame_sequence=placeholder.sequence)
        slot = LatestRenderSlot()
        web.start()
        config = DemoInferenceConfig.from_environment()
        renderer = RenderWorker(slot, frame_hub, status, config.preview_config, web_config, stop_event)
        renderer.start()
        logger.info("Initializing local pose and fall models.")
        estimator = PoseEstimator(config.pose_model_path, **config.pose_kwargs)
        detector = FallDetector(**config.fall_kwargs)
        status.update_pose(backend=config.pose_backend)
        status.update_fall(
            backend=config.fall_backend,
            threshold=config.fall_threshold,
            threshold_source=config.fall_threshold_source,
        )
        device_id = _ensure_local_device_id(root / ".device")
        cloud = DemoCloudCoordinator(
            endpoint=config.api_endpoint,
            device_id=device_id,
            device_key_file=root / DEVICE_KEY_FILE,
            settings_path=root / ".settings",
            token_refresh_interval=config.token_refresh_interval,
            ping_interval_seconds=config.ping_interval_seconds,
            update_settings_interval_seconds=config.update_settings_interval_seconds,
            alert_queue_size=config.alert_queue_size,
            alert_max_age_seconds=config.alert_max_age_seconds,
            status=status,
            stop_event=stop_event,
            restart_requested=restart_requested,
        )
        cloud.start()
        reason = _run_inference_supervisor(
            config=config,
            estimator=estimator,
            detector=detector,
            slot=slot,
            renderer=renderer,
            cloud=cloud,
            status=status,
            stop_event=stop_event,
            restart_requested=restart_requested,
        )
        if reason == "stopped":
            return 0
        logger.error("Demo runtime exiting for restart: %s", reason)
        return 1
    except Exception as exc:
        logger.exception("Fatal Lumisafe demo startup/runtime error: %s", exc)
        return 1
    finally:
        # The supervisor closes an active stream before returning.  The remaining
        # shutdown order keeps no worker or web handler alive after local sensing.
        stop_event.set()
        if renderer is not None:
            renderer.stop()
        if cloud is not None:
            cloud.stop()
        if web is not None:
            web.close()
        runtime_lock.release()
        restore_signals()


def main() -> None:
    """Systemd-facing entry point with a non-zero fatal exit status."""
    code = run_demo()
    if code:
        raise SystemExit(code)


__all__ = [
    "DemoConfigurationError",
    "DemoInferenceConfig",
    "DemoRuntimeError",
    "RuntimeLock",
    "load_web_config",
    "main",
    "run_demo",
]
