"""Pure depth/skeleton composition and thin OpenCV window ownership."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from src.app.fall import FallDetectionResult
from src.vision.pose import COCO17_EDGES
from src.vision.types import PoseResult


@dataclass(frozen=True)
class PreviewConfig:
    window_name: str = "Lumisafe Fall Demo"
    scale: int = 3
    depth_min_mm: float = 300.0
    depth_max_mm: float = 4000.0
    sensor_confidence_min: int = 30
    keypoint_confidence: float = 0.30
    alert_hold_seconds: float = 3.0

    def __post_init__(self) -> None:
        if not self.window_name:
            raise ValueError("PREVIEW_WINDOW_NAME must not be empty")
        if int(self.scale) < 1:
            raise ValueError("PREVIEW_SCALE must be at least 1")
        if not (
            math.isfinite(float(self.depth_min_mm))
            and math.isfinite(float(self.depth_max_mm))
            and float(self.depth_min_mm) < float(self.depth_max_mm)
        ):
            raise ValueError("PREVIEW_DEPTH_MIN_MM must be finite and below PREVIEW_DEPTH_MAX_MM")
        if not 0 <= int(self.sensor_confidence_min) <= 255:
            raise ValueError("PREVIEW_SENSOR_CONFIDENCE_MIN must be in [0,255]")
        if not 0.0 <= float(self.keypoint_confidence) <= 1.0:
            raise ValueError("PREVIEW_KEYPOINT_CONFIDENCE must be in [0,1]")
        if not math.isfinite(float(self.alert_hold_seconds)) or self.alert_hold_seconds < 0.0:
            raise ValueError("PREVIEW_ALERT_HOLD_SECONDS must be finite and non-negative")


@dataclass(frozen=True)
class PreviewState:
    loop_fps: float
    readiness_fraction: float
    fall_threshold: float
    cooldown_remaining_seconds: float
    classifier_enabled: bool
    alert_latched: bool
    pose_backend: str = "yolo_v9"
    fall_backend: str = "gru_v9"


class DemoPreview:
    """Compose one diagnostic frame and optionally show it in a non-blocking window."""

    _DEPTH_SHAPE = (180, 240)
    _CANVAS_SHAPE = (240, 240)
    _PAD_TOP = 30
    _ACCENT_GRAY = (150, 150, 150)
    _ACCENT_CYAN = (255, 220, 0)
    _ACCENT_AMBER = (0, 191, 255)
    _ACCENT_GREEN = (80, 220, 80)
    _ACCENT_RED = (40, 40, 255)

    def __init__(self, config: Optional[PreviewConfig] = None) -> None:
        self.config = config or PreviewConfig()
        self._window_open = False

    @property
    def window_open(self) -> bool:
        return self._window_open

    def _depth_canvas(
        self, depth: np.ndarray, sensor_confidence: np.ndarray
    ) -> np.ndarray:
        depth_value = np.asarray(depth)
        confidence_value = np.asarray(sensor_confidence)
        if depth_value.ndim != 2 or confidence_value.ndim != 2:
            raise ValueError("preview depth and sensor confidence must be two-dimensional")
        if depth_value.shape != confidence_value.shape:
            raise ValueError("preview depth and sensor confidence shapes must match")
        if depth_value.shape != self._DEPTH_SHAPE:
            raise ValueError(
                "preview expects native depth shape (180, 240); "
                f"received {depth_value.shape!r}"
            )

        depth_float = depth_value.astype(np.float32, copy=True)
        confidence = confidence_value.astype(np.float32, copy=False)
        valid = np.isfinite(depth_float) & (depth_float > 0.0)
        clipped = np.clip(
            np.nan_to_num(
                depth_float,
                nan=self.config.depth_max_mm,
                posinf=self.config.depth_max_mm,
                neginf=self.config.depth_min_mm,
            ),
            self.config.depth_min_mm,
            self.config.depth_max_mm,
        )
        normalized = 1.0 - (
            (clipped - self.config.depth_min_mm)
            / (self.config.depth_max_mm - self.config.depth_min_mm)
        )
        depth_u8 = np.round(np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        colored[~valid] = 0

        low_confidence = (~np.isfinite(confidence)) | (
            confidence < self.config.sensor_confidence_min
        )
        colored[low_confidence] = (
            colored[low_confidence].astype(np.float32) * 0.25
        ).astype(np.uint8)

        canvas = np.zeros((self._CANVAS_SHAPE[0], self._CANVAS_SHAPE[1], 3), dtype=np.uint8)
        canvas[self._PAD_TOP : self._PAD_TOP + self._DEPTH_SHAPE[0], :, :] = colored
        return canvas

    @staticmethod
    def _finite_point(point: np.ndarray, width: int, height: int) -> bool:
        return bool(
            point.shape == (2,)
            and np.isfinite(point).all()
            and 0.0 <= float(point[0]) < width
            and 0.0 <= float(point[1]) < height
        )

    def _draw_pose(self, canvas: np.ndarray, pose: PoseResult, accent: tuple[int, int, int]) -> None:
        try:
            keypoints = np.asarray(pose.keypoints, dtype=np.float32)
            confidences = np.asarray(pose.confidences, dtype=np.float32)
        except (AttributeError, TypeError, ValueError):
            return
        if keypoints.shape != (17, 2) or confidences.shape != (17,):
            return

        height, width = canvas.shape[:2]
        gate = float(self.config.keypoint_confidence)
        for first, second in COCO17_EDGES:
            if (
                np.isfinite(confidences[first])
                and np.isfinite(confidences[second])
                and confidences[first] >= gate
                and confidences[second] >= gate
                and self._finite_point(keypoints[first], width, height)
                and self._finite_point(keypoints[second], width, height)
            ):
                cv2.line(
                    canvas,
                    tuple(np.rint(keypoints[first]).astype(int)),
                    tuple(np.rint(keypoints[second]).astype(int)),
                    accent,
                    2,
                    lineType=cv2.LINE_AA,
                )

        for index, point in enumerate(keypoints):
            if (
                np.isfinite(confidences[index])
                and confidences[index] >= gate
                and self._finite_point(point, width, height)
            ):
                center = tuple(np.rint(point).astype(int))
                cv2.circle(canvas, center, 4, accent, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, center, 6, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        try:
            bbox = np.asarray(pose.bbox_xyxy, dtype=np.float32) if pose.bbox_xyxy is not None else None
        except (AttributeError, TypeError, ValueError):
            bbox = None
        if bbox is not None and bbox.shape == (4,) and np.isfinite(bbox).all():
            x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
            if x2 > x1 and y2 > y1:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, 2, lineType=cv2.LINE_AA)

    @staticmethod
    def _metadata_value(detection: Optional[FallDetectionResult], key: str, default=None):
        if detection is None or not isinstance(detection.metadata, dict):
            return default
        return detection.metadata.get(key, default)

    def _state_text(
        self,
        pose: PoseResult,
        detection: Optional[FallDetectionResult],
        state: PreviewState,
    ) -> tuple[str, tuple[int, int, int]]:
        if not state.classifier_enabled:
            return "FALL DISABLED", self._ACCENT_GRAY
        if state.readiness_fraction < 1.0 - 1e-9:
            percent = int(round(np.clip(state.readiness_fraction, 0.0, 1.0) * 100.0))
            return f"COLLECTING {percent}%", self._ACCENT_CYAN

        if detection is None:
            if state.alert_latched:
                return "FALL ALERT LATCHED", self._ACCENT_RED
            return f"NO DECISION / threshold {state.fall_threshold:.3f}", self._ACCENT_AMBER

        score = float(detection.confidence)
        if not np.isfinite(score):
            score_text = "score --"
        else:
            score_text = f"score {score:.3f} / threshold {state.fall_threshold:.3f}"
        if detection.triggered or state.alert_latched:
            suffix = " ALERT LATCHED" if state.alert_latched else ""
            return f"FALL {score_text}{suffix}", self._ACCENT_RED
        return f"MONITORING {score_text}", self._ACCENT_GREEN

    def compose(
        self,
        depth: np.ndarray,
        sensor_confidence: np.ndarray,
        pose: PoseResult,
        detection: Optional[FallDetectionResult],
        state: PreviewState,
    ) -> np.ndarray:
        """Return a deterministic uint8 BGR image without opening a window or mutating inputs."""

        canvas = self._depth_canvas(depth, sensor_confidence)
        state_text, accent = self._state_text(pose, detection, state)
        self._draw_pose(canvas, pose, accent)

        # Keep status panels in the padded margins so the central torso remains visible.
        cv2.rectangle(canvas, (0, 0), (239, 29), (12, 12, 12), -1)
        cv2.rectangle(canvas, (0, 210), (239, 239), (12, 12, 12), -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            canvas,
            f"POSE {state.pose_backend} | FALL {state.fall_backend}",
            (4, 11),
            font,
            0.30,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        person = "PERSON" if bool(getattr(pose, "person_present", False)) else "NO PERSON"
        pose_line = (
            f"{person} kp {int(getattr(pose, 'valid_keypoints', 0))} "
            f"conf {float(getattr(pose, 'detection_confidence', 0.0)):.2f} "
            f"infer {float(getattr(pose, 'inference_ms', 0.0)):.1f}ms"
        )
        cv2.putText(canvas, pose_line, (4, 23), font, 0.27, (235, 235, 235), 1, cv2.LINE_AA)

        cv2.putText(canvas, state_text, (4, 221), font, 0.28, accent, 1, cv2.LINE_AA)
        ratio = self._metadata_value(detection, "valid_frame_ratio")
        try:
            ratio_value = float(ratio)
        except (TypeError, ValueError):
            ratio_value = float("nan")
        ratio_text = f"valid {ratio_value:.2f}" if np.isfinite(ratio_value) else "valid --"
        try:
            fps_value = float(state.loop_fps)
        except (TypeError, ValueError):
            fps_value = float("nan")
        fps_text = f"FPS {fps_value:.1f}" if np.isfinite(fps_value) else "FPS --"
        try:
            cooldown = max(0.0, float(state.cooldown_remaining_seconds))
        except (TypeError, ValueError):
            cooldown = 0.0
        cooldown_text = f" COOLDOWN {cooldown:.0f}s" if cooldown > 0.0 else ""
        detail = f"{fps_text} {ratio_text}{cooldown_text}"
        cv2.putText(canvas, detail, (4, 233), font, 0.27, (220, 220, 220), 1, cv2.LINE_AA)
        return canvas.astype(np.uint8, copy=False)

    def open(self) -> None:
        """Create the HighGUI window once; callers may do this before camera acquisition."""

        if self._window_open:
            return
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        self._window_open = True

    def show(self, frame: np.ndarray) -> bool:
        """Display one frame and return False for q, Escape, or a closed window."""

        if not self._window_open:
            self.open()
        image = np.asarray(frame)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("preview frame must be a uint8 BGR image")
        if self.config.scale == 1:
            display = image
        else:
            display = cv2.resize(
                image,
                (image.shape[1] * int(self.config.scale), image.shape[0] * int(self.config.scale)),
                interpolation=cv2.INTER_NEAREST,
            )
        cv2.imshow(self.config.window_name, display)
        key = int(cv2.waitKey(1)) & 0xFF
        if key in (ord("q"), 27):
            return False
        try:
            visible = cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE)
        except (AttributeError, cv2.error):
            visible = 1.0
        return bool(visible >= 1.0)

    def close(self) -> None:
        """Destroy the window once, tolerating already-closed native windows."""

        if not self._window_open:
            return
        try:
            cv2.destroyWindow(self.config.window_name)
        except (AttributeError, cv2.error):
            pass
        finally:
            self._window_open = False


__all__ = ["DemoPreview", "PreviewConfig", "PreviewState"]
