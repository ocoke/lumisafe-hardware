"""Timestamp-aware fall detection for the Lumisafe device runtime."""
from __future__ import annotations

import logging
import time
import warnings
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple, Union

import numpy as np

from src.detector.backend import (
    BackendScore,
    FallClassifierBackend,
    FallWindow,
    GRUV9Backend,
    LegacyGRUBackend,
)
from src.vision.pose import PoseResult


logger = logging.getLogger(__name__)
_NATIVE_X_MAX = 240.0
_NATIVE_PADDED_Y_MIN = 30.0
_NATIVE_PADDED_Y_MAX = 210.0


@dataclass
class FallDetectionResult:
    triggered: bool
    confidence: float
    metadata: dict


@dataclass(frozen=True)
class _TimedPose:
    pose: PoseResult
    epoch_timestamp: float
    monotonic_timestamp: float


ExplicitSequence = Union[
    np.ndarray,
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    dict,
    FallWindow,
]


class FallDetector:
    """Resample pose observations to the active backend's native cadence."""

    def __init__(
        self,
        window_seconds: float = 3.0,
        target_fps: float = 8.0,
        *,
        backend: str = "legacy_gru",
        model_path: Optional[str] = None,
        model_device: str = "auto",
        threshold: float = 0.5,
        threshold_source: str = "runtime",
        min_keypoints: int = 6,
        heatmap_threshold: float = 0.30,
        feature_ema: float = 0.0,
        sequence_length: Optional[int] = None,
        min_valid_frame_ratio: float = 0.70,
        max_interpolation_gap_seconds: float = 0.25,
        reset_gap_seconds: float = 1.0,
        reset_absence_seconds: float = 1.0,
        classifier_backend: Optional[FallClassifierBackend] = None,
    ) -> None:
        self.backend_name = str(backend)
        self.window_seconds = float(window_seconds)
        self.target_fps = float(target_fps)
        self.threshold = float(threshold)
        self.threshold_source = str(threshold_source)
        self.min_keypoints = int(min_keypoints)
        self.heatmap_threshold = float(heatmap_threshold)
        self.min_valid_frame_ratio = float(min_valid_frame_ratio)
        self.max_interpolation_gap_seconds = float(max_interpolation_gap_seconds)
        self.reset_gap_seconds = float(reset_gap_seconds)
        self.reset_absence_seconds = float(reset_absence_seconds)
        if self.target_fps <= 0:
            raise ValueError("FALL_TARGET_FPS must be positive")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("FALL_THRESHOLD must be in [0,1]")
        if not 0.0 <= self.min_valid_frame_ratio <= 1.0:
            raise ValueError("FALL_MIN_VALID_FRAME_RATIO must be in [0,1]")
        if self.min_keypoints < 0 or self.min_keypoints > 17:
            raise ValueError("FALL_MODEL_MIN_KP must be in [0,17]")
        if self.max_interpolation_gap_seconds <= 0.0:
            raise ValueError("FALL_MAX_INTERPOLATION_GAP_SECONDS must be positive")
        if self.reset_gap_seconds <= 0.0 or self.reset_absence_seconds < 0.0:
            raise ValueError("fall reset intervals must be non-negative and source-gap reset positive")

        legacy_default = max(1, int(round(self.window_seconds * self.target_fps)))
        configured_length = int(sequence_length or legacy_default)
        self.classifier: Optional[FallClassifierBackend]
        if classifier_backend is not None:
            self.classifier = classifier_backend
            self.backend_name = classifier_backend.backend_name
        elif self.backend_name == "disabled":
            self.classifier = None
        elif self.backend_name == "legacy_gru":
            if not model_path:
                raise ValueError(
                    "FALL_BACKEND=legacy_gru requires a local FALL_MODEL_PATH; use "
                    "FALL_BACKEND=disabled to intentionally disable classification"
                )
            try:
                self.classifier = LegacyGRUBackend(
                    model_path,
                    device=model_device,
                    min_keypoints=self.min_keypoints,
                    heatmap_threshold=heatmap_threshold,
                    feature_ema=feature_ema,
                    sequence_length=configured_length,
                    sample_fps=self.target_fps,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Fall backend legacy_gru failed validation for {model_path}: {exc}"
                ) from exc
        elif self.backend_name == "gru_v9":
            if not model_path:
                raise ValueError(
                    "FALL_BACKEND=gru_v9 requires a local FALL_MODEL_PATH; use "
                    "FALL_BACKEND=disabled to intentionally disable classification"
                )
            try:
                self.classifier = GRUV9Backend(
                    model_path,
                    device=model_device,
                    min_keypoints=self.min_keypoints,
                    heatmap_threshold=heatmap_threshold,
                    feature_ema=feature_ema,
                    sequence_length=configured_length,
                    sample_fps=self.target_fps,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Fall backend gru_v9 failed validation for {model_path}: {exc}"
                ) from exc
        else:
            raise ValueError(
                f"Unsupported FALL_BACKEND {self.backend_name!r}; no candidate is promoted"
            )

        if self.classifier is not None:
            self.sequence_length = int(self.classifier.sequence_length)
            backend_fps = float(self.classifier.sample_fps)
            if sequence_length is not None and int(sequence_length) != self.sequence_length:
                raise ValueError(
                    f"FALL_SEQUENCE_LENGTH={sequence_length} conflicts with "
                    f"{self.backend_name} native length {self.sequence_length}"
                )
            if not np.isclose(self.target_fps, backend_fps):
                raise ValueError(
                    f"FALL_TARGET_FPS={self.target_fps} conflicts with "
                    f"{self.backend_name} cadence {backend_fps}"
                )
            self.target_fps = backend_fps
        else:
            self.sequence_length = configured_length
        self.window_size = self.sequence_length
        self.native_span_seconds = (self.sequence_length - 1) / self.target_fps
        self.buffer: Deque[_TimedPose] = deque()
        self._absence_started: Optional[float] = None
        self._absence_reset_active = False
        self._explicit_warning_emitted = False
        self._last_clear_log = float("-inf")
        logger.info(
            "Fall backend=%s sequence_length=%d sample_fps=%.3f threshold=%.3f source=%s model=%s",
            self.backend_name,
            self.sequence_length,
            self.target_fps,
            self.threshold,
            self.threshold_source,
            model_path,
        )

    def set_threshold(self, value: float) -> None:
        threshold = float(value)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("fall threshold must be in [0,1]")
        self.threshold = threshold

    def _clear(self, reason: str) -> None:
        now = time.monotonic()
        if self.buffer and now - self._last_clear_log >= 5.0:
            logger.warning("Clearing fall temporal buffer: %s", reason)
            self._last_clear_log = now
        self.buffer.clear()

    def reset(self, reason: str = "runtime reset") -> None:
        """Discard temporal state when a camera session is replaced.

        This is intentionally a local operation: callers must retain the loaded
        classifier/model while ensuring no pose observations from an old camera
        epoch can contribute to the next decision.
        """
        self._clear(reason)
        self._absence_started = None
        self._absence_reset_active = False

    def add_frame(self, pose: PoseResult) -> None:
        try:
            epoch = float(pose.timestamp)
            monotonic = (
                time.monotonic()
                if pose.monotonic_timestamp is None
                else float(pose.monotonic_timestamp)
            )
        except (AttributeError, TypeError, ValueError):
            self._clear("malformed pose timestamp")
            return
        if not np.isfinite(epoch) or not np.isfinite(monotonic):
            self._clear("non-finite source timestamp")
            return
        if self.buffer:
            delta = monotonic - self.buffer[-1].monotonic_timestamp
            if delta <= 0.0:
                self._clear("non-increasing monotonic timestamp")
                self._absence_started = None
                self._absence_reset_active = False
            elif delta > self.reset_gap_seconds:
                self._clear(f"source gap {delta:.3f}s exceeds {self.reset_gap_seconds:.3f}s")
                self._absence_started = None
                self._absence_reset_active = False

        if pose.person_present:
            if self._absence_reset_active:
                self._clear("person reappeared after prolonged absence")
            self._absence_started = None
            self._absence_reset_active = False
        else:
            if self._absence_started is None:
                self._absence_started = monotonic
            elif self._absence_reset_active:
                self._clear("continued prolonged no-person interval")
            elif monotonic - self._absence_started >= self.reset_absence_seconds:
                self._clear("continuous no-person interval")
                self._absence_reset_active = True

        self.buffer.append(_TimedPose(pose, epoch, monotonic))
        keep_after = monotonic - (self.native_span_seconds + 1.0)
        while len(self.buffer) > 1 and self.buffer[1].monotonic_timestamp < keep_after:
            self.buffer.popleft()

    def is_ready(self) -> bool:
        return bool(
            self.buffer
            and self.buffer[-1].monotonic_timestamp - self.buffer[0].monotonic_timestamp
            >= self.native_span_seconds - 1e-9
        )

    @property
    def buffered_span_seconds(self) -> float:
        """Return the observed monotonic temporal coverage without mutating state."""

        if len(self.buffer) < 2:
            return 0.0
        span = float(
            self.buffer[-1].monotonic_timestamp - self.buffer[0].monotonic_timestamp
        )
        return max(0.0, span) if np.isfinite(span) else 0.0

    @property
    def readiness_fraction(self) -> float:
        """Return temporal readiness for an observational preview/status surface."""

        if self.classifier is None or self.is_ready():
            return 1.0
        if self.native_span_seconds <= 0.0:
            return 0.0
        return float(np.clip(self.buffered_span_seconds / self.native_span_seconds, 0.0, 1.0))

    def as_numpy(self) -> np.ndarray:
        if not self.buffer:
            return np.empty((0, 0, 0), dtype=np.float32)
        return np.stack([sample.pose.keypoints for sample in self.buffer]).astype(np.float32)

    @staticmethod
    def _joint_valid(xy: np.ndarray, conf: np.ndarray, gate: float) -> np.ndarray:
        return (
            np.isfinite(xy).all(axis=-1)
            & np.isfinite(conf)
            & (conf >= gate)
            & (xy[..., 0] >= 0.0)
            & (xy[..., 0] < _NATIVE_X_MAX)
            & (xy[..., 1] >= _NATIVE_PADDED_Y_MIN)
            & (xy[..., 1] < _NATIVE_PADDED_Y_MAX)
        )

    @staticmethod
    def _raw_valid(xy: np.ndarray) -> np.ndarray:
        return (
            np.isfinite(xy).all(axis=-1)
            & (xy[..., 0] >= 0.0)
            & (xy[..., 0] < _NATIVE_X_MAX)
            & (xy[..., 1] >= _NATIVE_PADDED_Y_MIN)
            & (xy[..., 1] < _NATIVE_PADDED_Y_MAX)
        )

    @staticmethod
    def _box_valid(box: np.ndarray) -> bool:
        return bool(
            box.shape == (4,)
            and np.isfinite(box).all()
            and box[2] > box[0]
            and box[3] > box[1]
        )

    def _sample_arrays(self, sample: _TimedPose) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pose = sample.pose
        xy = np.asarray(pose.keypoints, dtype=np.float32).copy()
        conf = np.asarray(pose.confidences, dtype=np.float32).copy()
        if xy.shape != (17, 2) or conf.shape != (17,):
            raise ValueError("PoseResult must contain COCO17 keypoints/confidences")
        valid = self._joint_valid(xy, conf, self.heatmap_threshold)
        xy[~valid] = np.nan
        conf[~valid] = 0.0

        raw = np.full((17, 2), np.nan, dtype=np.float32)
        if pose.raw_keypoints is not None:
            candidate = np.asarray(pose.raw_keypoints, dtype=np.float32)
            if candidate.shape == (17, 2):
                raw_valid = self._raw_valid(candidate)
                raw[raw_valid] = candidate[raw_valid]
        box = np.full((4,), np.nan, dtype=np.float32)
        if pose.bbox_xyxy is not None:
            candidate_box = np.asarray(pose.bbox_xyxy, dtype=np.float32)
            if self._box_valid(candidate_box):
                box[:] = candidate_box
        return xy, conf, raw, box

    def build_window(self) -> Optional[FallWindow]:
        if not self.is_ready():
            return None
        samples = list(self.buffer)
        source_t = np.array([sample.monotonic_timestamp for sample in samples], dtype=np.float64)
        source_epoch = np.array([sample.epoch_timestamp for sample in samples], dtype=np.float64)
        latest = source_t[-1]
        target_t = latest - np.arange(self.sequence_length - 1, -1, -1) / self.target_fps
        if target_t[0] < source_t[0] - 1e-9:
            return None

        epoch_out = np.interp(target_t, source_t, source_epoch).astype(np.float64)
        xy_out = np.full((self.sequence_length, 17, 2), np.nan, dtype=np.float32)
        raw_out = np.full_like(xy_out, np.nan)
        conf_out = np.zeros((self.sequence_length, 17), dtype=np.float32)
        bbox_out = np.full((self.sequence_length, 4), np.nan, dtype=np.float32)

        decoded = [self._sample_arrays(sample) for sample in samples]
        present_source = np.array([sample.pose.person_present for sample in samples], dtype=bool)
        for target_index, target in enumerate(target_t):
            right = int(np.searchsorted(source_t, target, side="left"))
            if right < len(source_t) and np.isclose(source_t[right], target, atol=1e-9, rtol=0.0):
                xy, conf, raw, box = decoded[right]
                if present_source[right]:
                    xy_out[target_index] = xy
                    conf_out[target_index] = conf
                    raw_out[target_index] = raw
                    bbox_out[target_index] = box
                continue
            if right == 0 or right >= len(source_t):
                continue
            left = right - 1
            gap = source_t[right] - source_t[left]
            if gap <= 0.0 or gap > self.max_interpolation_gap_seconds:
                continue
            if not (present_source[left] and present_source[right]):
                continue
            if (~present_source[left : right + 1]).any():
                continue
            alpha = float((target - source_t[left]) / gap)
            left_xy, left_conf, left_raw, left_box = decoded[left]
            right_xy, right_conf, right_raw, right_box = decoded[right]
            joint_ok = self._joint_valid(left_xy, left_conf, self.heatmap_threshold) & self._joint_valid(
                right_xy, right_conf, self.heatmap_threshold
            )
            xy_out[target_index, joint_ok] = (
                left_xy[joint_ok] + alpha * (right_xy[joint_ok] - left_xy[joint_ok])
            )
            conf_out[target_index, joint_ok] = np.minimum(
                left_conf[joint_ok], right_conf[joint_ok]
            )
            raw_ok = self._raw_valid(left_raw) & self._raw_valid(right_raw)
            raw_out[target_index, raw_ok] = (
                left_raw[raw_ok] + alpha * (right_raw[raw_ok] - left_raw[raw_ok])
            )
            if self._box_valid(left_box) and self._box_valid(right_box):
                bbox_out[target_index] = left_box + alpha * (right_box - left_box)

        valid_counts = self._joint_valid(xy_out, conf_out, self.heatmap_threshold).sum(axis=1)
        present_out = valid_counts >= self.min_keypoints
        return FallWindow(
            epoch_timestamps=epoch_out,
            monotonic_timestamps=target_t.astype(np.float64),
            xy=xy_out,
            raw_xy=raw_out,
            kp_conf=conf_out,
            present=present_out,
            bbox_xyxy=bbox_out,
        )

    @staticmethod
    def _validate_window(window: FallWindow, length: int) -> bool:
        return bool(
            window.epoch_timestamps.shape == (length,)
            and window.monotonic_timestamps.shape == (length,)
            and window.xy.shape == (length, 17, 2)
            and window.raw_xy.shape == (length, 17, 2)
            and window.kp_conf.shape == (length, 17)
            and window.present.shape == (length,)
            and window.bbox_xyxy.shape == (length, 4)
            and np.isfinite(window.epoch_timestamps).all()
            and np.isfinite(window.monotonic_timestamps).all()
            and np.all(np.diff(window.monotonic_timestamps) > 0.0)
        )

    def _window_from_dict(self, values: dict) -> Optional[FallWindow]:
        xy_value = values.get("xy")
        if xy_value is None:
            xy_value = values.get("xy_240")
        kp_conf_value = values.get("kp_conf")
        present_value = values.get("present")
        epoch_value = values.get("epoch_timestamps")
        monotonic_value = values.get("monotonic_timestamps")
        if any(
            value is None
            for value in (xy_value, kp_conf_value, present_value, epoch_value, monotonic_value)
        ):
            return None
        xy = np.asarray(xy_value, dtype=np.float32)
        length = xy.shape[0] if xy.ndim else 0
        raw_value = values.get("raw_xy")
        bbox_value = values.get("bbox_xyxy")
        raw = (
            np.full((length, 17, 2), np.nan, dtype=np.float32)
            if raw_value is None
            else np.asarray(raw_value, dtype=np.float32)
        )
        bbox = (
            np.full((length, 4), np.nan, dtype=np.float32)
            if bbox_value is None
            else np.asarray(bbox_value, dtype=np.float32)
        )
        return FallWindow(
            epoch_timestamps=np.asarray(epoch_value, dtype=np.float64),
            monotonic_timestamps=np.asarray(monotonic_value, dtype=np.float64),
            xy=xy,
            raw_xy=raw,
            kp_conf=np.asarray(kp_conf_value, dtype=np.float32),
            present=np.asarray(present_value, dtype=bool),
            bbox_xyxy=bbox,
        )

    def _legacy_explicit(
        self,
        sequence: Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], list],
        confidences: Optional[np.ndarray],
        present: Optional[np.ndarray],
    ) -> Optional[tuple[FallWindow, str]]:
        if self.backend_name not in {"legacy_gru", "legacy_deployed"}:
            logger.warning("Timestamp-free explicit fall input rejected for %s", self.backend_name)
            return None
        if not self._explicit_warning_emitted:
            warnings.warn(
                "Timestamp-free FallDetector input is deprecated; pass FallWindow or a timestamped dictionary",
                DeprecationWarning,
                stacklevel=3,
            )
            self._explicit_warning_emitted = True
        xy: Optional[np.ndarray] = None
        kp_conf = confidences
        pres = present
        if isinstance(sequence, (tuple, list)):
            if len(sequence) > 0:
                xy = np.asarray(sequence[0], dtype=np.float32)
            if len(sequence) > 1 and kp_conf is None:
                kp_conf = np.asarray(sequence[1], dtype=np.float32)
            if len(sequence) > 2 and pres is None:
                pres = np.asarray(sequence[2], dtype=bool)
        else:
            xy = np.asarray(sequence, dtype=np.float32)
        if xy is None or xy.shape != (self.sequence_length, 17, 2):
            return None
        if kp_conf is None:
            kp_conf = np.ones((self.sequence_length, 17), dtype=np.float32)
        if pres is None:
            pres = np.ones((self.sequence_length,), dtype=bool)
        now_epoch = time.time()
        now_mono = time.monotonic()
        offsets = np.arange(self.sequence_length - 1, -1, -1) / self.target_fps
        window = FallWindow(
            epoch_timestamps=now_epoch - offsets,
            monotonic_timestamps=now_mono - offsets,
            xy=xy,
            raw_xy=np.full_like(xy, np.nan),
            kp_conf=np.asarray(kp_conf, dtype=np.float32),
            present=np.asarray(pres, dtype=bool),
            bbox_xyxy=np.full((self.sequence_length, 4), np.nan, dtype=np.float32),
        )
        return window, "legacy_explicit"

    def detect(
        self,
        sequence: Optional[ExplicitSequence] = None,
        *,
        confidences: Optional[np.ndarray] = None,
        present: Optional[np.ndarray] = None,
    ) -> Optional[FallDetectionResult]:
        if self.classifier is None:
            return None
        sampling = "timestamp_resampled"
        try:
            if sequence is None:
                window = self.build_window()
            elif isinstance(sequence, FallWindow):
                window = sequence
                sampling = "explicit_timestamps"
            elif isinstance(sequence, dict):
                window = self._window_from_dict(sequence)
                sampling = "explicit_timestamps"
            else:
                legacy = self._legacy_explicit(sequence, confidences, present)
                if legacy is None:
                    return None
                window, sampling = legacy
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            logger.error("Malformed fall window rejected: %s", exc)
            return None
        if window is None or not self._validate_window(window, self.sequence_length):
            return None

        derived_present = (
            self._joint_valid(window.xy, window.kp_conf, self.heatmap_threshold).sum(axis=1)
            >= self.min_keypoints
        ) & np.asarray(window.present, dtype=bool)
        valid_ratio = float(derived_present.mean())
        if valid_ratio + 1e-12 < self.min_valid_frame_ratio:
            return None
        if not np.array_equal(derived_present, window.present):
            window = FallWindow(
                epoch_timestamps=window.epoch_timestamps,
                monotonic_timestamps=window.monotonic_timestamps,
                xy=window.xy,
                raw_xy=window.raw_xy,
                kp_conf=window.kp_conf,
                present=derived_present,
                bbox_xyxy=window.bbox_xyxy,
            )
        try:
            score: Optional[BackendScore] = self.classifier.score_window(window)
        except Exception as exc:
            logger.error("Fall backend %s rejected window: %s", self.backend_name, exc)
            return None
        if score is None:
            return None
        raw_score = float(score.raw_score)
        confidence = float(score.confidence)
        if not np.isfinite(raw_score) or not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            logger.error("Fall backend %s returned invalid score", self.backend_name)
            return None
        metadata = {
            "backend": self.backend_name,
            "model_sequence_length": self.sequence_length,
            "sample_fps": self.target_fps,
            "source_span_seconds": float(
                window.monotonic_timestamps[-1] - window.monotonic_timestamps[0]
            ),
            "valid_frame_ratio": valid_ratio,
            "raw_score": raw_score,
            "confidence": confidence,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "timestamp": float(window.epoch_timestamps[-1]),
            "sampling": sampling,
        }
        return FallDetectionResult(
            triggered=confidence >= self.threshold,
            confidence=confidence,
            metadata=metadata,
        )
