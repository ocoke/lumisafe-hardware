"""Ultralytics YOLO adapter for the pinned ToF pose v9 checkpoint."""
from __future__ import annotations

import importlib.metadata
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.vision.types import PoseResult


logger = logging.getLogger(__name__)
NATIVE_SHAPE = (180, 240)
PAD_Y = 30.0
PREPROCESSING_VERSION = "tof-v9-depth-u8-v1"


def depth_to_v9_rgb(depth: np.ndarray) -> np.ndarray:
    """Convert native depth millimetres into v9's three-channel uint8 input."""

    depth_array = np.asarray(depth)
    if depth_array.shape != NATIVE_SHAPE:
        raise ValueError(
            f"Pose v9 requires native depth shape {NATIVE_SHAPE}, got {depth_array.shape}"
        )
    clean = np.nan_to_num(depth_array, nan=0.0, posinf=0.0, neginf=0.0)
    depth_u8 = np.rint(np.clip(clean, 0.0, 4000.0) / 4000.0 * 255.0).astype(np.uint8)
    return np.repeat(depth_u8[..., None], 3, axis=2)


def _normalise_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    raise ValueError(f"Unexpected YOLO class names schema: {names!r}")


def _to_numpy(value: Any) -> np.ndarray:
    if value is None:
        return np.empty((0,), dtype=np.float32)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class PoseV9Adapter:
    """Load, validate, warm up, and run the pinned pose-v9 model contract."""

    backend_name = "yolo_v9"

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        detection_confidence: float = 0.25,
        confidence_threshold: float = 0.25,
        min_keypoints: int = 6,
        threads: Optional[int] = 4,
        filter_profile: str = "none",
        range_mm: float = 4000.0,
        yolo_factory: Optional[Any] = None,
    ) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Pose backend yolo_v9 model is not a local file: {path}"
            )
        if filter_profile != "none":
            raise ValueError(
                f"Unsupported pose v9 filter profile {filter_profile!r}; only 'none' is validated"
            )
        if not np.isclose(float(range_mm), 4000.0):
            raise ValueError("Pose v9 requires POSE_RANGE_MM=4000")
        self.model_path = path
        self.device = device
        self.detection_confidence = float(detection_confidence)
        self.confidence_threshold = float(confidence_threshold)
        self.min_keypoints = int(min_keypoints)
        if not 0.0 <= self.detection_confidence <= 1.0:
            raise ValueError("POSE_DETECTION_CONFIDENCE must be in [0,1]")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("POSE_CONFIDENCE_THRESHOLD must be in [0,1]")
        if not 0 <= self.min_keypoints <= 17:
            raise ValueError("POSE_MIN_KEYPOINTS must be in [0,17]")
        self.filter_profile = filter_profile
        self._model_ready = False
        self._last_input_error_log = float("-inf")

        if threads and threads > 0:
            try:
                import torch

                torch.set_num_threads(int(threads))
            except (ImportError, RuntimeError):
                pass

        if yolo_factory is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Pose backend yolo_v9 requires ultralytics==8.4.103"
                ) from exc
            yolo_factory = YOLO

        try:
            self.model = yolo_factory(str(path))
            self._validate_model_schema()
            started = time.perf_counter()
            result = self._predict(np.zeros((*NATIVE_SHAPE, 3), dtype=np.uint8))
            warmup_ms = (time.perf_counter() - started) * 1000.0
            self._validate_result_schema(result)
        except Exception as exc:
            raise RuntimeError(
                f"Pose backend yolo_v9 failed validation for {path}: {exc}"
            ) from exc

        self._model_ready = True
        try:
            ultralytics_version = importlib.metadata.version("ultralytics")
        except importlib.metadata.PackageNotFoundError:
            ultralytics_version = "injected-test-double"
        runtime_versions = {}
        for distribution in ("torch", "torchvision", "numpy", "opencv-python"):
            try:
                runtime_versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                runtime_versions[distribution] = "unavailable"
        logger.info(
            "Pose backend=%s model=%s task=pose classes={0: person} kpt_shape=[17,3] "
            "warmup_ms=%.2f ultralytics=%s preprocessing=%s filter=%s runtimes=%s",
            self.backend_name,
            self.model_path,
            warmup_ms,
            ultralytics_version,
            PREPROCESSING_VERSION,
            self.filter_profile,
            runtime_versions,
        )

    def _predict_kwargs(self, source: np.ndarray) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "source": source,
            "imgsz": 256,
            "conf": self.detection_confidence,
            "max_det": 1,
            "save": False,
            "verbose": False,
        }
        if self.device != "auto":
            kwargs["device"] = self.device
        return kwargs

    def _predict(self, source: np.ndarray) -> Any:
        results = self.model.predict(**self._predict_kwargs(source))
        if not isinstance(results, (list, tuple)) or len(results) != 1:
            raise ValueError("YOLO predict must return exactly one Results object per frame")
        return results[0]

    def _validate_model_schema(self) -> None:
        if getattr(self.model, "task", None) != "pose":
            raise ValueError(f"expected task='pose', got {getattr(self.model, 'task', None)!r}")
        if _normalise_names(getattr(self.model, "names", None)) != {0: "person"}:
            raise ValueError(f"expected one person class, got {getattr(self.model, 'names', None)!r}")
        inner = getattr(self.model, "model", None)
        kpt_shape = list(getattr(inner, "kpt_shape", []) or [])
        if kpt_shape != [17, 3]:
            raise ValueError(f"expected kpt_shape [17, 3], got {kpt_shape!r}")

    @staticmethod
    def _validate_result_schema(result: Any) -> None:
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        if boxes is None or keypoints is None:
            raise ValueError("YOLO result must contain boxes and keypoints")
        xyxy = _to_numpy(getattr(boxes, "xyxy", None))
        box_conf = _to_numpy(getattr(boxes, "conf", None))
        xy = _to_numpy(getattr(keypoints, "xy", None))
        kp_conf = _to_numpy(getattr(keypoints, "conf", None))
        if xyxy.ndim != 2 or xyxy.shape[1:] != (4,):
            raise ValueError(f"expected boxes.xyxy shape (N,4), got {xyxy.shape}")
        if box_conf.ndim != 1 or box_conf.shape[0] != xyxy.shape[0]:
            raise ValueError(f"expected boxes.conf shape (N,), got {box_conf.shape}")
        if xy.ndim != 3 or xy.shape[1:] != (17, 2):
            raise ValueError(f"expected keypoints.xy shape (N,17,2), got {xy.shape}")
        if kp_conf.ndim != 2 or kp_conf.shape != xy.shape[:2]:
            raise ValueError(f"expected keypoints.conf shape (N,17), got {kp_conf.shape}")
        if not (xyxy.shape[0] == xy.shape[0] == kp_conf.shape[0]):
            raise ValueError("YOLO boxes/keypoints detection counts differ")

    @staticmethod
    def _inference_ms(result: Any, wall_ms: float) -> float:
        speed = getattr(result, "speed", None)
        value = speed.get("inference") if isinstance(speed, dict) else None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(wall_ms)
        return value if np.isfinite(value) and value >= 0.0 else float(wall_ms)

    def process(
        self,
        depth: np.ndarray,
        confidence: np.ndarray,
        *,
        timestamp: Optional[float] = None,
        monotonic_timestamp: Optional[float] = None,
    ) -> Optional[PoseResult]:
        if depth is None or confidence is None:
            return None
        depth_array = np.asarray(depth)
        confidence_array = np.asarray(confidence)
        if depth_array.shape != confidence_array.shape:
            self._log_input_error(
                "Pose v9 depth/confidence shape mismatch: %s versus %s",
                depth_array.shape,
                confidence_array.shape,
            )
            return None
        if depth_array.shape != NATIVE_SHAPE:
            self._log_input_error("Pose v9 unsupported sensor shape: %s", depth_array.shape)
            return None

        epoch = time.time() if timestamp is None else float(timestamp)
        monotonic = time.monotonic() if monotonic_timestamp is None else float(monotonic_timestamp)
        source = depth_to_v9_rgb(depth_array)
        started = time.perf_counter()
        try:
            result = self._predict(source)
            self._validate_result_schema(result)
        except Exception as exc:
            logger.error("Pose v9 inference failed for %s: %s", self.model_path, exc)
            return None
        wall_ms = (time.perf_counter() - started) * 1000.0
        inference_ms = self._inference_ms(result, wall_ms)

        boxes = result.boxes
        keypoints_result = result.keypoints
        xyxy = _to_numpy(boxes.xyxy).astype(np.float32, copy=False)
        box_conf = _to_numpy(boxes.conf).astype(np.float32, copy=False)
        xy_all = _to_numpy(keypoints_result.xy).astype(np.float32, copy=False)
        conf_all = _to_numpy(keypoints_result.conf).astype(np.float32, copy=False)
        if xyxy.shape[0] == 0:
            return PoseResult(
                timestamp=epoch,
                monotonic_timestamp=monotonic,
                keypoints=np.full((17, 2), np.nan, dtype=np.float32),
                raw_keypoints=None,
                confidences=np.zeros((17,), dtype=np.float32),
                valid_keypoints=0,
                person_present=False,
                roi_area=0,
                inference_ms=inference_ms,
                bbox_xyxy=None,
                detection_confidence=0.0,
            )

        selected = int(np.argmax(box_conf))
        native_xy = xy_all[selected].copy()
        kp_conf = conf_all[selected].copy()
        native_valid = (
            np.isfinite(native_xy).all(axis=1)
            & (native_xy[:, 0] >= 0.0)
            & (native_xy[:, 0] < NATIVE_SHAPE[1])
            & (native_xy[:, 1] >= 0.0)
            & (native_xy[:, 1] < NATIVE_SHAPE[0])
            & np.isfinite(kp_conf)
        )
        raw_xy = native_xy.astype(np.float32, copy=True)
        raw_xy[:, 1] += PAD_Y
        raw_xy[~native_valid] = np.nan

        gated_valid = native_valid & (kp_conf >= self.confidence_threshold)
        gated_xy = raw_xy.copy()
        gated_xy[~gated_valid] = np.nan
        kp_conf[~gated_valid] = 0.0
        kp_conf = np.clip(kp_conf, 0.0, 1.0).astype(np.float32, copy=False)
        valid_count = int(gated_valid.sum())

        box = xyxy[selected].astype(np.float32, copy=True)
        box[[1, 3]] += PAD_Y
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            box_value = None
        else:
            box_value = box

        return PoseResult(
            timestamp=epoch,
            monotonic_timestamp=monotonic,
            keypoints=gated_xy.astype(np.float32, copy=False),
            raw_keypoints=raw_xy.astype(np.float32, copy=False),
            confidences=kp_conf,
            valid_keypoints=valid_count,
            person_present=valid_count >= self.min_keypoints,
            roi_area=0,
            inference_ms=inference_ms,
            bbox_xyxy=box_value,
            detection_confidence=float(np.clip(box_conf[selected], 0.0, 1.0)),
        )

    def _log_input_error(self, message: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._last_input_error_log >= 5.0:
            logger.error(message, *args)
            self._last_input_error_log = now
