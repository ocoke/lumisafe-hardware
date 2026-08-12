"""Offline PP-Human ST-GCN input contract and optional Paddle adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.detector.backend import BackendScore, FallWindow


def build_pphuman_input(window: FallWindow) -> Optional[np.ndarray]:
    if window.raw_xy.shape != (50, 17, 2) or window.bbox_xyxy.shape != (50, 4):
        raise ValueError("PP-Human requires 50 COCO17 raw-pose and bbox frames")
    if not np.asarray(window.present, dtype=bool).all():
        return None
    output = np.empty((1, 2, 50, 17, 1), dtype=np.float32)
    for index in range(50):
        xy = window.raw_xy[index]
        box = window.bbox_xyxy[index]
        if not np.isfinite(xy).all() or not np.isfinite(box).all():
            return None
        if not (
            (xy[:, 0] >= 0).all()
            and (xy[:, 0] < 240).all()
            and (xy[:, 1] >= 30).all()
            and (xy[:, 1] < 210).all()
            and box[2] > box[0]
            and box[3] > box[1]
        ):
            return None
        width, height = box[2] - box[0], box[3] - box[1]
        output[0, 0, index, :, 0] = (xy[:, 0] - box[0]) / width * 384.0
        output[0, 1, index, :, 0] = (xy[:, 1] - box[1]) / height * 512.0
    return output


def interpret_pphuman_output(values: np.ndarray, *, output_kind: str) -> BackendScore:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.shape != (2,) or not np.isfinite(vector).all():
        raise ValueError("PP-Human output must contain two finite class values")
    raw = float(vector[0])
    if output_kind == "logits":
        shifted = vector - vector.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
    elif output_kind == "probabilities":
        if (vector < 0).any() or (vector > 1).any() or not np.isclose(vector.sum(), 1.0, atol=1e-4):
            raise ValueError("PP-Human probability output is not normalized")
        probabilities = vector
    else:
        raise ValueError("output_kind must be pinned as logits or probabilities from an inspected fixture")
    return BackendScore(raw_score=raw, confidence=float(probabilities[0]))


class PPHumanSTGCNBackend:
    backend_name = "pphuman_stgcn"
    sequence_length = 50

    def __init__(
        self,
        model_path: str,
        *,
        output_kind: str,
        predictor: Callable[[np.ndarray], np.ndarray],
        sample_fps: float = 8.0,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(model_path)
        if output_kind not in {"logits", "probabilities"}:
            raise ValueError("inspect a fixture and set output_kind to logits or probabilities")
        self.output_kind = output_kind
        self.predictor = predictor
        self.sample_fps = float(sample_fps)

    def score_window(self, window: FallWindow) -> Optional[BackendScore]:
        features = build_pphuman_input(window)
        if features is None:
            return None
        try:
            return interpret_pphuman_output(self.predictor(features), output_kind=self.output_kind)
        except (RuntimeError, TypeError, ValueError):
            return None


def make_paddle_predictor(model_path: str) -> Callable[[np.ndarray], np.ndarray]:
    """Create a minimal Paddle Inference callable without importing Paddle elsewhere."""
    try:
        import paddle.inference as paddle_infer
    except ImportError as exc:
        raise RuntimeError("install Paddle only in the isolated PP-Human environment") from exc
    path = Path(model_path)
    if path.is_dir():
        model_files = sorted(path.glob("*.pdmodel"))
        parameter_files = sorted(path.glob("*.pdiparams"))
        if len(model_files) != 1 or len(parameter_files) != 1:
            raise ValueError("PP-Human directory must contain one .pdmodel and one .pdiparams")
        config = paddle_infer.Config(str(model_files[0]), str(parameter_files[0]))
    elif path.suffix == ".json":
        config = paddle_infer.Config(str(path))
    else:
        raise ValueError("PP-Human model path must be an exported model directory or JSON model")
    config.disable_gpu()
    predictor = paddle_infer.create_predictor(config)
    input_names = predictor.get_input_names()
    output_names = predictor.get_output_names()
    if len(input_names) != 1 or len(output_names) != 1:
        raise ValueError(
            f"expected one PP-Human input/output, got {input_names!r}/{output_names!r}"
        )
    input_handle = predictor.get_input_handle(input_names[0])
    output_handle = predictor.get_output_handle(output_names[0])

    def predict(features: np.ndarray) -> np.ndarray:
        input_handle.reshape(features.shape)
        input_handle.copy_from_cpu(features)
        predictor.run()
        return np.asarray(output_handle.copy_to_cpu())

    return predict
