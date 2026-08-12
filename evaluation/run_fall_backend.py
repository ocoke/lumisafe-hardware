"""Run one isolated fall backend over frozen pose-v9 replays."""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.backends.legacy_gru import LegacyDeployedBackend, LegacyResampledBackend
from evaluation.schemas import SCORE_SCHEMA_VERSION, ScoreRecord, load_manifest
from src.app.fall import FallDetector
from src.vision.pose import PoseResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--backend",
        required=True,
        choices=["legacy_deployed", "legacy_resampled", "tflite_transformer", "pphuman_stgcn"],
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--min-keypoints", type=int, default=6)
    parser.add_argument("--confidence-gate", type=float, default=0.30)
    parser.add_argument("--pphuman-output-kind", choices=["logits", "probabilities"])
    return parser.parse_args()


def make_backend(args: argparse.Namespace) -> Any:
    common = dict(
        model_path=args.model,
        sample_fps=args.sample_fps,
        min_keypoints=args.min_keypoints,
        heatmap_threshold=args.confidence_gate,
        sequence_length=24,
    )
    if args.backend == "legacy_deployed":
        return LegacyDeployedBackend(**common)
    if args.backend == "legacy_resampled":
        return LegacyResampledBackend(**common)
    if args.backend == "tflite_transformer":
        from evaluation.backends.tflite_transformer import TFLiteTransformerBackend

        return TFLiteTransformerBackend(
            args.model,
            sample_fps=args.sample_fps,
            confidence_gate=args.confidence_gate,
        )
    if args.backend == "pphuman_stgcn":
        if args.pphuman_output_kind is None:
            raise ValueError("--pphuman-output-kind is required after inspecting the exported fixture")
        from evaluation.backends.pphuman_stgcn import PPHumanSTGCNBackend, make_paddle_predictor

        return PPHumanSTGCNBackend(
            args.model,
            output_kind=args.pphuman_output_kind,
            predictor=make_paddle_predictor(args.model),
            sample_fps=args.sample_fps,
        )
    raise AssertionError(args.backend)


def load_poses(path: Path) -> list[PoseResult]:
    with np.load(path) as replay:
        epoch = replay["epoch_timestamps"].astype(np.float64)
        monotonic = replay["monotonic_timestamps"].astype(np.float64)
        xy = replay["xy_240"].astype(np.float32)
        raw_xy = replay["raw_xy_240"].astype(np.float32)
        confidence = replay["kp_conf"].astype(np.float32)
        present = replay["present"].astype(bool)
        boxes = replay["bbox_xyxy_240"].astype(np.float32)
        detection_confidence = replay["detection_confidence"].astype(np.float32)
        inference_ms = replay["pose_inference_ms"].astype(np.float32)
    return [
        PoseResult(
            timestamp=float(epoch[index]),
            monotonic_timestamp=float(monotonic[index]),
            keypoints=xy[index],
            raw_keypoints=(raw_xy[index] if np.isfinite(raw_xy[index]).any() else None),
            confidences=confidence[index],
            valid_keypoints=int(
                (np.isfinite(xy[index]).all(axis=1) & (confidence[index] >= 0.30)).sum()
            ),
            person_present=bool(present[index]),
            roi_area=0,
            inference_ms=float(inference_ms[index]),
            bbox_xyxy=(boxes[index] if np.isfinite(boxes[index]).all() else None),
            detection_confidence=float(detection_confidence[index]),
        )
        for index in range(len(epoch))
    ]


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    backend = make_backend(args)
    detector = FallDetector(
        backend=backend.backend_name,
        target_fps=args.sample_fps,
        threshold=args.threshold,
        min_keypoints=args.min_keypoints,
        heatmap_threshold=args.confidence_gate,
        min_valid_frame_ratio=0.70,
        classifier_backend=backend,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for item in load_manifest(manifest_path):
            replay_path = Path(item["path"])
            if not replay_path.is_absolute():
                replay_path = manifest_path.parent / replay_path
            consecutive = deque(maxlen=backend.sequence_length)
            for pose in load_poses(replay_path):
                detector.add_frame(pose)
                consecutive.append(pose)
                started = time.perf_counter()
                if args.backend == "legacy_deployed" and len(consecutive) == backend.sequence_length:
                    detection = detector.detect(
                        (
                            np.stack([sample.keypoints for sample in consecutive]),
                            np.stack([sample.confidences for sample in consecutive]),
                            np.asarray([sample.person_present for sample in consecutive], dtype=bool),
                        )
                    )
                elif args.backend == "legacy_deployed":
                    detection = None
                else:
                    detection = detector.detect()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                metadata = detection.metadata if detection else {}
                record = ScoreRecord(
                    schema_version=SCORE_SCHEMA_VERSION,
                    clip_id=str(item["clip_id"]),
                    backend=args.backend,
                    monotonic_timestamp=float(pose.monotonic_timestamp or 0.0),
                    epoch_timestamp=pose.timestamp,
                    raw_score=metadata.get("raw_score"),
                    confidence=(detection.confidence if detection else None),
                    threshold=args.threshold,
                    triggered=(detection.triggered if detection else None),
                    decision=detection is not None,
                    valid_frame_ratio=metadata.get("valid_frame_ratio"),
                    inference_ms=elapsed_ms,
                )
                output.write(record.to_json() + "\n")


if __name__ == "__main__":
    main()
