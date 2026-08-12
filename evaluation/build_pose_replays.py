"""Freeze raw ToF clips through the production pose-v9 adapter."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.schemas import POSE_REPLAY_SCHEMA_VERSION, load_manifest
from src.vision.pose import PoseEstimator
from src.vision.pose_v9 import PREPROCESSING_VERSION


POSE_UPSTREAM_TAG = "v9.0.0"
POSE_UPSTREAM_COMMIT = "b4310dec801ea442b8609909dce4ebd3eff03185"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pose-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detection-confidence", type=float, default=0.25)
    parser.add_argument("--joint-confidence", type=float, default=0.25)
    parser.add_argument("--min-keypoints", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    estimator = PoseEstimator(
        args.pose_model,
        backend="yolo_v9",
        device=args.device,
        detection_confidence=args.detection_confidence,
        confidence_threshold=args.joint_confidence,
        min_keypoints=args.min_keypoints,
        filter_profile="none",
    )
    output_clips = []
    for item in load_manifest(manifest_path):
        raw_path = Path(item["path"])
        if not raw_path.is_absolute():
            raw_path = manifest_path.parent / raw_path
        with np.load(raw_path) as raw:
            epochs = np.asarray(raw["epoch_timestamps"], dtype=np.float64)
            monotonic = np.asarray(raw["monotonic_timestamps"], dtype=np.float64)
            depth = raw["depth_mm"]
            sensor_confidence = raw["sensor_confidence"]
            if not (len(epochs) == len(monotonic) == len(depth) == len(sensor_confidence)):
                raise ValueError(f"raw capture lengths differ for {raw_path}")
            monotonic = monotonic - monotonic[0]
            results = [
                estimator.process(
                    depth[index],
                    sensor_confidence[index],
                    timestamp=float(epochs[index]),
                    monotonic_timestamp=float(monotonic[index]),
                )
                for index in range(len(depth))
            ]
        if any(result is None for result in results):
            raise RuntimeError(f"pose inference failed for a valid frame in {raw_path}")
        poses = [result for result in results if result is not None]
        clip_id = str(item["clip_id"])
        replay_path = output_dir / f"{clip_id}.pose-v9.npz"
        np.savez_compressed(
            replay_path,
            epoch_timestamps=epochs,
            monotonic_timestamps=monotonic,
            xy_240=np.stack([pose.keypoints for pose in poses]).astype(np.float32),
            raw_xy_240=np.stack(
                [
                    pose.raw_keypoints
                    if pose.raw_keypoints is not None
                    else np.full((17, 2), np.nan, dtype=np.float32)
                    for pose in poses
                ]
            ).astype(np.float32),
            kp_conf=np.stack([pose.confidences for pose in poses]).astype(np.float32),
            present=np.asarray([pose.person_present for pose in poses], dtype=np.uint8),
            bbox_xyxy_240=np.stack(
                [
                    pose.bbox_xyxy
                    if pose.bbox_xyxy is not None
                    else np.full((4,), np.nan, dtype=np.float32)
                    for pose in poses
                ]
            ).astype(np.float32),
            detection_confidence=np.asarray(
                [pose.detection_confidence for pose in poses], dtype=np.float32
            ),
            pose_inference_ms=np.asarray([pose.inference_ms for pose in poses], dtype=np.float32),
        )
        sidecar = {
            "schema_version": POSE_REPLAY_SCHEMA_VERSION,
            "clip_id": clip_id,
            "pose_model_filename": Path(args.pose_model).name,
            "upstream_tag": POSE_UPSTREAM_TAG,
            "upstream_commit": POSE_UPSTREAM_COMMIT,
            "ultralytics_version": importlib.metadata.version("ultralytics"),
            "preprocessing_version": PREPROCESSING_VERSION,
            "pose_detection_confidence": args.detection_confidence,
            "pose_joint_confidence": args.joint_confidence,
            "pose_min_keypoints": args.min_keypoints,
            "filter_profile": "none",
            "replay": replay_path.name,
        }
        replay_path.with_suffix(".json").write_text(
            json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        output_item = dict(item)
        output_item["path"] = replay_path.name
        output_clips.append(output_item)
    (output_dir / "manifest.json").write_text(
        json.dumps({"schema_version": POSE_REPLAY_SCHEMA_VERSION, "clips": output_clips}, indent=2)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
