"""Capture raw ToF clips without importing cloud or notification code."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.schemas import RAW_CAPTURE_SCHEMA_VERSION
from src.vision.pose import ToFStream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--clip-id", default=None)
    parser.add_argument("--device-model", default="Raspberry Pi 5")
    parser.add_argument("--room-camera-id", required=True)
    parser.add_argument("--mounting-orientation", required=True)
    parser.add_argument("--staged-activity", required=True)
    parser.add_argument("--subject-pseudonym", required=True)
    parser.add_argument("--consent-notes", required=True)
    parser.add_argument("--range-mm", type=float, default=4000.0)
    parser.add_argument("--no-rotate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_id = args.clip_id or f"clip-{uuid.uuid4().hex[:12]}"
    depth_frames: list[np.ndarray] = []
    confidence_frames: list[np.ndarray] = []
    epoch_timestamps: list[float] = []
    monotonic_timestamps: list[float] = []
    stream = ToFStream(range_mm=args.range_mm, rotate_180=not args.no_rotate)
    if not stream.open():
        raise RuntimeError("failed to open ToF stream")
    started_epoch = time.time()
    deadline = time.monotonic() + max(0.0, args.duration_seconds)
    try:
        while time.monotonic() < deadline:
            depth, confidence = stream.get()
            if depth is None or confidence is None:
                continue
            epoch_timestamps.append(time.time())
            monotonic_timestamps.append(time.monotonic())
            depth_frames.append(depth)
            confidence_frames.append(confidence)
    finally:
        stream.close()
    if not depth_frames:
        raise RuntimeError("capture completed without a valid frame")

    npz_path = output_dir / f"{clip_id}.tof.npz"
    np.savez_compressed(
        npz_path,
        epoch_timestamps=np.asarray(epoch_timestamps, dtype=np.float64),
        monotonic_timestamps=np.asarray(monotonic_timestamps, dtype=np.float64),
        depth_mm=np.stack(depth_frames),
        sensor_confidence=np.stack(confidence_frames),
    )
    metadata = {
        "schema_version": RAW_CAPTURE_SCHEMA_VERSION,
        "clip_id": clip_id,
        "device_model": args.device_model,
        "room_camera_identifier": args.room_camera_id,
        "mounting_orientation": args.mounting_orientation,
        "rotation_enabled": not args.no_rotate,
        "range_mm": args.range_mm,
        "staged_activity": args.staged_activity,
        "subject_pseudonym": args.subject_pseudonym,
        "capture_start_epoch": started_epoch,
        "capture_end_epoch": time.time(),
        "consent_data_handling_notes": args.consent_notes,
        "ground_truth": "Store fall intervals separately; do not add them to the raw array.",
        "npz": npz_path.name,
    }
    (output_dir / f"{clip_id}.tof.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(npz_path)


if __name__ == "__main__":
    main()
