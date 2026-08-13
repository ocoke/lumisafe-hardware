# Lumisafe Hardware

The Raspberry Pi device runtime starts from the repository root:

```bash
python main.py
```

Production uses the `yolo_v9` pose backend and keeps `legacy_gru` as the fall-classifier default.
The evaluated local `gru_v9` backend is available for a supervised staging demo only; it does not
change the production default. Models are local files; see `models/README.md`. Candidate comparison
tools and their isolated dependencies live under `evaluation/` and are never imported by `main.py`.

Initial runtime settings:

```dotenv
POSE_BACKEND=yolo_v9
POSE_MODEL_PATH=models/pose/v9_fp32.pt
POSE_DEVICE=cpu
POSE_THREADS=4
POSE_RANGE_MM=4000
POSE_DETECTION_CONFIDENCE=0.25
POSE_CONFIDENCE_THRESHOLD=0.25
POSE_MIN_KEYPOINTS=6
POSE_FILTER_PROFILE=none

FALL_BACKEND=legacy_gru
FALL_MODEL_PATH=models/fall/deployed-gru.pt
FALL_TARGET_FPS=8
FALL_THRESHOLD=0.5
FALL_MODEL_MIN_KP=6
FALL_MIN_VALID_FRAME_RATIO=0.70
FALL_MAX_INTERPOLATION_GAP_SECONDS=0.25
FALL_RESET_GAP_SECONDS=1.0
FALL_RESET_ABSENCE_SECONDS=1.0

# Optional supervised OpenCV preview; remains disabled by default for headless devices.
PREVIEW_ENABLED=false
PREVIEW_WINDOW_NAME=Lumisafe Fall Demo
PREVIEW_SCALE=3
PREVIEW_DEPTH_MIN_MM=300
PREVIEW_DEPTH_MAX_MM=4000
PREVIEW_SENSOR_CONFIDENCE_MIN=30
PREVIEW_KEYPOINT_CONFIDENCE=0.30
PREVIEW_ALERT_HOLD_SECONDS=3
```

For the staged v9 demo, set `FALL_BACKEND=gru_v9`, point `FALL_MODEL_PATH` at
`models/fall/gru_v9_local.pt`, and set `FALL_SEQUENCE_LENGTH=24` / `FALL_TARGET_FPS=8`. This
backend requires the recorded structured GRU bundle v1; use `legacy_gru` for raw state-dictionary
checkpoints. Its `0.7727575898170471` bundle threshold is benchmark metadata, not the live alert
threshold. `FALL_THRESHOLD` is the sole settings-first exception: it resolves from `.settings`,
then process environment/`.env`, then default `0.5`. Enable the preview with
`PREVIEW_ENABLED=true` from a graphical desktop session. The preview displays fixed-range depth,
the already-padded COCO17 skeleton and bbox, pose quality, collection readiness, score/threshold,
cooldown, and FPS. Press `q` or Escape to stop the live process cleanly. The only live command remains:

```bash
python main.py
```

Process environment and `.env` values take precedence over cloud `.settings`, except
`FALL_THRESHOLD`, which is settings-first. Consequently, an environment-owned setting cannot be
rolled back from the cloud until that key is removed from the environment/`.env` and the process is
restarted. `FALL_THRESHOLD` changes instead take effect from `.settings` during the controlled
runtime reconstruction. Rollback is explicit: select
`POSE_BACKEND=legacy_unet` with its matching checkpoint, or retain/select `FALL_BACKEND=legacy_gru`.
Initialization errors never select another backend automatically.

Run offline unit tests with `python -m pytest -q`. Hardware/model tests use the `hardware` and
`models` markers. Before deployment, record the exact 64-bit Raspberry Pi OS and Python version,
verify compatible wheels, and complete the live/soak/thermal acceptance described in the handoff.

This project is distributed under AGPL-3.0-only. The release owner must include the complete
corresponding source and build/install information, retain Ultralytics notices, add notices for any
eventually promoted third-party backend, and separately confirm model/dataset redistribution rights.
