# Lumisafe Hardware

The Raspberry Pi device runtime starts from the repository root:

```bash
python main.py
```

Production uses the `yolo_v9` pose backend and keeps `legacy_gru` as the fall-classifier default
until an offline candidate passes the locked Lumisafe-data and Raspberry Pi 5 acceptance gates.
Models are local files; see `models/README.md`. Candidate comparison tools and their isolated
dependencies live under `evaluation/` and are never imported by `main.py`.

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
```

Process environment and `.env` values take precedence over cloud `.settings`. Consequently, a
setting owned by the deployment environment cannot be rolled back from the cloud until that key is
removed from the environment/`.env` and the process is restarted. Rollback is explicit: select
`POSE_BACKEND=legacy_unet` with its matching checkpoint, or retain/select `FALL_BACKEND=legacy_gru`.
Initialization errors never select another backend automatically.

Run offline unit tests with `python -m pytest -q`. Hardware/model tests use the `hardware` and
`models` markers. Before deployment, record the exact 64-bit Raspberry Pi OS and Python version,
verify compatible wheels, and complete the live/soak/thermal acceptance described in the handoff.

This project is distributed under AGPL-3.0-only. The release owner must include the complete
corresponding source and build/install information, retain Ultralytics notices, add notices for any
eventually promoted third-party backend, and separately confirm model/dataset redistribution rights.
