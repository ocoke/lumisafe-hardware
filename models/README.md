# Local model delivery

Model binaries are local deployment inputs and are ignored by Git. The runtime never downloads a
model and does not require a content hash.

## Pose v9

- local path: `models/pose/v9_fp32.pt`
- source: `https://github.com/ocoke/tof-pose-landmarker/releases/download/v9.0.0/v9_fp32.pt`
- release/tag: `v9.0.0` (`b4310dec801ea442b8609909dce4ebd3eff03185`)
- expected file size: 7,771,630 bytes (informational, not an identity check)
- contract: Ultralytics pose task, one `person` class, 17 keypoints with `(x,y,confidence)`
- checkpoint metadata license: `AGPL-3.0 (https://ultralytics.com/license)`

Download the file out of band and set `POSE_MODEL_PATH` to its local path. The later
`v9-macchiato` snapshot `19e26522ef9d298ec8e7173d2d73a8066414665c` is preprocessing/live
inference reference code only and does not replace the release checkpoint.

The upstream repository currently has no explicit repository-level license in the reviewed
snapshot. Resolve permission to redistribute the release asset independently before distribution.

## Fall model

`FALL_BACKEND=legacy_gru` requires the exact deployed GRU state dictionary at the configured
`FALL_MODEL_PATH`. Record its filename, threshold, 24-sample window, 8 Hz cadence, and acquisition
source in the release manifest. `FALL_BACKEND=disabled` is the only supported classifier-off mode.

No replacement fall classifier has been promoted. Candidate model files and their optional
runtimes remain in isolated evaluation environments until the locked Lumisafe event-level and
Raspberry Pi 5 gates pass.
