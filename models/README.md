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

### v9 GRU staging artifact

The selected offline demo candidate is available as an explicit staging backend, but its local
binary is intentionally not committed:

- logical candidate: `gru_v9_local`
- runtime backend: `gru_v9`
- adapter: `gru_v9_features_v1`
- local path: `models/fall/gru_v9_local.pt`
- expected informational size: `494909` bytes (diagnostic warning only; not an identity gate)
- architecture: `PoseGRUAttnClassifier`, COCO17, six features per joint, binary sigmoid score
- sequence/cadence: 24 samples at 8 Hz; native span `2.875` seconds
- keypoint confidence gate: `0.30`
- minimum valid keypoints/frame: `6`
- minimum valid frame ratio/window: `0.70`
- feature EMA: `0.0`, pending confirmation against the exact training run manifest before demo use
- benchmark decision threshold: `0.7727575898170471`
- benchmark threshold source: `validation_lock`
- operational threshold: `.settings["FALL_THRESHOLD"]`, then process environment/`.env`, then
  default `0.5`; it is intentionally independent of the bundle benchmark threshold
- acquisition source: `http://192.168.1.94:8000/builds/gru_v9/best.pt`
- report sources: `test_metrics.json`, `validation_metrics.json`, `search_results.csv`, and
  `test_predictions.csv` from that artifact directory
- acquisition date: **record the actual local copy date**
- pose source: the exact `v9_fp32.pt` record and v9 settings used for the frozen replay
- model/data rights and provenance: **pending release-owner confirmation**

The file must be a structured GRU bundle with `format_version=1`. The runtime reads its nested
`model_state`, requires COCO17/six-feature metadata, and constructs the recorded hidden-128,
MLP-64 architecture before strict loading. It validates the 24/8 feature contract, finite bundle
benchmark-threshold metadata, and pose schema 9 before finite `[0,1]` smoke inference. The live
decision uses the independently resolved operational threshold. A missing or incompatible
artifact fails `FALL_BACKEND=gru_v9` startup; it never falls back silently. Raw state dictionaries
remain supported only through `FALL_BACKEND=legacy_gru`.

### Legacy rollback record

Keep the deployed artifact at a distinct path such as `models/fall/deployed-gru.pt` and record its
effective threshold, sequence length, cadence, minimum-keypoint gate, confidence gate, and feature
EMA before staging. Rollback is an explicit environment edit followed by restart:

```dotenv
FALL_BACKEND=legacy_gru
FALL_MODEL_PATH=models/fall/deployed-gru.pt
FALL_THRESHOLD=<recorded deployed threshold>
FALL_TARGET_FPS=<recorded deployed cadence>
FALL_SEQUENCE_LENGTH=<recorded deployed length>
FALL_MODEL_MIN_KP=<recorded deployed value>
FALL_MODEL_HEATMAP_THRESH=<recorded deployed value>
FALL_MODEL_EMA=<recorded deployed value>
```

No replacement fall classifier has been promoted. Candidate model files and their optional
runtimes remain in isolated evaluation environments until the locked Lumisafe event-level and
Raspberry Pi 5 gates pass.
