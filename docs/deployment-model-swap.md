# Pose v9 / fall model-swap deployment record

## Pinned production pose contract

- backend: `yolo_v9`
- checkpoint: `v9_fp32.pt` from v9.0.0 at
  `b4310dec801ea442b8609909dce4ebd3eff03185`
- Ultralytics: `8.4.103`
- preprocessing: native `(180,240)` depth millimetres, finite-cleaned, clipped to 4000 mm,
  rounded into uint8, then repeated into three channels
- thresholds: detection `0.25`, per-joint `0.25`, minimum six gated joints
- coordinate contract: COCO17 in padded 240-by-240 coordinates with native Y plus 30
- filter profile: `none`
- operational limit: one person (`max_det=1`), no tracking or identity continuity; multi-person fall
  detection is unsupported

The tag supplies the checkpoint/training configuration. Snapshot
`19e26522ef9d298ec8e7173d2d73a8066414665c` is reference-only for live inference and does not
publish a replacement checkpoint. Upstream metrics are context, not a Lumisafe acceptance gate.

## Fall deployment status

`legacy_gru` remains the production default and explicit rollback. The local `gru_v9` adapter is
implemented as a supervised staging-demo path only; no replacement is promoted and no Raspberry Pi
rehearsal result is claimed by this record. Its selected checkpoint is a structured GRU bundle v1:
COCO17/six features, hidden size 128, MLP size 64, a 24-sample/8 Hz feature contract, pose schema
9, and benchmark threshold `0.7727575898170471`. Runtime validation uses restricted CPU loading,
strict parameter loading, explicit metadata checks, and smoke inference; it does not calculate
model hashes. The operational `FALL_THRESHOLD` resolves from `.settings`, then process
environment/`.env`, then default `0.5`, and must be recorded with its source during Pi deployment.
The selected checkpoint, threshold, and rollback record are documented in `models/README.md`.
Complete `evaluation/artifacts.example.json`, capture consented Lumisafe data, freeze v9 replays,
and sign numeric recall, false-alert/device-day, time-to-detect, non-inferiority, event-matching,
duplicate-alert, objective/tie-breaker, and temporal-event-policy requirements before viewing the
locked test result. If neither candidate passes, retain the GRU and open a separate model-development
task; do not weaken the gate.

## Target acceptance record (must be completed on-device)

The development workstation is not deployment evidence. Record these values from the selected
64-bit Raspberry Pi 5 image before release:

- Raspberry Pi OS release: **pending**
- Python version: **pending** (must be at least 3.10)
- cooling configuration: **pending**
- installed NumPy/OpenCV/PyTorch/Torchvision/Ultralytics versions: **pending**
- cold load and warmup: **pending**
- pose and end-to-end p50/p95/p99 latency and sustained FPS: **pending**
- CPU, RSS/peak RSS, temperature, throttling, and soak duration: **pending**
- network-timeout temporal-gap test: **pending**
- notification, cooldown, Ctrl+C cleanup, and controlled fall/hard-negative results: **pending**
- GRU bundle-v1 preflight (strict load and finite smoke inference): **pending on the target Pi**

Failure to sustain 8 Hz blocks promotion; do not silently lower the fall sampling cadence.
