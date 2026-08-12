# Offline fall-classifier evaluation

This directory is intentionally isolated from `main.py`. Candidate dependencies are installed in
separate virtual environments, and all candidates consume the same frozen pose-v9 replay.

Pinned provenance:

- pose: `ocoke/tof-pose-landmarker` tag `v9.0.0`, commit
  `b4310dec801ea442b8609909dce4ebd3eff03185`, asset `v9_fp32.pt`;
- live-code reference only: snapshot `19e26522ef9d298ec8e7173d2d73a8066414665c`;
- TFLite candidate: `punpayut/Fall-Detection` commit
  `8978b03cdf028ef5c0b326b5592133f8bf59f211`;
- PP-Human candidate: PaddleDetection `release/2.9` snapshot
  `b25522a0f4bde8c80603f3ba5e3472059972e3b5`;
- unlicensed reference only: GajuuzZ commit
  `7ed2faa4d6147dfd576f58869b6c25545208af35`.

Before acquisition, record for each external artifact: filename, URL, source snapshot, acquisition
date, declared rights status, and introspected input/output names, shapes, and dtypes. Do not record
or enforce file hashes.

Run commands from the repository root. `capture_tof.py` requires the metadata flags shown by
`--help`; labels and fall intervals remain separate from raw captures. Typical next steps are:

```bash
python evaluation/build_pose_replays.py --manifest /data/raw/manifest.json \
  --pose-model models/pose/v9_fp32.pt --output-dir /data/replays
python evaluation/run_fall_backend.py --manifest /data/replays/manifest.json \
  --backend legacy_resampled --model models/fall/deployed.pt --threshold 0.5 \
  --output evaluation/results/run-name/legacy_resampled.jsonl
python evaluation/report_metrics.py --run-dir evaluation/results/run-name
```

The TFLite runner is used only from its LiteRT environment. PP-Human deliberately requires a
small, separately reviewed Paddle predictor wrapper after the exported fixture establishes whether
the output is logits or probabilities. No candidate may be copied into `src/` until the signed,
locked event-level gate and Raspberry Pi 5 resource gate pass.

The manifest split must be fixed by subject and environment/device group. Include fall directions,
slow collapses, occlusion and distance strata plus fast sitting, bed entry, intentional lying,
kneeling, bending, floor exercise, person swaps, sensor dropout, partial bodies, and no-person clips.
The single-person v9 contract has no identity tracking and does not support multi-person fall use.
