# Handoff: ToF Pose v9 and Fall-Classifier Model Swap

- **Prepared:** 2026-08-11
- **Repository baseline:** branch `v2`, commit `e60ef0da4dcd7d1452b71ffbce2fbcfb174eb3cc`
- **Target device:** Raspberry Pi 5, 64-bit Raspberry Pi OS
- **Runtime invariant:** the deployed device continues to start from the repository root with `python main.py`
- **License decision:** distribute the resulting application under AGPL-3.0 and satisfy the corresponding-source obligations
- **Fall-model decision:** evaluate candidates outside the device runtime, then promote one validated backend; do not make an upstream demo model the production default without Lumisafe data

The target, licensing posture, and evaluation-first rollout above are explicit user decisions from 2026-08-11. The exact Raspberry Pi OS release and Python version still have to be recorded from—or chosen for—the deployment image; do not assume them from the development workstation.

## 1. Outcome and boundaries

This work is a model-service swap inside the existing single-process device runtime. It is not a rewrite, service split, training project, or packaging exercise.

The completed runtime must still follow this path:

```text
python main.py
  -> ToFStream.get()
  -> PoseEstimator.process(depth, sensor_confidence)
  -> PoseResult
  -> FallDetector.add_frame(...)
  -> selected production fall-classifier backend
  -> FallDetectionResult
  -> NotificationDispatcher
```

The implementation has two deliberately separate lanes:

1. **Production lane:** `main.py` and `src/` contain only the live camera pipeline, pose v9 support, the current fall backend, and—after promotion—the one selected replacement backend.
2. **Evaluation lane:** capture, replay, candidate adapters, threshold calibration, comparison reports, and experimental dependencies live under a top-level `evaluation/` directory. They run with explicit commands such as `python evaluation/run_fall_backend.py`; `main.py` must not import them.

Do not:

- turn the repository into an installable package or add `pyproject.toml`, `setup.py`, a service mesh, RPC, queues, or subprocess-based inference;
- replace `python main.py` with a new launcher;
- import the RGB detector, AlphaPose, SORT, or tracking pipeline from Human-Falling-Detect-Tracks;
- download models implicitly at runtime;
- add SHA-256 checks, a content-addressed model store, or mandatory model hashes;
- remove the existing SHA-256 operation in `src/app/otp.py`—that is part of the OTP protocol and is unrelated to model verification;
- mix unvalidated TFLite, Paddle, or TSSTG dependencies into the production `requirements.txt` during comparison;
- use upstream RGB-pose accuracy claims as evidence that a classifier works on Lumisafe ToF poses.

## 2. Repository review: current framework

### 2.1 Runtime and lifecycle

`main.py` is the only device entry point. It currently:

1. loads `.env` and `.settings` values;
2. creates or reads the device identity and credentials;
3. binds the device and obtains a token;
4. synchronizes cloud settings;
5. builds `PoseEstimator`, `ToFStream`, `FallDetector`, and `NotificationDispatcher`;
6. runs camera capture, pose inference, temporal fall inference, notification, metrics, token refresh, heartbeat, and cloud-settings polling in one synchronous loop;
7. returns from the inner loop when cloud settings change, then rebuilds the models from the outer loop.

There is no existing model server boundary. The useful service seams are Python class contracts:

- `PoseEstimator.process(depth, confidence) -> Optional[PoseResult]`
- `FallDetector.add_frame(pose)` and `FallDetector.detect() -> Optional[FallDetectionResult]`
- `PoseFallClassifier.predict(xy, kp_conf, present, threshold) -> (triggered, score)`

Keep these call sites stable. New backend selection belongs behind the classes, not in duplicated branches throughout `main.py`.

### 2.2 ToF input

`src/vision/pose.py::ToFStream` opens Arducam CSI camera index `0` in depth mode. A valid frame is expected to contain:

- `depth`: two-dimensional array, normally `(180, 240)`, in millimetres;
- `confidence`: same spatial shape, sensor confidence data;
- an optional 180-degree rotation controlled by `POSE_NO_ROTATE`.

The v9 model consumes depth only. Keep acquiring sensor confidence because it remains useful for diagnostics and backward compatibility, but do not invent a fourth YOLO input channel or multiply depth by confidence.

### 2.3 Existing pose estimator

The current `PoseEstimator` is a custom `EdgePoseUNetV2`:

- input: padded `float32 (1, 3, 240, 240)` containing normalized depth, normalized sensor confidence, and their product;
- output: 17 heatmaps in COCO joint order;
- postprocessing: ROI masking, heatmap decoding, confidence gates, bone legality, jump rejection, OneEuro filtering, median filtering, and EMA;
- weights: a raw PyTorch state dictionary loaded strictly into the locally defined network.

The stable downstream object is:

```python
@dataclass
class PoseResult:
    timestamp: float            # Unix epoch seconds captured; notification/API time
    keypoints: np.ndarray       # float32 (17, 2), padded 240x240 coordinates
    confidences: np.ndarray     # float32 (17,)
    valid_keypoints: int
    person_present: bool
    roi_area: int
    inference_ms: float
```

Preserve these fields and their meanings where possible. Extend the dataclass only with defaulted fields at the end so existing construction remains valid:

```python
    monotonic_timestamp: Optional[float] = None  # time.monotonic() captured; interval math only
    raw_keypoints: Optional[np.ndarray] = None   # float32 (17,2), padded pre-joint-gate XY
    bbox_xyxy: Optional[np.ndarray] = None  # float32 (4,), padded coordinates
    detection_confidence: float = 0.0
```

The optional raw keypoints and bounding box support diagnostics and a possible PP-Human evaluation without forcing that candidate into production. `raw_keypoints` contains finite/in-bounds YOLO XY before the per-joint confidence gate; the stable `keypoints` field remains the gated downstream pose.

Capture both clocks immediately after `ToFStream.get()` succeeds and pass them to `PoseEstimator.process()` as optional keyword arguments. When callers omit them, the estimator may acquire both immediately on entry. For legacy callers that construct a `PoseResult` without `monotonic_timestamp`, `FallDetector.add_frame()` must wrap the pose in an internal timed sample and stamp `time.monotonic()` at ingestion; do not mutate the caller’s object or treat repeated `None` values as zero. Never send the monotonic value to the API, compare the epoch `timestamp` for elapsed-time sampling, or reconstruct one clock from the other.

### 2.4 Existing fall detector

`src/app/fall.py::FallDetector` stores `PoseResult` objects in a `deque`. With the defaults, it creates a nominal `3 seconds * 8 FPS = 24 frames` window. It passes:

- `xy`: `float32 (T, 17, 2)`;
- `kp_conf`: `float32 (T, 17)`;
- `present`: `float32 (T,)`.

It does not currently propagate timestamps as arrays or pass pose bounding boxes to the classifier; both are required by the new resampling layer and PP-Human evaluation.

The current `src/detector/detector.py::PoseFallClassifier` creates six features per joint—normalized `x/y`, `vx/vy`, confidence, and validity—and feeds a binary GRU-attention network. Its outward result is a sigmoid score and a thresholded boolean.

`FallDetectionResult` is the stable notification boundary:

```python
@dataclass
class FallDetectionResult:
    triggered: bool
    confidence: float
    metadata: dict
```

Keep it unchanged. `confidence` must remain a finite fall-class score in `[0, 1]` because `NotificationDispatcher` multiplies it by 100. Extend `metadata` with backend and temporal-quality details rather than adding notifier-specific branches.

### 2.5 Repository gaps and defects relevant to this swap

The checkout currently has no tests, model assets, lockfile, documented model-delivery process, or evaluation fixtures. `README.md` contains only a title. Local model paths point to absent files and appear older than the most recent model-related commit.

Fix these issues as part of the swap because they directly affect input correctness, temporal inference, or alert delivery:

1. **Cooldown clock ordering:** in `main.py`, `now` is read during fall cooldown handling before it is refreshed later in the loop. It is normally stale from a prior iteration and can be unbound with a one-frame fall window. Assign `now = time.time()` before detection/cooldown logic and use that same value for the remaining periodic checks.
2. **NumPy dictionary path:** `FallDetector._normalize_inputs()` uses Python `or` with NumPy arrays. Replace it with explicit `is None` checks; otherwise a documented dictionary input can raise an ambiguous-truth-value error.
3. **Camera buffer ownership:** `ToFStream.get()` takes references to SDK buffers, releases the frame, and only then copies. Copy `depth_data` and `confidence_data` before `releaseFrame(frame)`.
4. **False temporal duration:** `FALL_TARGET_FPS` changes deque length but does not resample by timestamp. Network calls and v9 latency can make 24 consecutive frames represent a very different duration. Implement the timestamp-aware window described in section 5.
5. **Silent classifier disablement:** an invalid fall model currently logs a warning and continues without classification. `FALL_BACKEND=disabled` must be the only intentional classifier-off state. Any other configured backend must fail initialization visibly and must never fall back silently; logs must identify the backend, model path, and validation error. Construct and validate both models before opening the camera, or put camera open plus all later initialization inside one `try/finally`, so fail-hard startup cannot leak an open stream.
6. **YOLO no-detection semantics:** the existing ready U-Net normally returns a `PoseResult` even when `person_present=False`; v9 must preserve that timeline behavior. A valid v9 frame with no YOLO detection returns an explicit empty `PoseResult`, while `None` remains reserved for an invalid sensor input or unavailable estimator.
7. **Configuration defaults:** update `get_env()` so a missing `.settings` file behaves as an empty object and the provided default is returned. The new backend selectors cannot safely rely on the current unconditional file open.
8. **Interrupt propagation:** `run_pose_loop()` currently catches `KeyboardInterrupt`, closes the stream, returns, and is then restarted by `main()`'s outer loop. Re-raise after cleanup (or return an explicit stop signal consumed by `main`) so one Ctrl+C closes the camera and exits the process.

Record but do not expand this task to solve the following unrelated architecture issues unless a test cannot proceed without them:

- token refresh is local to `run_pose_loop()` and may be lost when the loop rebuilds;
- synchronous network calls can stall inference for their request timeout;
- pairing scripts and systemd files have undeclared or machine-specific assumptions;
- there is no formal runtime systemd unit in this repository.

## 3. Pose v9 integration contract

### 3.1 Pinned upstream inputs

Use the following versioned sources, not the upstream default branch:

- repository: [ocoke/tof-pose-landmarker](https://github.com/ocoke/tof-pose-landmarker)
- release: [v9.0.0 “Macchiato”](https://github.com/ocoke/tof-pose-landmarker/releases/tag/v9.0.0), currently marked prerelease
- tag commit: [`b4310dec801ea442b8609909dce4ebd3eff03185`](https://github.com/ocoke/tof-pose-landmarker/commit/b4310dec801ea442b8609909dce4ebd3eff03185)
- deployment asset: [`v9_fp32.pt`](https://github.com/ocoke/tof-pose-landmarker/releases/download/v9.0.0/v9_fp32.pt), 7,771,630 bytes
- exact inference library: `ultralytics==8.4.103`

The release tag is authoritative for the checkpoint and training configuration. The later [`v9-macchiato` snapshot at `19e26522`](https://github.com/ocoke/tof-pose-landmarker/tree/19e26522ef9d298ec8e7173d2d73a8066414665c) is one commit after the tag and is reference-only for live preprocessing/inference code and latency display; it publishes no replacement weight. Record this distinction rather than presenting the moving branch as the pinned model source.

Do not substitute `yolo26n-pose.pt`; that is the COCO training initializer, not the ToF-fine-tuned deployment weight. No v9 ONNX, NCNN, TFLite, or TorchScript release asset is available. Start with the published FP32 PyTorch checkpoint. Treat NCNN export as a separate optimization task only if measured Raspberry Pi performance fails.

The upstream-reported 793-frame result is MPJPE 8.60 px, PCK@12 77.89%, PCK@24 92.49%, and detection coverage 97.35%. MPJPE is calculated over visible joints in samples where a person was detected; missed person detections count as PCK failures and are also visible in the separate coverage number. The labels were projected from MediaPipe RGB poses and the public repository does not contain everything needed to reproduce the evaluation. Use the numbers as upstream context, not a Lumisafe acceptance gate.

### 3.2 Runtime dependencies

Keep `requirements.txt` as the production install surface. Reconcile it with the pinned v9 environment rather than installing the upstream project as a package:

- Python `>=3.10`; record and test the exact supported interpreter on the selected 64-bit Pi 5 deployment image;
- `numpy>=1.26,<2`;
- `opencv-python>=4.11,<5`, excluding `4.13.0.90` if that release remains incompatible;
- `torch>=2.6,<3`;
- `torchvision>=0.21,<1`;
- `ultralytics==8.4.103`;
- `Pillow>=10,<13`;
- `PyYAML>=6,<7`;
- the existing Arducam SDK, `python-dotenv`, `requests`, and `rich` dependencies.

Remove `mediapipe` from production requirements if a repository-wide search still confirms it is unused after the swap. MediaPipe belongs neither in the v9 runtime nor in the fall evaluation path.

Confirm all wheels on a clean 64-bit Raspberry Pi 5 image before merging dependency changes. Do not use the local development machine’s current Python 3.13/NumPy 2 environment as proof of deployability.

### 3.3 Adapter placement

Keep `PoseEstimator` as the application-facing facade. Put YOLO-specific work in a small module such as `src/vision/pose_v9.py`, then select it from the existing facade. A temporary `POSE_BACKEND=legacy_unet|yolo_v9` selector is acceptable for rollback; the intended default is `yolo_v9`.

Do not copy the upstream preview UI, CLI, project configuration, camera loop, or training code. Reimplement only the documented preprocessing and `Results` decoding needed by this runtime.

### 3.4 Model loading and validation

At startup:

1. resolve `POSE_MODEL_PATH` as a local file and reject a missing path before constructing `YOLO`; this prevents Ultralytics from treating the value as a model name and downloading it;
2. load with `YOLO(model_path)`;
3. verify `model.task == "pose"`, a normalized `model.names == {0: "person"}`, and a normalized `model.model.kpt_shape == [17, 3]`; reject any other artifact;
4. run a zero-image warmup with shape `(180, 240, 3)` and the same inference options used live;
5. verify the high-level result contains boxes and keypoints with expected ranks, even when they are empty;
6. log backend name, model path, task/schema, warmup time, and runtime versions.

This is the complete artifact check. Do not calculate or require a model hash. Do not parse Ultralytics’ raw output tensor because its `(1, 300, 57)`-style representation is version-specific.

### 3.5 Exact preprocessing

For each valid `(180, 240)` depth frame:

```python
depth_clean = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
depth_u8 = np.rint(np.clip(depth_clean, 0.0, 4000.0) / 4000.0 * 255.0).astype(np.uint8)
depth_rgb = np.repeat(depth_u8[..., None], 3, axis=2)
```

Then call the pinned high-level API with the equivalent of:

```python
predict_kwargs = dict(
    source=depth_rgb,
    imgsz=256,
    conf=pose_detection_confidence,
    max_det=1,
    save=False,
    verbose=False,
)
if pose_device != "auto":
    predict_kwargs["device"] = pose_device
model.predict(**predict_kwargs)
```

Ultralytics 8.4.103 does not accept `device="auto"`. When `POSE_DEVICE=auto`, omit the keyword and allow Ultralytics to select its default; when it is explicit, pass the configured value. The Pi 5 production default remains `cpu`.

Use `POSE_DETECTION_CONFIDENCE=0.25` as the initial person-box threshold. Keep `POSE_CONFIDENCE_THRESHOLD`, but redefine it clearly as the per-joint YOLO confidence threshold and start at `0.25`. Thresholds must be calibrated on Lumisafe data before release.

Reject mismatched depth/confidence shapes and unsupported sensor dimensions with a rate-limited error. v9 is established only for native `(180, 240)` depth. Do not silently resize another sensor format.

### 3.6 Exact result adaptation

Use only the stable Ultralytics `Results` fields:

- `boxes.xyxy`: `(N, 4)`;
- `boxes.conf`: `(N,)`;
- `keypoints.xy`: `(N, 17, 2)`;
- `keypoints.conf`: `(N, 17)`.

`max_det=1` defines a single-person operational contract and normally yields zero or one result. For any `N >= 1`, select `argmax(boxes.conf)` defensively, matching the upstream decoder. Ultralytics maps pose coordinates back to the original `240 x 180` source frame. Preserve Lumisafe’s existing padded `240 x 240` coordinate contract by adding 30 pixels to every valid Y coordinate; X is unchanged. Apply the same Y offset to the box.

This task does not add identity tracking. A multi-person scene is unsupported: the model may switch which person it emits, corrupting a temporal fall sequence. Include multi-person/person-swap clips in evaluation, document the limitation in deployment notes, and do not claim multi-person fall support. If that scenario is required later, make detection continuity/tracking a separate authorized task rather than importing SORT here.

For a detection:

1. cast coordinates and confidence to `float32`;
2. invalidate non-finite or out-of-native-frame joints;
3. retain the finite/in-bounds pre-gate copy as optional `raw_keypoints`, then set joints below `POSE_CONFIDENCE_THRESHOLD` to `NaN` with confidence `0` in the stable `keypoints` field;
4. set `valid_keypoints` to the count remaining;
5. set `person_present = valid_keypoints >= POSE_MIN_KEYPOINTS`;
6. populate the optional padded bounding box and detection confidence;
7. populate `inference_ms` from `result.speed["inference"]`, using measured wall time if absent;
8. keep `roi_area` as a sensor-mask diagnostic if it is retained, but do not use the old ROI mask to reject or alter a valid YOLO result.

For no detection on a valid sensor frame, return—not `None`—this result:

```text
timestamp:             captured Unix epoch timestamp
monotonic_timestamp:   captured monotonic timestamp
keypoints:             float32 (17,2), all NaN
raw_keypoints:         None
confidences:           float32 (17,), all zero
valid_keypoints:       0
person_present:        false
roi_area:              diagnostic value or 0
inference_ms:          populated
bbox_xyxy:             None
detection_confidence:  0.0
```

Reset all temporal pose filters after no-person/invalid detection; never carry a previous person into an empty frame.

### 3.7 Legacy postprocessing policy

Do not apply the U-Net-only heatmap decoder, heatmap ROI mask, soft-argmax, or width multiplier to v9. Keep their settings only inside the temporary legacy backend.

For the first v9 replay baseline, use confidence/finite/bounds checks only. Disable adaptive bone rejection, jump rejection, median filtering, OneEuro filtering, and EMA unless a named offline comparison demonstrates that a particular filter improves pose stability without lowering fall-event recall or increasing time-to-detect. Rapid descent is the signal of interest, so filters must not be accepted solely because a standing skeleton looks smoother.

If a filter is eventually promoted, expose one explicit v9 filter profile rather than layering several undocumented legacy defaults. Record the profile in evaluation output and runtime logs.

## 4. Fall-classifier candidates and decision

No reviewed pretrained classifier has demonstrated performance on v9 ToF skeletons. All candidates were trained from RGB-derived poses, so confidence semantics, missing joints, viewpoints, occlusion, and motion distributions differ from Lumisafe. The current GRU must be included as the control, not assumed correct.

### 4.1 Ranking

| Rank | Candidate | Why it is considered | Blocking concerns | Disposition |
|---|---|---|---|---|
| 1 | [punpayut/Fall-Detection](https://github.com/punpayut/Fall-Detection) 30-frame TFLite Transformer | Binary output, COCO-equivalent 17 joints, approximately 313 KiB, Raspberry Pi 5 deployment example; repository materials declare MIT | MediaPipe-domain input, horizontal-pose normalization behavior, weak checkpoint/results traceability, target runtime wheel, and weight/data redistribution terms must be verified | First offline candidate |
| 2 | [PaddleDetection PP-Human ST-GCN](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/docs/tutorials/pphuman_action_en.md) | Official model/config, COCO17, binary Fall/Others, stronger provenance; project code declares Apache-2.0 | Paddle runtime footprint and ARM support, 50-frame latency, bbox preprocessing, T4-only published speed, and checkpoint/data redistribution terms | Mandatory benchmark if it installs and runs acceptably on Pi 5 |
| 3 | [GajuuzZ/Human-Falling-Detect-Tracks](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks) TSSTG | Existing PyTorch runtime, explicit transition/action classes, useful reference architecture | Custom 14-node graph, seven independent outputs, opaque external checkpoint, no explicit repository or weight license | Reference/prototype only; do not ship without written rights |

If PP-Human cannot be installed on the supported Pi image without bringing in an unsuitable full framework, record that as a measured disqualification. Do not convert its weights as part of this task. If the TFLite model fails the ToF corpus, do not promote it merely because it is small.

Freeze these source snapshots in evaluation provenance, without file hashes:

- punpayut commit [`8978b03cdf028ef5c0b326b5592133f8bf59f211`](https://github.com/punpayut/Fall-Detection/commit/8978b03cdf028ef5c0b326b5592133f8bf59f211), artifact `deployment/raspberry_pi/fall_detection_transformer.tflite`;
- PaddleDetection release/2.9 snapshot [`b25522a0f4bde8c80603f3ba5e3472059972e3b5`](https://github.com/PaddlePaddle/PaddleDetection/commit/b25522a0f4bde8c80603f3ba5e3472059972e3b5), external artifact `STGCN.zip`; record the download date because the archive URL itself is not content-versioned;
- GajuuzZ commit [`7ed2faa4d6147dfd576f58869b6c25545208af35`](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks/commit/7ed2faa4d6147dfd576f58869b6c25545208af35), external Google Drive artifact expected locally as `Models/TSSTG/tsstg-model.pth`.

For every acquired artifact, save its filename, source URL, source snapshot, acquisition date, declared rights status, and introspected input/output names, shapes, and dtypes. Do not add a digest or enforce identity by hash.

### 4.2 Candidate 1: TFLite Transformer contract

The committed Raspberry Pi model expects:

- input name `input_features`;
- input shape `float32 (1, 30, 51)`;
- 30 frames × 17 keypoints × `[x, y, confidence]`;
- output shape `(1, 1)`, interpreted as a raw fall score;
- binary labels `0 = no fall`, `1 = fall`.

The model uses the same named joints as COCO17 but not COCO array order. Apply this exact COCO-index remap:

```python
TFLITE_JOINT_ORDER = [15, 3, 7, 1, 11, 13, 5, 9, 0, 16, 4, 8, 2, 12, 14, 6, 10]
```

That corresponds to:

```text
Left Ankle, Left Ear, Left Elbow, Left Eye, Left Hip, Left Knee,
Left Shoulder, Left Wrist, Nose, Right Ankle, Right Ear, Right Elbow,
Right Eye, Right Hip, Right Knee, Right Shoulder, Right Wrist
```

The upstream model was trained on MediaPipe-normalized coordinates, not padded pixels. For each valid Lumisafe joint, first convert `xy_240` back to native normalized coordinates with `x_native = x / 240` and `y_native = (y - 30) / 180`; reject out-of-native-frame or missing joints and emit zero X/Y/confidence for them. Then apply the explicit alphabetical joint remap.

Implement an evaluation variant named `tflite_upstream_exact` that reproduces the upstream hip-centred normalization:

- confidence greater than `0.3` determines whether each shoulder/hip can contribute to the reference midpoint;
- one valid side is used when its counterpart is below the gate;
- if no hip midpoint exists, return the unnormalised frame features, matching upstream;
- otherwise subtract the hip midpoint from all X/Y values;
- divide both axes by the absolute vertical Y distance between shoulder and hip midpoints only when that distance is finite and at least `1e-5`; otherwise keep the centred but unscaled coordinates.

Any stricter behavior—such as declaring a small torso-height denominator a no-decision—must be a separately named validation variant, not described as parity. Real horizontal fall sequences must remain scoreable and meet fall recall/latency gates; stationary lying sequences are hard negatives. If the upstream normalizer or a guarded variant makes horizontal falls systematically unscoreable or unstable, disqualify this candidate.

YOLO joint confidence is not MediaPipe visibility. Evaluate raw clipped confidence and confidence-gated variants on the validation partition, choose one, and freeze it before test. Treat the scalar output as `raw_score` until Lumisafe calibration supports calling it a probability. Do not copy the upstream demo threshold `0.90` or a notebook threshold into production.

Use a lightweight TFLite/LiteRT interpreter in the isolated evaluation environment. Add the exact tested ARM64 runtime dependency to production only if this candidate wins. Do not add full TensorFlow to `requirements.txt` by default.

### 4.3 Candidate 2: PP-Human ST-GCN contract

Use the official release/2.9 configuration and inference asset:

- [fall configuration](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/config/examples/infer_cfg_fall_down.yml)
- [official inference archive](https://bj.bcebos.com/v1/paddledet/models/pipeline/STGCN.zip)

The relevant contract is:

- input skeleton: one person, two coordinate channels, 50 frames, 17 COCO joints—effectively `(N, C, T, V, M) = (1, 2, 50, 17, 1)`;
- no keypoint-confidence channel in the action tensor;
- coordinates normalized relative to the person bounding box and mapped to `coord_size: [384, 512]`;
- class `0 = Fall Down`, class `1 = Others`;
- official wrapper chooses the maximum class; inspect the exported output once to determine whether its values are probabilities or logits before labeling the fall score.

Use v9’s pre-gate `PoseResult.raw_keypoints` and per-frame `bbox_xyxy` as the closest available adapter inputs; they are not equivalent to PP-Human’s tracked-person/MOT sequence. Measure the effect of box jitter and any separately named smoothing variant. Do not silently derive a box from visible joints unless that fallback is evaluated, because missing ankles/wrists can change normalization materially. Preserve the 50-frame contract; do not squeeze it into the legacy 24-frame window. Known identity changes in labeled replay must clear the sequence. Live `max_det=1` is not tracking, so PP-Human cannot be promoted for multi-person deployment without a separately validated continuity solution.

The primary PP-Human adapter requires all 50 frames to have `person_present=True`, a finite positive-area bbox, and finite/in-bounds `(17,2)` `raw_keypoints`. Otherwise it returns no decision; never feed NaN into Paddle and never invent coordinates. This deliberately avoids PP-Human’s tracker-loss path, which can evaluate a shorter tracked sequence after zero-tail `AutoPadding`, because Lumisafe has no equivalent track identity. A separately named offline parity experiment may reproduce zero-tail padding, but it cannot become the promoted contract without passing the same locked evaluation.

The official documentation reports 96.43% precision on a business test set and approximately 2.7 ms/person with TensorRT FP16 on an NVIDIA T4. Neither number predicts Pi 5 performance or ToF fall recall. Measure both.

### 4.4 Candidate 3: GajuuzZ TSSTG reference contract

If licensing is clarified and an engineer prototypes it offline, use the actual model contract rather than feeding COCO17 directly:

1. select COCO joints `[0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]`;
2. convert padded Lumisafe coordinates to native 240-by-180 coordinates and apply upstream `normalize_points_with_size` using width 240 and height 180;
3. apply upstream per-frame `scale_pose` min/max scaling to `[-1, 1]`, preserving its missing/outlier behavior for the parity variant;
4. append the fourteenth node as the elementwise average of the left/right shoulder X, Y, **and score**, exactly as upstream;
5. transpose into a point stream `(N, 3, T, 14)` and create a motion stream `(N, 2, T-1, 14)` from coordinate deltas;
6. use the native 30-frame window;
7. read fall class index `6` from the seven independent sigmoid outputs: Standing, Walking, Sitting, Lying Down, Stand up, Sit down, Fall Down.

The seven scores need not sum to one. Treat the fall channel as a raw score. Original ST-GCN’s BSD-2-Clause license does not grant rights to GajuuzZ’s modifications or checkpoint; do not vendor either without explicit permission.

## 5. Timestamp-aware fall window

Implement cadence correction in `FallDetector`, not in `main.py` and not separately in every production backend.

Add a shared production contract in `src/detector/backend.py` (or an equivalently small model-neutral module):

```python
@dataclass(frozen=True)
class FallWindow:
    epoch_timestamps: np.ndarray       # float64 (L,), API/event time only
    monotonic_timestamps: np.ndarray   # float64 (L,), cadence math
    xy: np.ndarray                     # float32 (L,17,2)
    raw_xy: np.ndarray                 # float32 (L,17,2), NaN when unavailable
    kp_conf: np.ndarray                # float32 (L,17)
    present: np.ndarray                # bool (L,)
    bbox_xyxy: np.ndarray              # float32 (L,4), NaN when missing

@dataclass(frozen=True)
class BackendScore:
    raw_score: float
    confidence: float                  # finite fall-class score in [0,1]

class FallClassifierBackend(Protocol):
    sequence_length: int
    sample_fps: float
    def score_window(self, window: FallWindow) -> Optional[BackendScore]: ...
```

`None` is the only no-decision value. It propagates through `FallDetector.detect()` as `None`, so no `FallDetectionResult` and no notification are created. Never encode no-decision as `(False, NaN)`, a zero score, or an ordinary non-fall. The existing GRU’s public `predict(...) -> (bool, float)` method may remain as a compatibility helper, but the runtime adapter must implement `score_window` so invalid windows are representable.

For GRU, TFLite, and TSSTG sigmoid outputs, validate finiteness and bound the fall channel to `[0,1]`; retain the unmodified value as `raw_score`. For PP-Human, inspect the official exported fixture: if it emits logits, apply a two-class softmax and use class 0; if it emits already normalized probabilities, validate their range/sum and use class 0. Pin the observed behavior in a contract test. The bounded value becomes `FallDetectionResult.confidence` and is thresholded; it is a model confidence, not a claimed calibrated medical probability.

Each backend declares its native `sequence_length` and configured evaluation/runtime sample rate. At 8 Hz:

- legacy GRU: 24 samples, spanning 23 intervals / 2.875 seconds;
- TFLite Transformer: 30 samples, spanning 29 intervals / 3.625 seconds;
- PP-Human: 50 samples, spanning 49 intervals / 6.125 seconds.

Use timestamps rather than describing these as exactly 3.0, 3.75, or 6.25 seconds.

Required behavior:

1. Buffer internal timed samples by the pose’s `monotonic_timestamp`, or by the ingestion fallback defined in section 2.3, for at least the backend’s native span plus one second. Preserve their epoch timestamps alongside them.
2. Clear the buffer on a non-increasing monotonic timestamp or a source gap greater than `FALL_RESET_GAP_SECONDS=1.0`; log the reason at a limited rate.
3. For a score at latest monotonic time `t`, construct exactly `L` target times from `t - (L-1)/fps` through `t`. Derive each target epoch timestamp by interpolating the bracketing epoch values; never use epoch time to choose samples.
4. On an exact source time, copy the sample. Otherwise interpolate a joint only when valid observations bracket the target, both endpoint frames have `person_present=True`, no recorded no-person sample occurs between them, both endpoint joint confidences meet the configured gate, and the endpoint gap is no more than `FALL_MAX_INTERPOLATION_GAP_SECONDS=0.25`. Linearly interpolate X/Y and set confidence to the smaller endpoint confidence. Otherwise emit `NaN` X/Y and zero confidence.
5. Resample `raw_keypoints` and boxes on the same endpoints/no-person/gap rules. Linearly interpolate raw X/Y only when every required endpoint coordinate is finite/in native bounds, and interpolate four box coordinates only when both boxes are finite and positive-area; otherwise use NaNs for the affected raw pose or box. Derive each resampled `present` flag from the configured minimum count of valid gated joints, not by interpolating booleans.
6. A no-person sample prevents interpolation across that instant. After `FALL_RESET_ABSENCE_SECONDS=1.0` continuously without a present person, clear the entire buffer. A reappearing subject then has to accumulate one full native span before scoring. Shorter absences remain explicit invalid samples and are governed by the coverage gate.
7. Do not score until a full native time span exists. Never zero-pad an early live sequence and call it ready.
8. If fewer than 70% of resampled frames meet the backend’s minimum valid-joint rule, return no decision. The primary PP-Human adapter is stricter: all 50 resampled frames must satisfy its raw-keypoint and bbox rule from section 4.3. Treat 70% for the other backends as an initial safety gate to validate and freeze before promotion, not a substitute for model calibration.
9. On invalid/non-finite backend input or output, return no decision/no alert and log the failure; never turn a numerical error into a high fall score.

Replace the live internal tuple assembly with `FallWindow`, including the `(L,4)` box array. Preserve existing `detect(np.ndarray)` and tuple forms only for the `legacy_gru` backend: route them through the unchanged consecutive-frame compatibility path and mark metadata `sampling="legacy_explicit"`. Emit a deprecation warning once. A timestamp-bearing dictionary/`FallWindow` is mandatory for non-legacy backends and all evaluation tooling; reject timestamp-free explicit input there rather than assuming a cadence. Extend dictionary input with `raw_xy`, `bbox_xyxy`, `epoch_timestamps`, and `monotonic_timestamps`.

Add these fields to `FallDetectionResult.metadata` for every scored window:

```text
backend
model_sequence_length
sample_fps
source_span_seconds
valid_frame_ratio
raw_score
confidence
threshold
timestamp
```

The existing notification payload and cooldown remain unchanged. Evaluate consecutive-window confirmation or hysteresis separately; do not silently bundle a new event policy with the model swap.

## 6. Evaluation lane—outside `main.py`

### 6.1 Proposed layout

Create standalone, non-packaged tooling:

```text
evaluation/
  README.md
  capture_tof.py
  build_pose_replays.py
  run_fall_backend.py
  report_metrics.py
  schemas.py
  backends/
    legacy_gru.py
    tflite_transformer.py
    pphuman_stgcn.py
    gajuuzz_tsstg.py        # optional; disabled until licensed
  requirements-tflite.txt
  requirements-paddle.txt
tests/
  test_pose_v9.py
  test_fall_window.py
  test_fall_backends.py
  test_main_runtime.py
```

This is source organization only; do not add packaging metadata or require editable installation. Commands run from the repository root. Experimental runtime dependencies stay in the evaluation-specific requirement files.

Add captured data, generated replays, reports, and model binaries to `.gitignore`. Commit only schemas, small synthetic/non-sensitive fixtures, source/provenance notes, and code. Do not commit resident or participant recordings.

### 6.2 Raw ToF capture schema

`capture_tof.py` must use `ToFStream` directly and must not import authentication, cloud settings, notification code, or `main.py`. Write one compressed NPZ per clip with:

```text
epoch_timestamps       float64 (N,), `time.time()` captured immediately after each frame
monotonic_timestamps   float64 (N,), `time.monotonic()` captured at the same point
depth_mm               native dtype or float32 (N,180,240)
sensor_confidence      native dtype (N,180,240)
```

Write a sidecar JSON containing `clip_id`, device model, room/camera identifier, mounting orientation, rotation setting, range setting, staged activity, subject pseudonym, capture start/end, and consent/data-handling notes. Keep ground-truth fall intervals separate from the raw array.

### 6.3 Frozen v9 replay schema

`build_pose_replays.py` loads raw clips through the production `PoseEstimator` adapter and writes a frozen NPZ:

```text
epoch_timestamps       float64 (N,), copied from raw capture
monotonic_timestamps   float64 (N,), rebased to start at 0 for portable replay
xy_240                 float32 (N,17,2)
raw_xy_240             float32 (N,17,2), NaN when unavailable
kp_conf                float32 (N,17)
present                uint8/boolean (N,)
bbox_xyxy_240          float32 (N,4), NaN when absent
detection_confidence   float32 (N,)
pose_inference_ms      float32 (N,)
```

Record the pose model filename, upstream tag/commit, Ultralytics version, preprocessing version, threshold settings, and filter profile in sidecar metadata. Do not record or require a hash.

All fall candidates must consume the same frozen v9 replay for a comparison run. Replay injects the stored epoch and rebased monotonic timestamps into `PoseResult`; it must not replace them with replay execution time. This prevents pose nondeterminism, timing changes, or later preprocessing edits from giving one classifier a different input.

### 6.4 Label and split rules

Maintain a manifest with:

- clip ID and replay path;
- subject pseudonym;
- room/camera/device identifiers;
- activity label;
- fall onset, impact, and recovery timestamps where applicable;
- fall direction and subtype;
- occlusion, distance, partial-body, and no-person flags;
- fixed `train`/`validation`/`test` split.

Split by subject **and** environment/device group. Never split overlapping windows from one clip across partitions. Use validation only for confidence treatment, preprocessing variants, temporal confirmation, calibration, and threshold choice. Lock those decisions before opening the test results.

Include staged forward, backward, lateral, slow-collapse, occluded, near, and far falls. Hard negative activities must include fast sitting, getting into bed, intentional lying, kneeling/crouching, bending/picking objects up, tying shoes, floor exercise, rolling, standing from the floor, walking through the field of view, partial bodies, person swaps, sensor dropout, and prolonged no-person periods.

### 6.5 Proposed evaluation commands

Each candidate must run in its own virtual environment because TFLite/LiteRT and Paddle can have incompatible or heavy dependency stacks. The implemented CLI should support an equivalent workflow:

```bash
python evaluation/capture_tof.py --output-dir /data/lumisafe-tof --duration-seconds 60

python evaluation/build_pose_replays.py \
  --manifest /data/lumisafe-tof/manifest.json \
  --pose-model models/pose/v9_fp32.pt \
  --output-dir /data/lumisafe-v9-replays

python evaluation/run_fall_backend.py \
  --manifest /data/lumisafe-v9-replays/manifest.json \
  --backend legacy_deployed \
  --output evaluation/results/run-name/legacy_deployed.jsonl

python evaluation/run_fall_backend.py \
  --manifest /data/lumisafe-v9-replays/manifest.json \
  --backend legacy_resampled \
  --output evaluation/results/run-name/legacy_resampled.jsonl

# Run from the dedicated TFLite environment.
python evaluation/run_fall_backend.py \
  --manifest /data/lumisafe-v9-replays/manifest.json \
  --backend tflite_transformer \
  --output evaluation/results/run-name/tflite_transformer.jsonl

# Run separately from the dedicated Paddle environment.
python evaluation/run_fall_backend.py \
  --manifest /data/lumisafe-v9-replays/manifest.json \
  --backend pphuman_stgcn \
  --output evaluation/results/run-name/pphuman_stgcn.jsonl

python evaluation/report_metrics.py --run-dir evaluation/results/run-name
```

Every backend runner writes the same versioned JSONL score schema. `report_metrics.py` performs no inference and merges those files into aggregate CSV/JSON and a concise Markdown report. Evaluation commands must never send notifications, call Lumisafe APIs, or be imported by `main.py`.

Obtain the exact deployed GRU checkpoint and record its threshold, window, target-FPS setting, pose filter configuration, and model path before comparison. Run two controls: `legacy_deployed` reproduces today’s consecutive-frame semantics; `legacy_resampled` uses the proposed timestamp window. This separates model effects from cadence changes. If the deployed artifact/config cannot be obtained, state that no current-model non-inferiority comparison is possible and use only preregistered absolute safety gates.

### 6.6 Metrics and promotion gate

Primary metrics are event-level:

- fall sensitivity/recall and miss count;
- false alerts per observed device-hour and projected device-day, always with the exact negative observation time and a confidence interval; do not project from a short curated clip set without reporting the uncertainty;
- precision/PPV;
- time-to-detect from annotated onset and impact;
- duplicate alerts per event.

Secondary metrics:

- PR-AUC on imbalanced data;
- reliability/calibration and Brier score when treating an output as probability;
- pose coverage and valid-window rate;
- performance by distance, viewpoint, direction, occlusion, and activity;
- model load time, classifier p50/p95/p99 latency, end-to-end p50/p95/p99 latency, sustained FPS, CPU, RSS/peak RSS, temperature, and throttling on the target Pi 5.

Before viewing the locked test result, the product/safety owner must write numeric requirements for minimum event recall, maximum false alerts/device-day, and maximum time-to-detect. The preregistration must also define the GRU non-inferiority margin, the single optimization objective and tie-breaker, the event-matching time window, when repeated windows count as duplicate alerts, and the exact one-window/consecutive-window/hysteresis policy. Do not derive safety thresholds from upstream RGB metrics or select the trade-off after seeing test results. Any model/preprocessing/threshold change after a failed locked test requires a new untouched holdout.

A candidate is eligible to become the **provisional winner** only when all of these offline conditions are true:

1. it meets the signed event-level safety requirements on the locked test set;
2. if a valid deployed GRU control exists, it meets the preregistered recall non-inferiority margin and wins the preregistered objective/tie-breaker;
3. malformed, non-finite, sparse, and no-person fixtures fail to no-decision rather than alert/crash, while real horizontal falls remain scoreable and stationary lying remains a tested hard negative;
4. isolated Pi 5 classifier timing/load/RSS measurements fit the provisional deployment budget;
5. its code, checkpoint, and required runtime can be redistributed under the project’s chosen AGPL posture;
6. the chosen confidence handling, native window, sampling rate, threshold, and any temporal confirmation policy are frozen in the report.

If both primary candidates fail, keep the current GRU as the explicit rollback/control and open a separate fine-tuning or model-development task. Do not weaken the gate to force a swap.

## 7. Production promotion and rollback

Only after a candidate becomes the offline provisional winner in section 6 may its minimal adapter move from `evaluation/backends/` into `src/detector/` and its exact tested runtime dependency move into `requirements.txt`. Land this first as a **staging integration** with `FALL_BACKEND=legacy_gru` still the default; do not expose the candidate-selection framework to `main.py`.

At that point:

1. add `FALL_BACKEND=legacy_gru|<promoted_backend>` to runtime configuration;
2. keep `FALL_MODEL_PATH` as a local configurable path;
3. make the promoted backend declare its fixed sequence length and input contract;
4. use `FALL_TARGET_FPS=8` initially unless the frozen report specifies a different tested cadence;
5. set `FALL_THRESHOLD` to the frozen Lumisafe validation threshold;
6. reject backend/model contract mismatches at startup;
7. log the active pose backend, fall backend, model filenames, thresholds, cadence, and versions once;
8. retain the legacy GRU adapter and weight path for explicit rollback during the first rollout;
9. run production-path Pi 5 load/live/soak benchmarks and notification/runtime regression tests from section 10;
10. make the new backend the release default only after the staging integration sustains 8 Hz, fits the recorded load/RSS/p95/thermal budgets, and passes alert/cooldown/cleanup tests.

Do not run two classifiers in `main.py` for the evaluation phase. For canary rollout, assign devices explicitly to either the legacy or promoted backend and compare their telemetry/reviewed events externally. Rollback is an explicit local `.env`/deployment configuration change followed by a process restart. Cloud `.settings` can control a key only when the same key is absent from the process environment and `.env`; document ownership for every new setting. Do not claim cloud rollback while environment precedence would ignore it, and do not automatically fall back after an initialization error.

The production runtime must not contain candidate-ranking logic, metric aggregation, dataset labels, replay readers, Paddle imports when Paddle did not win, or TFLite imports when TFLite did not win.

## 8. Runtime configuration contract

### 8.1 Pose settings

| Setting | Initial value | Meaning |
|---|---:|---|
| `POSE_BACKEND` | `yolo_v9` | `legacy_unet` is temporary rollback only |
| `POSE_MODEL_PATH` | `models/pose/v9_fp32.pt` | Local model; no implicit download |
| `POSE_DEVICE` | `cpu` | Pi 5 target |
| `POSE_THREADS` | `4` | Initial PyTorch CPU thread count; benchmark before changing |
| `POSE_RANGE_MM` | `4000` | Must match v9 normalization |
| `POSE_DETECTION_CONFIDENCE` | `0.25` | YOLO person-box threshold |
| `POSE_CONFIDENCE_THRESHOLD` | `0.25` | Per-joint YOLO confidence gate |
| `POSE_MIN_KEYPOINTS` | `6` | Initial person-present rule; calibrate |
| `POSE_NO_ROTATE` | deployment-specific | Preserve current sensor orientation behavior |
| `POSE_FILTER_PROFILE` | `none` | Initial v9 baseline; promote only a validated named profile |

Legacy-only settings such as `POSE_WIDTH_MULT`, `POSE_USE_SOFTMAX`, and heatmap ROI options must not change v9 inference. Deprecate them in logs when `POSE_BACKEND=yolo_v9`; remove them only after the rollback period.

### 8.2 Fall settings after promotion

| Setting | Initial value | Meaning |
|---|---:|---|
| `FALL_BACKEND` | `legacy_gru` until promotion | Then set to the selected tested backend |
| `FALL_MODEL_PATH` | release-specific local path | No runtime download or hash requirement |
| `FALL_TARGET_FPS` | `8` | Timestamp resampling cadence |
| `FALL_THRESHOLD` | frozen validation value | Never copy an upstream demo default |
| `FALL_MODEL_MIN_KP` | `6` initially | Per-frame validity rule; freeze with report |
| `FALL_MIN_VALID_FRAME_RATIO` | `0.70` initially | Below this returns no decision |
| `FALL_MAX_INTERPOLATION_GAP_SECONDS` | `0.25` initially | Longer gaps remain missing |
| `FALL_RESET_GAP_SECONDS` | `1.0` initially | Clears buffer after a source timestamp discontinuity |
| `FALL_RESET_ABSENCE_SECONDS` | `1.0` initially | Clears readiness after continuous absence |
| `FALL_COOLDOWN_SECONDS` | preserve current deployment value | Notification policy, not classifier logic |

The backend owns sequence length. Treat `FALL_SEQUENCE_LENGTH` and `FALL_WINDOW_SECONDS` as legacy-GRU settings; reject values that contradict a promoted model’s native contract instead of padding/cropping silently.

## 9. Model assets and licensing

Use a simple local layout:

```text
models/
  README.md
  pose/v9_fp32.pt
  fall/<promoted-model-file>
```

Ignore binary model files in Git unless the project deliberately decides to redistribute them in the repository. `models/README.md` should record filename, upstream URL, release/tag or commit, expected task/input/output schema, license, and installation steps. File existence, successful load, schema checks, and finite smoke inference are sufficient; do not add checksums.

The chosen AGPL distribution posture requires an implementation/release owner to:

1. add the AGPL-3.0 license and required notices to the distributed Lumisafe runtime;
2. provide the complete corresponding source and build/install information for the exact deployed version;
3. retain Ultralytics notices and satisfy its AGPL terms for code and model use;
4. document third-party MIT/Apache notices for any promoted fall backend;
5. review model/dataset redistribution terms independently from source-code licenses.

The downloaded `v9_fp32.pt` checkpoint metadata declares `license = "AGPL-3.0 (https://ultralytics.com/license)"`. That is direct licensing evidence embedded in the model artifact; it is distinct from the repository-level issue below.

The public `ocoke/tof-pose-landmarker` repository currently has no explicit `LICENSE` file. AGPL compliance with Ultralytics does not automatically grant rights to copy that repository’s source or redistribute its release asset. Before production distribution, obtain an explicit license/permission from the upstream author or add a clear upstream license if Lumisafe controls that repository. Until then, do not copy upstream source verbatim; keep the local adapter independently implemented from the documented inference contract.

GajuuzZ’s repository and checkpoint likewise lack an explicit usable license. Keep that candidate out of production unless rights are resolved in writing.

## 10. Test plan

Use `pytest` as a development/evaluation dependency in `requirements-dev.txt`; do not add it to production `requirements.txt`. Tests run from the repository root with:

```bash
python -m pytest -q
```

Hardware/model integration tests must use explicit markers such as `@pytest.mark.hardware` and `@pytest.mark.models`, skip with a clear reason when their prerequisites are absent, and run on the Pi with `python -m pytest -q -m "hardware or models"`. Unit tests must not require network, camera hardware, or model downloads.

### 10.1 Pose unit tests

- depth cleaning and exact `[0, 4000] -> [0, 255]` conversion for NaN, infinities, negative values, 0, boundary, and over-range input;
- three identical depth channels and native `(180, 240, 3)` shape;
- mismatched or unsupported sensor shapes fail clearly;
- fake Ultralytics results for no person, one person, and defensive highest-box-confidence selection when a result contains multiple people despite `max_det=1`;
- COCO17 shape enforcement and malformed checkpoint/result rejection;
- native-to-padded conversion, including `y += 30` for joints and boxes;
- joint confidence invalidation and `POSE_MIN_KEYPOINTS` boundary;
- no-person `PoseResult` with NaNs/zeros and temporal-filter reset;
- legacy `PoseResult` construction without a monotonic timestamp receives a per-ingestion internal timestamp rather than repeated zero values;
- local missing model does not trigger an implicit download;
- warmup and inference timing fallback;
- diagnostic ROI cannot veto a valid YOLO person.

### 10.2 Fall-window unit tests

- readiness uses timestamp span, not raw deque length;
- exact target timestamps for 24-, 30-, and 50-sample backends;
- short-gap interpolation and long-gap missing behavior;
- no zero-padding before readiness;
- continuous absence clears readiness;
- non-monotonic timestamps reset safely;
- valid-frame-ratio boundary;
- NaN/Inf/all-zero/sparse input returns no decision;
- dictionary input with NumPy arrays no longer raises;
- backend-native sequence length cannot be overridden incompatibly;
- metadata reports backend, cadence, span, coverage, raw score, and threshold.

### 10.3 Candidate contract tests

- TFLite input is exactly `(1,30,51)` float32 with the explicit 17-joint remap;
- TFLite `tflite_upstream_exact` coordinate conversion and `>0.3` reference-joint behavior, including the upstream no-scale branch near a horizontal torso;
- real horizontal-fall sequences remain scoreable; stationary lying remains a hard negative;
- TFLite output is finite and mapped to a raw fall score;
- PP-Human input is exactly one-person COCO17/50-frame format with v9 bbox normalization;
- PP-Human requires 100% finite raw-keypoint/positive-area-bbox coverage and returns no decision instead of receiving NaNs or implicit padding;
- PP-Human fall class is index 0 and output interpretation is documented from an inspected fixture;
- optional TSSTG test verifies 13-joint selection, shoulder midpoint, point/motion streams, and fall class index 6;
- `legacy_deployed` reproduces consecutive-frame behavior and `legacy_resampled` consumes the same resampled replay as candidates.

### 10.4 Runtime integration tests

- load the real local `v9_fp32.pt` without network access;
- process a small non-sensitive captured ToF fixture and emit stable `PoseResult` shapes;
- every valid camera frame, including no-person frames, reaches the fall temporal buffer;
- cooldown uses the current iteration time, including the one-frame-window edge case;
- the existing notification payload still contains device ID, timestamp, and integer confidence percentage;
- configuration precedence is tested: environment/`.env` wins over `.settings`, missing `.settings` still permits defaults, and a settings-triggered rebuild uses the effective backend;
- missing/corrupt configured models fail visibly and never select another backend silently;
- a fail-hard model initialization cannot leak an opened Arducam stream;
- one Ctrl+C closes the Arducam stream, exits `python main.py`, and does not reopen it;
- `python main.py` remains the only production start command;
- importing/running production code does not import `evaluation/`, TFLite/Paddle candidate modules, or dataset tooling before promotion.

### 10.5 Raspberry Pi 5 acceptance

Run on a clean 64-bit target image:

1. cold start and model warmup;
2. recorded replay benchmark without network traffic;
3. live camera benchmark;
4. extended run long enough to expose memory growth and thermal throttling;
5. deliberate network timeout/cloud refresh during live inference to verify temporal-gap handling;
6. controlled fall and hard-negative scenarios after thresholds are frozen.

Record OS/Python/runtime versions, Pi cooling configuration, pose p50/p95/p99, complete pipeline FPS/latency, CPU, RSS, and temperature. v9 has no upstream Pi 5 benchmark, so failure to sustain the configured 8 Hz blocks promotion. Do not silently lower `FALL_TARGET_FPS` because that changes every temporal model’s contract.

## 11. Implementation order

Follow this order so each change has a usable rollback and a measurable result:

1. **Baseline safeguards:** add tests for current contracts; fix cooldown ordering, NumPy dictionary handling, and camera-buffer copying.
2. **Pose facade and v9 adapter:** add local-load/schema validation, exact preprocessing, result conversion, no-person frames, optional bbox fields, and v9 configuration. Keep `python main.py` unchanged as the launcher.
3. **Pose fixtures and Pi benchmark:** validate v9 output and sustained performance before altering the fall backend.
4. **Timestamp-aware `FallDetector`:** resample a stable backend-native window and keep the current GRU behind the existing facade as the control.
5. **External evaluation tooling:** implement capture/replay schemas and candidate adapters under `evaluation/`; keep dependencies isolated.
6. **Locked comparison:** freeze v9 replays, calibrate on validation, run the locked test once, and write the comparison report.
7. **Provisional-winner staging:** move only the offline winner and its exact tested dependency into `src/`/`requirements.txt`; add explicit `FALL_BACKEND` selection but keep `legacy_gru` as the default.
8. **Production-path acceptance:** run live Pi 5 throughput/soak and notification/runtime regressions with the staged adapter.
9. **Release promotion/canary:** make the staged backend the default only after production-path acceptance; deploy legacy and new backends to separate controlled devices, then broaden rollout after review.
10. **Cleanup after stabilization:** remove the legacy pose backend and its obsolete settings only after the v9 rollback period; retain the legacy fall backend as long as the rollout policy requires.

## 12. Definition of done

The task is complete only when:

- the repository’s device runtime still starts with `python main.py` and no packaging conversion occurred;
- `PoseEstimator` uses the pinned v9 checkpoint through the documented adapter and preserves the padded COCO17 `PoseResult` contract;
- valid no-person camera frames advance/reset temporal state rather than retaining stale poses;
- fall windows are timestamp-resampled to a backend-native contract;
- evaluation code, datasets, reports, and unselected dependencies remain outside the production runtime;
- the exact deployed GRU controls (when obtainable), TFLite Transformer, and viable PP-Human backend were compared on the same frozen v9 ToF replays, each in an isolated evaluation environment;
- a replacement backend was released only after preregistered event-level, staging, and Pi 5 gates, or the report explicitly concludes that no candidate qualifies;
- the notification boundary and cooldown behavior are regression-tested;
- model delivery uses local configurable files with load/schema/smoke validation and no hash framework;
- AGPL corresponding-source/notices are in place and upstream v9 asset permission is resolved before production distribution;
- the handoff’s model versions, preprocessing, thresholds, cadence, filter profile, benchmark environment, and rollback settings are reflected in committed documentation.

## 13. Primary references

- [ToF Pose Landmarker repository](https://github.com/ocoke/tof-pose-landmarker)
- [ToF Pose Landmarker v9.0.0 release](https://github.com/ocoke/tof-pose-landmarker/releases/tag/v9.0.0)
- [v9 live inference implementation](https://github.com/ocoke/tof-pose-landmarker/blob/19e26522ef9d298ec8e7173d2d73a8066414665c/src/macchiato/live_preview.py)
- [v9 depth normalization](https://github.com/ocoke/tof-pose-landmarker/blob/19e26522ef9d298ec8e7173d2d73a8066414665c/src/macchiato/preprocessing/depth_normalization.py)
- [Ultralytics licensing](https://www.ultralytics.com/license)
- [punpayut Fall-Detection](https://github.com/punpayut/Fall-Detection)
- [punpayut Raspberry Pi deployment](https://github.com/punpayut/Fall-Detection/tree/main/deployment/raspberry_pi)
- [PP-Human action-recognition documentation](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/docs/tutorials/pphuman_action_en.md)
- [PP-Human fall configuration](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/config/examples/infer_cfg_fall_down.yml)
- [GajuuzZ Human-Falling-Detect-Tracks](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks)
- [Original ST-GCN repository](https://github.com/yysijie/st-gcn)
