# Handoff: v9 GRU Demo Promotion and Live Skeleton Preview

- **Prepared:** 2026-08-12
- **Repository baseline:** branch `v2`, commit `0159310d2eb5805e9fb6546a17fa5691a412f57f`
- **Benchmark:** `v9_classifier_benchmark_v1`
- **Benchmark host:** `mac_arm64_cpu_2026_08`
- **Selected demo candidate:** `gru_v9_local` with adapter `gru_v9_features_v1`
- **Runtime invariant:** the live device still starts from the repository root with `python main.py`
- **Scope:** stage one already-evaluated classifier in the live runtime and add an optional OpenCV demo preview; do not move the evaluation framework into production

This handoff continues [the pose-v9 and fall-model swap handoff](./pose-v9-fall-classifier-model-swap.md). Pose v9, timestamped fall windows, and the isolated evaluation lane are already present in the repository. This document is the implementation plan for the next, narrower milestone: make the locally trained v9 GRU available as an explicit staging backend, retain the deployed GRU as rollback, and show the depth image, COCO17 skeleton, and fall state in a real-time preview during a supervised demo. The benchmark CSV supplied with the task is the source of truth for the comparison below.

## 1. Decision

Use `gru_v9_local` for the first live demo.

Do not spend the demo milestone making PP-Human run on macOS, and do not promote TSSTG or the TFLite Transformer. The local GRU is the only candidate that is both technically low-churn and reasonably balanced on the supplied benchmark:

| Candidate | Status | Fall recall | Precision | F1 | Specificity | False-positive rate | PR-AUC | MCC | Mean total latency | Model size | Demo disposition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gru_v9_local` | complete | 0.5667 | 0.3542 | **0.4359** | **0.8155** | **0.1845** | **0.4434** | **0.3197** | 0.888 ms | 494,909 B | **Stage for demo** |
| `tsstg_gajuuzz_pretrained` | complete | 0.5000 | 0.3191 | 0.3896 | 0.8095 | 0.1905 | 0.3712 | 0.2608 | 8.313 ms | 24,708,522 B | Keep evaluation-only |
| `punpayut_transformer_tflite30` | complete | **0.8667** | 0.2031 | 0.3291 | 0.3929 | 0.6071 | 0.2395 | 0.1946 | **0.444 ms** | **320,912 B** | Reject for this demo |
| `pphuman_stgcn_pretrained` | runtime unavailable | — | — | — | — | — | — | — | — | 13,526,946 B | Defer; not a demo blocker |

At the validation-locked threshold `0.7727575898170471`, the selected GRU produced `TP=17`, `TN=137`, `FP=31`, and `FN=13` over 198 benchmark samples. Compared with TSSTG, it found two more positives, missed two fewer positives, produced one fewer false alarm, ran about 9.4 times faster on the benchmark Mac, and used about one-fiftieth of the model storage. TSSTG also has unresolved repository/checkpoint licensing and must remain evaluation-only.

The latency breakdown also favors a low-risk GRU staging swap. These are Mac CPU measurements only:

| Candidate | Preprocess mean | Inference mean | Total mean | Total p50 | Total p95 |
|---|---:|---:|---:|---:|---:|
| `gru_v9_local` | 0.567 ms | 0.321 ms | 0.888 ms | 0.946 ms | 1.027 ms |
| `tsstg_gajuuzz_pretrained` | 0.328 ms | 7.985 ms | 8.313 ms | 8.180 ms | 8.869 ms |
| `punpayut_transformer_tflite30` | 0.358 ms | 0.086 ms | 0.444 ms | 0.476 ms | 0.510 ms |

For completeness, accuracy/ROC-AUC were `0.7778/0.7063` for the GRU, `0.7626/0.7040` for TSSTG, and `0.4646/0.6565` for TFLite. Accuracy and ROC-AUC are secondary here because the data are imbalanced and the live cost of false alerts is material.

The TFLite candidate found nine more positive samples than the GRU, but also produced 102 false positives instead of 31. Its 60.7% false-positive rate would make a live demonstration unstable and its lower PR-AUC/MCC show that changing only the threshold is unlikely to resolve the class separation on this dataset. Keep its adapter in `evaluation/`; do not import TensorFlow Lite into `main.py` for this milestone.

PP-Human remains a useful future benchmark because it has stronger upstream provenance, but a runtime marked `runtime_unavailable` supplies no inference correctness or latency evidence on the current host. Solving Paddle installation or converting the model is a separate evaluation task, not part of a successful GRU demo.

### 1.1 What this decision does not prove

This is a demo selection, not a production-safety approval. The benchmark is small, has only 30 positive samples, and reports sample-level values rather than false alerts per device-hour and event-level time-to-detect. Fourteen of 198 clips/samples had no pose, giving pose availability of `0.9292929293`; the metrics cannot show how either pose absence or overlapping temporal windows were distributed among subjects and scenes.

Before claiming the new GRU is better than the deployed classifier, confirm and preserve:

- the subject/room/device separation of training, validation, and test data;
- that `threshold_source=validation_lock` means the reported test samples were not used to choose the threshold;
- the exact v9 checkpoint and pose settings used to build the benchmark replay;
- whether the 198 rows are independent clips, events, or correlated sliding windows;
- event matching, duplicate-alert handling, and enough negative observation time to report false alerts per device-hour with uncertainty.

Do not lower the threshold during the live demo to force a trigger. If a rehearsed sequence scores below the locked threshold, record the miss and return to evaluation/training rather than tuning on the demonstration subject.

## 2. Scope and boundaries

The target live path remains one synchronous process:

```text
python main.py
  -> ToFStream.get()
  -> PoseEstimator.process()
  -> PoseResult (COCO17, padded 240 x 240 coordinates)
  -> FallDetector timestamp resampling (24 samples at 8 Hz)
  -> selected GRU backend
  -> FallDetectionResult / NotificationDispatcher
  -> optional OpenCV preview of the same frame and result
```

In scope:

- add `FALL_BACKEND=gru_v9` as a named staging choice;
- load the exact GRU state dictionary used for `gru_v9_local`;
- preserve the `gru_v9_features_v1` preprocessing, 24-sample length, 8 Hz cadence, minimum-keypoint gate, and validation-locked threshold;
- retain `legacy_gru` as an explicit rollback backend;
- add an optional, non-blocking OpenCV preview to the existing loop;
- show depth, pose skeleton, bbox, pose quality, classifier score/threshold, temporal warm-up, fall state, cooldown, and loop FPS;
- add unit/integration tests and complete a Raspberry Pi demo rehearsal.

Out of scope:

- changing `python main.py`, turning the repository into a package, or creating a separate model service;
- importing anything from `evaluation/` into `main.py` or `src/`;
- putting TFLite, Paddle, or TSSTG dependencies in production requirements;
- making PP-Human work on macOS or converting it to another runtime;
- retraining or changing GRU features as part of the live integration;
- adding person tracking or multi-person fall support; v9 remains a single-person `max_det=1` system;
- changing notification payloads, cooldown policy, or cloud APIs;
- bypassing device binding/authentication for demo mode;
- recording model hashes. Model validation remains path, load, strict state-dictionary compatibility, contract, finite smoke inference, and informational byte size.

The evaluation tools remain separately runnable under `evaluation/`. Only the selected GRU adapter and local checkpoint become runtime inputs. Offline reports, datasets, calibration, candidate dependencies, and score-merging code do not move into `src/`.

## 3. Existing runtime seams

The current repository already has most of the required model path:

- `main.py::run_pose_loop()` reads pose and fall settings, constructs both models before opening the camera, and calls `FallDetector.add_frame()` / `detect()` for each valid pose result.
- `src/vision/pose.py::PoseEstimator` emits `PoseResult` with gated COCO17 keypoints, confidences, person presence, bbox, epoch time, and monotonic capture time.
- `src/app/fall.py::FallDetector` resamples source poses by monotonic timestamp and builds a `FallWindow` with native 24-by-8 Hz semantics.
- `src/detector/backend.py::LegacyGRUBackend` already calls `PoseFallClassifier`, whose feature/model contract appears to match benchmark adapter `gru_v9_features_v1`; the exact run manifest and strict checkpoint load must confirm that match before staging.
- `src/detector/detector.py::PoseFallClassifier` safely loads either a raw legacy state dictionary or a validated GRU bundle v1, then applies `build_sequence_features()`. See [the bundle-runtime corrective handoff](gru-v9-bundle-checkpoint-runtime-fix.md) for the v9 bundle contract.
- `NotificationDispatcher` consumes the unchanged `FallDetectionResult` boundary.

The production gap is naming and controlled promotion: `FallDetector` accepts only `disabled` or `legacy_gru`, even though the new local GRU uses the same runtime family. The visualization gap is also narrow: OpenCV is already a production dependency, and the runtime already has the depth, confidence, pose, fall result, and timing needed to compose an overlay.

## 4. GRU staging contract

### 4.1 Exact artifact and preprocessing record

Copy the exact checkpoint that produced benchmark candidate `gru_v9_local` to:

```text
models/fall/gru_v9_local.pt
```

The file is a deployment input and remains ignored by Git. Record the following in `models/README.md` and the device deployment record:

| Field | Required value |
|---|---|
| Logical candidate | `gru_v9_local` |
| Adapter | `gru_v9_features_v1` |
| Filename | `gru_v9_local.pt` |
| Acquisition source | exact local training/evaluation run path or artifact registry entry |
| Acquisition date | actual copy date |
| Informational byte size | `494909` from the benchmark; a mismatch is a warning to investigate, not a hash gate |
| Architecture | `PoseGRUAttnClassifier`, COCO17, six features/joint, binary sigmoid score |
| Sequence | 24 samples |
| Cadence | 8 Hz; native timestamp span is `(24 - 1) / 8 = 2.875` seconds |
| Keypoint confidence gate | `0.30` |
| Minimum valid keypoints/frame | `6` |
| Minimum valid frame ratio/window | `0.70` |
| Feature EMA | the value used in the benchmark; expected `0.0`, but confirm from the run manifest |
| Decision threshold | `0.7727575898170471` |
| Threshold source | `validation_lock` |
| Pose source | exact `v9_fp32.pt` record and v9 settings used for the frozen replay |
| Training-data/model rights | owner, permitted use, redistribution decision, and dataset provenance |

Do not copy an arbitrary similarly named training checkpoint. The selected artifact is a structured
GRU bundle v1: its nested state dictionary, recorded 128/64 architecture, feature configuration,
threshold, and pose schema must all match runtime settings. See [the corrective handoff](gru-v9-bundle-checkpoint-runtime-fix.md).

The evaluated feature contract must remain unchanged:

1. consume padded 240-by-240 COCO17 `xy`, YOLO keypoint confidence, and per-frame presence;
2. mark a joint valid only when its coordinates are finite and confidence meets the configured gate;
3. center each frame on hips, shoulders, or valid-joint median using the existing fallback order;
4. scale by the existing shoulder/hip/torso statistic;
5. emit normalized `x`, `y`, temporal `vx`, `vy`, confidence, and valid flag for every joint;
6. create the current frame mask from at least six valid keypoints and mean top-six confidence;
7. run the fixed 24-frame attention GRU and apply sigmoid once;
8. compare the score with the locked threshold.

Do not add smoothing, alter confidence calibration, change missing-joint filling, resize the sequence, or use consecutive frames instead of the existing timestamp-aware window. Any such change creates a new adapter version and must return to offline evaluation.

### 4.2 Runtime backend implementation

In `src/detector/backend.py`, add a small named adapter that reuses the existing GRU implementation rather than duplicating model or feature code:

```python
class GRUV9Backend(LegacyGRUBackend):
    backend_name = "gru_v9"
    native_sequence_length = 24
    native_sample_fps = 8.0

    def __init__(self, model_path: str, **kwargs) -> None:
        # Reject, do not silently adapt, non-native temporal settings.
        ...
        super().__init__(model_path, **kwargs)
```

The actual implementation should use explicit typed parameters rather than an unrestricted `**kwargs`. Validate `sequence_length == 24` and `sample_fps == 8.0` before calling the parent. Keep `score_window(window) -> Optional[BackendScore]` and the existing finite `[0,1]` smoke inference. Generalize parent error text from “legacy GRU” to “GRU” where necessary so startup diagnostics identify the configured backend accurately.

This semantic alias is intentional. It preserves `legacy_gru` and its old checkpoint/config as rollback while making logs and result metadata state that the new v9-trained checkpoint is active. Do not replace the class implementation with a copy of the evaluation backend and do not add an in-process candidate selector.

In `src/app/fall.py`:

1. import `GRUV9Backend`;
2. accept `backend_name == "gru_v9"` and instantiate it with the same model path, device, confidence gate, minimum-keypoint gate, feature EMA, sequence length, and sample FPS;
3. keep `legacy_gru` behavior intact;
4. fail startup when `gru_v9` has no model path, cannot strictly load, has a non-native temporal configuration, or fails smoke inference;
5. keep `disabled` as the only classifier-off state;
6. write `backend="gru_v9"` into every successful detection’s metadata.

Do not automatically fall back from `gru_v9` to `legacy_gru`; a silent fallback makes a demonstration result uninterpretable. Rollback is an explicit config edit followed by process restart.

### 4.3 Readiness data for the preview

The preview must not inspect `FallDetector.buffer` directly. Add read-only public properties to `FallDetector`:

```python
@property
def buffered_span_seconds(self) -> float: ...

@property
def readiness_fraction(self) -> float: ...
```

`buffered_span_seconds` is zero with fewer than two timed samples; otherwise it is the non-negative difference between the newest and oldest monotonic timestamps. `readiness_fraction` is `1.0` for a disabled classifier or when `is_ready()` is true, otherwise `clip(buffered_span_seconds / native_span_seconds, 0, 1)`. These properties are observational only and must not modify the buffer, resampling, classification, or notification behavior.

## 5. Live preview design

### 5.1 Placement and dependency boundary

Add `src/vision/preview.py`. Use the existing `opencv-python` and NumPy dependencies; do not add Qt, Tkinter, a browser server, a second process, or a package entry point.

Keep frame composition separately testable from window display:

```python
@dataclass(frozen=True)
class PreviewConfig:
    window_name: str
    scale: int
    depth_min_mm: float
    depth_max_mm: float
    sensor_confidence_min: int
    keypoint_confidence: float
    alert_hold_seconds: float

@dataclass(frozen=True)
class PreviewState:
    loop_fps: float
    readiness_fraction: float
    fall_threshold: float
    cooldown_remaining_seconds: float
    classifier_enabled: bool
    alert_latched: bool

class DemoPreview:
    def compose(
        self,
        depth: np.ndarray,
        sensor_confidence: np.ndarray,
        pose: PoseResult,
        detection: Optional[FallDetectionResult],
        state: PreviewState,
    ) -> np.ndarray: ...

    def show(self, frame: np.ndarray) -> bool: ...  # False means q/Esc/window close
    def close(self) -> None: ...
```

`compose()` must be a pure image operation: no window calls, sleeps, inference, file writes, notifications, or environment reads. It returns a `uint8` BGR image. `show()` alone owns `cv2.namedWindow`, `cv2.imshow`, `cv2.waitKey(1)`, optional resizing, and window-close detection.

### 5.2 Depth canvas and coordinate alignment

The source depth frame is normally `(180, 240)`, while v9 keypoints and bbox use the padded `(240, 240)` coordinate system. Compose the background exactly as follows:

1. validate that depth and sensor confidence are two-dimensional, equal-shaped arrays;
2. finite-clean and clip depth to the configured fixed display range, default `300..4000 mm`;
3. normalize against that fixed range, not each frame’s min/max, to prevent visible color flicker;
4. invert if desired so nearer pixels are visually brighter/warmer, then apply one stable OpenCV colormap such as `COLORMAP_TURBO`;
5. render non-finite/non-positive depth pixels black, clip other finite depths to the display endpoints, and darken pixels below `PREVIEW_SENSOR_CONFIDENCE_MIN` rather than changing the pose input;
6. insert the 180-by-240 result into rows `30:210` of a black 240-by-240 canvas;
7. draw the already-rotated `PoseResult.keypoints` and `bbox_xyxy` directly on that canvas; do not rotate or add the 30-pixel Y offset again.

If a future sensor mode is not 180-by-240, `compose()` should return a clear placeholder/error frame or raise a caught validation error. It must not stretch the image while leaving keypoint coordinates unchanged.

Use the standard COCO17 edges already defined by the runtime:

```text
(5,7) (7,9) (6,8) (8,10) (5,6)
(5,11) (6,12) (11,12)
(11,13) (13,15) (12,14) (14,16)
(0,1) (0,2) (1,3) (2,4)
```

Draw a joint/edge only when its relevant coordinates are finite, in bounds, and its confidence is at least `PREVIEW_KEYPOINT_CONFIDENCE` (default `0.30`). A line requires both endpoints. Draw the bbox only when all four values are finite and width/height are positive. The overlay is diagnostic only; it must never change `PoseResult`, confidence gates, or fall inputs.

### 5.3 Information layout and state semantics

Use a translucent dark header or compact panels; do not cover the central torso. At a minimum show:

- backend: `POSE yolo_v9` and `FALL gru_v9`;
- pose: `PERSON`, `NO PERSON`, valid keypoint count, detection confidence, pose inference milliseconds;
- loop rate: rolling FPS already calculated by `main.py`;
- temporal status: `COLLECTING 0–100%`, `NO DECISION`, `MONITORING`, `FALL`, or `DISABLED`;
- score and locked threshold, labelled **score**, not “probability” or “certainty”;
- valid-frame ratio when detection metadata provides it;
- notification cooldown remaining when non-zero.

State rules are deterministic:

| Runtime condition | Display state | Skeleton/accent |
|---|---|---|
| classifier is disabled | `FALL DISABLED` | gray |
| classifier enabled and `readiness_fraction < 1` | `COLLECTING n%` | cyan |
| detector ready but `detect()` returns `None` | `NO DECISION` | amber |
| finite detection below threshold | `MONITORING score / threshold` | green |
| detection is triggered | `FALL score / threshold` | red |
| trigger occurred within preview hold interval | keep red banner with `ALERT LATCHED` | red, even if the next score falls |
| notification cooldown active | append `COOLDOWN Ns`; do not imply the model is disabled | retain score state |

`NO DECISION` is not the same as “no fall.” It means the temporal window was malformed, too sparse, not yet recoverable after a gap, or the backend rejected it. Do not display a zero score for `None`. During warm-up, show collection progress and no synthetic score.

The red display latch is visual only. Default `PREVIEW_ALERT_HOLD_SECONDS=3`. To keep `compose()` pure, `main.py` owns a separate `preview_alert_until_monotonic`, updates it when a triggered result appears, and passes `alert_latched=time.monotonic() < preview_alert_until_monotonic` in `PreviewState`. It must not resend notifications, extend `fall_cooldown_until`, or turn later non-triggered results into `FallDetectionResult(triggered=True)`.

### 5.4 Window behavior and failure handling

- Call `cv2.waitKey(1)` exactly once per displayed frame; never block the inference loop waiting for input.
- `q`, Escape, or closing the preview window returns `False` from `show()`.
- `run_pose_loop()` converts `False` into the same clean stop path as Ctrl+C so the outer `while True` does not restart the camera.
- `DemoPreview.close()` calls `cv2.destroyWindow()` defensively and is idempotent.
- Construct the models and preview before opening the ToF stream. On Linux, check for a graphical `DISPLAY` or `WAYLAND_DISPLAY` before calling HighGUI. If preview creation fails when explicitly enabled, report the display error before camera acquisition.
- Put stream close and preview close in the same `finally` block.
- After a successfully created window, a transient rendering error should be logged once, disable the preview, and allow sensing/classification/notifications to continue. Do not create a restart loop that repeatedly opens windows.
- When `PREVIEW_ENABLED=false`, do not call any OpenCV HighGUI function. Headless production must remain unchanged.

The Pi demo must run from a graphical desktop session or a correctly forwarded display. Do not install `opencv-python-headless` alongside `opencv-python`; the headless wheel cannot create the requested window.

## 6. Main-loop integration

Add these environment settings in `main.py` using the existing `get_env()`/parse helpers:

| Setting | Demo value | Behavior |
|---|---:|---|
| `PREVIEW_ENABLED` | `true` | Default in code remains `false` for unattended/headless devices |
| `PREVIEW_WINDOW_NAME` | `Lumisafe Fall Demo` | Window title |
| `PREVIEW_SCALE` | `3` | Nearest-neighbor display scale, producing 720-by-720 output |
| `PREVIEW_DEPTH_MIN_MM` | `300` | Fixed display lower bound only |
| `PREVIEW_DEPTH_MAX_MM` | `4000` | Fixed display upper bound only |
| `PREVIEW_SENSOR_CONFIDENCE_MIN` | `30` | Display darkening only |
| `PREVIEW_KEYPOINT_CONFIDENCE` | `0.30` | Overlay visibility gate only |
| `PREVIEW_ALERT_HOLD_SECONDS` | `3` | Visual latch only |

Validate `scale >= 1`, finite `depth_min < depth_max`, confidence in `[0,255]`, keypoint confidence in `[0,1]`, and non-negative hold duration. Invalid preview configuration should fail startup clearly when preview is enabled.

Integrate rendering after `detection = fall_detector.detect()` and cooldown handling, so the preview shows the exact result used for the notification decision. Preserve the latest rolling FPS value outside the five-second metrics reset. The loop order should be:

```text
capture frame and both timestamps
  -> pose inference
  -> add pose to FallDetector
  -> classify/no-decision
  -> notification and cooldown decision
  -> compose/show preview using that pose/result/cooldown
  -> periodic token, heartbeat, and cloud-settings work
```

Rendering before network maintenance avoids a stale overlay, but the existing timestamp resampler must still clear/reject a window if later network work causes a source gap over `FALL_RESET_GAP_SECONDS`.

When cloud settings change and `run_pose_loop()` returns for model rebuild, close both the preview and stream. On the next loop, rebuild the preview with the new settings. Environment/`.env` values take precedence over `.settings`; therefore cloud settings cannot change or roll back a key pinned in `.env` until the key is removed and the process is restarted.

Do not add an offline replay or web-camera branch to `main.py`. Offline evaluation and visualization may use separate commands under `evaluation/`; only the physical ToF live runtime is required to preserve `python main.py`.

## 7. Demo configuration

Use these values for the staged live run after copying both model files:

```dotenv
POSE_BACKEND=yolo_v9
POSE_MODEL_PATH=models/pose/v9_fp32.pt
POSE_DEVICE=cpu
POSE_RANGE_MM=4000
POSE_DETECTION_CONFIDENCE=0.25
POSE_CONFIDENCE_THRESHOLD=0.25
POSE_MIN_KEYPOINTS=6
POSE_FILTER_PROFILE=none

FALL_BACKEND=gru_v9
FALL_MODEL_PATH=models/fall/gru_v9_local.pt
FALL_MODEL_DEVICE=cpu
FALL_WINDOW_SECONDS=3
FALL_TARGET_FPS=8
FALL_SEQUENCE_LENGTH=24
FALL_THRESHOLD=0.7727575898170471
FALL_MODEL_MIN_KP=6
FALL_MODEL_HEATMAP_THRESH=0.30
FALL_MODEL_EMA=0.0
FALL_MIN_VALID_FRAME_RATIO=0.70
FALL_MAX_INTERPOLATION_GAP_SECONDS=0.25
FALL_RESET_GAP_SECONDS=1.0
FALL_RESET_ABSENCE_SECONDS=1.0

PREVIEW_ENABLED=true
PREVIEW_WINDOW_NAME=Lumisafe Fall Demo
PREVIEW_SCALE=3
PREVIEW_DEPTH_MIN_MM=300
PREVIEW_DEPTH_MAX_MM=4000
PREVIEW_SENSOR_CONFIDENCE_MIN=30
PREVIEW_KEYPOINT_CONFIDENCE=0.30
PREVIEW_ALERT_HOLD_SECONDS=3
```

Before using `FALL_MODEL_EMA=0.0`, verify it matches the actual benchmark command/run manifest. If it does not, use the evaluated value and correct this handoff/deployment record. Do not silently accept the expected value.

The runtime still requires its normal API endpoint, device identity/binding, and network configuration. Preview mode is not an authentication bypass. If the demo site cannot reach the API, resolve that in the normal deployment configuration or explicitly accept limited notification functionality; do not add hard-coded demo credentials or a bypass branch.

### 7.1 Explicit rollback record

Before staging, capture the deployed GRU’s exact path, threshold, sequence length, cadence, keypoint gates, and feature EMA. Keep the old artifact at a distinct path such as:

```text
models/fall/deployed-gru.pt
```

Rollback requires editing the effective environment and restarting:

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

Do not overwrite the old model file with the new one and do not use `FALL_BACKEND=disabled` as a normal rollback. Because `.env` overrides cloud settings, this rollback is local/manual when the fall keys are present in `.env`.

## 8. File-by-file implementation map

| File | Required change |
|---|---|
| `src/detector/backend.py` | Add `GRUV9Backend` as a strict 24-sample/8 Hz named adapter over the existing GRU implementation; export it and improve generic GRU validation messages |
| `src/app/fall.py` | Route `FALL_BACKEND=gru_v9`; keep `legacy_gru`; add read-only span/readiness properties; preserve metadata and no-decision behavior |
| `src/vision/preview.py` | New pure composer plus thin HighGUI owner; depth canvas, skeleton, bbox, status panels including an externally supplied alert-latched state, clean close |
| `main.py` | Parse preview settings, initialize before stream, own the monotonic visual-latch deadline, pass current pose/detection/state to preview, handle q/Escape as a terminal stop, close preview in `finally` |
| `tests/test_fall_backends.py` | Verify `gru_v9` identity, native temporal invariants, strict load/smoke behavior, finite score, and unchanged legacy backend |
| `tests/test_fall_window.py` | Verify new backend selection, metadata, readiness fraction/span, gap reset, and no-decision semantics |
| `tests/test_preview.py` | New pure image tests for depth shape/padding, confidence masking, coordinate alignment, bbox/joints, all display states, invalid inputs, and alert latch |
| `tests/test_main_runtime.py` | Mock preview/stream and verify disabled-headless behavior, call order, q/Escape terminal exit, cloud-rebuild cleanup, and renderer failure containment |
| `models/README.md` | Add the exact local GRU artifact/config/provenance record and keep legacy artifact rollback record |
| `README.md` | Document `gru_v9` staging and the optional preview; retain `python main.py` as the only live command |
| `docs/deployment-model-swap.md` | Record the demo result and Pi measurements only after the rehearsal; do not declare production promotion early |
| `requirements.txt` | **No change expected**; OpenCV, NumPy, and PyTorch are already present |
| `evaluation/` | **No production imports or dependency changes**; keep PP-Human/TFLite/TSSTG work isolated |

Do not commit `.env`, `.device`, `.device.key`, `.settings`, model binaries, replay data, or benchmark JSONL. They are deployment/evaluation inputs and are already ignored where appropriate.

## 9. Tests and acceptance

The current baseline is `26 passed` with `python -m pytest -q` at commit `0159310`. Keep those tests green and add the cases below.

### 9.1 Backend unit tests

Use a temporary valid GRU state dictionary generated from `PoseGRUAttnClassifier`; do not require the private trained artifact in ordinary CI.

Required cases:

1. `GRUV9Backend` reports `backend_name == "gru_v9"`, `sequence_length == 24`, and `sample_fps == 8.0`.
2. The matching state dictionary loads and scores a `(24,17,2)` window to a finite `[0,1]` value.
3. Sequence lengths 23/25 and non-8 Hz cadence fail initialization instead of resampling to a new learned contract.
4. Missing file, incompatible state dictionary, NaN/Inf smoke result, and wrong feature/model shape fail startup.
5. Sparse or malformed windows return `None`/no decision and never emit a high score.
6. Threshold equality triggers (`score >= threshold`); just below does not.
7. `legacy_gru` still loads its prior fixture and returns metadata identifying itself.

Add one model-marked preflight test on the demo device that loads `models/fall/gru_v9_local.pt`, checks its informational size, performs strict load plus deterministic finite smoke inference, and records the model/config names. Size is diagnostic only; do not turn it into a content identity check.

### 9.2 Preview unit tests

Test `compose()` without opening a real window:

- a 180-by-240 depth frame becomes a 240-by-240 BGR canvas with black padding in rows `0:30` and `210:240` before overlays;
- fixed depth values map consistently between frames, and NaN/Inf/out-of-range values do not crash;
- low sensor confidence only affects rendering, never the input arrays;
- a keypoint at native `(x, y)` appears at padded `(x, y+30)` because `PoseResult` already contains the padded value; the renderer adds no offset;
- invalid/low-confidence joints and edges are absent;
- a valid bbox is drawn and malformed/NaN boxes are ignored;
- no-person, collecting, no-decision, monitoring, triggered, latched, disabled, and cooldown labels are distinct;
- no-decision has no fabricated score;
- source depth, confidence, pose arrays, detection metadata, and preview state are not mutated;
- output dtype/shape are deterministic.

Mock HighGUI for `show()` tests. Assert one `waitKey(1)` call per displayed frame, q and Escape return false, ordinary frames return true, and `close()` is idempotent.

### 9.3 Runtime integration tests

With mocked model, stream, notifier, clocks, and preview:

1. preview-disabled mode never constructs a window or calls HighGUI;
2. preview receives the same `PoseResult` and `FallDetectionResult` used for notification logic;
3. a triggered result sends one notification when cooldown is inactive and only changes visual state during cooldown;
4. `detection=None` after readiness displays no-decision, not zero/no-fall;
5. `show() == False` exits the outer process path instead of restarting `run_pose_loop()`;
6. Ctrl+C, model startup failure, preview startup failure, camera-open failure, cloud-settings rebuild, and unexpected loop exception each close every resource that was successfully opened;
7. a transient post-start renderer exception disables preview once while fall processing continues;
8. environment values still override `.settings`, and startup logs print the selected fall backend, model path, native sequence/cadence, threshold, and preview state.

### 9.4 Raspberry Pi demo acceptance

Mac classifier timings are not target-device evidence. Run the staged backend and preview on the actual cooled Raspberry Pi 5 image and record:

- OS, Python, CPU governor/cooling, dependency versions, pose and fall artifact records;
- cold model-load/warm-up time and RSS/peak RSS;
- classifier and preview p50/p95/p99 latency;
- end-to-end pose-loop FPS with preview off and on;
- CPU, memory, temperature, and throttle flags during at least a 30-minute rehearsal;
- pose coverage and invalid/no-decision fraction;
- notification/cooldown behavior and time from annotated fall onset to alert;
- clean q/Escape, close-button, Ctrl+C, and cloud-settings restart behavior.

Demo gate:

1. runtime starts only with `python main.py` and logs `FALL_BACKEND=gru_v9` plus threshold `0.7727575898170471`;
2. preview opens when enabled and no HighGUI call occurs when disabled;
3. skeleton/bbox alignment is visually correct at all canvas edges and after the configured 180-degree sensor rotation;
4. after about 2.875 seconds of usable temporal coverage, display changes from collecting to a real score or explicit no-decision;
5. preview adds no more than 5 ms p95 and the complete live loop sustains at least 8 FPS without thermal throttling;
6. no crash or false high fall score occurs for no-person, partial pose, timestamp gap, NaN/Inf fixture, or stationary lying sequence;
7. a supervised, safety-controlled positive sequence on a mat is detected at the locked threshold, or the miss is recorded and the demo is not represented as passed;
8. q/Escape closes preview and camera once and exits without the outer restart loop reopening them;
9. switching back to the recorded `legacy_gru` configuration and restarting restores the old backend without code changes.

Use trained supervision, a spotter, and appropriate fall protection for any staged positive. Never ask a participant to improvise an uncontrolled fall merely to trigger the display.

Passing this demo gate authorizes a successful staging demonstration. It does not authorize unattended safety deployment. Production promotion still requires the event-level corpus, false-alert/device-hour, time-to-detect, subgroup, soak, and release-owner gates in the earlier handoff.

## 10. Demo operator runbook

### Before demo day

1. Confirm the exact v9 pose and GRU artifacts are present at their configured paths and readable by the runtime user.
2. Confirm the GRU artifact is the one that produced the supplied benchmark; complete its provenance/rights record.
3. Save the effective legacy rollback settings and verify a rollback start once.
4. Apply the staged environment from section 7 without committing secrets or `.env`.
5. Run `python -m pytest -q`.
6. Start from the Pi graphical desktop and run `python main.py`; do not use an evaluation command for the live demo.
7. Verify the startup log, depth orientation, bbox, all visible joints, score label, threshold label, and collecting transition.
8. Rehearse hard negatives—walking, sitting quickly, bending, crouching, and intentional lying—and the supervised positive protocol. Do not change the locked threshold after observing rehearsal/test outcomes without creating a new validation run.
9. Verify notification credentials/connectivity and cooldown, or document before the demo that only local visualization is in scope.
10. Complete the 30-minute resource/thermal rehearsal and capture the acceptance record.

### During the demo

1. From the repository root, run:

   ```bash
   python main.py
   ```

2. Confirm the preview says `POSE yolo_v9`, `FALL gru_v9`, and `COLLECTING`.
3. Keep one person fully in the supported field of view; multi-person identity continuity is unsupported.
4. Wait until the display reaches `MONITORING` before demonstrating activity.
5. Demonstrate pose response and several normal activities first.
6. Perform only the rehearsed, supervised positive sequence. The red preview latch is a visualization; the notification cooldown is a separate runtime state.
7. Press `q` or Escape to exit and confirm the preview and ToF stream close.

### If something fails

- **Model fails startup:** do not disable classification. Verify path, strict checkpoint architecture, permissions, native 24/8 settings, and benchmark artifact identity.
- **Preview does not open:** verify a graphical session/display and that `opencv-python-headless` is not installed. Set `PREVIEW_ENABLED=false` only if a headless run is explicitly acceptable; classification should remain active.
- **Skeleton is shifted vertically:** the renderer probably added the 30-pixel pad twice. Pose keypoints are already padded.
- **Skeleton is rotated incorrectly:** do not rotate in the renderer. Fix the existing `POSE_NO_ROTATE`/stream setting and validate pose input orientation.
- **Display says no decision:** inspect pose coverage, valid-frame ratio, timestamps, confidence gate, and source gaps. Do not convert it to a score of zero.
- **Live fall misses:** keep the locked threshold, save the replay/log, and return it to model evaluation. Do not tune on the demo subject.
- **Repeated false alerts:** stop claiming the demo passed, retain the recorded evidence, and roll back explicitly to the prior backend/config.
- **PP-Human remains unavailable:** leave it deferred. It is unrelated to the selected GRU demo path.

## 11. Implementation order

1. **Freeze the evidence.** Save the supplied CSV/result report outside ignored transient output, record dataset/split semantics, and identify the exact GRU training artifact and feature EMA.
2. **Record both artifacts.** Copy the new GRU to its distinct local path; record the old deployed GRU and its rollback config. Do not overwrite either.
3. **Add the named backend.** Implement `GRUV9Backend`, strict 24/8 invariants, `FallDetector` routing, readiness properties, and backend tests. Keep `legacy_gru` as default during this staging commit.
4. **Build the pure preview.** Implement depth composition, coordinate-aligned skeleton/bbox, state panels, and pure image tests before calling HighGUI.
5. **Integrate lifecycle.** Add optional settings and renderer calls to `run_pose_loop()`, including terminal q/Escape behavior and cleanup tests.
6. **Update operator documentation.** Add the staged config, model record, preview controls, and rollback instructions without committing local credentials or models.
7. **Run repository tests.** Require the baseline plus new tests to pass.
8. **Run Pi preflight.** Load both models, inspect overlay alignment, and measure preview-off/on performance.
9. **Rehearse and execute the supervised demo.** Complete every demo gate and retain the results.
10. **Decide separately on release default.** Keep `legacy_gru` as default until the broader production gate is approved. If approved later, change only the documented deployment default/config; retain explicit rollback.

## 12. Definition of done

This handoff is complete when:

- `python main.py` is still the only live entry point;
- `FALL_BACKEND=gru_v9` loads the exact evaluated local GRU and rejects non-native settings;
- `legacy_gru` remains an explicit, tested rollback;
- the locked threshold and all adapter/model parameters are recorded and visible at startup;
- no evaluation module or candidate-only dependency is imported into production;
- the optional OpenCV preview shows aligned depth, skeleton, bbox, pose state, temporal readiness, score/threshold, fall latch, cooldown, and FPS;
- headless mode makes no HighGUI calls;
- no-decision, no-person, monitoring, triggered, and cooldown states are visually distinct and semantically accurate;
- q/Escape, Ctrl+C, cloud rebuild, and errors clean up camera/window resources without unintended restart;
- all unit/integration tests pass;
- the actual Pi demo meets the performance, thermal, safety, behavior, and rollback gates;
- the deployment record clearly says “staging demo” until the separate event-level production gate is signed.

## 13. Follow-up after the demo

Keep PP-Human as a separate evaluation investigation. First determine a supported Paddle/Paddle Inference runtime for the exact deployment OS/CPU and inspect the exported model’s input/output names, dtypes, and whether output is logits or probabilities. Run it in its own evaluation environment over the same frozen v9 replays. Do not convert it to ONNX or manually port weights merely to unblock this demo; that would introduce a new unverified model artifact and parity project.

Continue collecting subject/scene-separated ToF events and hard negatives. The next model decision should optimize pre-registered event recall, false alerts per device-hour, and detection latency rather than sample accuracy alone. If the GRU needs improvement, train and evaluate a new adapter/version outside `main.py`, then repeat the same narrow promotion path.

## 14. Relevant repository documents

- [Original pose-v9 and classifier model-swap handoff](./pose-v9-fall-classifier-model-swap.md)
- [Current deployment record](../deployment-model-swap.md)
- [Offline evaluation guide](../../evaluation/README.md)
- [Local model-delivery record](../../models/README.md)
