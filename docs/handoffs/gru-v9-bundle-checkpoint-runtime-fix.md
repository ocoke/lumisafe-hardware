# Handoff: GRU v9 Bundle Checkpoint Runtime Fix

- **Prepared:** 2026-08-13
- **Repository baseline inspected:** branch `v2`, commit `a3a2e3be67031aa4acb850addee9289cf5f07541`
- **Affected entry point:** `python main.py`
- **Affected backend:** `FALL_BACKEND=gru_v9`
- **Artifact inspected:** `best.pt`, 494,909 bytes
- **Artifact source:** `http://192.168.1.94:8000/builds/gru_v9/best.pt`
- **Required outcome:** load the structured training bundle safely and without breaking raw-state-dictionary legacy GRU models

## 1. Diagnosis and decision

The downloaded model is valid. The runtime loader has the wrong checkpoint contract.

`src/detector/detector.py::PoseFallClassifier` currently does this:

```python
state = torch.load(str(self.model_path), map_location=self.device)
self.model.load_state_dict(state)
```

That code assumes the entire file is a raw mapping of parameter name to tensor. `best.pt` is instead a versioned training/deployment bundle with these top-level fields:

```text
format_version
model_state
model_config
feature_config
decision_threshold
estimator
data
training
validation_metrics
```

The real PyTorch state dictionary is nested under `model_state`. This directly explains the startup message:

- all model parameters are reported missing because none are present at the bundle’s top level;
- all bundle metadata fields are reported unexpected because they were passed to `load_state_dict()` as if they were parameters.

There is also a second incompatibility that would appear immediately after a naïve `checkpoint["model_state"]` fix. The bundle says:

```json
{
  "k": 17,
  "f": 6,
  "hidden_size": 128,
  "mlp_size": 64,
  "dropout": 0.1
}
```

The current runtime constructs `PoseGRUAttnClassifier(k=17, f=6)` without passing `mlp`, so the class default `mlp=128` is used. The checkpoint’s first MLP tensor is shaped `[64, 102]`, while the current runtime model expects `[128, 102]`. Extracting only `model_state` would therefore replace the missing/unexpected-key error with tensor size-mismatch errors.

The correct fix is a backward-compatible checkpoint loader that:

1. loads with `weights_only=True` onto CPU;
2. recognizes either the existing raw state-dictionary form or structured bundle format version 1;
3. reads bundle architecture and feature metadata;
4. constructs `PoseGRUAttnClassifier` with the recorded hidden and MLP sizes;
5. verifies the runtime feature settings against the bundle;
6. strictly loads `model_state`;
7. keeps the explicit runtime threshold but verifies it agrees with the bundle threshold;
8. performs the existing finite smoke inference;
9. never silently falls back to another backend.

Do not strip and re-save the state dictionary as the production remedy. That would discard the exact architecture, feature configuration, decision threshold, training record, and provenance needed to prevent the next configuration mismatch. Do not hard-code `mlp=64` globally either; that would break or misrepresent legacy raw checkpoints trained with the existing 128-wide MLP.

## 2. Evidence from the inspected artifact

The artifact was loaded using PyTorch’s restricted weights-only loader. No file hash was computed or used.

### 2.1 Bundle contract

| Field | Inspected value | Runtime consequence |
|---|---|---|
| `format_version` | `1` | Support explicitly; reject unsupported versions |
| `model_state` | mapping with all 14 expected parameter tensors | Pass this nested mapping to strict loading |
| `model_config.k` | `17` | Must equal COCO17 runtime contract |
| `model_config.f` | `6` | Must equal `[x,y,vx,vy,confidence,valid]` feature count |
| `model_config.hidden_size` | `128` | Pass as `hid=128` |
| `model_config.mlp_size` | `64` | Pass as `mlp=64`; current default is wrong for this artifact |
| `model_config.dropout` | `0.1` | Pass through for architecture parity; inference remains `eval()` |
| `feature_config.sequence_length` | `24` | Matches `FALL_SEQUENCE_LENGTH=24` |
| `feature_config.kp_conf_threshold` | `0.3` | Matches `FALL_MODEL_HEATMAP_THRESH=0.30` |
| `feature_config.min_kps` | `6` | Matches `FALL_MODEL_MIN_KP=6` |
| `feature_config.ema` | `0.0` | Matches `FALL_MODEL_EMA=0.0` |
| `decision_threshold` | `0.7727575898170471` | Use this exact value in the staged `.env` |
| `estimator.pose_schema_version` | `9` | Matches the v9 pose schema requirement |
| `estimator.name` | `macchiato-v9-yolo26n-pose` | Record and reconcile with the exact v9 artifact used by replay/live runtime |

The bundle contains hash-shaped provenance strings for its source estimator/data. Per the project requirement, the runtime must not calculate, compare, or enforce those fields. They may remain opaque informational metadata in the bundle. Runtime identity and compatibility checks are based on explicit format, model/feature contract, strict parameter loading, artifact source record, and smoke inference—not SHA-256.

### 2.2 Parameter shapes

The inspected `model_state` contains:

```text
mlp.0.weight       [64, 102]
mlp.0.bias         [64]
mlp.3.weight       [128, 64]
mlp.3.bias         [128]
gru.weight_ih_l0   [384, 128]
gru.weight_hh_l0   [384, 128]
gru.bias_ih_l0     [384]
gru.bias_hh_l0     [384]
att.0.weight       [64, 128]
att.0.bias         [64]
att.2.weight       [1, 64]
att.2.bias         [1]
head.weight        [1, 128]
head.bias          [1]
```

The MLP input width `102` is exactly `17 keypoints × 6 features`. A locally constructed `PoseGRUAttnClassifier(k=17, f=6, hid=128, mlp=64, dropout=0.1)` accepted all bundle parameters with strict loading. A 24-frame all-zero feature smoke input with a valid frame mask produced a finite sigmoid score of approximately `0.02053`. This proves the file is internally loadable with the recorded architecture; it does not prove live fall-detection quality.

### 2.3 Benchmark and threshold record

The artifact server also exposes:

- `test_metrics.json`
- `validation_metrics.json`
- `search_results.csv`
- `test_predictions.csv`

`test_metrics.json` matches the previously supplied benchmark result:

| Metric | Test value |
|---|---:|
| Samples / sessions | 198 / 9 |
| Accuracy | 0.7777777778 |
| Precision | 0.3541666667 |
| Fall recall | 0.5666666667 |
| F1 | 0.4358974359 |
| Specificity | 0.8154761905 |
| False-positive rate | 0.1845238095 |
| PR-AUC | 0.4434296932 |
| ROC-AUC | 0.7063492063 |
| MCC | 0.3197236530 |
| TP / TN / FP / FN | 17 / 137 / 31 / 13 |

The checkpoint/test report threshold is `0.7727575898170471`. The current environment uses `0.7727576494216919`; the difference is about `5.96e-8` and did not cause the startup failure. Use the checkpoint/report value going forward so the deployment record has one canonical decimal representation. A loader comparison may allow an absolute float tolerance of `1e-6`, but it must log both values and reject a material mismatch rather than silently replacing the environment threshold.

The bundle’s embedded `validation_metrics` are validation-set values and therefore differ from the test metrics above. Do not overwrite or confuse the test benchmark with embedded validation results.

## 3. Configuration assessment

The supplied fall settings are contract-compatible except for the canonical threshold spelling:

```dotenv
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
```

`FALL_WINDOW_SECONDS=3` and `FALL_SEQUENCE_LENGTH=24` do not conflict. The native timestamp span is `(24-1)/8 = 2.875` seconds; the existing detector already treats 24 and 8 Hz as authoritative for the backend.

The pose and preview values are unrelated to this traceback. Pose initialization reached the fall-loader step, and preview/camera acquisition had not started. Keep the existing pose settings while verifying the estimator provenance issue in section 8. Keep preview enabled only from a graphical session with `DISPLAY` or `WAYLAND_DISPLAY` available.

## 4. Loader design

### 4.1 Add a normalized checkpoint descriptor

In `src/detector/detector.py`, introduce a private immutable descriptor near `PoseFallClassifier`:

```python
@dataclass(frozen=True)
class _GRUCheckpoint:
    state_dict: Mapping[str, torch.Tensor]
    kind: str                       # "raw_state_dict" or "bundle_v1"
    format_version: Optional[int]
    k: int
    feature_dim: int
    hidden_size: int
    mlp_size: int
    dropout: float
    sequence_length: Optional[int]
    kp_conf_threshold: Optional[float]
    min_kps: Optional[int]
    ema: Optional[float]
    decision_threshold: Optional[float]
    estimator_name: Optional[str]
    pose_schema_version: Optional[int]
```

This descriptor is internal runtime metadata. It does not change `FallDetectionResult`, notification payloads, or the public `python main.py` entry point.

### 4.2 Load safely and distinguish formats

Add `_load_gru_checkpoint(path: Path) -> _GRUCheckpoint` with this decision order:

```python
loaded = torch.load(path, map_location="cpu", weights_only=True)

if _is_raw_state_dict(loaded):
    # Existing legacy format: every key is a string and every value is a Tensor.
    return descriptor_with_legacy_architecture_defaults(loaded)

if isinstance(loaded, Mapping) and "model_state" in loaded:
    return parse_bundle_v1(loaded)

raise ValueError("unsupported GRU checkpoint: expected raw state_dict or bundle v1")
```

`_is_raw_state_dict()` should accept ordinary dict/ordered mappings whose non-empty values are tensors. It must not classify the bundle as raw because the bundle contains nested mappings and scalar metadata.

Use `weights_only=True` explicitly even though newer PyTorch releases may default to it. This keeps the safety boundary clear and avoids executing arbitrary pickle globals from a model file. The project requires PyTorch 2.6 or newer, where this argument is supported. If a future legitimate bundle cannot be read with the restricted loader, fail with a remediation message; do not retry automatically with `weights_only=False`.

Load onto CPU first. This artifact is small, and CPU loading allows metadata validation before allocating a CUDA/MPS model. Instantiate the validated model on the configured target device afterward and strictly load the CPU state tensors into it.

### 4.3 Raw state-dictionary compatibility

For a raw state dictionary, preserve the current legacy architecture assumptions:

```text
k=17
feature_dim=6
hidden_size=128
mlp_size=128
dropout=<existing runtime/default value>
feature and threshold metadata unavailable
```

The legacy backend must continue to load the same raw checkpoints it loads today. Do not infer arbitrary hidden/MLP sizes from tensor shapes for unversioned raw files in this fix; the legacy runtime contract is already known, and speculative inference could accept an unintended architecture.

For `FALL_BACKEND=gru_v9`, require `bundle_v1`. The evaluated artifact is a bundle, and accepting an unversioned raw file under this staging name would discard the configuration checks that distinguish it from the legacy model. `legacy_gru` remains the explicit raw-checkpoint route and rollback.

### 4.4 Bundle version 1 validation

For a bundle, require these fields:

```text
format_version
model_state
model_config
feature_config
decision_threshold
estimator.pose_schema_version
```

Accept additional metadata fields so the format can remain flexible. Do not reject `data`, `training`, `validation_metrics`, or future informational fields merely because the runtime does not use them.

Validate before constructing the model:

- `format_version == 1`;
- `model_state` is a non-empty mapping of string keys to tensors;
- `k == 17` and `f == 6`;
- `hidden_size` and `mlp_size` are positive integers with reasonable allocation bounds;
- `dropout` is finite and in `[0,1)`;
- feature sequence length is a positive integer;
- keypoint threshold and EMA are finite and in their documented ranges;
- minimum keypoints is an integer in `[0,17]`;
- decision threshold is finite and in `[0,1]`;
- pose schema version is `9` for `gru_v9`.

Do not use a model/data hash as part of validation. Do not download another model automatically if validation fails.

### 4.5 Instantiate from the descriptor

Change `PoseFallClassifier` construction from fixed defaults to:

```python
checkpoint = _load_gru_checkpoint(self.model_path)
self.checkpoint = checkpoint
self.model = PoseGRUAttnClassifier(
    k=checkpoint.k,
    f=checkpoint.feature_dim,
    hid=checkpoint.hidden_size,
    mlp=checkpoint.mlp_size,
    dropout=checkpoint.dropout,
).to(self.device)
self.model.load_state_dict(checkpoint.state_dict, strict=True)
self.model.eval()
```

The model class itself already accepts `hid` and `mlp`; no layer rewrite is needed.

Wrap strict-load failures with a message that includes checkpoint kind and recorded architecture, for example:

```text
gru_v9 bundle_v1 strict load failed (k=17, f=6, hidden=128, mlp=64): ...
```

Do not include secrets or the entire metadata object in logs.

### 4.6 Verify feature configuration

After parsing but before smoke inference, compare the bundle to the runtime inputs supplied to `PoseFallClassifier`:

| Bundle field | Runtime value |
|---|---|
| `sequence_length` | `FALL_SEQUENCE_LENGTH` |
| `kp_conf_threshold` | `FALL_MODEL_HEATMAP_THRESH` |
| `min_kps` | `FALL_MODEL_MIN_KP` |
| `ema` | `FALL_MODEL_EMA` |

Integer fields must match exactly. Float fields should use `math.isclose(..., rel_tol=0.0, abs_tol=1e-6)`. A mismatch must fail startup with both field values named. Never override the runtime silently and never continue with partially matching preprocessing; the benchmark applies only to the recorded adapter.

### 4.7 Verify backend identity and threshold

Extend `GRUV9Backend` with an explicit `decision_threshold` argument. `FallDetector` already owns the configured threshold and should pass it when constructing `GRUV9Backend`:

```python
self.classifier = GRUV9Backend(
    model_path,
    ...,
    decision_threshold=self.threshold,
)
```

After `PoseFallClassifier` loads:

1. require `classifier.checkpoint.kind == "bundle_v1"`;
2. require `pose_schema_version == 9`;
3. compare the runtime decision threshold with the bundle threshold using absolute tolerance `1e-6`;
4. log the estimator name for provenance, without making an estimator-name string the only compatibility gate;
5. retain the existing native `24 @ 8 Hz` backend checks and finite smoke inference.

The checkpoint threshold remains a validation input, not a hidden source of behavior. `FallDetector.threshold` continues to drive the final `score >= threshold` decision, and the value remains visible in result metadata and configuration. This preserves explicit rollback and cloud/environment behavior.

## 5. File-by-file changes

| File | Required change |
|---|---|
| `src/detector/detector.py` | Add restricted dual-format loader and normalized descriptor; instantiate GRU from bundle config; compare feature contract; retain raw legacy support |
| `src/detector/backend.py` | Require bundle v1 for `GRUV9Backend`; accept/validate configured threshold; keep strict 24/8 contract and smoke test |
| `src/app/fall.py` | Pass `self.threshold` into `GRUV9Backend`; preserve disabled/legacy behavior and no silent fallback |
| `tests/test_gru_v9_backend.py` | Replace the misleading raw-default GRU v9 fixture with a realistic version-1 bundle using `mlp_size=64`; keep a separate raw legacy fixture |
| `tests/test_fall_backends.py` | Add malformed/unsupported bundle contract tests if kept as the shared backend-contract suite |
| `models/README.md` | Correct the claim that `gru_v9_local.pt` must be raw; record bundle v1, hidden 128, MLP 64, canonical threshold, artifact/report URLs |
| `README.md` | Replace the staged threshold with `0.7727575898170471` and state that `gru_v9` requires its structured bundle |
| `docs/handoffs/gru-v9-live-demo-and-skeleton-preview.md` | Correct “raw state dictionary” language and threshold; link to this corrective handoff |
| `docs/deployment-model-swap.md` | Record the bundle contract and final Pi preflight result after it passes |
| `requirements.txt` | No change expected; PyTorch already satisfies the restricted-loader requirement |

Do not change preview rendering, notification payloads, model-evaluation dependencies, or the `python main.py` entry point as part of this repair.

## 6. Test plan

### 6.1 Loader unit tests

Build small local fixtures with `torch.save()`; ordinary CI must not depend on the private HTTP server.

1. **Raw legacy success:** save `PoseGRUAttnClassifier(k=17, f=6, hid=128, mlp=128).state_dict()` and prove `legacy_gru` still loads and scores.
2. **Realistic bundle success:** save bundle v1 with `model_state` from `mlp=64`, matching `model_config`, `feature_config`, threshold, and pose schema; prove `gru_v9` strictly loads, exposes MLP output width 64, and returns a finite score.
3. **Top-level regression:** prove the bundle is not passed directly to `load_state_dict()`.
4. **Unsupported version:** bundle version 2 fails with a clear version message.
5. **Missing required field:** parameterize missing `model_state`, `model_config`, `feature_config`, threshold, and pose schema failures.
6. **Invalid types/ranges:** reject booleans where integers are expected, NaN/Inf, zero/negative dimensions, dropout 1, and threshold outside `[0,1]`.
7. **Architecture mismatch:** bundle metadata says MLP 64 but tensors are MLP 128; strict load fails and names the recorded architecture.
8. **Feature mismatches:** sequence 30 vs 24, gate 0.2 vs 0.3, minimum keypoints 8 vs 6, and EMA 0.2 vs 0 fail independently.
9. **Threshold mismatch:** a materially different configured threshold fails; the tiny CSV/checkpoint representation difference is accepted by the specified tolerance.
10. **Wrong pose schema:** schema 8 fails for `gru_v9`.
11. **Extra metadata:** unknown informational fields are tolerated.
12. **Restricted loading:** monkeypatch/inspect the loader call to assert `weights_only=True` and `map_location="cpu"`; there is no unsafe retry.
13. **Malformed state mapping:** empty, non-string keys, and non-tensor values fail before model allocation.
14. **No hash dependency:** bundle hash-shaped metadata may be absent or arbitrary without affecting runtime compatibility; do not compute or compare it.

Update the existing `write_state()` test helper so it is used only for the legacy test. Add a separate `write_bundle()` helper matching the inspected artifact. The current test accidentally passed because it generated the exact raw 128-wide format the old loader expected; it did not exercise the selected artifact contract.

### 6.2 Runtime integration tests

With models/stream/preview mocked:

1. a valid bundle initializes `FALL_BACKEND=gru_v9` before camera open;
2. a bad bundle exits through `ModelInitializationError` and never opens the camera;
3. logs identify backend, bundle version, architecture, feature config, threshold, and estimator name without dumping data/provenance fields;
4. the classifier threshold used in `FallDetectionResult` remains the explicit configured value;
5. no backend fallback occurs;
6. `legacy_gru` continues to initialize from its old raw state dictionary;
7. preview startup and `ToFStream.open()` happen only after the corrected model smoke test passes.

### 6.3 Actual artifact preflight

Mark this test as model/integration-only so it is skipped in ordinary CI. On a machine with the local artifact, it must:

1. load `models/fall/gru_v9_local.pt` using the production loader;
2. report `bundle_v1`, `k=17`, `f=6`, `hidden=128`, `mlp=64`, `sequence=24`, and `pose_schema=9`;
3. report the canonical threshold and runtime feature matches;
4. strictly load all tensors;
5. run deterministic finite smoke inference twice and compare within normal numerical tolerance;
6. report the informational file size only; do not perform a hash operation.

Then run the full suite:

```bash
python -m pytest -q
```

## 7. Raspberry Pi deployment runbook

### 7.1 Before deploying code

1. Rotate the exposed OTP secret and update it through the normal secret-management/deployment path. Do not put it in this handoff, Git, logs, shell history, screenshots, or test fixtures.
2. Preserve the current known-working legacy GRU file and effective rollback settings under a distinct filename.
3. Do not modify or re-save `best.pt`.
4. Confirm `models/fall/gru_v9_local.pt` is the 494,909-byte artifact from the recorded `best.pt` URL. File size is informational evidence only.
5. Change the configured threshold to `0.7727575898170471`.

### 7.2 Deploy and preflight

After the loader fix and tests are merged/deployed:

1. install/update the code without overwriting local `.env`, device credentials, or model files;
2. activate the same Python environment used by `python main.py`;
3. run the bundle-specific and runtime tests;
4. run the actual-artifact preflight;
5. confirm a graphical session is available if `PREVIEW_ENABLED=true`;
6. from the repository root, run:

   ```bash
   python main.py
   ```

Expected startup evidence should resemble:

```text
Initializing pose estimator...
GRU checkpoint loaded: backend=gru_v9 format=bundle_v1 model=(k=17,f=6,hidden=128,mlp=64)
GRU feature contract: sequence=24 kp_conf=0.3 min_kps=6 ema=0.0 threshold=0.7727575898170471
Fall detector initialized: backend=gru_v9, 24 samples at 8 Hz.
Opening ToF stream...
ToF stream started.
```

Do not log model/data hash metadata or any secret.

### 7.3 Live acceptance

The fix is accepted when:

- model initialization completes without missing/unexpected/size-mismatch errors;
- camera open still occurs only after pose, fall, and preview validation;
- the preview displays `FALL gru_v9`, collects a 24-at-8-Hz window, and then displays a finite score or explicit no-decision;
- result metadata reports `backend=gru_v9`, model sequence 24, sample FPS 8, and the canonical threshold;
- no-person/sparse/timestamp-gap inputs remain no-decision and do not produce a false high alert;
- Ctrl+C and preview quit close the stream/window without restart;
- the existing supervised demo and Pi performance/thermal gates still pass;
- explicit rollback to `legacy_gru` works without code changes.

Passing loader tests proves format compatibility only. It does not improve or revalidate the model’s 56.7% test fall recall or 18.45% false-positive rate. Retain the staging/demo label and the broader production gate from the earlier handoff.

## 8. Pose-estimator provenance check

The bundle records estimator name `macchiato-v9-yolo26n-pose` and pose schema 9. The runtime uses `POSE_BACKEND=yolo_v9` with `models/pose/v9_fp32.pt`. Schema compatibility is necessary but does not establish that the live pose checkpoint and preprocessing are identical to those used to create the training/evaluation features.

Before representing the benchmark as the live pipeline’s expected performance, record and compare—without hashes—the following explicit fields from the replay build and deployed pose artifact:

- upstream release/source and artifact filename;
- pose schema version and COCO17 joint order;
- native depth preprocessing, rotation, range, and 30-pixel vertical padding;
- detection and keypoint-confidence settings;
- person-presence/minimum-keypoint semantics;
- filtering profile;
- capture cadence and timestamp resampling.

If those fields differ, the loader can still be technically compatible, but the live input distribution is different. Treat the Pi run as a new staging validation rather than assuming the Mac benchmark transfers unchanged.

## 9. Safe immediate recovery before the fix

There is no checkpoint-only way to make this exact bundle work with the current runtime: extracting `model_state` still leaves the 64-vs-128 MLP architecture mismatch. Do not pad, reshape, or partially load weights.

If the device must run before the code repair is deployed, the only safe recovery is an explicit rollback to the previously deployed raw GRU and its recorded settings:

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

Restart `python main.py` after changing the effective environment. Do not use `FALL_BACKEND=disabled` as a substitute for a working classifier, and do not rely on cloud rollback for keys pinned in `.env` because environment values take precedence.

## 10. Definition of done

- The runtime explicitly supports raw legacy state dictionaries and structured GRU bundle version 1.
- `gru_v9` requires and validates the structured bundle used in the benchmark.
- The model is instantiated from recorded `hidden_size=128` and `mlp_size=64` rather than fixed defaults.
- Bundle feature settings and explicit runtime threshold are checked before camera open.
- Strict parameter loading and finite smoke inference pass for the exact 494,909-byte artifact.
- `legacy_gru` raw-checkpoint behavior and rollback remain intact.
- No unsafe pickle fallback, implicit download, model hash enforcement, silent config override, or backend fallback is introduced.
- Documentation no longer claims the selected artifact is a raw state dictionary.
- All tests and the actual Pi preflight pass.
- The device still starts with `python main.py` and the evaluation framework remains outside the main runtime.
- The exposed OTP credential has been rotated and is absent from committed files/documentation.
