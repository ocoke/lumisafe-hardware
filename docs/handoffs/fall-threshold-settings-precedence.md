# Handoff: Make `.settings` Authoritative for `FALL_THRESHOLD`

- **Prepared:** 2026-08-13
- **Repository baseline:** branch `v2`, commit `a3a2e3be67031aa4acb850addee9289cf5f07541`
- **Live entry point:** `python main.py`
- **Scope:** configuration precedence for `FALL_THRESHOLD` only
- **Required precedence:** `.settings` value, then process environment/`.env`, then default `0.5`
- **Requested effective value for the supplied device settings:** `0.5`

## 1. Required behavior

Change the runtime so the fall decision threshold is resolved in this order:

1. Use `.settings["FALL_THRESHOLD"]` when the file is readable and contains that key.
2. Otherwise use `FALL_THRESHOLD` from the process environment/`.env`.
3. Otherwise use the code default `0.5`.

This is an intentional exception to the repository’s existing environment-first `get_env()` behavior. Do not reverse precedence for pose settings, fall feature settings, model paths, backend selection, credentials, or preview settings as part of this task.

Given:

```json
{
  "POSE_USE_ROI": false,
  "POSE_ROI_CONF": 30,
  "POSE_ROI_DEPTH_MIN": 300,
  "POSE_ROI_DEPTH_MAX": 3000,
  "POSE_NO_ROTATE": true,
  "FALL_MODEL_HEATMAP_THRESH": 0.35,
  "FALL_THRESHOLD": 0.5
}
```

and an `.env` containing a different `FALL_THRESHOLD`, the effective fall threshold must be:

```text
value = 0.5
source = .settings
```

If `.settings` is missing, unreadable, malformed, or does not contain `FALL_THRESHOLD`, fall back to the environment/`.env`. If neither source supplies the key, use `0.5`.

Only the `FALL_THRESHOLD` key receives this rule. For example, `FALL_MODEL_HEATMAP_THRESH` continues to use the existing environment-first behavior. With `.env` value `0.30` and `.settings` value `0.35`, its effective value remains `0.30` unless a separate task changes global precedence.

## 2. Why two runtime changes are required

Changing configuration lookup alone is insufficient.

### 2.1 Current lookup selects `.env` first

`main.py::get_env()` currently starts with:

```python
value = os.getenv(name)
```

It reads `.settings` only when the environment value is absent/empty. Because `load_dotenv()` has already loaded `.env` into `os.environ`, an `.env` `FALL_THRESHOLD` always prevents the cloud-synchronized setting from taking effect.

Do not modify `get_env()` globally. Existing documentation and tests intentionally rely on environment-first behavior for other keys. Add a focused resolver for the fall threshold.

### 2.2 The GRU backend currently requires the checkpoint threshold

`src/detector/backend.py::GRUV9Backend` currently compares the runtime threshold with the checkpoint bundle’s `decision_threshold` and fails when they differ materially.

The evaluated GRU bundle records:

```text
checkpoint decision_threshold = 0.7727575898170471
```

The requested `.settings` value is:

```text
operational FALL_THRESHOLD = 0.5
```

Therefore, after settings-first lookup is added, model initialization will still fail unless the equality constraint is removed. The bundle threshold must remain benchmark/calibration metadata, while the operational threshold controls live alerting.

The model bundle must still validate its architecture, feature configuration, pose schema, strict state dictionary, and finite inference. This task changes threshold policy only; it does not weaken those model/feature checks.

## 3. Configuration contract

### 3.1 Resolution table

| `.settings` state | Environment/`.env` state | Effective value | Source |
|---|---|---:|---|
| contains valid `FALL_THRESHOLD: 0.5` | contains any value | `0.5` | `.settings` |
| readable but key absent | contains `0.7` | `0.7` | `environment/.env` |
| file absent | contains `0.7` | `0.7` | `environment/.env` |
| malformed/unreadable file | contains `0.7` | `0.7` after warning | `environment/.env` |
| key absent/file absent | key absent/empty | `0.5` | `default` |
| contains invalid threshold | any fallback | startup failure | `.settings` |

An invalid value in the authoritative `.settings` must not silently fall back to `.env`; doing so would make cloud configuration appear accepted while the device runs a different threshold.

### 3.2 Accepted values

Accept:

- JSON integers/floats such as `0`, `0.5`, and `1`;
- numeric strings such as `"0.5"` for compatibility with environment-shaped settings.

Reject:

- booleans (`true`/`false`), even though Python treats `bool` as an integer subtype;
- `null`, blank strings, arrays, objects, and non-numeric strings;
- NaN or positive/negative infinity;
- numbers outside inclusive range `[0,1]`.

The error must name `FALL_THRESHOLD`, the selected source, and the allowed range without dumping all settings or secrets.

### 3.3 Process environment and `.env`

`load_dotenv()` exposes `.env` through `os.getenv()`. If the real process environment already defines `FALL_THRESHOLD`, standard dotenv behavior leaves that process value in place. The resolver does not need to distinguish those two fallback sources; report them as `environment/.env`.

The user-visible precedence is therefore:

```text
.settings
  -> process environment / .env
  -> default 0.5
```

## 4. Implementation design

### 4.1 Add a typed resolution result

In `main.py`, add a small immutable value near the parsing helpers:

```python
@dataclass(frozen=True)
class ResolvedThreshold:
    value: float
    source: str
```

Import `dataclass` from `dataclasses`. This result makes precedence testable and allows startup logs/telemetry to distinguish a cloud-controlled threshold from an environment fallback.

### 4.2 Add strict parsing

Add a private helper:

```python
def _parse_fall_threshold(raw: object, *, source: str) -> float:
    if isinstance(raw, bool) or raw is None:
        raise ModelInitializationError(
            f"FALL_THRESHOLD from {source} must be a number in [0,1]"
        )
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ModelInitializationError(
            f"FALL_THRESHOLD from {source} must be a number in [0,1]"
        ) from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ModelInitializationError(
            f"FALL_THRESHOLD from {source} must be finite and in [0,1]"
        )
    return value
```

Import `math`. Do not reuse `parse_float()` for this setting because `parse_float()` silently substitutes a default, losing both source and invalid-authoritative-setting detection.

### 4.3 Add the targeted resolver

Add:

```python
def resolve_fall_threshold(default: float = 0.5) -> ResolvedThreshold:
    settings = load_local_settings()
    if "FALL_THRESHOLD" in settings:
        source = ".settings"
        raw = settings["FALL_THRESHOLD"]
    else:
        raw = os.getenv("FALL_THRESHOLD")
        if raw is None or raw == "":
            source = "default"
            raw = default
        else:
            source = "environment/.env"
    return ResolvedThreshold(
        value=_parse_fall_threshold(raw, source=source),
        source=source,
    )
```

Do not call `get_env("FALL_THRESHOLD")` inside this resolver because that would restore environment-first behavior.

`load_local_settings()` already returns `{}` and logs a warning for missing/malformed files, which naturally selects the fallback. Do not add a second JSON parser in `main.py`.

### 4.4 Use the resolved value in `run_pose_loop()`

Replace:

```python
fall_threshold = parse_float(get_env("FALL_THRESHOLD", default="0.5"), 0.5)
```

with:

```python
resolved_fall_threshold = resolve_fall_threshold(default=0.5)
fall_threshold = resolved_fall_threshold.value
fall_threshold_source = resolved_fall_threshold.source
```

Pass `fall_threshold` unchanged into `FallDetector`.

Log the result before or as part of fall-model initialization:

```text
Fall threshold resolved: value=0.500000 source=.settings
```

Do not log `.settings` contents.

### 4.5 Remove checkpoint-threshold equality

In `src/detector/backend.py::GRUV9Backend`:

- remove the `decision_threshold` constructor argument;
- remove parsing/validation of that runtime argument;
- remove `math.isclose(runtime_threshold, checkpoint.decision_threshold, ...)` and its mismatch exception;
- continue requiring a valid bundle-v1 `decision_threshold` field as metadata;
- continue requiring bundle v1, pose schema 9, native 24 samples at 8 Hz, strict model/feature compatibility, and finite smoke inference.

In `src/app/fall.py`, stop passing `decision_threshold=self.threshold` to `GRUV9Backend`.

`FallDetector` already validates its operational `threshold` is in `[0,1]` and uses it here:

```python
triggered = confidence >= self.threshold
```

That remains the only live decision threshold. The checkpoint threshold does not participate in alert decisions.

### 4.6 Keep benchmark threshold visible but separate

The checkpoint’s `0.7727575898170471` threshold explains the recorded benchmark metrics. Retain it on the normalized checkpoint descriptor and log it separately after loading:

```text
GRU checkpoint benchmark threshold: 0.772758
Operational fall threshold: 0.500000 source=.settings
```

Never label the operational `0.5` value “validation locked.” Conversely, never present the supplied TP/TN/FP/FN metrics—measured at `0.7727575898170471`—as the expected metrics at live threshold `0.5`. If performance evidence is needed for `0.5`, rerun the frozen replay with `0.5` without recalibrating on the test set.

### 4.7 Optional threshold source metadata

Prefer adding an optional `threshold_source: str = "runtime"` argument to `FallDetector` and include it in `FallDetectionResult.metadata`:

```python
metadata = {
    ...,
    "threshold": self.threshold,
    "threshold_source": self.threshold_source,
}
```

`main.py` passes `resolved_fall_threshold.source`. The default preserves existing tests/callers. This is useful for diagnosing cloud changes and confirming that preview/notification behavior is using the intended control source. It does not change the notification payload.

If source metadata is intentionally omitted to keep the service boundary smaller, startup logging and tests must still prove the source; do not omit both.

## 5. Cloud settings lifecycle

The existing startup order is compatible with this policy:

1. acquire/refresh device token;
2. fetch cloud settings;
3. store successful response in `.settings`;
4. call `run_pose_loop()`;
5. resolve `FALL_THRESHOLD` from the newly stored `.settings`;
6. initialize `FallDetector` and open the camera only after model validation.

During runtime, the cloud poll compares the remote response with `current_settings`. When changed, it stores `.settings` and returns from `run_pose_loop()`. The outer loop rebuilds the pose/fall runtime, and the resolver reads the new threshold. A valid cloud threshold change therefore takes effect on reconstruction without requiring a full OS/process restart.

Preserve these rules:

- threshold changes do not mutate an already-built detector in the middle of a fall window;
- model/camera resources close before reconstruction;
- a rebuilt detector starts with a fresh temporal buffer;
- invalid authoritative threshold fails clearly before the camera opens;
- cloud/network failure does not delete an existing `.settings` file;
- no model or settings file is downloaded implicitly by the classifier backend.

## 6. File-by-file modification map

| File | Change |
|---|---|
| `main.py` | Add strict parser, `ResolvedThreshold`, and settings-first resolver; replace `get_env()` use for `FALL_THRESHOLD`; log effective source/value |
| `src/detector/backend.py` | Remove runtime/checkpoint threshold equality and constructor argument; retain checkpoint threshold as validated metadata |
| `src/app/fall.py` | Stop passing threshold into `GRUV9Backend`; optionally accept/store `threshold_source` for result metadata |
| `tests/test_main_runtime.py` | Add precedence, fallback, invalid-value, and targeted-exception tests |
| `tests/test_gru_v9_backend.py` | Prove bundle threshold and operational threshold may differ; keep bundle/model compatibility tests |
| `tests/test_fall_window.py` | If source metadata is implemented, verify effective threshold/source in result metadata |
| `README.md` | Document `FALL_THRESHOLD` as the only settings-first exception and give the fallback order |
| `models/README.md` | Distinguish checkpoint benchmark threshold from operational settings threshold |
| `docs/deployment-model-swap.md` | Record effective value/source during Pi deployment rather than calling every threshold checkpoint-locked |

No changes are required to `requirements.txt`, model files, preview rendering, pose inference, notification payloads, evaluation dependencies, or the `python main.py` entry point.

## 7. Test plan

### 7.1 Resolver tests

Add these focused tests to `tests/test_main_runtime.py`:

1. `.settings` numeric `0.5` overrides environment `0.7727575898170471`.
2. `.settings` numeric string `"0.5"` is accepted and wins.
3. `.settings` exists without the key, so environment value is used.
4. `.settings` is missing, so environment value is used.
5. environment key is empty and settings key is absent, so default `0.5` is used.
6. both sources are absent, so default `0.5` is used.
7. process environment fallback wins over the same key loaded from `.env` according to normal dotenv semantics.
8. settings values `true`, `null`, `""`, `"abc"`, `NaN`, infinity, `-0.01`, and `1.01` fail with `ModelInitializationError` naming `.settings`.
9. invalid environment fallback fails and names `environment/.env`.
10. exact boundaries `0` and `1` are accepted.
11. existing generic test still proves environment precedes `.settings` for `SAMPLE_SETTING`.
12. explicit regression test proves `FALL_MODEL_HEATMAP_THRESH` still uses generic environment-first lookup.

Use `tmp_path`/`monkeypatch.chdir()` and `monkeypatch.setenv()`/`delenv()`; do not read the developer/device’s real `.settings` or `.env` in tests.

### 7.2 GRU threshold-independence tests

Using the realistic bundle-v1 fixture:

1. bundle threshold `0.7727575898170471` loads successfully while `FallDetector.threshold` is `0.5`;
2. `GRUV9Backend` no longer accepts/requires a runtime `decision_threshold` argument;
3. bundle threshold remains finite validated metadata;
4. a bundle threshold outside `[0,1]` still fails parsing;
5. classification score `0.50` triggers at operational threshold `0.5` regardless of bundle threshold;
6. classification score just below `0.5` does not trigger;
7. feature config mismatch still fails, proving only threshold equality was removed;
8. `legacy_gru` behavior is unchanged.

### 7.3 Runtime/cloud integration tests

Mock cloud settings, models, stream, and clocks:

1. initial fetched `.settings` threshold is resolved before `FallDetector` construction;
2. camera does not open if authoritative threshold is invalid;
3. startup log reports effective threshold/source and separate bundle benchmark threshold;
4. a cloud update from `0.5` to `0.6` stores settings, closes the loop resources, reconstructs the detector, and uses `0.6` with a fresh buffer;
5. a cloud response with the same settings does not rebuild;
6. cloud fetch failure retains the last stored valid threshold;
7. notification decisions use the reconstructed detector’s effective threshold;
8. no threshold change silently falls back to checkpoint metadata.

Run the complete suite:

```bash
python -m pytest -q
```

## 8. Raspberry Pi verification

With the supplied `.settings` and `.env`, launch from the repository root:

```bash
python main.py
```

Expected startup evidence:

```text
Fall threshold resolved: value=0.500000 source=.settings
GRU checkpoint benchmark threshold: 0.772758
Fall detector initialized: backend=gru_v9, 24 samples at 8 Hz, threshold=0.500000
```

Verify:

1. no checkpoint-threshold mismatch error occurs;
2. preview shows operational threshold `0.5`, not `0.7727575898170471`;
3. detection metadata/logs identify `.settings` as the source;
4. temporarily removing only `FALL_THRESHOLD` from `.settings` causes the configured environment/`.env` fallback to appear after reconstruction;
5. restoring `.settings` `FALL_THRESHOLD: 0.5` restores the authoritative value;
6. changing unrelated `.settings` keys does not alter threshold precedence;
7. `FALL_MODEL_HEATMAP_THRESH` remains the expected environment-first value and still matches the model feature contract;
8. camera, preview, notification cooldown, Ctrl+C, and cloud reconstruction continue working normally.

Changing the live threshold from the benchmark value may materially change sensitivity and false alerts. For a demo, rehearse both positive and hard-negative sequences at `0.5`. For production, run the frozen replay at `0.5` and record event recall, false alerts/device-hour, and detection latency before approval.

## 9. Rollback

Because `.settings` is authoritative for `FALL_THRESHOLD`, editing `.env` alone cannot roll back the live threshold while the settings key exists.

To change/rollback the operational threshold:

1. update `FALL_THRESHOLD` through the cloud settings source, or remove the key to intentionally use the environment fallback;
2. allow the runtime to store the new `.settings` and reconstruct, or restart `python main.py`;
3. verify the startup log’s value and source;
4. do not change model weights, feature gates, or backend merely to change a decision threshold.

To roll back the entire classifier, select `legacy_gru` and its recorded artifact/config. Its effective decision threshold still follows this same `.settings`-first `FALL_THRESHOLD` rule unless the key is removed.

## 10. Definition of done

- `.settings` `FALL_THRESHOLD` overrides process environment and `.env`.
- Missing/absent settings key falls back to environment/`.env`; missing both uses `0.5`.
- Invalid authoritative settings fail visibly before camera open.
- Other keys retain existing environment-first behavior.
- `GRUV9Backend` no longer requires operational threshold equality with checkpoint benchmark metadata.
- The bundle threshold remains validated and visible as benchmark metadata only.
- `FallDetector` makes decisions using the effective resolved threshold.
- Startup logs—and preferably detection metadata—identify threshold value and source.
- Cloud setting changes take effect on the existing controlled runtime reconstruction path.
- Unit, integration, full repository, and Raspberry Pi verification pass.
- `python main.py` remains the live entry point; no package conversion, model rewrite, new dependency, hash check, or evaluation import is introduced.
