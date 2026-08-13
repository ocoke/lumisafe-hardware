from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from src.app.fall import FallDetector
from src.detector.backend import FallWindow, GRUV9Backend, LegacyGRUBackend
from src.detector.detector import PoseGRUAttnClassifier, _load_gru_checkpoint


LOCKED_THRESHOLD = 0.7727575898170471


def write_state(path):
    """Write the historical raw checkpoint format used by legacy_gru."""
    torch.save(PoseGRUAttnClassifier(k=17, f=6, hid=128, mlp=128).state_dict(), path)


def bundle_payload(*, model: PoseGRUAttnClassifier | None = None) -> dict:
    model = model or PoseGRUAttnClassifier(k=17, f=6, hid=128, mlp=64, dropout=0.1)
    return {
        "format_version": 1,
        "model_state": model.state_dict(),
        "model_config": {
            "k": 17,
            "f": 6,
            "hidden_size": 128,
            "mlp_size": 64,
            "dropout": 0.1,
        },
        "feature_config": {
            "sequence_length": 24,
            "kp_conf_threshold": 0.3,
            "min_kps": 6,
            "ema": 0.0,
        },
        "decision_threshold": LOCKED_THRESHOLD,
        "estimator": {
            "name": "macchiato-v9-yolo26n-pose",
            "pose_schema_version": 9,
        },
        "training": {"opaque": "metadata is tolerated"},
    }


def write_bundle(path, payload: dict | None = None):
    torch.save(payload or bundle_payload(), path)


def make_window():
    timestamps = np.arange(24, dtype=np.float64) / 8.0
    xy = np.full((24, 17, 2), 120.0, dtype=np.float32)
    confidence = np.ones((24, 17), dtype=np.float32)
    boxes = np.tile(np.array([60, 30, 180, 210], dtype=np.float32), (24, 1))
    return FallWindow(
        epoch_timestamps=1000.0 + timestamps,
        monotonic_timestamps=timestamps,
        xy=xy,
        raw_xy=xy.copy(),
        kp_conf=confidence,
        present=np.ones(24, dtype=bool),
        bbox_xyxy=boxes,
    )


def test_legacy_gru_still_loads_raw_state_dictionary(tmp_path):
    model_path = tmp_path / "legacy_gru.pt"
    write_state(model_path)

    backend = LegacyGRUBackend(str(model_path), device="cpu")

    assert backend.classifier.checkpoint.kind == "raw_state_dict"
    assert backend.classifier.model.mlp[0].out_features == 128
    assert backend.score_window(make_window()) is not None


def test_gru_v9_strict_native_contract_and_finite_score(tmp_path, caplog):
    model_path = tmp_path / "gru_v9_local.pt"
    write_bundle(model_path)
    with caplog.at_level(logging.INFO, logger="src.detector.backend"):
        backend = GRUV9Backend(str(model_path), device="cpu")

    assert backend.backend_name == "gru_v9"
    assert backend.sequence_length == 24
    assert backend.sample_fps == 8.0
    assert backend.classifier.checkpoint.kind == "bundle_v1"
    assert backend.classifier.model.mlp[0].out_features == 64
    score = backend.score_window(make_window())
    assert score is not None
    assert np.isfinite(score.raw_score)
    assert 0.0 <= score.confidence <= 1.0
    assert "GRU checkpoint benchmark threshold: 0.772758" in caplog.text


def test_gru_v9_rejects_raw_state_dictionary(tmp_path):
    model_path = tmp_path / "legacy_gru.pt"
    write_state(model_path)

    with pytest.raises(ValueError, match="requires a structured GRU bundle v1"):
        GRUV9Backend(str(model_path), device="cpu")


@pytest.mark.parametrize(
    ("sequence_length", "sample_fps"), [(23, 8.0), (25, 8.0), (24, 7.0)]
)
def test_gru_v9_rejects_non_native_temporal_settings(tmp_path, sequence_length, sample_fps):
    with pytest.raises(ValueError, match="requires"):
        GRUV9Backend(
            str(tmp_path / "missing.pt"),
            sequence_length=sequence_length,
            sample_fps=sample_fps,
        )


@pytest.mark.parametrize(
    "field",
    ("model_state", "model_config", "feature_config", "decision_threshold", "estimator"),
)
def test_gru_v9_rejects_bundle_missing_required_field(tmp_path, field):
    model_path = tmp_path / "bad_bundle.pt"
    payload = bundle_payload()
    del payload[field]
    write_bundle(model_path, payload)

    with pytest.raises(ValueError, match="missing required field"):
        GRUV9Backend(str(model_path), device="cpu")


def test_gru_v9_rejects_unsupported_bundle_version(tmp_path):
    model_path = tmp_path / "version_two.pt"
    payload = bundle_payload()
    payload["format_version"] = 2
    write_bundle(model_path, payload)

    with pytest.raises(ValueError, match="format_version=2"):
        GRUV9Backend(str(model_path), device="cpu")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    (
        ("hidden_size", True, "integer"),
        ("mlp_size", 0, r"\[1, 4096\]"),
        ("dropout", 1.0, r"\[0.0, 1.0\)"),
    ),
)
def test_gru_v9_rejects_invalid_model_config(tmp_path, field, value, error):
    model_path = tmp_path / "bad_bundle.pt"
    payload = bundle_payload()
    payload["model_config"][field] = value
    write_bundle(model_path, payload)

    with pytest.raises(ValueError, match=error):
        GRUV9Backend(str(model_path), device="cpu")


def test_gru_v9_rejects_feature_mismatches_but_not_operational_threshold(tmp_path):
    model_path = tmp_path / "bundle.pt"
    write_bundle(model_path)

    with pytest.raises(ValueError, match="feature_config.min_kps=6.*runtime min_kps=8"):
        GRUV9Backend(
            str(model_path),
            device="cpu",
            min_keypoints=8,
        )
    backend = GRUV9Backend(str(model_path), device="cpu")
    assert backend.classifier.checkpoint.decision_threshold == LOCKED_THRESHOLD


def test_gru_v9_still_validates_the_bundle_benchmark_threshold(tmp_path):
    model_path = tmp_path / "invalid_threshold_bundle.pt"
    payload = bundle_payload()
    payload["decision_threshold"] = 1.01
    write_bundle(model_path, payload)

    with pytest.raises(ValueError, match=r"decision_threshold.*\[0.0, 1.0\]"):
        GRUV9Backend(str(model_path), device="cpu")


def test_gru_v9_does_not_accept_an_operational_threshold_argument(tmp_path):
    model_path = tmp_path / "bundle.pt"
    write_bundle(model_path)

    with pytest.raises(TypeError, match="decision_threshold"):
        GRUV9Backend(str(model_path), device="cpu", decision_threshold=0.5)


def test_gru_v9_rejects_wrong_pose_schema_and_architecture(tmp_path):
    schema_path = tmp_path / "wrong_schema.pt"
    payload = bundle_payload()
    payload["estimator"]["pose_schema_version"] = 8
    write_bundle(schema_path, payload)

    with pytest.raises(ValueError, match="pose_schema_version=9"):
        GRUV9Backend(str(schema_path), device="cpu")

    architecture_path = tmp_path / "wrong_architecture.pt"
    payload = bundle_payload(model=PoseGRUAttnClassifier(k=17, f=6, hid=128, mlp=128))
    write_bundle(architecture_path, payload)
    with pytest.raises(ValueError, match="format=bundle_v1.*mlp=64"):
        GRUV9Backend(str(architecture_path), device="cpu")


def test_checkpoint_loader_uses_restricted_cpu_loading(monkeypatch, tmp_path):
    model_path = tmp_path / "ignored.pt"
    calls = []
    state = PoseGRUAttnClassifier(k=17, f=6).state_dict()

    def fake_load(*args, **kwargs):
        calls.append((args, kwargs))
        return state

    monkeypatch.setattr("src.detector.detector.torch.load", fake_load)
    checkpoint = _load_gru_checkpoint(model_path)

    assert checkpoint.kind == "raw_state_dict"
    assert calls == [((model_path,), {"map_location": "cpu", "weights_only": True})]


def test_fall_detector_routes_gru_v9_and_exposes_readiness(tmp_path):
    model_path = tmp_path / "gru_v9_local.pt"
    write_bundle(model_path)
    detector = FallDetector(
        backend="gru_v9",
        model_path=str(model_path),
        model_device="cpu",
        sequence_length=24,
        target_fps=8.0,
        threshold=0.5,
    )
    assert detector.backend_name == "gru_v9"
    assert detector.threshold == 0.5
    assert detector.classifier is not None
    assert detector.classifier.classifier.checkpoint.decision_threshold == LOCKED_THRESHOLD
    assert detector.readiness_fraction == 0.0
    assert detector.buffered_span_seconds == 0.0


def test_unknown_bundle_metadata_is_ignored(tmp_path):
    model_path = tmp_path / "bundle_with_metadata.pt"
    payload = deepcopy(bundle_payload())
    payload["data"] = {"opaque_provenance": "not inspected"}
    write_bundle(model_path, payload)

    backend = GRUV9Backend(str(model_path), device="cpu")
    assert backend.classifier.checkpoint.estimator_name == "macchiato-v9-yolo26n-pose"


@pytest.mark.models
def test_local_gru_v9_bundle_preflight():
    """Exercise the ignored deployment artifact when it is present on a staging machine."""
    model_path = Path("models/fall/gru_v9_local.pt")
    if not model_path.is_file():
        pytest.skip("local gru_v9 staging artifact is not installed")

    backend = GRUV9Backend(str(model_path), device="cpu")
    checkpoint = backend.classifier.checkpoint
    assert checkpoint.kind == "bundle_v1"
    assert (checkpoint.k, checkpoint.feature_dim) == (17, 6)
    assert (checkpoint.hidden_size, checkpoint.mlp_size) == (128, 64)
    assert checkpoint.sequence_length == 24
    assert checkpoint.pose_schema_version == 9
    assert checkpoint.decision_threshold == LOCKED_THRESHOLD

    xy = np.zeros((24, 17, 2), dtype=np.float32)
    confidence = np.ones((24, 17), dtype=np.float32)
    present = np.ones((24,), dtype=np.float32)
    first_score = backend.classifier.score(xy, confidence, present)
    second_score = backend.classifier.score(xy, confidence, present)
    assert np.isfinite(first_score) and np.isfinite(second_score)
    assert np.isclose(first_score, second_score, rtol=1e-5, atol=1e-7)
