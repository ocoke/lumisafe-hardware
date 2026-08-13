"""Fall detection dataset, model, and runtime helpers."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


logger = logging.getLogger(__name__)


# ----------------------------- Visualization helpers ----------------------------- #

COCO17_EDGES = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
]


def draw_pose(
    img_240: np.ndarray,
    xy_240: np.ndarray,
    kp_conf: np.ndarray,
    heatmap_thresh: float = 0.30,
    draw_lines: bool = True,
) -> np.ndarray:
    """Overlay a COCO17 skeleton on a 240x240 RGB image."""
    H, W = img_240.shape[:2]
    K = xy_240.shape[0]
    if draw_lines:
        for a, b in COCO17_EDGES:
            if a < K and b < K:
                xa, ya = xy_240[a]
                xb, yb = xy_240[b]
                ca, cb = float(kp_conf[a]), float(kp_conf[b])
                if 0 <= xa < W and 0 <= ya < H and 0 <= xb < W and 0 <= yb < H:
                    if (ca + cb) * 0.5 >= heatmap_thresh:
                        cv2.line(img_240, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 255), 2)
    for i in range(K):
        x, y = xy_240[i]
        c = float(kp_conf[i])
        if 0 <= x < W and 0 <= y < H and c >= heatmap_thresh:
            cv2.circle(img_240, (int(x), int(y)), 4, (0, 255, 0), -1)
            cv2.circle(img_240, (int(x), int(y)), 6, (255, 255, 255), 1)
    return img_240


def draw_prob_bar(canvas: np.ndarray, prob: float, thr: float) -> np.ndarray:
    """Draw a simple probability bar with a threshold tick."""
    H, W = canvas.shape[:2]
    bar_y1 = H - 26
    bar_y2 = H - 10
    cv2.rectangle(canvas, (10, bar_y1), (W - 10, bar_y2), (80, 80, 80), 1)
    maxw = W - 20
    pw = int(max(0, min(maxw, prob * maxw)))
    cv2.rectangle(canvas, (10, bar_y1), (10 + pw, bar_y2), (60, 180, 60), -1)
    tx = 10 + int(max(0, min(maxw, thr * maxw)))
    cv2.line(canvas, (tx, bar_y1 - 4), (tx, bar_y2 + 4), (60, 180, 255), 2)
    return canvas


# ----------------------------- Metrics & calibration ----------------------------- #

@torch.no_grad()
def metrics_at_threshold(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    """Return accuracy/precision/recall/F1 at the provided probability threshold."""
    pred = (p >= t).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-8, (prec + rec))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1)


@torch.no_grad()
def find_best_threshold(loader: DataLoader, model: nn.Module, device: torch.device) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Sweeps thresholds from 0.05..0.95 to find the best F1 score."""
    model.eval()
    all_p, all_y = [], []
    for X, y, mask_t in loader:
        X = X.to(device).float()
        mask_t = mask_t.to(device).float()
        p = torch.sigmoid(model(X, mask_t=mask_t).squeeze(-1))
        all_p.append(p.cpu())
        all_y.append(y)
    all_p = torch.cat(all_p).numpy()
    all_y = torch.cat(all_y).numpy()

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        m = metrics_at_threshold(all_p, all_y, t)
        if m["f1"] > best_f1:
            best_f1, best_t = m["f1"], float(t)
    return best_t, best_f1, all_p, all_y


def build_split(ds: Dataset, train_frac: float = 0.8, seed: int = 2025) -> Tuple[List[int], List[int]]:
    """Split dataset into train/val indices while balancing labels."""
    items = ds.items  # type: ignore[attr-defined]
    labels_np = np.array([1 if y == 1 else 0 for _, y in items], dtype=np.int64)
    pos_idx = np.where(labels_np == 1)[0].tolist()
    neg_idx = np.where(labels_np == 0)[0].tolist()
    rng = np.random.RandomState(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    def take_split(idxs: Sequence[int], frac: float) -> Tuple[List[int], List[int]]:
        n = len(idxs)
        n_tr = int(round(n * frac))
        return idxs[:n_tr], idxs[n_tr:]

    pos_tr, pos_va = take_split(pos_idx, train_frac)
    neg_tr, neg_va = take_split(neg_idx, train_frac)
    train_indices = pos_tr + neg_tr
    val_indices = pos_va + neg_va
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


@torch.no_grad()
def predict_one_clip(model: nn.Module, device: torch.device, X: torch.Tensor, mask_t: torch.Tensor) -> float:
    """Return sigmoid probability for a single (1,T,K,F) sequence."""
    p = torch.sigmoid(model(X.to(device).float(), mask_t=mask_t.to(device).float()).squeeze(-1))
    return float(p.item())


# ----------------------------- Feature engineering ----------------------------- #

NUM_KEYPOINTS = 17
FEATURE_DIM = 6  # [x', y', vx, vy, conf, valid]

# COCO indices for readability
NOSE = 0
L_EYE = 1
R_EYE = 2
L_EAR = 3
R_EAR = 4
L_SHO = 5
R_SHO = 6
L_ELB = 7
R_ELB = 8
L_WRI = 9
R_WRI = 10
L_HIP = 11
R_HIP = 12
L_KNE = 13
R_KNE = 14
L_ANK = 15
R_ANK = 16


def _safe_center_scale(xy: np.ndarray, conf: np.ndarray, min_scale: float = 8.0) -> Tuple[np.ndarray, float]:
    """Pick a stable center/scale for normalization."""
    def mid(a: int, b: int) -> np.ndarray:
        return (xy[a] + xy[b]) * 0.5

    finite = np.isfinite(xy).all(axis=1)
    has_hips = finite[L_HIP] and finite[R_HIP] and conf[L_HIP] >= 0.15 and conf[R_HIP] >= 0.15
    has_shoulders = finite[L_SHO] and finite[R_SHO] and conf[L_SHO] >= 0.15 and conf[R_SHO] >= 0.15

    if has_hips:
        center = mid(L_HIP, R_HIP)
    elif has_shoulders:
        center = mid(L_SHO, R_SHO)
    else:
        v = (conf >= 0.15) & finite
        center = np.nanmedian(np.where(v[:, None], xy, np.nan), axis=0)
        if np.isnan(center).any():
            center = np.array([120.0, 120.0], dtype=np.float32)

    cands = []
    if has_shoulders:
        cands.append(np.linalg.norm(xy[L_SHO] - xy[R_SHO]))
    if has_hips:
        cands.append(np.linalg.norm(xy[L_HIP] - xy[R_HIP]))
    if has_hips and has_shoulders:
        cands.append(
            np.linalg.norm((xy[L_SHO] + xy[R_SHO]) * 0.5 - (xy[L_HIP] + xy[R_HIP]) * 0.5)
        )
    if cands:
        s = float(np.median(cands))
    else:
        d = np.linalg.norm(xy - center, axis=1)
        d = np.where(finite, d, np.nan)
        s = float(np.nanmedian(d))
    if not np.isfinite(s):
        s = 24.0
    s = max(min_scale, min(s, 200.0))
    return center.astype(np.float32), float(s)


def _build_features_xy(
    xy_t: np.ndarray,
    conf_t: np.ndarray,
    present_t: int,
    conf_thresh: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct per-frame features and validity mask."""
    feat = np.zeros((NUM_KEYPOINTS, FEATURE_DIM), dtype=np.float32)

    if present_t <= 0:
        vmask = np.zeros((NUM_KEYPOINTS,), dtype=bool)
        return feat, vmask

    finite = np.isfinite(xy_t).all(axis=1)
    vmask = (conf_t >= conf_thresh) & finite
    if not vmask.any():
        return feat, vmask

    cx, s = _safe_center_scale(xy_t, conf_t)
    xy_norm = (xy_t - cx[None, :]) / (s + 1e-6)
    xy_norm = np.nan_to_num(xy_norm, nan=0.0, posinf=0.0, neginf=0.0)

    w = (conf_t * vmask.astype(np.float32)).astype(np.float32)
    feat[:, 0:2] = xy_norm * w[:, None]
    feat[:, 4] = w
    feat[:, 5] = vmask.astype(np.float32)
    return feat, vmask


def build_sequence_features(
    xy_240: np.ndarray,
    kp_conf: np.ndarray,
    present: np.ndarray,
    ema: float = 0.0,
    conf_thresh: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (T,K,F) features + valid mask for each keypoint."""
    T = xy_240.shape[0]
    X = np.zeros((T, NUM_KEYPOINTS, FEATURE_DIM), dtype=np.float32)
    valid_t = np.zeros((T, NUM_KEYPOINTS), dtype=bool)

    xy_s = xy_240.copy()
    if 0.0 < ema < 1.0:
        for k in range(NUM_KEYPOINTS):
            prev = None
            for t in range(T):
                ok = (present[t] > 0) and (kp_conf[t, k] >= conf_thresh) and np.isfinite(xy_s[t, k]).all()
                if not ok:
                    prev = None
                    continue
                if prev is None:
                    prev = xy_s[t, k].copy()
                else:
                    xy_s[t, k] = ema * prev + (1.0 - ema) * xy_s[t, k]
                    prev = xy_s[t, k].copy()

    for t in range(T):
        feat, vmask = _build_features_xy(xy_s[t], kp_conf[t], int(present[t]), conf_thresh=conf_thresh)
        X[t] = feat
        valid_t[t] = vmask

    for t in range(1, T):
        dv = X[t, :, 0:2] - X[t - 1, :, 0:2]
        V = (valid_t[t] & valid_t[t - 1])[:, None]
        X[t, :, 2:4] = np.where(V, dv, 0.0)

    return X, valid_t


def _fix_length(arr: np.ndarray, T: int) -> np.ndarray:
    """Center-crop or pad an array along time dimension to length T."""
    t = arr.shape[0]
    if t == T:
        return arr
    if t > T:
        s = (t - T) // 2
        return arr[s : s + T]
    pad_shape = (T - t,) + arr.shape[1:]
    pad = np.zeros(pad_shape, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


# ----------------------------- Dataset ----------------------------- #

class PoseSequenceDataset(Dataset):
    """Loads pose `.pose.npz` files and converts them into model-ready tensors."""

    def __init__(
        self,
        root: str,
        T: int = 24,
        include_unsure: bool = False,
        min_kps: int = 6,
        ema: float = 0.0,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.T = T
        self.include_unsure = include_unsure
        self.min_kps = int(min_kps)
        self.ema = float(ema)

        self.items: List[Tuple[str, int]] = []
        for lbl, y in [("pos", 1), ("neg", 0), ("unsure", -1)]:
            d = self.root / lbl
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.pose.npz")):
                if y == -1 and not include_unsure:
                    continue
                self.items.append((str(f), y))
        if not self.items:
            raise RuntimeError(f"No .pose.npz files found under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def _frame_mask(self, kp_conf: np.ndarray, present: np.ndarray) -> np.ndarray:
        frame_ok = (kp_conf >= 0.30).sum(axis=1) >= self.min_kps
        frame_ok = frame_ok & (present > 0)
        return frame_ok.astype(np.float32)

    def __getitem__(self, idx: int):
        path, y = self.items[idx]
        Z = np.load(path)
        xy_240 = Z["xy_240"].astype(np.float32)
        kp_conf = Z["kp_conf"].astype(np.float32)
        present = Z["present"].astype(np.uint8)
        frame_conf = Z["frame_conf"].astype(np.float32) if "frame_conf" in Z.files else None
        valid_kps = Z["valid_kps"].astype(np.uint8) if "valid_kps" in Z.files else None

        if valid_kps is not None:
            frame_ok = (valid_kps >= self.min_kps) & (present > 0)
        else:
            frame_ok = (kp_conf >= 0.30).sum(axis=1) >= self.min_kps
            frame_ok = frame_ok & (present > 0)

        X, _ = build_sequence_features(xy_240, kp_conf, present, ema=self.ema, conf_thresh=0.30)

        if frame_conf is None:
            k_top = min(6, kp_conf.shape[1])
            topk = np.partition(kp_conf, -k_top, axis=1)[:, -k_top:]
            frame_conf = topk.mean(axis=1).astype(np.float32)
            frame_conf[present == 0] = 0.0

        frame_mask = frame_ok.astype(np.float32) * frame_conf.astype(np.float32)

        X = _fix_length(X, self.T)
        frame_mask = _fix_length(frame_mask, self.T)

        X_t = torch.from_numpy(X)
        y_t = torch.tensor(1 if y == 1 else 0, dtype=torch.long)
        mask_t = torch.from_numpy(frame_mask.astype(np.float32))
        return X_t, y_t, mask_t


# ----------------------------- Model ----------------------------- #

class PoseGRUAttnClassifier(nn.Module):
    """
    Frame encoder: flatten (K*F) -> MLP -> 128
    Temporal encoder: GRU(128 -> H)
    Mask-aware attention pooling over time -> logits
    """

    def __init__(self, k: int, f: int, hid: int = 128, mlp: int = 128, dropout: float = 0.10) -> None:
        super().__init__()
        self.kf = k * f
        self.mlp = nn.Sequential(
            nn.Linear(self.kf, mlp),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp, 128),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(input_size=128, hidden_size=hid, num_layers=1, batch_first=True)
        self.att = nn.Sequential(
            nn.Linear(hid, hid // 2),
            nn.Tanh(),
            nn.Linear(hid // 2, 1),
        )
        self.head = nn.Linear(hid, 1)

    def forward(self, X: torch.Tensor, mask_t: Optional[torch.Tensor] = None) -> torch.Tensor:  # type: ignore[override]
        """
        Parameters
        ----------
        X:
            Tensor shaped ``(B, T, K, F)``.
        mask_t:
            Optional ``(B, T)`` frame-level mask (1 keeps the frame).
        """

        B, T, K_, F_ = X.shape
        x = X.view(B, T, K_ * F_)
        x = self.mlp(x)
        h, _ = self.gru(x)

        if mask_t is not None:
            mask_t = mask_t.to(h.device).float()
            a = self.att(h).squeeze(-1)
            a = a.masked_fill(mask_t <= 0, -1e9)
            a = a + torch.log(torch.clamp(mask_t, min=1e-6))
            w = torch.softmax(a, dim=1)

            all_zero = (mask_t.sum(dim=1, keepdim=True) <= 0)
            if all_zero.any():
                w_fallback = torch.softmax(self.att(h).squeeze(-1), dim=1)
                w = torch.where(all_zero, w_fallback, w)

            pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        else:
            pooled = h.mean(dim=1)

        logit = self.head(pooled).squeeze(-1)
        return logit


# ----------------------------- Runtime inference ----------------------------- #

_GRU_LEGACY_HIDDEN_SIZE = 128
_GRU_LEGACY_MLP_SIZE = 128
_GRU_MAX_ARCHITECTURE_SIZE = 4096


@dataclass(frozen=True)
class _GRUCheckpoint:
    """Normalized metadata for supported GRU checkpoint formats."""

    state_dict: Mapping[str, torch.Tensor]
    kind: str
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


def _is_raw_state_dict(value: object) -> bool:
    """Return whether *value* is the legacy all-tensor state-dictionary format."""
    return (
        isinstance(value, Mapping)
        and bool(value)
        and all(isinstance(key, str) and isinstance(tensor, torch.Tensor) for key, tensor in value.items())
    )


def _require_mapping(value: object, field: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"GRU bundle field {field!r} must be a mapping")
    return value


def _require_int(value: object, field: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"GRU bundle field {field!r} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"GRU bundle field {field!r} must be {bounds}; received {value!r}")
    return value


def _require_float(
    value: object,
    field: str,
    *,
    minimum: float,
    maximum: float,
    include_maximum: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"GRU bundle field {field!r} must be a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"GRU bundle field {field!r} must be finite")
    valid_maximum = converted <= maximum if include_maximum else converted < maximum
    if converted < minimum or not valid_maximum:
        right_bracket = "]" if include_maximum else ")"
        raise ValueError(
            f"GRU bundle field {field!r} must be in [{minimum}, {maximum}{right_bracket}; "
            f"received {converted!r}"
        )
    return converted


def _parse_gru_bundle_v1(bundle: Mapping[object, object]) -> _GRUCheckpoint:
    required_fields = (
        "format_version",
        "model_state",
        "model_config",
        "feature_config",
        "decision_threshold",
        "estimator",
    )
    for field in required_fields:
        if field not in bundle:
            raise ValueError(f"GRU bundle v1 is missing required field {field!r}")

    format_version = _require_int(bundle["format_version"], "format_version", minimum=1)
    if format_version != 1:
        raise ValueError(f"unsupported GRU bundle format_version={format_version!r}; expected 1")

    model_state = _require_mapping(bundle["model_state"], "model_state")
    if not _is_raw_state_dict(model_state):
        raise ValueError(
            "GRU bundle field 'model_state' must be a non-empty mapping of string keys to tensors"
        )
    model_config = _require_mapping(bundle["model_config"], "model_config")
    feature_config = _require_mapping(bundle["feature_config"], "feature_config")
    estimator = _require_mapping(bundle["estimator"], "estimator")

    def required(mapping: Mapping[object, object], field: str, parent: str) -> object:
        if field not in mapping:
            raise ValueError(f"GRU bundle v1 is missing required field {parent}.{field}")
        return mapping[field]

    k = _require_int(required(model_config, "k", "model_config"), "model_config.k", minimum=1)
    feature_dim = _require_int(
        required(model_config, "f", "model_config"), "model_config.f", minimum=1
    )
    if k != NUM_KEYPOINTS:
        raise ValueError(f"GRU bundle model_config.k must be {NUM_KEYPOINTS}; received {k}")
    if feature_dim != FEATURE_DIM:
        raise ValueError(
            f"GRU bundle model_config.f must be {FEATURE_DIM}; received {feature_dim}"
        )
    hidden_size = _require_int(
        required(model_config, "hidden_size", "model_config"),
        "model_config.hidden_size",
        minimum=1,
        maximum=_GRU_MAX_ARCHITECTURE_SIZE,
    )
    mlp_size = _require_int(
        required(model_config, "mlp_size", "model_config"),
        "model_config.mlp_size",
        minimum=1,
        maximum=_GRU_MAX_ARCHITECTURE_SIZE,
    )
    dropout = _require_float(
        required(model_config, "dropout", "model_config"),
        "model_config.dropout",
        minimum=0.0,
        maximum=1.0,
        include_maximum=False,
    )

    sequence_length = _require_int(
        required(feature_config, "sequence_length", "feature_config"),
        "feature_config.sequence_length",
        minimum=1,
    )
    kp_conf_threshold = _require_float(
        required(feature_config, "kp_conf_threshold", "feature_config"),
        "feature_config.kp_conf_threshold",
        minimum=0.0,
        maximum=1.0,
    )
    min_kps = _require_int(
        required(feature_config, "min_kps", "feature_config"),
        "feature_config.min_kps",
        minimum=0,
        maximum=NUM_KEYPOINTS,
    )
    ema = _require_float(
        required(feature_config, "ema", "feature_config"),
        "feature_config.ema",
        minimum=0.0,
        maximum=1.0,
    )
    decision_threshold = _require_float(
        bundle["decision_threshold"], "decision_threshold", minimum=0.0, maximum=1.0
    )
    pose_schema_version = _require_int(
        required(estimator, "pose_schema_version", "estimator"),
        "estimator.pose_schema_version",
        minimum=1,
    )
    estimator_name = estimator.get("name")
    if estimator_name is not None and not isinstance(estimator_name, str):
        raise ValueError("GRU bundle field 'estimator.name' must be a string when present")

    return _GRUCheckpoint(
        state_dict=model_state,
        kind="bundle_v1",
        format_version=format_version,
        k=k,
        feature_dim=feature_dim,
        hidden_size=hidden_size,
        mlp_size=mlp_size,
        dropout=dropout,
        sequence_length=sequence_length,
        kp_conf_threshold=kp_conf_threshold,
        min_kps=min_kps,
        ema=ema,
        decision_threshold=decision_threshold,
        estimator_name=estimator_name,
        pose_schema_version=pose_schema_version,
    )


def _load_gru_checkpoint(path: Path, *, legacy_dropout: float = 0.10) -> _GRUCheckpoint:
    """Load a raw legacy state dictionary or validated version-1 GRU bundle safely."""
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            "Unable to load GRU checkpoint with PyTorch's restricted weights-only loader; "
            "use a trusted raw state_dict or bundle v1 compatible with weights_only=True"
        ) from exc

    if _is_raw_state_dict(loaded):
        return _GRUCheckpoint(
            state_dict=loaded,
            kind="raw_state_dict",
            format_version=None,
            k=NUM_KEYPOINTS,
            feature_dim=FEATURE_DIM,
            hidden_size=_GRU_LEGACY_HIDDEN_SIZE,
            mlp_size=_GRU_LEGACY_MLP_SIZE,
            dropout=float(legacy_dropout),
            sequence_length=None,
            kp_conf_threshold=None,
            min_kps=None,
            ema=None,
            decision_threshold=None,
            estimator_name=None,
            pose_schema_version=None,
        )
    bundle_markers = {
        "format_version",
        "model_state",
        "model_config",
        "feature_config",
        "decision_threshold",
        "estimator",
    }
    if isinstance(loaded, Mapping) and any(field in loaded for field in bundle_markers):
        return _parse_gru_bundle_v1(loaded)
    raise ValueError("unsupported GRU checkpoint: expected raw state_dict or bundle v1")


def _validate_runtime_feature_contract(
    checkpoint: _GRUCheckpoint,
    *,
    sequence_length: int,
    heatmap_threshold: float,
    min_kps: int,
    feature_ema: float,
) -> None:
    """Reject preprocessing differences from a versioned bundle's recorded contract."""
    if checkpoint.kind != "bundle_v1":
        return

    comparisons = (
        ("sequence_length", checkpoint.sequence_length, sequence_length, False),
        ("kp_conf_threshold", checkpoint.kp_conf_threshold, heatmap_threshold, True),
        ("min_kps", checkpoint.min_kps, min_kps, False),
        ("ema", checkpoint.ema, feature_ema, True),
    )
    for field, bundle_value, runtime_value, is_float in comparisons:
        if is_float:
            matches = math.isclose(
                float(bundle_value), float(runtime_value), rel_tol=0.0, abs_tol=1e-6
            )
        else:
            matches = bundle_value == runtime_value
        if not matches:
            raise ValueError(
                f"GRU bundle feature_config.{field}={bundle_value!r} conflicts with "
                f"runtime {field}={runtime_value!r}"
            )


class PoseFallClassifier:
    """Loads a GRU fall model checkpoint and scores incoming pose sequences."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "auto",
        min_kps: int = 6,
        heatmap_threshold: float = 0.30,
        feature_ema: float = 0.0,
        sequence_length: int = 24,
        dropout: float = 0.10,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Fall detector weights not found: {self.model_path}")

        if device == "auto":
            if torch.backends.mps.is_available():
                torch_device = torch.device("mps")
            elif torch.cuda.is_available():
                torch_device = torch.device("cuda")
            else:
                torch_device = torch.device("cpu")
        else:
            torch_device = torch.device(device)

        self.device = torch_device
        self.min_kps = int(min_kps)
        self.heatmap_threshold = float(heatmap_threshold)
        self.feature_ema = float(feature_ema)
        self.sequence_length = max(1, int(sequence_length))

        self.checkpoint = _load_gru_checkpoint(self.model_path, legacy_dropout=dropout)
        _validate_runtime_feature_contract(
            self.checkpoint,
            sequence_length=self.sequence_length,
            heatmap_threshold=self.heatmap_threshold,
            min_kps=self.min_kps,
            feature_ema=self.feature_ema,
        )
        self.model = PoseGRUAttnClassifier(
            k=self.checkpoint.k,
            f=self.checkpoint.feature_dim,
            hid=self.checkpoint.hidden_size,
            mlp=self.checkpoint.mlp_size,
            dropout=self.checkpoint.dropout,
        ).to(self.device)
        try:
            self.model.load_state_dict(self.checkpoint.state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                "GRU checkpoint strict load failed "
                f"(format={self.checkpoint.kind}, k={self.checkpoint.k}, "
                f"f={self.checkpoint.feature_dim}, hidden={self.checkpoint.hidden_size}, "
                f"mlp={self.checkpoint.mlp_size}): {exc}"
            ) from exc
        self.model.eval()

    def _frame_mask(self, kp_conf: np.ndarray, present: np.ndarray) -> np.ndarray:
        frame_ok = (kp_conf >= self.heatmap_threshold).sum(axis=1) >= self.min_kps
        frame_ok = frame_ok & (present > 0)
        k_top = min(6, kp_conf.shape[1])
        topk = np.partition(kp_conf, -k_top, axis=1)[:, -k_top:]
        frame_conf = topk.mean(axis=1).astype(np.float32)
        frame_conf[present == 0] = 0.0
        return frame_ok.astype(np.float32) * frame_conf.astype(np.float32)

    def _prep_sequence(
        self,
        xy_240: np.ndarray,
        kp_conf: np.ndarray,
        present: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X, _ = build_sequence_features(xy_240, kp_conf, present, ema=self.feature_ema, conf_thresh=self.heatmap_threshold)
        mask_t = self._frame_mask(kp_conf, present)
        X = _fix_length(X, self.sequence_length)
        mask_t = _fix_length(mask_t, self.sequence_length)
        return X, mask_t

    @torch.no_grad()
    def score(self, xy_240: np.ndarray, kp_conf: Optional[np.ndarray], present: Optional[np.ndarray]) -> float:
        """Return fall probability for a sequence of keypoints."""
        if xy_240.ndim != 3 or xy_240.shape[1] != NUM_KEYPOINTS or xy_240.shape[2] != 2:
            raise ValueError(f"Expected (T,17,2) xy array, got {xy_240.shape}")

        T = xy_240.shape[0]
        if kp_conf is None:
            kp_conf = np.ones((T, NUM_KEYPOINTS), dtype=np.float32)
        if present is None:
            present = np.ones((T,), dtype=np.float32)

        xy = xy_240.astype(np.float32)
        kc = kp_conf.astype(np.float32)
        pr = present.astype(np.float32)

        X, mask_t = self._prep_sequence(xy, kc, pr)
        X_t = torch.from_numpy(X).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(mask_t).unsqueeze(0).to(self.device)
        logits = self.model(X_t, mask_t=mask)
        prob = torch.sigmoid(logits).item()
        return float(prob)

    @torch.no_grad()
    def predict(
        self,
        xy_240: np.ndarray,
        kp_conf: Optional[np.ndarray],
        present: Optional[np.ndarray],
        threshold: float,
    ) -> Tuple[bool, float]:
        """Return (triggered, probability) for a provided threshold."""
        prob = self.score(xy_240, kp_conf, present)
        logger.debug("Fall confidence %.4f (threshold %.4f)", prob, threshold)
        return prob >= threshold, prob


__all__ = [
    "COCO17_EDGES",
    "PoseGRUAttnClassifier",
    "PoseSequenceDataset",
    "PoseFallClassifier",
    "draw_pose",
    "draw_prob_bar",
    "metrics_at_threshold",
    "find_best_threshold",
    "build_split",
    "predict_one_clip",
    "build_sequence_features",
]
