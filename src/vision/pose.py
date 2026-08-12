"""Pose estimation pipeline for the Arducam ToF camera."""
from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.vision.types import PoseResult

try:  # pragma: no cover - hardware import
    import ArducamDepthCamera as ac
except ImportError:  # pragma: no cover - handled at runtime
    ac = None


logger = logging.getLogger(__name__)


# ----------------------------- Utility functions -----------------------------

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

STABLE_JOINTS = {0, 5, 6, 11, 12}
SCALE_BONES = [(5, 6), (11, 12), (5, 11), (6, 12)]
BONE_RATIO_MIN = 0.15
BONE_RATIO_MAX = 3.0
BONE_RATIO_EMA = 0.05
CONF_HI = 350.0


def normalize_conf_for_model(conf_01: np.ndarray, conf_hi: float = CONF_HI) -> np.ndarray:
    """Convert 0..1 conf to log1p-normalized scale for the model."""
    conf_raw = np.clip(conf_01 * 255.0, 0.0, conf_hi)
    return np.log1p(conf_raw) / np.log1p(conf_hi)


def pad_to_square(depth: np.ndarray, conf: np.ndarray, out_hw: Tuple[int, int] = (240, 240)) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Pad depth/conf arrays to a square tensor."""
    height, width = depth.shape
    out_h, out_w = out_hw
    pad_left = (out_w - width) // 2
    pad_right = out_w - width - pad_left
    pad_top = (out_h - height) // 2
    pad_bottom = out_h - height - pad_top

    depth_padded = np.pad(depth, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    conf_padded = np.pad(conf, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    return depth_padded, conf_padded, (pad_left, pad_top, pad_right, pad_bottom)


def apply_joint_legality(
    xy: np.ndarray,
    kc: np.ndarray,
    conf_gate: float,
    heatmap_thresh: float,
    bone_ratio_ref: np.ndarray,
    frame_size: float = 240.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounds/finite/conf + bone-length consistency check. Invalid joints -> NaN + zero conf."""
    xy_out = xy.copy()
    kc_out = kc.copy()
    k_count = xy_out.shape[0]

    finite = np.isfinite(xy_out).all(axis=1)
    in_bounds = (
        (xy_out[:, 0] >= 0.0) & (xy_out[:, 0] <= frame_size - 1.0) &
        (xy_out[:, 1] >= 0.0) & (xy_out[:, 1] <= frame_size - 1.0)
    )
    conf_ok = kc_out >= float(conf_gate)
    valid = finite & in_bounds & conf_ok

    xy_out[~valid] = np.nan
    kc_out[~valid] = 0.0

    xy_norm = xy_out / float(frame_size)
    scale_vals = []
    for a, b in SCALE_BONES:
        if a < k_count and b < k_count and valid[a] and valid[b]:
            scale_vals.append(np.linalg.norm(xy_norm[a] - xy_norm[b]))
    if not scale_vals:
        for a, b in COCO17_EDGES:
            if a < k_count and b < k_count and valid[a] and valid[b]:
                scale_vals.append(np.linalg.norm(xy_norm[a] - xy_norm[b]))
    scale = float(np.median(scale_vals)) if scale_vals else 0.0

    invalid = np.zeros(k_count, dtype=bool)
    if scale > 1e-6:
        for i, (a, b) in enumerate(COCO17_EDGES):
            if a >= k_count or b >= k_count:
                continue
            if not (valid[a] and valid[b]):
                continue
            length = np.linalg.norm(xy_norm[a] - xy_norm[b])
            ratio = length / scale
            ref = bone_ratio_ref[i]
            if np.isfinite(ref):
                if ratio < ref * BONE_RATIO_MIN or ratio > ref * BONE_RATIO_MAX:
                    invalid[a] = True
                    invalid[b] = True

        if invalid.any():
            xy_out[invalid] = np.nan
            kc_out[invalid] = 0.0
            valid[invalid] = False

        ref_conf = max(conf_gate, heatmap_thresh)
        for i, (a, b) in enumerate(COCO17_EDGES):
            if a >= k_count or b >= k_count:
                continue
            if not (valid[a] and valid[b]):
                continue
            if kc_out[a] < ref_conf or kc_out[b] < ref_conf:
                continue
            length = np.linalg.norm(xy_norm[a] - xy_norm[b])
            ratio = length / scale
            if not np.isfinite(bone_ratio_ref[i]):
                bone_ratio_ref[i] = ratio
            else:
                bone_ratio_ref[i] = (1.0 - BONE_RATIO_EMA) * bone_ratio_ref[i] + BONE_RATIO_EMA * ratio

    return xy_out, kc_out, bone_ratio_ref


def reject_jumps(
    prev_xy: np.ndarray,
    cur_xy: np.ndarray,
    cur_conf: np.ndarray,
    conf_thresh: float,
    base_step_stable: float = 0.10,
    base_step_other: float = 0.18,
    global_gain: float = 1.5,
) -> np.ndarray:
    """If a joint teleports too far in one frame, keep the previous value."""
    out = cur_xy.copy()

    prev_ok = np.isfinite(prev_xy).all(axis=1)
    cur_ok = np.isfinite(cur_xy).all(axis=1) & (cur_conf >= conf_thresh)
    d = np.linalg.norm(cur_xy - prev_xy, axis=1)

    stable_mask = np.zeros(cur_xy.shape[0], dtype=bool)
    for k in STABLE_JOINTS:
        if k < stable_mask.size:
            stable_mask[k] = True
    stable_ok = stable_mask & prev_ok & cur_ok
    global_d = 0.0
    if stable_ok.sum() >= 2:
        prev_center = prev_xy[stable_ok].mean(axis=0)
        cur_center = cur_xy[stable_ok].mean(axis=0)
        global_d = float(np.linalg.norm(cur_center - prev_center))

    for k in range(cur_xy.shape[0]):
        if not (prev_ok[k] and cur_ok[k]):
            continue
        step0 = base_step_stable if k in STABLE_JOINTS else base_step_other
        c = float(np.clip(cur_conf[k], 0.0, 1.0))
        step = step0 * (0.35 + 0.65 * c) + (global_gain * global_d)
        if d[k] > step:
            out[k] = prev_xy[k]
    return out


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0, dt: float = 1 / 30) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.dt = float(dt)
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None

    def step(self, x: np.ndarray) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x

        dx = (x - self.x_prev) / self.dt
        a_d = _alpha(self.d_cutoff, self.dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = _alpha(cutoff, self.dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def build_person_mask(
    depth_raw: np.ndarray,
    conf_raw: np.ndarray,
    out_hw: Tuple[int, int] = (240, 240),
    conf_thr: int = 30,
    depth_min: int = 300,
    depth_max: int = 3000,
    close_iter: int = 1,
    dilate_iter: int = 0,
    kernel_size: int = 5,
) -> Tuple[np.ndarray, int]:
    """Build a binary ROI/person mask at the model resolution."""
    mask = (conf_raw >= conf_thr) & (depth_raw >= depth_min) & (depth_raw <= depth_max)
    mask = mask.astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, kernel_size), max(1, kernel_size)))
    if close_iter:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if dilate_iter:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iter)

    mask_padded, _, _ = pad_to_square(mask, mask, out_hw)
    area = int((mask_padded > 0).sum())
    mask_float = (mask_padded > 0).astype(np.float32)
    return mask_float, area


def apply_roi_mask_to_logits(logits: torch.Tensor, mask_01: Optional[np.ndarray]) -> torch.Tensor:
    """Apply ROI mask to logits before decoding keypoints."""
    if mask_01 is None:
        return logits
    mask_tensor = torch.from_numpy(mask_01).to(logits.device, dtype=torch.bool)
    mask_tensor = mask_tensor.view(1, 1, *mask_tensor.shape).expand_as(logits)
    masked = logits.clone()
    masked = masked.masked_fill(~mask_tensor, -1e4)
    return masked


def argmax_2d(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x, y, peak_prob) from logits via argmax."""
    _, keypoints, height, width = logits.shape
    flat = logits.view(1, keypoints, -1)
    idx = flat.argmax(dim=-1)
    xs = (idx % width).float().squeeze(0)
    ys = (idx // width).float().squeeze(0)
    sigmoid = torch.sigmoid(logits).view(1, keypoints, -1)
    peak = torch.gather(sigmoid, 2, idx.unsqueeze(-1)).squeeze(0).squeeze(-1)
    return xs, ys, peak


def soft_argmax_2d(logits: torch.Tensor, beta: float = 2.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft-argmax over the heatmap."""
    _, keypoints, height, width = logits.shape
    flat = (logits * beta).view(1, keypoints, -1)
    softmax = torch.softmax(flat, dim=-1)

    ys = torch.arange(height, device=logits.device, dtype=torch.float32).view(1, 1, height, 1).expand(1, keypoints, height, width).reshape(1, keypoints, -1)
    xs = torch.arange(width, device=logits.device, dtype=torch.float32).view(1, 1, 1, width).expand(1, keypoints, height, width).reshape(1, keypoints, -1)

    expected_x = (softmax * xs).sum(dim=-1).squeeze(0)
    expected_y = (softmax * ys).sum(dim=-1).squeeze(0)
    peak_prob, _ = softmax.max(dim=-1)
    return expected_x, expected_y, peak_prob.squeeze(0)


# ----------------------------- Model definition -----------------------------

from math import ceil
import torch.nn as nn


def make_divisible(value: float, divisor: int = 8) -> int:
    return int(ceil(value / divisor) * divisor)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, act: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.act(self.bn(self.conv(x)))


class DWSeparable(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, s: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, s, 1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.use_residual = s == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        y = self.act(self.bn1(self.dw(x)))
        y = self.act(self.bn2(self.pw(y)))
        if self.use_residual:
            y = x + y
        return y


class DownDS(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        mid = max(in_ch, out_ch)
        self.block = nn.Sequential(
            DWSeparable(in_ch, mid, s=2),
            DWSeparable(mid, out_ch, s=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.block(x)


class UpLite(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.reduce = ConvBNReLU(in_ch, out_ch, k=1, s=1, p=0)
        self.refine = DWSeparable(out_ch + skip_ch, out_ch, s=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reduce(x)
        diff_h = skip.shape[2] - x.shape[2]
        diff_w = skip.shape[3] - x.shape[3]
        if diff_h or diff_w:
            x = F.pad(x, (0, diff_w, 0, diff_h))
        x = torch.cat([skip, x], dim=1)
        return self.refine(x)


class EdgePoseUNetV2(nn.Module):
    def __init__(self, in_ch: int = 3, n_kpts: int = 17, width_mult: float = 1.15) -> None:
        super().__init__()
        c1 = make_divisible(24 * width_mult)
        c2 = make_divisible(48 * width_mult)
        c3 = make_divisible(96 * width_mult)
        c4 = make_divisible(192 * width_mult)

        self.stem = ConvBNReLU(in_ch, c1, k=3, s=2, p=1)
        self.e1 = DWSeparable(c1, c1, s=1)
        self.d1 = DownDS(c1, c2)
        self.e2 = DWSeparable(c2, c2, s=1)
        self.d2 = DownDS(c2, c3)
        self.e3 = DWSeparable(c3, c3, s=1)
        self.d3 = DownDS(c3, c4)
        self.e4 = DWSeparable(c4, c4, s=1)

        self.up1 = UpLite(c4, c3, c3)
        self.up2 = UpLite(c3, c2, c2)
        self.up3 = UpLite(c2, c1, c1)
        self.up4x2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(c1, c1, k=1, s=1, p=0),
        )

        self.head = nn.Conv2d(c1, n_kpts, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x1 = self.stem(x)
        x1 = self.e1(x1)
        x2 = self.d1(x1)
        x2 = self.e2(x2)
        x3 = self.d2(x2)
        x3 = self.e3(x3)
        x4 = self.d3(x3)
        x4 = self.e4(x4)

        y3 = self.up1(x4, x3)
        y2 = self.up2(y3, x2)
        y1 = self.up3(y2, x1)
        y0 = self.up4x2(y1)

        return self.head(y0)


# ----------------------------- Runtime classes -----------------------------

class LegacyPoseEstimator:
    """High-level helper for running the EdgePoseUNetV2 model."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "auto",
        width_mult: float = 1.15,
        range_mm: float = 4000.0,
        use_softmax: bool = False,
        confidence_threshold: float = 0.3,
        min_keypoints: int = 6,
        use_roi: bool = True,
        roi_confidence: int = 30,
        roi_depth_min: int = 300,
        roi_depth_max: int = 3000,
        roi_kernel: int = 5,
        roi_close: int = 1,
        roi_dilate: int = 0,
        roi_min_area: int = 200,
        threads: Optional[int] = None,
        med_window: int = 1,
        ema: float = 0.0,
        fps_hint: float = 8.0,
    ) -> None:
        if device == "auto":
            torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            torch_device = torch.device(device)
        self.device = torch_device
        self.range_mm = range_mm
        self.use_softmax = use_softmax
        self.confidence_threshold = confidence_threshold
        self.min_keypoints = min_keypoints
        self.use_roi = use_roi
        self.roi_confidence = roi_confidence
        self.roi_depth_min = roi_depth_min
        self.roi_depth_max = roi_depth_max
        self.roi_kernel = roi_kernel
        self.roi_close = roi_close
        self.roi_dilate = roi_dilate
        self.roi_min_area = roi_min_area
        self.med_window = max(1, int(med_window))
        self.ema = float(max(0.0, min(ema, 0.999)))
        self.fps_hint = float(max(1.0, fps_hint))
        self._med_buffer: Deque[np.ndarray] = deque(maxlen=self.med_window)
        self._ema_prev: Optional[np.ndarray] = None
        self._prev_xy_norm: Optional[np.ndarray] = None
        self._bone_ratio_ref = np.full((len(COCO17_EDGES),), np.nan, dtype=np.float32)
        dt = 1.0 / self.fps_hint
        self._filters = [
            OneEuro(min_cutoff=1.4, beta=0.8, d_cutoff=1.0, dt=dt) if k in STABLE_JOINTS
            else OneEuro(min_cutoff=2.2, beta=1.4, d_cutoff=1.0, dt=dt)
            for k in range(17)
        ]

        if threads and threads > 0:
            try:
                torch.set_num_threads(threads)
            except RuntimeError:
                pass

        self.model: Optional[torch.nn.Module] = None
        self._model_ready = False
        self._warned_unavailable = False

        if not os.path.isfile(model_path):
            logger.warning("Pose model weights not found: %s", model_path)
            return

        try:
            self.model = EdgePoseUNetV2(in_ch=3, n_kpts=17, width_mult=width_mult).to(self.device)
            state = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state)
            self.model.eval()
            self.model = self.model.to(memory_format=torch.channels_last)

            with torch.inference_mode():
                dummy = torch.zeros(1, 3, 240, 240, dtype=torch.float32, device=self.device).contiguous(memory_format=torch.channels_last)
                _ = self.model(dummy)
        except Exception as exc:  # pragma: no cover - depends on filesystem/torch
            logger.warning("Failed to initialize pose model: %s", exc)
            self.model = None
            return

        self._model_ready = True

    def process(
        self,
        depth: np.ndarray,
        confidence: np.ndarray,
        *,
        timestamp: Optional[float] = None,
        monotonic_timestamp: Optional[float] = None,
    ) -> Optional[PoseResult]:
        epoch = time.time() if timestamp is None else float(timestamp)
        monotonic = time.monotonic() if monotonic_timestamp is None else float(monotonic_timestamp)
        if depth is None or confidence is None:
            return None

        if not self._model_ready or self.model is None:
            if not self._warned_unavailable:
                logger.warning("Pose estimator is not ready; skipping frame processing.")
                self._warned_unavailable = True
            return None

        depth_norm = np.clip(depth / self.range_mm, 0, 1).astype(np.float32)
        conf_norm = np.clip(confidence / 255.0, 0, 1).astype(np.float32)
        conf_log = normalize_conf_for_model(conf_norm)
        depth_padded, conf_padded, _ = pad_to_square(depth_norm, conf_log, (240, 240))
        depth_conf = depth_padded * conf_padded
        tensor = torch.from_numpy(np.stack([depth_padded, conf_padded, depth_conf], axis=0)).unsqueeze(0).to(self.device)
        tensor = tensor.contiguous(memory_format=torch.channels_last)

        roi_mask_01: Optional[np.ndarray] = None
        roi_area = 0
        if self.use_roi:
            roi_mask_01, roi_area = build_person_mask(
                depth_raw=depth,
                conf_raw=confidence,
                out_hw=(240, 240),
                conf_thr=self.roi_confidence,
                depth_min=self.roi_depth_min,
                depth_max=self.roi_depth_max,
                close_iter=self.roi_close,
                dilate_iter=self.roi_dilate,
                kernel_size=self.roi_kernel,
            )

        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            if roi_mask_01 is not None and roi_area >= self.roi_min_area:
                logits = apply_roi_mask_to_logits(logits, roi_mask_01)
        inference_ms = (time.perf_counter() - start) * 1000.0

        if self.use_softmax:
            xs, ys, confs = soft_argmax_2d(logits)
        else:
            xs, ys, confs = argmax_2d(logits)

        keypoints = torch.stack([xs, ys], dim=-1).cpu().numpy()
        confidences = confs.clamp(0, 1).cpu().numpy()

        conf_gate = max(0.10, self.confidence_threshold * 0.5)
        keypoints, confidences, self._bone_ratio_ref = apply_joint_legality(
            keypoints,
            confidences,
            conf_gate=conf_gate,
            heatmap_thresh=self.confidence_threshold,
            bone_ratio_ref=self._bone_ratio_ref,
        )

        valid_mask = (confidences >= self.confidence_threshold) & np.isfinite(keypoints).all(axis=1)
        valid_count = int(valid_mask.sum())
        roi_ok = (roi_area >= self.roi_min_area) if roi_mask_01 is not None else True
        person_present = bool(valid_count >= self.min_keypoints and roi_ok)

        keypoints = self._apply_smoothing(keypoints, confidences, valid_mask, person_present, conf_gate)

        return PoseResult(
            timestamp=epoch,
            keypoints=keypoints,
            confidences=confidences,
            valid_keypoints=valid_count,
            person_present=person_present,
            roi_area=roi_area,
            inference_ms=inference_ms,
            monotonic_timestamp=monotonic,
        )

    def _apply_smoothing(
        self,
        keypoints: np.ndarray,
        confidences: np.ndarray,
        valid_mask: np.ndarray,
        person_present: bool,
        conf_gate: float,
    ) -> np.ndarray:
        """Apply median + OneEuro smoothing similar to the batch script."""
        smoothed = keypoints.copy()

        if self.med_window > 1:
            xy_for_med = smoothed.copy()
            if (~valid_mask).any():
                xy_for_med[~valid_mask] = np.nan
            self._med_buffer.append(xy_for_med)
            if any(np.isfinite(buf).any() for buf in self._med_buffer):
                med_stack = np.stack(self._med_buffer, axis=0)
                med_xy = np.nanmedian(med_stack, axis=0)
                smoothed = np.where(np.isnan(med_xy), smoothed, med_xy)

        if person_present:
            xy_norm = smoothed / 240.0
            if self._prev_xy_norm is not None:
                xy_norm = reject_jumps(self._prev_xy_norm, xy_norm, confidences, conf_thresh=conf_gate)

            for k in range(xy_norm.shape[0]):
                if confidences[k] < conf_gate or not np.isfinite(xy_norm[k]).all():
                    if self._filters[k].x_prev is not None:
                        xy_norm[k] = self._filters[k].x_prev
                    else:
                        xy_norm[k] = np.nan
                    continue
                xy_norm[k] = self._filters[k].step(xy_norm[k])

            self._prev_xy_norm = xy_norm.copy()
            smoothed = xy_norm * 240.0

            if 0.0 < self.ema < 1.0:
                if self._ema_prev is None:
                    self._ema_prev = smoothed.copy()
                smoothed = self.ema * self._ema_prev + (1.0 - self.ema) * smoothed
                self._ema_prev = smoothed.copy()
        else:
            self._prev_xy_norm = None
            for flt in self._filters:
                flt.reset()
            self._ema_prev = smoothed.copy() if person_present and self.ema > 0.0 else None

        return smoothed


class PoseEstimator:
    """Stable application facade selecting a validated pose backend."""

    def __init__(self, model_path: str, *, backend: str = "yolo_v9", **kwargs) -> None:
        self.backend = backend
        if backend == "yolo_v9":
            from src.vision.pose_v9 import PoseV9Adapter

            allowed = {
                "device",
                "detection_confidence",
                "confidence_threshold",
                "min_keypoints",
                "threads",
                "filter_profile",
                "range_mm",
                "yolo_factory",
            }
            adapter_kwargs = {key: value for key, value in kwargs.items() if key in allowed}
            self._adapter = PoseV9Adapter(model_path, **adapter_kwargs)
            logger.info(
                "POSE_BACKEND=yolo_v9 ignores legacy U-Net width, softmax, ROI, median, "
                "OneEuro, jump-rejection, bone-rejection, and EMA settings"
            )
        elif backend == "legacy_unet":
            legacy_kwargs = dict(kwargs)
            legacy_kwargs.pop("detection_confidence", None)
            legacy_kwargs.pop("filter_profile", None)
            legacy_kwargs.pop("yolo_factory", None)
            self._adapter = LegacyPoseEstimator(model_path, **legacy_kwargs)
        else:
            raise ValueError(
                f"Unsupported POSE_BACKEND {backend!r}; expected 'yolo_v9' or 'legacy_unet'"
            )
        if not getattr(self._adapter, "_model_ready", False):
            raise RuntimeError(
                f"Pose backend {backend} failed validation for local model {model_path}"
            )

    @property
    def _model_ready(self) -> bool:
        return bool(getattr(self._adapter, "_model_ready", False))

    def process(
        self,
        depth: np.ndarray,
        confidence: np.ndarray,
        *,
        timestamp: Optional[float] = None,
        monotonic_timestamp: Optional[float] = None,
    ) -> Optional[PoseResult]:
        return self._adapter.process(
            depth,
            confidence,
            timestamp=timestamp,
            monotonic_timestamp=monotonic_timestamp,
        )


class ToFStream:
    """Lightweight wrapper around the Arducam ToF SDK."""

    def __init__(self, range_mm: float = 4000.0, rotate_180: bool = True) -> None:
        self.range_mm = range_mm
        self.rotate_180 = rotate_180
        self.camera = None
        self._opened = False
        self._warned_closed = False

        if ac is None:  # pragma: no cover - hardware dependency
            logger.warning(
                "ArducamDepthCamera SDK is not installed. Install the SDK to use the ToF stream."
            )
            return

        try:
            self.camera = ac.ArducamCamera()
        except Exception as exc:  # pragma: no cover - hardware/SDK specific
            logger.warning("Failed to initialize Arducam camera interface: %s", exc)
            self.camera = None
            self._opened = False

    def open(self) -> bool:
        if self.camera is None:
            logger.warning("ToF camera interface is unavailable; cannot open stream.")
            return False

        if self._opened:
            return True

        try:
            result = self.camera.open(ac.Connection.CSI, 0)
        except Exception as exc:  # pragma: no cover - hardware/SDK specific
            logger.warning("Failed to open ToF camera: %s", exc)
            return False

        if result != 0:
            logger.warning("Failed to open ToF camera (error %s)", result)
            return False

        self.camera.setControl(ac.Control.RANGE, int(self.range_mm))
        start_result = self.camera.start(ac.FrameType.DEPTH)
        if start_result != 0:
            logger.warning("Failed to start depth stream (error %s)", start_result)
            try:
                self.camera.close()
            except Exception:
                pass
            return False
        self._opened = True
        self._warned_closed = False
        return True

    def get(self, timeout_ms: int = 200) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not self._opened or self.camera is None:
            if not self._warned_closed:
                logger.warning("ToF stream is not open; no frames will be returned.")
                self._warned_closed = True
            return None, None
        frame = self.camera.requestFrame(timeout_ms)
        if frame is None or not isinstance(frame, ac.DepthData):
            if frame is not None:
                self.camera.releaseFrame(frame)
            return None, None
        depth_data = frame.depth_data
        confidence_data = frame.confidence_data
        depth = None if depth_data is None else depth_data.copy()
        conf = None if confidence_data is None else confidence_data.copy()
        self.camera.releaseFrame(frame)
        if depth is None or depth.size == 0 or conf is None:
            return None, None
        if self.rotate_180:
            depth = cv2.rotate(depth, cv2.ROTATE_180)
            conf = cv2.rotate(conf, cv2.ROTATE_180)
        return depth, conf

    def close(self) -> None:
        if not self._opened or self.camera is None:
            return
        try:
            self.camera.stop()
        finally:
            try:
                self.camera.close()
            finally:
                self._opened = False
                self._warned_closed = False

    def is_open(self) -> bool:
        return self._opened
