"""Metrics for overlapped-speech detection.

Accuracy is not reported on purpose: overlap usually occupies well under 10% of a
recording, so a detector that never fires already looks "90% accurate".  The
duration-weighted precision/recall/F1, the precision-recall AUC and the overlap
detection error are the numbers that actually move when the model improves.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

__all__ = [
    "frame_metrics",
    "average_precision",
    "best_threshold",
    "recall_at_precision",
    "expected_calibration_error",
    "fit_temperature",
    "stratified_report",
    "confusion_matrix",
]


def _flat(x: Tensor, mask: Optional[Tensor]) -> Tensor:
    if mask is None:
        return x.reshape(-1)
    return x.reshape(-1)[mask.reshape(-1) > 0]


def frame_metrics(
    scores: Tensor,
    target: Tensor,
    mask: Optional[Tensor] = None,
    threshold: float = 0.5,
    frame_seconds: float = 0.01,
) -> Dict[str, float]:
    """Duration-weighted overlap metrics at a fixed operating point.

    Args:
        scores: ``[B, T]`` probability of "2+ speakers".
        target: ``[B, T]`` binary reference.
        frame_seconds: frame hop, used for the false-alarm rate per hour.
    """
    s = _flat(scores, mask)
    y = _flat(target, mask) > 0.5
    pred = s >= threshold
    tp = float((pred & y).sum())
    fp = float((pred & ~y).sum())
    fn = float((~pred & y).sum())
    tn = float((~pred & ~y).sum())
    precision = tp / max(tp + fp, 1e-9)
    recall = tp / max(tp + fn, 1e-9)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    ref = max(tp + fn, 1e-9)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ode": (fn + fp) / ref,  # overlap detection error, may exceed 1
        # seconds of false overlap per hour of audio
        "false_alarm_seconds_per_hour": fp / max(tp + fp + fn + tn, 1e-9) * 3600.0,
        "overlap_prior": float(y.float().mean()) if y.numel() else 0.0,
        "n_frames": int(y.numel()),
    }


def average_precision(scores: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> float:
    """Area under the precision-recall curve (interpolation-free, step-wise)."""
    s = _flat(scores, mask)
    y = (_flat(target, mask) > 0.5).float()
    if y.sum() == 0:
        return float("nan")
    order = torch.argsort(s, descending=True)
    y = y[order]
    tp = torch.cumsum(y, 0)
    fp = torch.cumsum(1 - y, 0)
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    prev_recall = torch.cat([torch.zeros(1, device=recall.device), recall[:-1]])
    return float(((recall - prev_recall) * precision).sum())


def best_threshold(scores: Tensor, target: Tensor, mask: Optional[Tensor] = None, n_steps: int = 101) -> Tuple[float, float]:
    """Threshold maximising F1, and that F1."""
    best = (0.5, -1.0)
    for i in range(n_steps):
        th = i / (n_steps - 1)
        f1 = frame_metrics(scores, target, mask, threshold=th)["f1"]
        if f1 > best[1]:
            best = (th, f1)
    return best


def recall_at_precision(scores: Tensor, target: Tensor, target_precision: float, mask: Optional[Tensor] = None, n_steps: int = 201) -> Dict[str, float]:
    """Highest recall reachable at or above a required precision."""
    best = {"recall": 0.0, "threshold": 1.0, "precision": 1.0}
    for i in range(n_steps):
        th = i / (n_steps - 1)
        m = frame_metrics(scores, target, mask, threshold=th)
        if m["precision"] >= target_precision and m["recall"] > best["recall"]:
            best = {"recall": m["recall"], "threshold": th, "precision": m["precision"]}
    return best


def confusion_matrix(pred_cls: Tensor, target_cls: Tensor, n_classes: int, mask: Optional[Tensor] = None) -> Tensor:
    p = _flat(pred_cls, mask).long()
    t = _flat(target_cls, mask).long()
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    idx = t * n_classes + p
    cm = torch.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    return cm


def expected_calibration_error(scores: Tensor, target: Tensor, mask: Optional[Tensor] = None, n_bins: int = 15, adaptive: bool = True) -> float:
    """ECE with equal-mass bins by default (fixed-width bins are misleading here)."""
    s = _flat(scores, mask)
    y = (_flat(target, mask) > 0.5).float()
    if s.numel() == 0:
        return float("nan")
    if adaptive:
        order = torch.argsort(s)
        s, y = s[order], y[order]
        edges = torch.linspace(0, s.numel(), n_bins + 1).long()
        chunks = [(edges[i].item(), edges[i + 1].item()) for i in range(n_bins) if edges[i + 1] > edges[i]]
        ece = 0.0
        for lo, hi in chunks:
            ece += (hi - lo) / s.numel() * abs(float(s[lo:hi].mean() - y[lo:hi].mean()))
        return ece
    bins = torch.clamp((s * n_bins).long(), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += float(sel.float().mean()) * abs(float(s[sel].mean() - y[sel].mean()))
    return ece


def fit_temperature(logits: Tensor, target: Tensor, mask: Optional[Tensor] = None, steps: int = 200, lr: float = 0.05) -> float:
    """Temperature scaling on the overlap logit, fitted on held-out data."""
    x = _flat(logits, mask).detach()
    y = (_flat(target, mask) > 0.5).float()
    with torch.enable_grad():  # usable from inside an inference-mode evaluation loop
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([log_t], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x / log_t.exp(), y)
            loss.backward()
            opt.step()
    return float(log_t.exp())


def stratified_report(
    scores: Tensor,
    target: Tensor,
    strata: Tensor,
    edges: Sequence[float],
    mask: Optional[Tensor] = None,
    threshold: float = 0.5,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Metrics inside bins of a per-frame or per-item covariate (RMS, SIR, RT60...).

    Pooled metrics hide the failure modes that matter; a detector can look strong
    overall while being useless on quiet interferers or in reverberant rooms.
    """
    out: Dict[str, Dict[str, float]] = {}
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (strata >= lo) & (strata < hi)
        if mask is not None:
            sel = sel & (mask > 0)
        if sel.sum() == 0:
            continue
        key = names[i] if names else f"[{lo:g},{hi:g})"
        m = frame_metrics(scores, target, sel.float(), threshold=threshold)
        m["average_precision"] = average_precision(scores, target, sel.float())
        out[key] = m
    return out
