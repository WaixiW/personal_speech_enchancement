"""Frame-level label construction for overlapped-speech detection.

Labels are derived from *per-source dry* signals, never from the mixture, so they
are independent of how loud the mixture ends up being.  The framing matches
:class:`osd.features.OSDFeatures` exactly: frame ``t`` covers samples
``[t * hop, t * hop + n_fft)`` and is marked active when the source occupies more
than ``occupancy`` of that window.

Three label tensors are produced:

``count``   number of simultaneously active speakers per frame (integer),
``cls``     ``min(count, max_speakers)`` -> ``{0: silence, 1: one speaker, 2: 2+}``,
``spk``     per-speaker activity, used by the permutation-invariant auxiliary head.

Optional boundary softening spreads probability mass over a few frames around
transitions, which keeps the loss from being dominated by annotation/alignment
jitter at speech onsets and offsets.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "frame_activity",
    "activity_from_waveform",
    "build_labels",
    "soften_class_targets",
]


def frame_activity(active_samples: np.ndarray, n_fft: int, hop_length: int, occupancy: float = 0.5) -> np.ndarray:
    """Rasterise a sample-level boolean activity track onto the frame grid."""
    active = active_samples.astype(np.float32)
    n_frames = 0 if active.shape[-1] < n_fft else 1 + (active.shape[-1] - n_fft) // hop_length
    if n_frames <= 0:
        return np.zeros(0, dtype=bool)
    cs = np.concatenate([[0.0], np.cumsum(active)])
    starts = np.arange(n_frames) * hop_length
    frac = (cs[starts + n_fft] - cs[starts]) / float(n_fft)
    return frac > occupancy


def activity_from_waveform(
    wav: np.ndarray,
    frame_len: int = 400,
    hop_length: int = 160,
    rel_threshold_db: float = -35.0,
    abs_floor_db: float = -60.0,
    min_active_frames: int = 3,
    max_gap_frames: int = 5,
) -> np.ndarray:
    """Energy-based activity of a *single dry source*, returned per sample.

    The threshold is relative to the source's own loud percentile, so it is
    invariant to how the source is later scaled.
    """
    wav = np.asarray(wav, dtype=np.float64).reshape(-1)
    if wav.size < frame_len:
        return np.zeros(wav.shape, dtype=bool)
    n_frames = 1 + (wav.size - frame_len) // hop_length
    idx = np.arange(n_frames)[:, None] * hop_length + np.arange(frame_len)[None, :]
    rms = np.sqrt(np.maximum((wav[idx] ** 2).mean(axis=1), 1e-20))
    ref = np.percentile(rms, 95)
    peak = np.max(np.abs(wav)) + 1e-12
    thresh = max(ref * 10 ** (rel_threshold_db / 20.0), peak * 10 ** (abs_floor_db / 20.0))
    act = rms > thresh
    act = _close_gaps(act, max_gap_frames)
    act = _drop_short(act, min_active_frames)
    out = np.zeros(wav.shape, dtype=bool)
    for start, end in _runs(act):
        out[start * hop_length : (end - 1) * hop_length + frame_len] = True
    return out


def _runs(mask: np.ndarray) -> List[tuple]:
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0:
        return mask
    out = mask.copy()
    for start, end in _runs(~mask):
        if 0 < start and end < mask.size and (end - start) <= max_gap:
            out[start:end] = True
    return out


def _drop_short(mask: np.ndarray, min_len: int) -> np.ndarray:
    if min_len <= 1:
        return mask
    out = mask.copy()
    for start, end in _runs(mask):
        if (end - start) < min_len:
            out[start:end] = False
    return out


def build_labels(
    activities: Sequence[np.ndarray],
    n_fft: int,
    hop_length: int,
    max_speakers: int = 2,
    n_spk_streams: int = 2,
    occupancy: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Build frame labels from per-speaker sample-level activity tracks."""
    frames = [frame_activity(a, n_fft, hop_length, occupancy) for a in activities]
    if not frames:
        raise ValueError("at least one activity track is required")
    n_frames = min(f.shape[0] for f in frames)
    frames = [f[:n_frames] for f in frames]
    stacked = np.stack(frames, axis=-1)  # [T, S]
    count = stacked.sum(axis=-1).astype(np.int64)
    cls = np.minimum(count, max_speakers).astype(np.int64)

    # Auxiliary per-speaker streams: keep the loudest ``n_spk_streams`` speakers by
    # activity duration; PIT makes the ordering irrelevant.
    order = np.argsort(-stacked.sum(axis=0))
    spk = np.zeros((n_frames, n_spk_streams), dtype=np.float32)
    for slot, src in enumerate(order[:n_spk_streams]):
        spk[:, slot] = stacked[:, src].astype(np.float32)
    return {"count": count, "cls": cls, "spk": spk, "per_speaker": stacked.astype(np.float32)}


def soften_class_targets(cls: np.ndarray, n_classes: int, smooth_frames: int = 3, floor: float = 0.0) -> np.ndarray:
    """One-hot targets with linear ramps across class boundaries.

    Overlap onsets and offsets are the least reliable part of any annotation, and
    they are also where a frame-synchronous model is most likely to be punished
    for being 20 ms early.  Ramping the target avoids fighting that jitter.
    """
    T = cls.shape[0]
    target = np.zeros((T, n_classes), dtype=np.float32)
    target[np.arange(T), cls] = 1.0
    if smooth_frames <= 0:
        return target
    change = np.where(np.diff(cls) != 0)[0]
    for c in change:
        left, right = cls[c], cls[c + 1]
        for k in range(1, smooth_frames + 1):
            w = 0.5 * (1.0 - k / (smooth_frames + 1.0))
            i, j = c - k + 1, c + k
            if 0 <= i < T:
                target[i, left] = 1.0 - w
                target[i, right] = w
            if 0 <= j < T:
                target[j, right] = 1.0 - w
                target[j, left] = w
    if floor > 0:
        target = target * (1.0 - floor * n_classes) + floor
    return target
