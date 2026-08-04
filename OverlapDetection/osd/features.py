"""Level-invariant multi-channel features for streaming overlapped-speech detection.

The whole point of this module is that every feature routed into the *multiplicity*
branch of the detector is mathematically invariant to a common, possibly
time-varying gain applied to all microphones:

    x_c[n] -> g[n] * x_c[n]     with g[n] > 0 slowly varying

Under that transform each frame of the STFT is scaled by (approximately) a single
positive scalar g_t.  The features below are built so that g_t cancels exactly:

* ``shape``  : log-magnitude spectrum minus its own per-frame mean over frequency
               (log g_t is a constant offset over frequency, so it disappears).
* ``delta``  : first difference over time of ``shape`` (already gain free).
* ``ild``    : log-magnitude *difference* between two microphones (common g_t cancels).
* ``ipd``    : phase difference between two microphones (gain does not touch phase).
* ``msc``    : magnitude-squared coherence, a ratio of second-order moments.
* ``gcc``    : GCC-PHAT, normalised by the cross-spectrum magnitude.

The absolute level is still useful for deciding *speech vs. silence*, so it is
exposed separately as ``level`` and is only consumed by the voice-activity branch
of the model (see :mod:`osd.model`).  Keeping the two paths apart is what stops
the network from answering "is it overlapped?" with "is it loud?".

All operations are strictly causal and cache-based so that the offline and the
streaming code paths produce bit-comparable results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "FeatureBundle",
    "OSDFeatures",
    "causal_moving_average",
    "default_mic_pairs",
]


def causal_moving_average(x: Tensor, window: int, cache: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """Causal moving average over the last dimension.

    Args:
        x: ``[B, D, T]``
        window: number of frames averaged, including the current one.
        cache: ``[B, D, window - 1]`` previous frames.  When ``None`` the first
            frame is replicated, which is what the offline path does as well.

    Returns:
        the averaged tensor with the same shape as ``x`` and the new cache.
    """
    if window <= 1:
        return x, x[..., :0]
    if cache is None:
        pad = x[..., :1].expand(-1, -1, window - 1)
    else:
        pad = cache
    padded = torch.cat([pad, x], dim=-1)
    y = F.avg_pool1d(padded, kernel_size=window, stride=1)
    return y, padded[..., -(window - 1):].contiguous()


def _causal_shift(x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """Shift ``[B, D, T]`` one frame to the right, replicating the first frame."""
    pad = x[..., :1] if cache is None else cache
    padded = torch.cat([pad, x], dim=-1)
    return padded[..., :-1], padded[..., -1:].contiguous()


def default_mic_pairs(n_mics: int) -> List[Tuple[int, int]]:
    """Reference-vs-rest pairs plus a couple of wide-baseline pairs.

    Reference pairs give a complete set of TDOAs; the extra pairs add redundancy
    that helps when the reference microphone is occluded or noisy.
    """
    pairs = [(0, c) for c in range(1, n_mics)]
    if n_mics >= 4:
        pairs.append((1, n_mics - 1))
        pairs.append((2, n_mics - 2))
    return [(i, j) for i, j in pairs if i != j]


@dataclass
class FeatureBundle:
    """Container for the three feature groups.

    Attributes:
        tf: ``[B, T, F, D_tf]`` gain-invariant time-frequency features.
        frame: ``[B, T, D_frame]`` gain-invariant frame-level features (GCC-PHAT).
        level: ``[B, T, D_level]`` level features.  **Not** gain invariant; only
            the voice-activity branch is allowed to see them.
        mag: ``[B, C, T, F]`` magnitude spectrogram, kept for diagnostics.
    """

    tf: Tensor
    frame: Tensor
    level: Tensor
    mag: Optional[Tensor] = None
    meta: Dict[str, Tensor] = field(default_factory=dict)


class OSDFeatures(nn.Module):
    """Streaming multi-channel feature extractor.

    Framing is ``center=False`` style: frame ``t`` covers samples
    ``[t * hop, t * hop + n_fft)``, i.e. it never looks into the future.  The
    algorithmic latency contributed by the front-end is therefore exactly one
    window (``n_fft / sample_rate`` seconds).
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: Optional[int] = None,
        n_mics: int = 6,
        ref_channel: int = 0,
        mic_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        use_shape: bool = True,
        use_delta: bool = True,
        use_ild: bool = True,
        use_ipd: bool = True,
        use_msc: bool = True,
        msc_window: int = 8,
        use_gcc: bool = True,
        gcc_max_lag: int = 12,
        level_mode: str = "relative",
        level_window: int = 200,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        assert level_mode in ("relative", "absolute", "none"), level_mode
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        assert self.win_length <= n_fft
        self.n_mics = n_mics
        self.ref_channel = ref_channel
        self.mic_pairs = list(mic_pairs) if mic_pairs is not None else default_mic_pairs(n_mics)
        has_pairs = len(self.mic_pairs) > 0  # single-channel input: spatial features drop out
        self.use_shape = use_shape
        self.use_delta = use_delta
        self.use_ild = use_ild and has_pairs
        self.use_ipd = use_ipd and has_pairs
        self.use_msc = use_msc and has_pairs
        self.msc_window = msc_window
        self.use_gcc = use_gcc and has_pairs
        self.gcc_max_lag = gcc_max_lag
        self.level_mode = level_mode
        self.level_window = level_window
        self.eps = eps

        window = torch.hann_window(self.win_length)
        if self.win_length < n_fft:
            left = (n_fft - self.win_length) // 2
            window = F.pad(window, (left, n_fft - self.win_length - left))
        self.register_buffer("window", window, persistent=False)

        lags = torch.cat([torch.arange(0, gcc_max_lag + 1), torch.arange(n_fft - gcc_max_lag, n_fft)])
        self.register_buffer("gcc_lag_index", lags, persistent=False)

    # ------------------------------------------------------------------ dims
    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def n_pairs(self) -> int:
        return len(self.mic_pairs)

    @property
    def dim_tf(self) -> int:
        d = 0
        if self.use_shape:
            d += 2  # reference channel and channel-averaged spectral shape
        if self.use_delta:
            d += 1
        if self.use_ild:
            d += self.n_pairs
        if self.use_ipd:
            d += 2 * self.n_pairs
        if self.use_msc:
            d += self.n_pairs
        return d

    @property
    def feature_slices(self) -> Dict[str, slice]:
        """Named slices into the last axis of ``FeatureBundle.tf``.

        ``shape``, ``delta``, ``ild`` and ``ipd`` are exactly invariant to any
        per-frame common gain.  ``msc`` averages second-order statistics over
        ``msc_window`` frames, so a gain that changes *within* that window
        re-weights the average slightly; it is invariant to gains that are constant
        over the window.
        """
        out: Dict[str, slice] = {}
        pos = 0
        if self.use_shape:
            out["shape"] = slice(pos, pos + 2)
            pos += 2
        if self.use_delta:
            out["delta"] = slice(pos, pos + 1)
            pos += 1
        if self.use_ild:
            out["ild"] = slice(pos, pos + self.n_pairs)
            pos += self.n_pairs
        if self.use_ipd:
            out["ipd"] = slice(pos, pos + 2 * self.n_pairs)
            pos += 2 * self.n_pairs
        if self.use_msc:
            out["msc"] = slice(pos, pos + self.n_pairs)
            pos += self.n_pairs
        return out

    @property
    def dim_frame(self) -> int:
        return (2 * self.gcc_max_lag + 1) * self.n_pairs if self.use_gcc else 0

    @property
    def dim_level(self) -> int:
        if self.level_mode == "none":
            return 0
        return 2  # frame level (absolute or long-term-removed) and its short-term slope

    # --------------------------------------------------------------- helpers
    def frames_for_length(self, num_samples: int) -> int:
        if num_samples < self.n_fft:
            return 0
        return 1 + (num_samples - self.n_fft) // self.hop_length

    def label_frames(self, num_samples: int) -> int:
        """Number of label frames for a waveform of ``num_samples`` samples."""
        return self.frames_for_length(num_samples)

    def _stft(self, wav: Tensor) -> Tensor:
        """``[B, C, L] -> [B, C, T, F]`` complex."""
        frames = wav.unfold(-1, self.n_fft, self.hop_length)  # [B, C, T, n_fft]
        frames = frames * self.window
        return torch.fft.rfft(frames, n=self.n_fft, dim=-1)

    # --------------------------------------------------------------- forward
    def forward(
        self,
        wav: Tensor,
        cache: Optional[Dict[str, Tensor]] = None,
        return_cache: bool = False,
        keep_mag: bool = False,
    ):
        """Compute features.

        Args:
            wav: ``[B, C, L]`` multi-channel waveform.
            cache: streaming state from a previous call.  ``None`` starts a new stream.
            return_cache: also return the updated cache.
            keep_mag: keep the magnitude spectrogram in the bundle (diagnostics).
        """
        assert wav.dim() == 3, f"expected [B, C, L], got {tuple(wav.shape)}"
        streaming = cache is not None
        cache = dict(cache) if cache is not None else {}

        if "wav_buf" in cache and cache["wav_buf"].numel() > 0:
            wav = torch.cat([cache["wav_buf"], wav], dim=-1)
        n_frames = self.frames_for_length(wav.shape[-1])
        if n_frames == 0:
            cache["wav_buf"] = wav
            empty = wav.new_zeros(wav.shape[0], 0, self.n_freqs, self.dim_tf)
            bundle = FeatureBundle(
                tf=empty,
                frame=wav.new_zeros(wav.shape[0], 0, self.dim_frame),
                level=wav.new_zeros(wav.shape[0], 0, self.dim_level),
            )
            return (bundle, cache) if return_cache else bundle
        # frame t spans [t * hop, t * hop + n_fft); the next frame to emit starts at
        # n_frames * hop, so everything before that can be dropped.
        cache["wav_buf"] = wav[..., n_frames * self.hop_length:].contiguous()

        X = self._stft(wav)  # [B, C, T, F]
        B, C, T, Fr = X.shape
        # Normalise every frame by its own mean magnitude across channels and
        # frequency.  The scale is gain-equivariant, so this division removes the
        # gain *exactly* while keeping the numerics around unity; the removed scale
        # is the only place loudness survives and it is handed to the VAD branch.
        raw_mag = X.abs()
        scale = raw_mag.mean(dim=(1, 3), keepdim=True).clamp_min(1e-20)  # [B, 1, T, 1]
        Xn = X / scale
        mag = Xn.abs().clamp_min(self.eps)  # eps is now relative to the frame level
        logmag = mag.log()
        shape = logmag - logmag.mean(dim=-1, keepdim=True)  # gain free by construction
        # absolute per-channel level, used by the loudness features only
        chan_level = logmag.mean(dim=-1) + scale.squeeze(-1).squeeze(1).log().unsqueeze(1)  # [B, C, T]
        X = Xn

        tf_feats: List[Tensor] = []
        if self.use_shape:
            tf_feats.append(shape[:, self.ref_channel])
            tf_feats.append(shape.mean(dim=1))
        if self.use_delta:
            ref_shape = shape[:, self.ref_channel].transpose(1, 2)  # [B, F, T]
            prev, cache["delta_buf"] = _causal_shift(ref_shape, cache.get("delta_buf") if streaming else None)
            tf_feats.append((ref_shape - prev).transpose(1, 2))
        if self.use_ild:
            for i, j in self.mic_pairs:
                tf_feats.append(logmag[:, i] - logmag[:, j])
        if self.use_ipd or self.use_msc:
            cross = [X[:, i] * X[:, j].conj() for i, j in self.mic_pairs]  # [B, T, F] each
        if self.use_ipd:
            for cr in cross:
                ang = torch.angle(cr)
                tf_feats.append(torch.cos(ang))
                tf_feats.append(torch.sin(ang))
        if self.use_msc:
            msc_cache = cache.get("msc_buf") if streaming else None
            stacked = []
            for p, (i, j) in enumerate(self.mic_pairs):
                stacked.append(cross[p].real)
                stacked.append(cross[p].imag)
                stacked.append(mag[:, i].pow(2))
                stacked.append(mag[:, j].pow(2))
            stat = torch.stack(stacked, dim=1)  # [B, 4P, T, F]
            b, d, t, f = stat.shape
            stat = stat.permute(0, 1, 3, 2).reshape(b, d * f, t)
            stat, new_cache = causal_moving_average(stat, self.msc_window, msc_cache)
            cache["msc_buf"] = new_cache
            stat = stat.reshape(b, d, f, t).permute(0, 1, 3, 2)  # [B, 4P, T, F]
            for p in range(self.n_pairs):
                sij_re, sij_im, sii, sjj = stat[:, 4 * p], stat[:, 4 * p + 1], stat[:, 4 * p + 2], stat[:, 4 * p + 3]
                msc = (sij_re.pow(2) + sij_im.pow(2)) / (sii * sjj).clamp_min(self.eps)
                tf_feats.append(msc.clamp(0.0, 1.0))

        tf = torch.stack(tf_feats, dim=-1) if tf_feats else mag.new_zeros(B, T, Fr, 0)

        frame_feats: List[Tensor] = []
        if self.use_gcc:
            for p, (i, j) in enumerate(self.mic_pairs):
                cr = X[:, i] * X[:, j].conj()
                cr = cr / cr.abs().clamp_min(self.eps)
                cc = torch.fft.irfft(cr, n=self.n_fft, dim=-1)  # [B, T, n_fft]
                frame_feats.append(cc.index_select(-1, self.gcc_lag_index))
        frame = torch.cat(frame_feats, dim=-1) if frame_feats else mag.new_zeros(B, T, 0)

        if self.level_mode == "none":
            level = tf.new_zeros(B, T, 0)
        else:
            ref_level = chan_level[:, self.ref_channel].unsqueeze(1)  # [B, 1, T]
            if self.level_mode == "relative":
                long_term, cache["level_buf"] = causal_moving_average(
                    ref_level, self.level_window, cache.get("level_buf") if streaming else None
                )
                lvl = ref_level - long_term
            else:
                lvl = ref_level
                cache["level_buf"] = cache.get("level_buf", ref_level[..., :0])
            prev, cache["level_slope_buf"] = _causal_shift(ref_level, cache.get("level_slope_buf") if streaming else None)
            level = torch.cat([lvl, ref_level - prev], dim=1).transpose(1, 2)  # [B, T, 2]

        bundle = FeatureBundle(tf=tf, frame=frame, level=level, mag=mag if keep_mag else None)
        return (bundle, cache) if return_cache else bundle
