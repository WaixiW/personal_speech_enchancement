"""Streaming multi-channel overlapped-speech detector.

Architecture (all blocks strictly causal in time):

    multi-channel waveform  [B, C, L]
        |
        +-- OSDFeatures ------------------------------------------------+
        |     tf     [B, T, F, D_tf]   gain-invariant spectral/spatial  |
        |     frame  [B, T, D_frame]   GCC-PHAT                         |
        |     level  [B, T, D_level]   loudness (VAD branch only) ------+
        |                                                              |
        v                                                              |
    band merge -> D_tf -> H                                            |
        |                                                              |
    N x TFBlock (cross-band freq conv + full-band linear + causal       |
                 narrow-band temporal conv)                            |
        |                                                              |
    attentive pooling over frequency  ->  [B, T, H_t]                   |
        |                                                              |
    M x CausalConformerBlock (windowed causal MHSA + causal conv)       |
        |                                                              |
        +--> multiplicity head  P(>=2 speakers | speech)   <-- no level access
        +--> speaker-activity head (PIT auxiliary)                      |
        +--> energy adversary head (gradient reversal)                  |
        +--> VAD head  P(speech) <---------------------------------------+

The class posterior is *factorised* rather than predicted directly:

    p(silence) = 1 - p_speech
    p(1 spk)   = p_speech * (1 - p_mult)
    p(2+ spk)  = p_speech * p_mult

Only the VAD factor may use loudness.  The multiplicity factor sees exclusively
gain-invariant features, so no amount of volume manipulation can change the
overlap decision - the shortcut is removed by construction, not by regularisation.

Deliberately there is no LSTM anywhere: convolutions and windowed attention are
easier to run causally with a cache, and they avoid the cuDNN RNN backward
problems documented in ``H20_LSTM_FPE_DEBUG_PLAN.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .features import OSDFeatures, default_mic_pairs

__all__ = ["OSDNetConfig", "OSDOutput", "StreamingOSDNet", "grad_reverse"]


# --------------------------------------------------------------------------- utils
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: float) -> Tensor:  # type: ignore[override]
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: Tensor):  # type: ignore[override]
        return -ctx.weight * grad, None


def grad_reverse(x: Tensor, weight: float = 1.0) -> Tensor:
    """Identity forward, negated-and-scaled gradient backward."""
    return _GradReverse.apply(x, weight)


class MelBandMerge(nn.Module):
    """Fixed triangular mel averaging over the frequency axis.

    Applied to already gain-invariant features, so invariance is preserved (a
    convex combination of invariant quantities stays invariant).  It keeps the
    time-frequency trunk affordable for streaming: 257 linear bins collapse to
    ``n_bands`` perceptual bands.
    """

    def __init__(self, n_freqs: int, n_bands: int, sample_rate: int = 16000, f_min: float = 50.0) -> None:
        super().__init__()
        self.n_bands = n_bands
        f_max = sample_rate / 2
        def hz2mel(f):
            return 2595.0 * math.log10(1.0 + f / 700.0)
        def mel2hz(m):
            return 700.0 * (10 ** (m / 2595.0) - 1.0)
        mels = torch.linspace(hz2mel(f_min), hz2mel(f_max), n_bands + 2)
        hz = torch.tensor([mel2hz(float(m)) for m in mels])
        bins = hz / f_max * (n_freqs - 1)
        mat = torch.zeros(n_bands, n_freqs)
        idx = torch.arange(n_freqs, dtype=torch.float32)
        for b in range(n_bands):
            left, center, right = bins[b], bins[b + 1], bins[b + 2]
            rise = (idx - left) / max(float(center - left), 1e-6)
            fall = (right - idx) / max(float(right - center), 1e-6)
            tri = torch.clamp(torch.minimum(rise, fall), min=0.0)
            if tri.sum() <= 0:
                tri[int(round(float(center)))] = 1.0
            mat[b] = tri / tri.sum()
        self.register_buffer("matrix", mat, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """``[B, T, F, D] -> [B, T, n_bands, D]``"""
        return torch.einsum("btfd,gf->btgd", x, self.matrix)


class CausalDWConv1d(nn.Module):
    """Depthwise 1-D convolution over time with left-only padding and a cache."""

    def __init__(self, dim: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.dim = dim
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, groups=dim)

    def forward(self, x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """``x``: ``[N, D, T]``; cache: ``[N, D, pad]``."""
        if self.pad == 0:
            return self.conv(x), x[..., :0]
        pad = x.new_zeros(x.shape[0], self.dim, self.pad) if cache is None else cache
        padded = torch.cat([pad, x], dim=-1)
        y = self.conv(padded)
        return y, padded[..., -self.pad:].contiguous()


class WindowedCausalSelfAttention(nn.Module):
    """Causal multi-head attention restricted to the last ``window`` frames.

    Restricting the receptive field bounds both the streaming cache and the
    compute per frame, and it keeps the offline and streaming paths numerically
    identical.
    """

    def __init__(self, dim: int, num_heads: int, window: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x: Tensor, cache: Optional[Tuple[Tensor, Tensor]] = None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, hd]
        if cache is not None and cache[0].shape[2] > 0:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        ctx = k.shape[2] - T  # number of cached frames
        # query i (absolute position ctx + i) may attend keys [ctx + i - window + 1, ctx + i]
        key_pos = torch.arange(k.shape[2], device=x.device).unsqueeze(0)
        qry_pos = torch.arange(T, device=x.device).unsqueeze(1) + ctx
        allowed = (key_pos <= qry_pos) & (key_pos > qry_pos - self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed.unsqueeze(0).unsqueeze(0))
        y = y.transpose(1, 2).reshape(B, T, D)
        keep = max(self.window - 1, 0)
        start = max(k.shape[2] - keep, 0) if keep else k.shape[2]
        new_cache = (k[:, :, start:].contiguous(), v[:, :, start:].contiguous())
        return self.out(y), new_cache


# --------------------------------------------------------------------------- blocks
class TFBlock(nn.Module):
    """Cross-band (frequency) modelling plus causal narrow-band (time) modelling."""

    def __init__(
        self,
        dim_hidden: int,
        n_bands: int,
        dim_squeeze: int = 8,
        freq_kernel: int = 5,
        time_kernel: int = 5,
        dilation: int = 1,
        conv_groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        groups = math.gcd(dim_hidden, conv_groups)
        self.norm_f = nn.LayerNorm(dim_hidden)
        self.conv_f = nn.Conv1d(dim_hidden, dim_hidden, freq_kernel, padding="same", groups=groups)
        self.act_f = nn.PReLU(dim_hidden)

        self.norm_full = nn.LayerNorm(dim_hidden)
        self.squeeze = nn.Conv1d(dim_hidden, dim_squeeze, 1)
        # full-band linear mixing per squeezed channel (as in CrossNet/SpatialNet):
        # lets a single frame relate distant frequency regions, which is where the
        # harmonic structure of a second voice shows up
        self.full = nn.Parameter(torch.empty(dim_squeeze, n_bands, n_bands))
        nn.init.kaiming_uniform_(self.full, a=math.sqrt(5))
        self.unsqueeze = nn.Conv1d(dim_squeeze, dim_hidden, 1)

        self.norm_t = nn.LayerNorm(dim_hidden)
        self.pw_in = nn.Conv1d(dim_hidden, 2 * dim_hidden, 1)
        self.dw_t = CausalDWConv1d(2 * dim_hidden, time_kernel, dilation)
        self.pw_out = nn.Conv1d(2 * dim_hidden, dim_hidden, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: Tensor, cache: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """``x``: ``[B, T, Fb, H]``."""
        B, T, Fb, H = x.shape

        y = self.norm_f(x).reshape(B * T, Fb, H).transpose(1, 2)
        y = self.act_f(self.conv_f(y)).transpose(1, 2).reshape(B, T, Fb, H)
        x = x + y

        y = self.norm_full(x).reshape(B * T, Fb, H).transpose(1, 2)
        y = F.silu(self.squeeze(y))  # [B*T, S, Fb]
        y = torch.einsum("nsf,sgf->nsg", y, self.full)
        y = F.silu(self.unsqueeze(y)).transpose(1, 2).reshape(B, T, Fb, H)
        x = x + y

        y = self.norm_t(x).permute(0, 2, 3, 1).reshape(B * Fb, H, T)
        y = F.silu(self.pw_in(y))
        y, new_cache = self.dw_t(y, cache)
        y = self.pw_out(F.silu(y))
        y = y.reshape(B, Fb, H, T).permute(0, 3, 1, 2)
        if self.dropout is not None:
            y = self.dropout(y)
        return x + y, new_cache


class FreqAttentivePool(nn.Module):
    """Attentive statistics pooling over the frequency axis."""

    def __init__(self, dim_hidden: int, dim_out: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim_hidden, 1)
        self.proj = nn.Linear(2 * dim_hidden, dim_out)

    def forward(self, x: Tensor) -> Tensor:
        """``[B, T, Fb, H] -> [B, T, dim_out]``"""
        w = torch.softmax(self.score(x), dim=2)
        mean = (w * x).sum(dim=2)
        var = (w * (x - mean.unsqueeze(2)).pow(2)).sum(dim=2)
        return self.proj(torch.cat([mean, var.clamp_min(1e-8).sqrt()], dim=-1))


class CausalConformerBlock(nn.Module):
    """Macaron-style Conformer block with windowed causal attention and causal conv."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ffn_mult: int = 4,
        conv_kernel: int = 15,
        attn_window: int = 200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_ffn1 = nn.LayerNorm(dim)
        self.ffn1 = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ffn_mult * dim, dim))
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = WindowedCausalSelfAttention(dim, num_heads, attn_window, dropout)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv_in = nn.Conv1d(dim, 2 * dim, 1)
        self.conv_dw = CausalDWConv1d(dim, conv_kernel)
        # normalise over channels only: any statistic pooled over time would look
        # into the future and break streaming equivalence
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_out = nn.Conv1d(dim, dim, 1)
        self.norm_ffn2 = nn.LayerNorm(dim)
        self.ffn2 = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ffn_mult * dim, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, cache: Optional[Dict[str, Any]] = None) -> Tuple[Tensor, Dict[str, Any]]:
        cache = cache or {}
        new_cache: Dict[str, Any] = {}
        x = x + 0.5 * self.dropout(self.ffn1(self.norm_ffn1(x)))
        y, new_cache["attn"] = self.attn(self.norm_attn(x), cache.get("attn"))
        x = x + self.dropout(y)
        y = self.norm_conv(x).transpose(1, 2)
        y = F.glu(self.conv_in(y), dim=1)
        y, new_cache["conv"] = self.conv_dw(y, cache.get("conv"))
        y = F.silu(self.conv_norm(y.transpose(1, 2))).transpose(1, 2)
        y = self.conv_out(y).transpose(1, 2)
        x = x + self.dropout(y)
        x = x + 0.5 * self.dropout(self.ffn2(self.norm_ffn2(x)))
        return self.norm_out(x), new_cache


# --------------------------------------------------------------------------- config
@dataclass
class OSDNetConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    win_length: Optional[int] = None
    n_mics: int = 6
    ref_channel: int = 0
    mic_pairs: Optional[Sequence[Tuple[int, int]]] = None
    # features
    use_delta: bool = True
    use_ild: bool = True
    use_ipd: bool = True
    use_msc: bool = True
    msc_window: int = 8
    use_gcc: bool = True
    gcc_max_lag: int = 12
    level_mode: str = "relative"
    level_window: int = 200
    # trunk
    n_bands: int = 64
    dim_hidden: int = 48
    dim_squeeze: int = 8
    n_tf_blocks: int = 4
    tf_time_kernel: int = 5
    tf_dilations: Sequence[int] = (1, 2, 4, 8)
    dim_temporal: int = 128
    n_conformer_blocks: int = 4
    num_heads: int = 4
    conv_kernel: int = 15
    attn_window: int = 200
    dropout: float = 0.1
    # heads
    max_speakers: int = 2  # 2 -> classes {silence, 1 spk, 2+ spk}
    n_spk_streams: int = 2  # auxiliary PIT speaker-activity streams
    energy_adv_weight: float = 1.0  # gradient-reversal strength for the energy probe
    label_delay_frames: int = 0  # >0 gives the model that many frames of lookahead

    @property
    def n_classes(self) -> int:
        return self.max_speakers + 1

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def latency_ms(self) -> float:
        """Algorithmic latency: analysis window plus the label delay."""
        return 1000.0 * (self.n_fft + self.label_delay_frames * self.hop_length) / self.sample_rate


@dataclass
class OSDOutput:
    logit_speech: Tensor  # [B, T]
    logit_mult: Tensor  # [B, T, max_speakers - 1]
    log_probs: Tensor  # [B, T, n_classes]
    spk_logits: Tensor  # [B, T, n_spk_streams]
    energy_pred: Tensor  # [B, T]
    trunk: Tensor  # [B, T, dim_temporal]
    level: Tensor  # [B, T, D_level]

    @property
    def overlap_logit(self) -> Tensor:
        """Logit of "at least two speakers", conditioned on speech."""
        return self.logit_mult[..., 0]

    def overlap_prob(self) -> Tensor:
        """Marginal p(2+ speakers) = p(speech) * p(2+ | speech)."""
        return self.log_probs[..., 2:].logsumexp(-1).exp()


# --------------------------------------------------------------------------- model
class StreamingOSDNet(nn.Module):
    def __init__(self, cfg: OSDNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.features = OSDFeatures(
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mics=cfg.n_mics,
            ref_channel=cfg.ref_channel,
            mic_pairs=cfg.mic_pairs,
            use_delta=cfg.use_delta,
            use_ild=cfg.use_ild,
            use_ipd=cfg.use_ipd,
            use_msc=cfg.use_msc,
            msc_window=cfg.msc_window,
            use_gcc=cfg.use_gcc,
            gcc_max_lag=cfg.gcc_max_lag,
            level_mode=cfg.level_mode,
            level_window=cfg.level_window,
        )
        self.band_merge = MelBandMerge(self.features.n_freqs, cfg.n_bands, cfg.sample_rate)
        self.input_norm = nn.LayerNorm(self.features.dim_tf)
        self.input_proj = nn.Linear(self.features.dim_tf, cfg.dim_hidden)
        dil = list(cfg.tf_dilations)
        while len(dil) < cfg.n_tf_blocks:
            dil.append(dil[-1])
        self.tf_blocks = nn.ModuleList(
            [
                TFBlock(
                    dim_hidden=cfg.dim_hidden,
                    n_bands=cfg.n_bands,
                    dim_squeeze=cfg.dim_squeeze,
                    time_kernel=cfg.tf_time_kernel,
                    dilation=dil[i],
                    dropout=cfg.dropout,
                )
                for i in range(cfg.n_tf_blocks)
            ]
        )
        self.pool = FreqAttentivePool(cfg.dim_hidden, cfg.dim_temporal)
        frame_dim = self.features.dim_frame
        self.frame_proj = nn.Sequential(nn.LayerNorm(frame_dim), nn.Linear(frame_dim, cfg.dim_temporal)) if frame_dim else None
        self.conformer = nn.ModuleList(
            [
                CausalConformerBlock(
                    dim=cfg.dim_temporal,
                    num_heads=cfg.num_heads,
                    conv_kernel=cfg.conv_kernel,
                    attn_window=cfg.attn_window,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_conformer_blocks)
            ]
        )
        # heads
        self.mult_head = nn.Sequential(
            nn.Linear(cfg.dim_temporal, cfg.dim_temporal), nn.SiLU(), nn.Linear(cfg.dim_temporal, cfg.max_speakers - 1)
        )
        self.spk_head = nn.Linear(cfg.dim_temporal, cfg.n_spk_streams)
        vad_in = cfg.dim_temporal + self.features.dim_level
        self.vad_head = nn.Sequential(nn.Linear(vad_in, cfg.dim_temporal // 2), nn.SiLU(), nn.Linear(cfg.dim_temporal // 2, 1))
        self.energy_head = nn.Linear(cfg.dim_temporal, 1)

    # ------------------------------------------------------------------ helpers
    def num_frames(self, num_samples: int) -> int:
        return self.features.frames_for_length(num_samples)

    def _compose_log_probs(self, logit_speech: Tensor, logit_mult: Tensor) -> Tensor:
        """Chain the factorised head outputs into class log-probabilities."""
        log_speech = F.logsigmoid(logit_speech)
        log_silence = F.logsigmoid(-logit_speech)
        parts = [log_silence]
        running = log_speech
        for k in range(logit_mult.shape[-1]):
            parts.append(running + F.logsigmoid(-logit_mult[..., k]))
            running = running + F.logsigmoid(logit_mult[..., k])
        parts.append(running)
        return torch.stack(parts, dim=-1)

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        wav: Tensor,
        cache: Optional[Dict[str, Any]] = None,
        return_cache: bool = False,
    ):
        """Args: ``wav`` ``[B, C, L]``.  Returns :class:`OSDOutput`."""
        streaming = cache is not None
        cache = dict(cache) if cache is not None else {}
        feat_cache_in = cache.get("features", {}) if streaming else None
        feats, feat_cache = self.features(wav, feat_cache_in, return_cache=True)
        cache["features"] = feat_cache

        x = self.band_merge(feats.tf)  # [B, T, n_bands, D_tf]
        x = self.input_proj(self.input_norm(x))
        tf_caches = cache.get("tf", [None] * len(self.tf_blocks))
        new_tf_caches = []
        for block, c in zip(self.tf_blocks, tf_caches):
            x, nc = block(x, c if streaming else None)
            new_tf_caches.append(nc)
        cache["tf"] = new_tf_caches

        h = self.pool(x)
        if self.frame_proj is not None:
            h = h + self.frame_proj(feats.frame)
        conf_caches = cache.get("conformer", [None] * len(self.conformer))
        new_conf_caches = []
        for block, c in zip(self.conformer, conf_caches):
            h, nc = block(h, c if streaming else None)
            new_conf_caches.append(nc)
        cache["conformer"] = new_conf_caches

        logit_mult = self.mult_head(h)
        spk_logits = self.spk_head(h)
        vad_in = torch.cat([h, feats.level], dim=-1) if feats.level.shape[-1] else h
        logit_speech = self.vad_head(vad_in).squeeze(-1)
        energy_pred = self.energy_head(grad_reverse(h, self.cfg.energy_adv_weight)).squeeze(-1)
        out = OSDOutput(
            logit_speech=logit_speech,
            logit_mult=logit_mult,
            log_probs=self._compose_log_probs(logit_speech, logit_mult),
            spk_logits=spk_logits,
            energy_pred=energy_pred,
            trunk=h,
            level=feats.level,
        )
        return (out, cache) if return_cache else out

    # ------------------------------------------------------------------- report
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def receptive_field_frames(self) -> int:
        """Left context, in frames, that can influence the current output."""
        rf = 1
        rf += sum(block.dw_t.pad for block in self.tf_blocks)
        rf += self.cfg.n_conformer_blocks * ((self.cfg.conv_kernel - 1) + (self.cfg.attn_window - 1))
        return rf
