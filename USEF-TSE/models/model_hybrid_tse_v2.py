"""
model_hybrid_tse_v2.py — Revised hybrid TSE targeting SOTA-level performance.

Architecture overview
─────────────────────
                    ┌─────────────────────────────────────────────────────────┐
   mix waveform ──► │ STFT │ real/imag │ MixEncoder (Conv2d+GN) │            │
                    │                               mix_feat [B,C,T,F]         │
                    │                                     │                    │
   aux waveform ──► │ STFT │ real/imag │ AuxEncoder (dedicated)│            │
                    │                               aux_feat [B,C,T_aux,F]    │
                    │                                     │                    │
                    │               SpeakerTokenExtractor (pool+LN+proj)       │
                    │                               spk_token [B,C]            │
                    │                                     │                    │
                    │      TF_gridnet_attentionblock       │                    │
                    │      (mix_feat Q, aux_feat K/V)      │                    │
                    │          aux_aligned [B,C,T,F]        │                    │
                    │                     │                 │                    │
                    │    cat([mix_feat, aux_aligned])        │                    │
                    │         x [B,2C,T,F]                  │                    │
                    │         permute → [B,F,T,2C]          │                    │
                    │                                        │                    │
                    │  ┌── CrossNet.encoder (Conv1d) ──────► [B,F,T,H_hidden]   │
                    │  │   CrossNet.pe (RandomChunk PE)                         │
                    │  │                                                         │
                    │  │   for each CrossNet layer i:                            │
                    │  │     x = CrossNetLayer_i(x)   ◄── [B,F,T,H_hidden]     │
                    │  │     x = FiLM_i(x, spk_token) ◄── spk_token re-injects │
                    │  │                                        at every depth   │
                    │  └── CrossNet.decoder (Linear) ──────► [B,F,T,2C]        │
                    │                                                            │
                    │         permute → [B,2C,T,F]                              │
                    │         deconv (ConvTranspose2d 2C→2)                     │
                    │         iSTFT + std rescale → est_source [B,L]            │
                    │                                          │                 │
                    │         (optional) speaker_head(spk_token)                 │
                    │          hookpoint for consistency/CE loss in training     │
                    └─────────────────────────────────────────────────────────┘

Four concrete revisions over model_hybrid_tse.py (v1)
──────────────────────────────────────────────────────
  R1  Separate MixEncoder and AuxEncoder (not shared weights).
      → Lets the network learn mixture- vs speaker-specific inductive biases independently.

  R2  Global SpeakerTokenExtractor:
        aux_feat [B,C,T,F] → mean pool → LayerNorm → Linear → spk_token [B,C]
      → Provides a stable, normalised conditioning signal for FiLM.

  R3  Per-layer FiLM (Feature-wise Linear Modulation) after every CrossNet layer:
        gamma, beta = Linear(C, 2*H_hidden)(spk_token)
        x = x * (1 + gamma[:, None, None, :]) + beta[:, None, None, :]
      Weights initialised to zero so FiLM starts as identity and learns to modulate.
      → Speaker identity is re-injected at every layer depth inside CrossNet.
      → Key insight from DCF-Net / dual-stream literature: repeated conditioning >> single injection.

  R4  speaker_head hookpoint:
        spk_token → Linear → LayerNorm → embedding [B, C]
      Training code can call model(mix, aux, return_spk_embedding=True) to get this embedding
      and compute centroid-based speaker consistency loss or CE speaker-ID loss.
      → Architecture-level support for consistency-aware training (arXiv:2507.09510 approach).

Usage (yaml fragment)
──────────────────────
  MaskNet: !new:models.model_hybrid_tse_v2.Tar_Model
    stft: !ref <STFT>
    istft: !ref <iSTFT>
    real_att: !ref <real_att>
    n_freqs: 65
    hidden_channels: 256   # API-compat, unused internally
    n_head: 4              # API-compat, unused internally
    emb_dim: 128
    emb_ks: 1              # API-compat, unused internally
    emb_hs: 1              # API-compat, unused internally
    num_layers: 6
    crossnet_dim_hidden: 192
    crossnet_dim_ffn: 384
    crossnet_dim_squeeze: 16
    crossnet_num_heads: 4
    crossnet_positional_encoding: true
    crossnet_positional_encoding_type: "random_chunk"
"""

import importlib.util
import os

import torch
import torch.nn as nn

# ── CrossNet import (avoids clash with USEF-TSE's top-level `models` package) ─────────────────
_CROSSNET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "CrossNet"))
_CROSSNET_PY = os.path.join(_CROSSNET_ROOT, "models", "arch", "CrossNet.py")


def _load_crossnet():
    spec = importlib.util.spec_from_file_location("_crossnet_arch_v2", _CROSSNET_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CrossNet


CrossNet = _load_crossnet()


# ── Sub-modules ──────────────────────────────────────────────────────────────────────────────

class MixEncoder(nn.Module):
    """Encode mixture real/imag STFT → emb_dim feature map."""

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        ks, padding = (3, 3), (1, 1)
        self.net = nn.Sequential(
            nn.Conv2d(2, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AuxEncoder(nn.Module):
    """
    Dedicated enrollment encoder with an extra conv stage.
    Separate weights from MixEncoder allow the network to learn speaker-specific
    features (e.g. F0 patterns, formant structure) without interference from
    the mixture's multi-talker content.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        ks, padding = (3, 3), (1, 1)
        self.net = nn.Sequential(
            nn.Conv2d(2, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
            nn.PReLU(emb_dim),
            nn.Conv2d(emb_dim, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
            nn.PReLU(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpeakerTokenExtractor(nn.Module):
    """
    Global mean-pool of aux TF map → LayerNorm → Linear → speaker token.
    LayerNorm before projection stabilises the conditioning signal regardless
    of enrollment duration or amplitude, improving FiLM behaviour.
    """

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, aux_feat: torch.Tensor) -> torch.Tensor:
        # aux_feat: [B, emb_dim, T_aux, F]
        z = aux_feat.mean(dim=(2, 3))          # [B, emb_dim]
        return self.proj(self.norm(z))         # [B, emb_dim]


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation: scale and shift a [B, F, T, H] feature map
    using a global conditioning vector [B, cond_dim].

    Initialised to the identity map (zero gamma, zero beta) so training starts
    from the same baseline as an unmodified CrossNet layer and gradually learns
    to modulate based on the speaker token.
    """

    def __init__(self, cond_dim: int, feat_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * feat_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, F, T, H]   cond: [B, cond_dim]
        gamma, beta = self.proj(cond).chunk(2, dim=-1)   # [B, H] each
        return x * (1.0 + gamma[:, None, None, :]) + beta[:, None, None, :]


# ── Main model ───────────────────────────────────────────────────────────────────────────────

class Tar_Model(nn.Module):

    def __init__(
        self,
        stft,
        istft,
        real_att,            # TF_gridnet_attentionblock: (mix_feat, aux_feat) → aligned aux
        n_freqs: int,
        hidden_channels: int,   # API-compat with USEF yaml; unused internally
        n_head: int,            # API-compat; unused internally
        emb_dim: int,
        emb_ks: int,            # API-compat; unused internally
        emb_hs: int,            # API-compat; unused internally
        num_layers: int = 6,
        eps: float = 1e-5,
        crossnet_dim_hidden: int = 192,
        crossnet_dim_ffn: int = 384,
        crossnet_dim_squeeze: int = 16,
        crossnet_num_heads: int = 4,
        crossnet_dropout: tuple = (0, 0, 0),
        crossnet_kernel_size: tuple = (5, 3),
        crossnet_conv_groups: tuple = (8, 8),
        crossnet_norms: tuple = ("LN", "LN", "GN", "LN", "LN", "LN"),
        crossnet_full_share: int = 0,
        crossnet_positional_encoding: bool = True,
        crossnet_positional_encoding_type: str = "random_chunk",
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        sep_channels = 2 * emb_dim

        self.stft = stft
        self.istft = istft

        # R1 — separate encoders
        self.mix_encoder = MixEncoder(emb_dim, eps=eps)
        self.aux_encoder = AuxEncoder(emb_dim, eps=eps)

        # Frame-level cue alignment (USEF-style cross-attention)
        self.cue_cross_attn = real_att

        # R2 — global speaker token
        self.spk_token_ext = SpeakerTokenExtractor(emb_dim)

        # Decoder (shared across all configs)
        ks, padding = (3, 3), (1, 1)
        self.deconv = nn.ConvTranspose2d(sep_channels, 2, ks, padding=padding)

        # CrossNet separation backbone
        self.crossnet = CrossNet(
            dim_input=sep_channels,
            dim_output=sep_channels,
            dim_squeeze=crossnet_dim_squeeze,
            num_layers=num_layers,
            num_freqs=n_freqs,
            encoder_kernel_size=5,
            dim_hidden=crossnet_dim_hidden,
            dim_ffn=crossnet_dim_ffn,
            num_heads=crossnet_num_heads,
            dropout=crossnet_dropout,
            kernel_size=crossnet_kernel_size,
            conv_groups=crossnet_conv_groups,
            norms=crossnet_norms,
            padding="zeros",
            full_share=crossnet_full_share,
            positional_encoding=crossnet_positional_encoding,
            positional_encoding_type=crossnet_positional_encoding_type,
        )

        # R3 — per-layer FiLM modules (one per CrossNet layer)
        self.film_layers = nn.ModuleList([
            FiLMLayer(cond_dim=emb_dim, feat_dim=crossnet_dim_hidden)
            for _ in range(num_layers)
        ])

        # R4 — speaker embedding head (hookpoint for consistency / ID loss in training)
        self.speaker_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    # ── Internal: conditioned CrossNet forward ─────────────────────────────────

    def _crossnet_conditioned_forward(
        self,
        x: torch.Tensor,
        spk_token: torch.Tensor,
    ) -> torch.Tensor:
        """
        Manually step through CrossNet's encoder → PE → layers → decoder,
        injecting FiLM after each CrossNetLayer.  Avoids modifying CrossNet internals.

        Args:
            x:         [B, F, T, 2*emb_dim]
            spk_token: [B, emb_dim]
        Returns:
            y:         [B, F, T, 2*emb_dim]
        """
        cn = self.crossnet
        B, F, T, H0 = x.shape

        # CrossNet conv encoder: [B*F, H0, T] → [B*F, H_hidden, T]
        x_h = cn.encoder(
            x.reshape(B * F, T, H0).permute(0, 2, 1).contiguous()
        ).permute(0, 2, 1).contiguous()
        H = x_h.shape[2]
        x_h = x_h.reshape(B, F, T, H).contiguous()

        # Positional encoding (replicates CrossNet.forward exactly)
        if cn.pe is not None:
            if cn.pe_type == "lstm":
                x_h = x_h.permute(0, 3, 2, 1)    # [B, H, T, F]
                x_h = cn.pe(x_h)
                x_h = x_h.permute(0, 3, 2, 1)    # [B, F, T, H]
            else:
                x_h = cn.pe(x_h)

        # Per-layer CrossNet + FiLM re-injection
        for layer, film in zip(cn.layers, self.film_layers):
            x_h, _ = layer(x_h)
            x_h = film(x_h, spk_token)           # R3: speaker cue at every depth

        return cn.decoder(x_h)                   # [B, F, T, 2*emb_dim]

    # ── Forward ────────────────────────────────────────────────────────────────

    def forward(
        self,
        input: torch.Tensor,
        aux: torch.Tensor,
        return_spk_embedding: bool = False,
    ):
        """
        Args:
            input:               mixture waveform [B, L]
            aux:                 enrollment waveform [B, L_aux]
            return_spk_embedding: if True, also returns speaker_head(spk_token) [B, emb_dim]
                                  so training code can attach consistency / ID losses.
        Returns:
            est_source [B, L]  (+ spk_emb [B, emb_dim] if return_spk_embedding=True)
        """
        input = input.unsqueeze(1)
        aux = aux.unsqueeze(1)

        std = input.std(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        input = input / std

        mix_c = self.stft(input)[-1]
        aux_c = self.stft(aux / aux.std(dim=(1, 2), keepdim=True).clamp(min=1e-8))[-1]

        # Stack real and imag, layout → [B, 2, T, F]
        mix_ri = torch.cat([mix_c.real, mix_c.imag], dim=1).permute(0, 1, 3, 2).contiguous()
        aux_ri = torch.cat([aux_c.real, aux_c.imag], dim=1).permute(0, 1, 3, 2).contiguous()

        # R1: separate encoding paths
        mix_feat = self.mix_encoder(mix_ri)    # [B, emb_dim, T, F]
        aux_feat = self.aux_encoder(aux_ri)    # [B, emb_dim, T_aux, F]

        # R2: global speaker token (before frame-level alignment)
        spk_token = self.spk_token_ext(aux_feat)              # [B, emb_dim]

        # Frame-level alignment: mix as Q, aux as K/V → aligned aux features
        aux_aligned = self.cue_cross_attn(mix_feat, aux_feat) # [B, emb_dim, T, F]

        # Concatenate mixture + aligned enrollment
        x = torch.cat([mix_feat, aux_aligned], dim=1)          # [B, 2*emb_dim, T, F]
        x = x.permute(0, 3, 2, 1).contiguous()                # [B, F, T, 2*emb_dim]

        # R3: CrossNet with per-layer FiLM
        x = self._crossnet_conditioned_forward(x, spk_token)  # [B, F, T, 2*emb_dim]

        x = x.permute(0, 3, 2, 1).contiguous()                # [B, 2*emb_dim, T, F]
        x = self.deconv(x)                                     # [B, 2, T, F]

        out_r = x[:, 0, :, :].permute(0, 2, 1).contiguous()
        out_i = x[:, 1, :, :].permute(0, 2, 1).contiguous()

        est_source = self.istft((out_r, out_i), input_type="real_imag").unsqueeze(1)
        est_source = (est_source * std).squeeze(1)

        if return_spk_embedding:
            # R4: speaker head output for training-time consistency / ID loss
            return est_source, self.speaker_head(spk_token)

        return est_source
