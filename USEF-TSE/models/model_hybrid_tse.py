"""
Hybrid TSE backbone: combines ideas from USEF-TSE, CrossNet, and X-TF-GridNet (architecture only).

- Encoding / fusion (USEF-TSE): STFT, shared TF conv encoder, TF_gridnet_attentionblock
  (mixture queries, enrollment keys/values), channel concat of mix + aligned aux.

- Extra conditioning (X-TF-GridNet–inspired): summary vector from enrollment TF map (before
  alignment) + MultiheadAttention + 1x1 conv fusion (TokenMixtureFusion), so global speaker
  context is injected into the 2*emb_dim representation before the separator.

- Separation (CrossNet): same stack as model_USEF_CrossNet — global / cross-band / narrow-band
  processing in [B, Freq, Time, Hidden] layout.

Training loop / losses are not defined here; wire this class like other Tar_Model entries in yaml.
"""

import importlib.util
import os

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

_CROSSNET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "CrossNet"))
_CROSSNET_PY = os.path.join(_CROSSNET_ROOT, "models", "arch", "CrossNet.py")


def _load_crossnet():
    """Load CrossNet without `from models.arch...` (clashes with USEF-TSE package name `models`)."""
    spec = importlib.util.spec_from_file_location("_crossnet_arch_hybrid", _CROSSNET_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CrossNet


CrossNet = _load_crossnet()


class AuxSummaryEncoder(nn.Module):
    """
    Compress enrollment TF features to a fixed-size token (X-TF-GridNet AuxEncoder idea:
    conv TF processing + global summary, without speaker-ID head).
    Operates on aux *before* mix–aux attention so the token retains enrollment-specific cues.
    """

    def __init__(self, emb_dim: int, token_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        hidden = max(emb_dim, token_dim)
        self.net = nn.Sequential(
            nn.Conv2d(emb_dim, hidden, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(1, hidden, eps=eps),
            nn.PReLU(hidden),
            nn.Conv2d(hidden, hidden, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(1, hidden, eps=eps),
            nn.PReLU(hidden),
        )
        self.proj = nn.Linear(hidden, token_dim)

    def forward(self, aux_bf: torch.Tensor) -> torch.Tensor:
        # aux_bf: [B, emb_dim, T, F]
        h = self.net(aux_bf)
        z = h.mean(dim=(2, 3))
        return self.proj(z)


class TokenMixtureFusion(nn.Module):
    """
    X-TF-GridNet FusionModule pattern: aux token attends to flattened mixture features,
    residual on token, broadcast + concat + 1x1 conv. embed_dim matches separator input channels.
    """

    def __init__(self, embed_dim: int, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.fusion = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1)
        self.alpha = Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, aux_token: torch.Tensor, esti: torch.Tensor) -> torch.Tensor:
        # aux_token: [B, embed_dim], esti: [B, embed_dim, T, F]
        aux = aux_token.unsqueeze(1)  # [B, 1, C]
        flat = esti.flatten(start_dim=2).transpose(1, 2)  # [B, T*F, C]
        aux_adapt, _ = self.attn(aux, flat, flat, need_weights=False)
        aux = aux + self.alpha * aux_adapt
        aux = aux.unsqueeze(-1).transpose(1, 2).expand_as(esti)
        return self.fusion(torch.cat((esti, aux), dim=1))


class Tar_Model(nn.Module):
    def __init__(
        self,
        stft,
        istft,
        real_att,
        n_freqs,
        hidden_channels,
        n_head,
        emb_dim,
        emb_ks,
        emb_hs,
        num_layers=6,
        eps=1e-5,
        crossnet_dim_hidden=192,
        crossnet_dim_ffn=384,
        crossnet_dim_squeeze=16,
        crossnet_num_heads=4,
        crossnet_dropout=(0, 0, 0),
        crossnet_kernel_size=(5, 3),
        crossnet_conv_groups=(8, 8),
        crossnet_norms=("LN", "LN", "GN", "LN", "LN", "LN"),
        crossnet_full_share=0,
        crossnet_positional_encoding=True,
        crossnet_positional_encoding_type="random_chunk",
        use_token_fusion=True,
        fusion_nhead=4,
        fusion_dropout=0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.use_token_fusion = use_token_fusion
        sep_channels = 2 * emb_dim

        self.stft = stft
        self.istft = istft
        self.att = real_att

        t_ksize = 3
        ks, padding = (t_ksize, 3), (t_ksize // 2, 1)

        self.conv = nn.Sequential(
            nn.Conv2d(2, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.deconv = nn.ConvTranspose2d(sep_channels, 2, ks, padding=padding)

        if use_token_fusion:
            self.aux_summary = AuxSummaryEncoder(emb_dim, token_dim=sep_channels, eps=eps)
            self.token_fusion = TokenMixtureFusion(
                embed_dim=sep_channels, nhead=fusion_nhead, dropout=fusion_dropout
            )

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

    def forward(self, input: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        input = input.unsqueeze(1)
        aux = aux.unsqueeze(1)

        std = input.std(dim=(1, 2), keepdim=True)
        input = input / std

        mix_c = self.stft(input)[-1]
        aux_c = self.stft(aux / aux.std(dim=(1, 2), keepdim=True))[-1]

        mix_ri = torch.cat([mix_c.real, mix_c.imag], dim=1)
        mix_ri = mix_ri.permute(0, 1, 3, 2).contiguous()

        aux_ri = torch.cat([aux_c.real, aux_c.imag], dim=1)
        aux_ri = aux_ri.permute(0, 1, 3, 2).contiguous()

        mix_ri = self.conv(mix_ri)
        aux_conv = self.conv(aux_ri)

        aux_token = None
        if self.use_token_fusion:
            aux_token = self.aux_summary(aux_conv)

        aux_aligned = self.att(mix_ri, aux_conv)
        x = torch.cat([mix_ri, aux_aligned], dim=1)

        if self.use_token_fusion:
            x = self.token_fusion(aux_token, x)

        x = x.permute(0, 3, 2, 1).contiguous()
        x = self.crossnet(x)
        x = x.permute(0, 3, 2, 1).contiguous()

        x = self.deconv(x)

        out_r = x[:, 0, :, :].permute(0, 2, 1).contiguous()
        out_i = x[:, 1, :, :].permute(0, 2, 1).contiguous()

        est_source = self.istft((out_r, out_i), input_type="real_imag").unsqueeze(1)
        est_source = est_source * std

        return est_source.squeeze(1)
