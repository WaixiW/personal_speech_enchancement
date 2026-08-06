import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import importlib.util
import sys
import os

# CrossNet lives under ../../CrossNet/models/, whose package name collides with
# USEF-TSE's own top-level `models` package, so `from models.arch...` resolves to
# the wrong one. Load it by file path instead, as models/model_hybrid_tse*.py do.
_CROSSNET_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'CrossNet', 'models', 'arch', 'CrossNet.py')
)


def _load_crossnet():
    spec = importlib.util.spec_from_file_location('_crossnet_arch', _CROSSNET_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CrossNet


CrossNet = _load_crossnet()

from models.local.PositionalEncoding import PositionalEncoding

EPS = 1e-8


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
        eps = 1e-5,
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
    ):
        super(Tar_Model, self).__init__()
        self.num_layers = num_layers

        self.stft = stft
        self.istft = istft

        self.att = real_att

        t_ksize = 3
        ks, padding = (t_ksize, 3), (t_ksize // 2, 1)

        self.conv = nn.Sequential(
            nn.Conv2d(2, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.deconv = nn.ConvTranspose2d(2*emb_dim, 2, ks, padding=padding)

        # Replace GridNetV2Block with CrossNet
        self.crossnet = CrossNet(
            dim_input=2*emb_dim,          # input feature dimension (after concat)
            dim_output=2*emb_dim,         # output feature dimension (same as input for deconv)
            dim_squeeze=crossnet_dim_squeeze,
            num_layers=num_layers,        # number of CrossNet layers
            num_freqs=n_freqs,            # frequency bins
            encoder_kernel_size=5,
            dim_hidden=crossnet_dim_hidden,
            dim_ffn=crossnet_dim_ffn,
            num_heads=crossnet_num_heads,
            dropout=crossnet_dropout,
            kernel_size=crossnet_kernel_size,
            conv_groups=crossnet_conv_groups,
            norms=crossnet_norms,
            padding='zeros',
            full_share=crossnet_full_share,
            positional_encoding=crossnet_positional_encoding,
            positional_encoding_type=crossnet_positional_encoding_type,
        )

    def forward(self, input, aux):
        # [B, N, L]
        input = input.unsqueeze(1)
        aux  = aux.unsqueeze(1)

        std = input.std(dim=(1, 2), keepdim=True)
        input = input / std

        mix_c = self.stft(input)[-1]
        aux_c = self.stft(aux / aux.std(dim=(1, 2), keepdim=True))[-1]

        mix_ri = torch.cat([mix_c.real, mix_c.imag], dim=1)
        mix_ri = mix_ri.permute(0, 1, 3, 2).contiguous()

        aux_ri = torch.cat([aux_c.real, aux_c.imag], dim=1)
        aux_ri = aux_ri.permute(0, 1, 3, 2).contiguous()

        mix_ri = self.conv(mix_ri)
        aux_ri = self.conv(aux_ri)

        aux_ri = self.att(mix_ri, aux_ri)

        x = torch.cat([mix_ri, aux_ri], dim=1)

        # Reshape for CrossNet: [B, C, T, Q] -> [B, Q, T, C] where C=2*emb_dim, Q=n_freqs
        x = x.permute(0, 3, 2, 1).contiguous()  # [B, Q, T, C]

        # CrossNet forward
        x = self.crossnet(x)

        # Reshape back: [B, Q, T, C] -> [B, C, T, Q]
        x = x.permute(0, 3, 2, 1).contiguous()

        x = self.deconv(x)

        out_r = x[:,0,:,:].permute(0, 2, 1).contiguous()
        out_i = x[:,1,:,:].permute(0, 2, 1).contiguous()

        est_source = self.istft((out_r, out_i), input_type="real_imag").unsqueeze(1)

        est_source = est_source * std

        return est_source.squeeze(1)
