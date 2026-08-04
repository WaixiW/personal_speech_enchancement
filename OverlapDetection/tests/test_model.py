"""Causality, streaming equivalence and the structural anti-shortcut guarantee."""

import torch

from osd.streaming import HysteresisDecoder, StreamingOSD


def test_forward_shapes(tiny_model, tiny_model_cfg):
    wav = torch.randn(2, tiny_model_cfg.n_mics, 128 * 30 + 256)
    out = tiny_model(wav)
    T = tiny_model.num_frames(wav.shape[-1])
    assert out.log_probs.shape == (2, T, tiny_model_cfg.n_classes)
    assert torch.allclose(out.log_probs.exp().sum(-1), torch.ones(2, T), atol=1e-5)
    assert out.spk_logits.shape == (2, T, tiny_model_cfg.n_spk_streams)
    assert out.overlap_prob().shape == (2, T)


def test_strictly_causal(tiny_model, tiny_model_cfg):
    torch.manual_seed(0)
    wav = torch.randn(1, tiny_model_cfg.n_mics, 128 * 40)
    ref = tiny_model(wav)
    tampered = wav.clone()
    tampered[..., 128 * 30 :] += 10.0 * torch.randn_like(tampered[..., 128 * 30 :])
    new = tiny_model(tampered)
    # frames whose analysis window ends before the tampered region must be identical
    safe = (128 * 30 - 256) // 128
    assert torch.allclose(ref.log_probs[:, :safe], new.log_probs[:, :safe], atol=1e-5)
    assert not torch.allclose(ref.log_probs[:, safe + 3 :], new.log_probs[:, safe + 3 :], atol=1e-3)


def test_multiplicity_head_ignores_loudness(tiny_model, tiny_model_cfg):
    """The overlap factor must not move when only the volume changes."""
    torch.manual_seed(0)
    wav = torch.randn(1, tiny_model_cfg.n_mics, 128 * 40)
    ref = tiny_model(wav)
    for gain_db in (-30.0, -6.0, 6.0, 30.0):
        out = tiny_model(wav * 10.0 ** (gain_db / 20.0))
        assert torch.allclose(ref.logit_mult, out.logit_mult, atol=1e-3), gain_db


def test_streaming_matches_offline(tiny_model, tiny_model_cfg):
    torch.manual_seed(0)
    wav = torch.randn(1, tiny_model_cfg.n_mics, 128 * 50 + 256)
    offline = tiny_model(wav)
    runner = StreamingOSD(tiny_model, chunk_frames=4)
    streamed = runner.run(wav)
    assert streamed.log_probs.shape == offline.log_probs.shape
    assert torch.allclose(streamed.log_probs, offline.log_probs, atol=1e-4)
    assert torch.allclose(streamed.trunk, offline.trunk, atol=1e-4)


def test_streaming_latency_accounting(tiny_model):
    runner = StreamingOSD(tiny_model, chunk_frames=8)
    # window (256 samples @ 16 kHz = 16 ms) + 7 hops of buffering
    assert abs(runner.latency_ms - (16.0 + 7 * 8.0)) < 1e-6


def test_single_channel_fallback():
    """With one microphone the spatial features drop out and the model still runs."""
    from osd.model import OSDNetConfig, StreamingOSDNet

    cfg = OSDNetConfig(
        n_mics=1, n_fft=256, hop_length=128, n_bands=16, dim_hidden=8, dim_temporal=16,
        n_tf_blocks=1, tf_dilations=(1,), n_conformer_blocks=1, num_heads=2, attn_window=8, dropout=0.0,
    )
    model = StreamingOSDNet(cfg).eval()
    assert model.features.dim_frame == 0 and not model.features.use_ipd
    wav = torch.randn(1, 1, 128 * 20 + 256)
    out = model(wav)
    assert out.log_probs.shape == (1, model.num_frames(wav.shape[-1]), 3)
    # the gain guarantee survives the loss of the spatial features
    scaled = model(wav * 10.0)
    assert torch.allclose(out.logit_mult, scaled.logit_mult, atol=1e-3)


def test_hysteresis_decoder():
    dec = HysteresisDecoder(onset=0.6, offset=0.4, min_duration_frames=3, min_gap_frames=2)
    probs = torch.tensor([0.1, 0.7, 0.8, 0.7, 0.5, 0.2, 0.1, 0.9, 0.9, 0.9, 0.1])
    events = dec.push(probs) + dec.flush()
    assert events, "expected at least one overlap event"
    assert events[0].start_frame == 1
    assert all(e.end_frame > e.start_frame for e in events)
