"""The invariance guarantees the whole design rests on."""

import torch

from osd.features import OSDFeatures, default_mic_pairs


def _features(**kwargs) -> OSDFeatures:
    base = dict(n_fft=256, hop_length=128, n_mics=4, gcc_max_lag=4, msc_window=4, level_window=20)
    base.update(kwargs)
    return OSDFeatures(**base)


def test_frame_count_and_dims():
    feats = _features()
    wav = torch.randn(2, 4, 256 * 8)
    out = feats(wav)
    assert out.tf.shape == (2, feats.frames_for_length(wav.shape[-1]), feats.n_freqs, feats.dim_tf)
    assert out.frame.shape == (2, out.tf.shape[1], feats.dim_frame)
    assert out.level.shape == (2, out.tf.shape[1], feats.dim_level)
    assert feats.n_pairs == len(default_mic_pairs(4))


def test_invariant_to_global_gain_exactly_in_double():
    """Algebraic invariance: in exact arithmetic the gain cancels completely."""
    feats = _features().double()
    wav = torch.randn(2, 4, 4096, dtype=torch.float64)
    ref = feats(wav)
    for gain_db in (-60.0, -12.0, 12.0, 60.0):
        scaled = feats(wav * 10.0 ** (gain_db / 20.0))
        assert (ref.tf - scaled.tf).abs().max() < 1e-9, gain_db
        assert (ref.frame - scaled.frame).abs().max() < 1e-9, gain_db


def test_invariant_to_global_gain_in_float32():
    """In float32 the residual is FFT rounding in the weakest spectral bins."""
    feats = _features()
    wav = torch.randn(2, 4, 4096)
    ref = feats(wav)
    for gain_db in (-40.0, -12.0, 12.0, 40.0):
        scaled = feats(wav * 10.0 ** (gain_db / 20.0))
        assert (ref.tf - scaled.tf).abs().max() < 5e-3, gain_db
        assert (ref.frame - scaled.frame).abs().max() < 5e-3, gain_db


def test_invariant_to_per_frame_gain():
    """An arbitrary loudness envelope must not move the invariant features.

    The gain is held constant inside each analysis frame, which is the regime the
    invariance claim covers: everything except the coherence block is then exact,
    and coherence only sees a re-weighting inside its 4-frame averaging window.
    """
    feats = _features().double()
    torch.manual_seed(0)
    n_fft, hop = feats.n_fft, feats.hop_length
    wav = torch.randn(1, 4, hop * 80 + n_fft, dtype=torch.float64)
    block_frames = 16
    block = block_frames * hop
    gain = torch.ones(wav.shape[-1], dtype=torch.float64)
    for k in range(wav.shape[-1] // block + 1):
        gain[k * block : (k + 1) * block] = 10.0 ** (float(torch.empty(1).uniform_(-20, 20)) / 20.0)
    ref = feats(wav)
    warped = feats(wav * gain)
    # keep only frames whose window, its predecessor and its coherence window all
    # sit inside one gain block; near a boundary the gain is not frame-constant
    n_frames = ref.tf.shape[1]
    phase = torch.arange(n_frames) % block_frames
    keep = (phase >= feats.msc_window) & (phase <= block_frames - n_fft // hop - 1)
    slices = feats.feature_slices
    for name in ("shape", "delta", "ild", "ipd", "msc"):
        a = ref.tf[:, keep][..., slices[name]]
        b = warped.tf[:, keep][..., slices[name]]
        assert (a - b).abs().max() < 1e-8, name
    # the level features are *supposed* to change: that is the point of keeping them separate
    assert (ref.level - warped.level).abs().max() > 1.0


def test_level_features_track_loudness():
    feats = _features(level_mode="absolute")
    wav = torch.randn(1, 4, 4096)
    quiet = feats(wav * 0.01).level[..., 0].mean()
    loud = feats(wav * 1.0).level[..., 0].mean()
    assert loud > quiet + 3.0


def test_streaming_matches_offline():
    feats = _features()
    torch.manual_seed(0)
    wav = torch.randn(1, 4, 128 * 40 + 256)
    offline = feats(wav)
    cache = {}
    tf_chunks, frame_chunks, level_chunks = [], [], []
    step = 128 * 3
    for start in range(0, wav.shape[-1], step):
        chunk = wav[..., start : start + step]
        if chunk.shape[-1] == 0:
            break
        out, cache = feats(chunk, cache, return_cache=True)
        tf_chunks.append(out.tf)
        frame_chunks.append(out.frame)
        level_chunks.append(out.level)
    tf = torch.cat(tf_chunks, dim=1)
    assert tf.shape == offline.tf.shape
    assert torch.allclose(tf, offline.tf, atol=1e-5)
    assert torch.allclose(torch.cat(frame_chunks, dim=1), offline.frame, atol=1e-5)
    assert torch.allclose(torch.cat(level_chunks, dim=1), offline.level, atol=1e-5)
