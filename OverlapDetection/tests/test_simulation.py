"""The simulator has to break the loudness/label correlation, not just create audio."""

import numpy as np
import pytest

from osd.labels import build_labels, frame_activity, soften_class_targets
from osd.rir import RIRBank, ism_rir
from osd.simulate import frame_rms, simulate_session
from osd.sources import SyntheticNoiseBank, SyntheticVoiceBank


def _bank(sim_cfg):
    return SyntheticVoiceBank(n_speakers=8, sample_rate=sim_cfg.sample_rate, seed=7)


def test_frame_activity_rasterisation():
    active = np.zeros(1000, dtype=bool)
    active[400:800] = True
    frames = frame_activity(active, n_fft=100, hop_length=50, occupancy=0.5)
    assert frames[8]  # frame 8 covers [400, 500)
    assert not frames[0]
    assert frames.shape[0] == 1 + (1000 - 100) // 50


def test_build_labels_counts():
    a = np.zeros(1000, dtype=bool)
    b = np.zeros(1000, dtype=bool)
    a[0:600] = True
    b[400:1000] = True
    labels = build_labels([a, b], n_fft=100, hop_length=50, max_speakers=2)
    assert labels["count"].max() == 2
    assert labels["cls"].max() == 2
    assert labels["spk"].shape[1] == 2
    soft = soften_class_targets(labels["cls"], 3, smooth_frames=2)
    assert np.allclose(soft.sum(-1), 1.0, atol=1e-5)


def test_ism_direct_path_delay():
    room = [5.0, 4.0, 3.0]
    mics = np.array([[2.0, 2.0, 1.5], [2.1, 2.0, 1.5]])
    src = [3.5, 2.0, 1.5]
    rir = ism_rir(room, src, mics, fs=16000, rt60=0.25, max_order=2)
    delay0 = int(np.argmax(np.abs(rir[0])))
    expected = np.linalg.norm(np.array(src) - mics[0]) / 343.0 * 16000
    assert abs(delay0 - expected) < 3
    # the closer microphone must peak earlier: this is the TDOA the model relies on
    assert int(np.argmax(np.abs(rir[1]))) < delay0


def test_session_shapes_and_alignment(tiny_sim_cfg, tiny_rir_cfg):
    rng = np.random.default_rng(0)
    bank = RIRBank(tiny_rir_cfg, split="train", n_rooms=4, seed=0)
    mix = simulate_session(tiny_sim_cfg, rng, _bank(tiny_sim_cfg), bank, SyntheticNoiseBank(tiny_sim_cfg.sample_rate))
    n_samples = int(tiny_sim_cfg.duration * tiny_sim_cfg.sample_rate)
    expected_frames = 1 + (n_samples - tiny_sim_cfg.n_fft) // tiny_sim_cfg.hop_length
    assert mix.wav.shape == (tiny_sim_cfg.n_mics, n_samples)
    assert mix.cls.shape[0] == expected_frames
    assert mix.cls_soft.shape == (expected_frames, 3)
    assert mix.level.shape[0] == expected_frames
    assert np.isfinite(mix.wav).all()
    assert np.abs(mix.wav).max() <= 10 ** (-tiny_sim_cfg.headroom_db / 20.0) + 1e-6


@pytest.mark.parametrize("policy", ["natural", "flat", "anticorrelated"])
def test_level_policies_change_energy_label_correlation(tiny_sim_cfg, tiny_rir_cfg, policy):
    """natural: overlap is louder; flat: no difference; anticorrelated: overlap is quieter."""
    bank = RIRBank(tiny_rir_cfg, split="train", n_rooms=8, seed=0)
    voices = _bank(tiny_sim_cfg)
    noise = SyntheticNoiseBank(tiny_sim_cfg.sample_rate)
    deltas = []
    for i in range(12):
        rng = np.random.default_rng([1, i])
        mix = simulate_session(tiny_sim_cfg, rng, voices, bank, noise, level_policy=policy, n_speakers=2)
        rms = frame_rms(mix.wav[0], tiny_sim_cfg.n_fft, tiny_sim_cfg.hop_length)[: mix.count.shape[0]]
        db = 20 * np.log10(rms + 1e-12)
        single, overlap = mix.count == 1, mix.count >= 2
        if single.sum() < 5 or overlap.sum() < 5:
            continue
        deltas.append(db[overlap].mean() - db[single].mean())
    assert deltas, "no usable sessions were generated"
    mean_delta = float(np.mean(deltas))
    if policy == "natural":
        assert mean_delta > 0.5
    elif policy == "flat":
        assert abs(mean_delta) < 2.5
    else:
        assert mean_delta < -1.0
