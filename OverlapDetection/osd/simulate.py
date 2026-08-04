"""Multi-channel conversational mixture simulator with energy-shortcut controls.

Why this file is the most important part of the recipe: a detector trained on
naively summed speech learns "loud = overlapped" because summing two comparable
sources raises the short-time power by about 3 dB, and that cue is far easier to
fit than speaker multiplicity.  The simulator therefore breaks the correlation
between local loudness and the label on purpose:

* ``level_policy="flat"`` divides the mixture by its own smoothed short-time RMS
  envelope, so overlapped and single-speaker regions have the *same* loudness.
  The gain is common to all microphones and slowly varying, so spatial cues,
  per-frame spectral shape and coherence are untouched.
* ``level_policy="anticorrelated"`` goes further and makes overlapped regions
  *quieter* than single-speaker regions.  Any model that still follows energy is
  actively wrong on this data, which is what makes it a useful stress set.
* ``level_policy="natural"`` keeps the physical levels; a fraction of natural data
  is retained so the model stays calibrated on realistic input.

Other controls that matter, all applied independently of the label:
per-source RIRs from one room, broad and independent SIR, noise added after room
rendering with a label-independent SNR, class-independent post-mix loudness
targets, headroom management so overlapped frames are not the only ones clipping,
and same-speaker mixtures as hard positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .labels import activity_from_waveform, build_labels, soften_class_targets
from .rir import RIRBank
from .sources import SourceBank

__all__ = ["SimConfig", "SimulatedMixture", "simulate_session", "flatten_level", "soft_limiter"]


@dataclass
class SimConfig:
    sample_rate: int = 16000
    duration: float = 8.0
    n_fft: int = 512
    hop_length: int = 160
    n_mics: int = 6
    ref_channel: int = 0
    max_speakers_label: int = 2
    n_spk_streams: int = 2

    # conversation structure
    speaker_count_probs: Dict[int, float] = field(default_factory=lambda: {1: 0.25, 2: 0.55, 3: 0.20})
    turn_seconds: Tuple[float, float] = (0.7, 3.5)
    pause_seconds: Tuple[float, float] = (0.05, 1.2)
    overlap_seconds: Tuple[float, float] = (0.15, 1.6)
    overlap_ratio_range: Tuple[float, float] = (0.0, 0.6)
    backchannel_prob: float = 0.25
    backchannel_seconds: Tuple[float, float] = (0.15, 0.6)
    leading_silence_seconds: Tuple[float, float] = (0.0, 0.8)
    same_speaker_prob: float = 0.05

    # levels
    sir_db_range: Tuple[float, float] = (-15.0, 15.0)
    sir_center_std: float = 4.0
    sir_center_prob: float = 0.5
    snr_db_range: Tuple[float, float] = (0.0, 25.0)
    noise_prob: float = 0.9
    target_rms_dbfs: Tuple[float, float] = (-30.0, -14.0)
    global_gain_db: Tuple[float, float] = (0.0, 0.0)
    headroom_db: float = 1.0
    limiter_prob: float = 0.1

    # anti-shortcut level policy
    level_policy_probs: Dict[str, float] = field(
        default_factory=lambda: {"natural": 0.4, "flat": 0.4, "anticorrelated": 0.2}
    )
    flatten_max_gain_db: float = 12.0
    flatten_smooth_ms: float = 200.0
    anticorrelated_db: float = 6.0

    # labels
    label_occupancy: float = 0.5
    label_smooth_frames: int = 3
    return_speaker_tracks: bool = False


@dataclass
class SimulatedMixture:
    wav: np.ndarray  # [C, L] float32
    cls: np.ndarray  # [T] int64
    cls_soft: np.ndarray  # [T, K] float32
    spk: np.ndarray  # [T, n_spk_streams] float32
    count: np.ndarray  # [T] int64
    level: np.ndarray  # [T] float32, frame log-level (target of the energy probe)
    meta: Dict[str, Any]
    speaker_tracks: Optional[np.ndarray] = None  # [S, C, L]


# --------------------------------------------------------------------------- utils
def frame_rms(x: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Short-time RMS on the label frame grid (frame t -> [t*hop, t*hop+n_fft))."""
    n = x.shape[-1]
    n_frames = 0 if n < n_fft else 1 + (n - n_fft) // hop_length
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64)
    power = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(n_frames) * hop_length
    return np.sqrt(np.maximum((power[starts + n_fft] - power[starts]) / n_fft, 1e-20))


def _upsample_envelope(env: np.ndarray, n_samples: int, hop_length: int, n_fft: int) -> np.ndarray:
    """Frame-rate envelope -> sample rate, linearly interpolated at frame centres."""
    if env.size == 0:
        return np.ones(n_samples)
    centres = np.arange(env.size) * hop_length + n_fft / 2.0
    return np.interp(np.arange(n_samples), centres, env, left=env[0], right=env[-1])


def _smooth(env: np.ndarray, win_frames: int) -> np.ndarray:
    if win_frames <= 1 or env.size == 0:
        return env
    k = np.hanning(min(win_frames, max(3, env.size)))
    k = k / k.sum()
    return np.convolve(np.pad(env, (k.size, k.size), mode="edge"), k, mode="same")[k.size : k.size + env.size]


def flatten_level(
    wav: np.ndarray,
    n_fft: int,
    hop_length: int,
    max_gain_db: float = 12.0,
    smooth_frames: int = 20,
    extra_env_db: Optional[np.ndarray] = None,
    ref_channel: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the short-time loudness envelope with a common, smooth gain.

    Args:
        wav: ``[C, L]``.
        extra_env_db: optional additional per-frame gain in dB, used by the
            ``anticorrelated`` policy to push overlapped frames *below* single
            speaker frames.

    Returns:
        the gain-adjusted waveform and the applied sample-rate gain.
    """
    rms = frame_rms(wav[ref_channel], n_fft, hop_length)
    speech = rms > np.percentile(rms, 40)
    target = np.median(rms[speech]) if speech.any() else np.median(rms)
    gain_db = 20.0 * np.log10(np.maximum(target, 1e-12) / np.maximum(rms, 1e-12))
    gain_db = np.clip(gain_db, -max_gain_db, max_gain_db)
    if extra_env_db is not None:
        gain_db = gain_db + extra_env_db[: gain_db.size]
    gain_db = _smooth(gain_db, smooth_frames)
    gain = _upsample_envelope(10.0 ** (gain_db / 20.0), wav.shape[-1], hop_length, n_fft)
    return wav * gain[None, :], gain


def soft_limiter(wav: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    """Smooth peak limiter; applied with a label-independent probability."""
    over = np.abs(wav) > threshold
    if not over.any():
        return wav
    out = wav.copy()
    sign = np.sign(wav[over])
    excess = np.abs(wav[over]) - threshold
    out[over] = sign * (threshold + (1.0 - threshold) * np.tanh(excess / max(1.0 - threshold, 1e-6)))
    return out


def _sample_sir(cfg: SimConfig, rng: np.random.Generator) -> float:
    if rng.random() < cfg.sir_center_prob:
        return float(np.clip(rng.normal(0.0, cfg.sir_center_std), *cfg.sir_db_range))
    return float(rng.uniform(*cfg.sir_db_range))


def _choice(probs: Dict[Any, float], rng: np.random.Generator):
    keys = list(probs)
    weights = np.array([probs[k] for k in keys], dtype=np.float64)
    weights = weights / weights.sum()
    return keys[int(rng.choice(len(keys), p=weights))]


# ------------------------------------------------------------------- conversation
def build_script(
    n_speakers: int,
    n_samples: int,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> List[List[Tuple[int, float]]]:
    """Sample a turn-taking script.

    Returns one list per speaker of ``(start_sample, duration_seconds)`` turns.
    Turn boundaries follow a simple conversational model - a pause or an overlap
    after each turn, plus occasional backchannels - which reproduces the bursty
    overlap statistics of real conversations far better than dropping utterances
    at independent random positions.
    """
    fs = cfg.sample_rate
    target_overlap = rng.uniform(*cfg.overlap_ratio_range)
    p_overlap = float(np.clip(target_overlap * 1.6, 0.0, 0.9)) if n_speakers > 1 else 0.0
    script: List[List[Tuple[int, float]]] = [[] for _ in range(n_speakers)]
    cursor = int(rng.uniform(*cfg.leading_silence_seconds) * fs)
    speaker = int(rng.integers(0, n_speakers))
    guard = 0
    while cursor < n_samples and guard < 200:
        guard += 1
        dur = float(rng.uniform(*cfg.turn_seconds))
        script[speaker].append((cursor, dur))
        end = cursor + int(dur * fs)
        if n_speakers > 1 and rng.random() < cfg.backchannel_prob:
            other = int(rng.choice([s for s in range(n_speakers) if s != speaker]))
            bc_dur = float(rng.uniform(*cfg.backchannel_seconds))
            bc_start = cursor + int(rng.uniform(0.2, max(0.25, dur - bc_dur)) * fs)
            if bc_start + int(bc_dur * fs) < n_samples:
                script[other].append((bc_start, bc_dur))
        if n_speakers > 1 and rng.random() < p_overlap:
            shift = -int(rng.uniform(*cfg.overlap_seconds) * fs)
        else:
            shift = int(rng.uniform(*cfg.pause_seconds) * fs)
        cursor = max(cursor + int(0.1 * fs), end + shift)
        if n_speakers > 1:
            speaker = int(rng.choice([s for s in range(n_speakers) if s != speaker]))
    return script


# ---------------------------------------------------------------------- simulator
def simulate_session(
    cfg: SimConfig,
    rng: np.random.Generator,
    source_bank: SourceBank,
    rir_bank: RIRBank,
    noise_bank: Optional[Any] = None,
    level_policy: Optional[str] = None,
    n_speakers: Optional[int] = None,
) -> SimulatedMixture:
    fs = cfg.sample_rate
    n_samples = int(cfg.duration * fs)
    n_spk = int(n_speakers if n_speakers is not None else _choice(cfg.speaker_count_probs, rng))
    policy = level_policy or _choice(cfg.level_policy_probs, rng)

    same_speaker = n_spk > 1 and rng.random() < cfg.same_speaker_prob
    if same_speaker:
        speakers = source_bank.sample_speakers(1, rng) * n_spk
    else:
        speakers = source_bank.sample_speakers(n_spk, rng)

    script = build_script(n_spk, n_samples, cfg, rng)
    dry = np.zeros((n_spk, n_samples), dtype=np.float32)
    activity = np.zeros((n_spk, n_samples), dtype=bool)
    for s in range(n_spk):
        for start, dur in script[s]:
            length = min(int(dur * fs), n_samples - start)
            if length <= int(0.05 * fs):
                continue
            utt = source_bank.utterance(speakers[s], length, rng)[:length]
            if utt.size < length:
                utt = np.pad(utt, (0, length - utt.size))
            utt = utt / (np.abs(utt).max() + 1e-8) * 0.5
            dry[s, start : start + length] += utt
            act = activity_from_waveform(utt, hop_length=cfg.hop_length, frame_len=cfg.n_fft)
            activity[s, start : start + length] |= act

    room, rirs, positions = rir_bank.sample(n_spk, rng)
    tracks = np.zeros((n_spk, cfg.n_mics, n_samples), dtype=np.float32)
    for s in range(n_spk):
        rir = rirs[s][: cfg.n_mics]
        conv = fftconvolve(dry[s][None, :], rir, mode="full", axes=-1)
        delay = int(np.argmax(np.abs(rir[cfg.ref_channel])))
        tracks[s] = conv[:, delay : delay + n_samples]

    # per-source scaling with independent SIR, measured over each source's own
    # active region so that duty cycle does not leak into the level
    sirs = [0.0]
    ref_rms = _active_rms(tracks[0, cfg.ref_channel], activity[0])
    tracks[0] /= max(ref_rms, 1e-8)
    for s in range(1, n_spk):
        sir_db = _sample_sir(cfg, rng)
        sirs.append(sir_db)
        rms = _active_rms(tracks[s, cfg.ref_channel], activity[s])
        tracks[s] *= 10.0 ** (-sir_db / 20.0) / max(rms, 1e-8)

    mix = tracks.sum(axis=0)

    labels = build_labels(
        [activity[s] for s in range(n_spk)],
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        max_speakers=cfg.max_speakers_label,
        n_spk_streams=cfg.n_spk_streams,
        occupancy=cfg.label_occupancy,
    )
    count = labels["count"]

    # ---- anti-shortcut level policy
    if policy == "flat":
        mix, gain = flatten_level(
            mix,
            cfg.n_fft,
            cfg.hop_length,
            cfg.flatten_max_gain_db,
            int(cfg.flatten_smooth_ms / 1000.0 * fs / cfg.hop_length),
            ref_channel=cfg.ref_channel,
        )
        tracks = tracks * gain[None, None, :]
    elif policy == "anticorrelated":
        extra = -cfg.anticorrelated_db * np.maximum(count.astype(np.float64) - 1.0, 0.0)
        mix, gain = flatten_level(
            mix,
            cfg.n_fft,
            cfg.hop_length,
            cfg.flatten_max_gain_db,
            int(cfg.flatten_smooth_ms / 1000.0 * fs / cfg.hop_length),
            extra_env_db=extra,
            ref_channel=cfg.ref_channel,
        )
        tracks = tracks * gain[None, None, :]

    # ---- noise, after room rendering, with label-independent SNR
    snr_db = None
    if noise_bank is not None and rng.random() < cfg.noise_prob:
        noise = noise_bank.sample(cfg.n_mics, n_samples, room.mic_pos if room is not None else None, rng)
        speech_mask = count > 0
        speech_rms = _active_rms(mix[cfg.ref_channel], _frames_to_samples(speech_mask, cfg, n_samples))
        noise_rms = float(np.sqrt(np.mean(noise[cfg.ref_channel] ** 2) + 1e-20))
        snr_db = float(rng.uniform(*cfg.snr_db_range))
        scale = speech_rms / max(noise_rms, 1e-8) * 10.0 ** (-snr_db / 20.0)
        mix = mix + noise * scale

    # ---- class-independent post-mix loudness, then headroom management
    target_rms = 10.0 ** (rng.uniform(*cfg.target_rms_dbfs) / 20.0)
    cur = float(np.sqrt(np.mean(mix[cfg.ref_channel] ** 2) + 1e-20))
    scale = target_rms / max(cur, 1e-8) * 10.0 ** (rng.uniform(*cfg.global_gain_db) / 20.0)
    mix = mix * scale
    tracks = tracks * scale
    if rng.random() < cfg.limiter_prob:
        mix = soft_limiter(mix, 10.0 ** (-cfg.headroom_db / 20.0))
    peak = float(np.abs(mix).max())
    ceiling = 10.0 ** (-cfg.headroom_db / 20.0)
    if peak > ceiling:
        mix = mix * (ceiling / peak)
        tracks = tracks * (ceiling / peak)

    n_frames = count.shape[0]
    level = np.log(frame_rms(mix[cfg.ref_channel], cfg.n_fft, cfg.hop_length)[:n_frames] + 1e-8).astype(np.float32)
    cls_soft = soften_class_targets(labels["cls"], cfg.max_speakers_label + 1, cfg.label_smooth_frames)

    meta = {
        "n_speakers": n_spk,
        "speakers": speakers,
        "same_speaker": same_speaker,
        "level_policy": policy,
        "sir_db": sirs,
        "snr_db": snr_db,
        "rt60": float(room.rt60) if room is not None else None,
        "room_id": int(room.room_id) if room is not None else None,
        "overlap_ratio": float((count >= 2).mean()) if n_frames else 0.0,
        "speech_ratio": float((count >= 1).mean()) if n_frames else 0.0,
        "rms_dbfs": float(20.0 * np.log10(np.sqrt(np.mean(mix[cfg.ref_channel] ** 2)) + 1e-12)),
        "peak": float(np.abs(mix).max()),
        "clipped": bool(np.abs(mix).max() >= 0.999),
    }
    return SimulatedMixture(
        wav=mix.astype(np.float32),
        cls=labels["cls"],
        cls_soft=cls_soft,
        spk=labels["spk"],
        count=count,
        level=level,
        meta=meta,
        speaker_tracks=tracks.astype(np.float32) if cfg.return_speaker_tracks else None,
    )


def _active_rms(x: np.ndarray, active: np.ndarray) -> float:
    if active.any():
        return float(np.sqrt(np.mean(x[active] ** 2) + 1e-20))
    return float(np.sqrt(np.mean(x**2) + 1e-20))


def _frames_to_samples(frame_mask: np.ndarray, cfg: SimConfig, n_samples: int) -> np.ndarray:
    out = np.zeros(n_samples, dtype=bool)
    for t in np.where(frame_mask)[0]:
        out[t * cfg.hop_length : min(n_samples, t * cfg.hop_length + cfg.n_fft)] = True
    if not out.any():
        out[:] = True
    return out
