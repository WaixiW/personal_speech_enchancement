"""Speech and noise sources for the overlap simulator.

:class:`WavSourceBank` is what should be used for real training: a manifest that
groups utterances by speaker, so mixtures can be built from *different* speakers
(and, for hard positives, from the same speaker at two positions).

:class:`SyntheticVoiceBank` generates voice-like signals - harmonic stack with a
moving F0, speaker-specific formants and phone-like segmentation.  It exists so
that the whole pipeline (simulation, training, diagnostics, streaming) can be
exercised without any corpus, and so unit tests stay fast and deterministic.  It
is not a substitute for real speech.

Noise: :class:`NoiseBank` reads multi-channel or single-channel noise files, and
:func:`diffuse_noise` synthesises spatially diffuse noise with the theoretical
sinc coherence of an ideal diffuse field, which is what a real room's noise floor
looks like to a compact array.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["SourceBank", "WavSourceBank", "SyntheticVoiceBank", "NoiseBank", "SyntheticNoiseBank", "diffuse_noise"]


class SourceBank:
    """Interface: sample an utterance for a speaker id."""

    @property
    def speakers(self) -> List[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def sample_speakers(self, n: int, rng: np.random.Generator) -> List[str]:
        spk = self.speakers
        idx = rng.choice(len(spk), size=n, replace=len(spk) < n)
        return [spk[int(i)] for i in np.atleast_1d(idx)]

    def utterance(self, speaker: str, min_samples: int, rng: np.random.Generator) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class WavSourceBank(SourceBank):
    """Speaker-grouped wav manifest.

    The manifest is either a JSON dict ``{speaker_id: [path, ...]}`` or a plain
    text file with ``speaker_id<TAB>path`` per line.
    """

    def __init__(self, manifest: str, sample_rate: int = 16000, min_utt_seconds: float = 0.5) -> None:
        import soundfile as sf  # imported lazily so the synthetic path needs no dependency

        self._sf = sf
        self.sample_rate = sample_rate
        self.min_utt_seconds = min_utt_seconds
        path = Path(manifest)
        if path.suffix == ".json":
            data = json.loads(path.read_text())
        else:
            data = {}
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                spk, wav = line.split(None, 1)
                data.setdefault(spk, []).append(wav.strip())
        self._data = {k: list(v) for k, v in data.items() if v}
        if not self._data:
            raise ValueError(f"empty manifest: {manifest}")
        self._keys = sorted(self._data)

    @property
    def speakers(self) -> List[str]:
        return self._keys

    def utterance(self, speaker: str, min_samples: int, rng: np.random.Generator) -> np.ndarray:
        files = self._data[speaker]
        chunks: List[np.ndarray] = []
        total = 0
        while total < min_samples:
            path = files[int(rng.integers(0, len(files)))]
            wav, sr = self._sf.read(path, dtype="float32", always_2d=True)
            wav = wav[:, 0]
            if sr != self.sample_rate:
                wav = _resample_poly(wav, sr, self.sample_rate)
            if wav.size < int(self.min_utt_seconds * self.sample_rate):
                continue
            chunks.append(wav)
            total += wav.size
        out = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return out[:max(min_samples, int(0.5 * self.sample_rate))]


def _resample_poly(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


class SyntheticVoiceBank(SourceBank):
    """Deterministic voice-like source generator (no corpus required)."""

    def __init__(self, n_speakers: int = 40, sample_rate: int = 16000, seed: int = 1234) -> None:
        self.sample_rate = sample_rate
        self._keys = [f"syn{idx:03d}" for idx in range(n_speakers)]
        self._seed = seed

    @property
    def speakers(self) -> List[str]:
        return self._keys

    def _profile(self, speaker: str) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self._seed + abs(hash(speaker)) % 100000)
        f0 = float(rng.uniform(85, 240))
        formants = np.sort(rng.uniform([300, 900, 2100], [900, 2100, 3400]))
        bandwidths = rng.uniform([60, 90, 120], [140, 200, 280])
        return {"f0": f0, "formants": formants, "bandwidths": bandwidths, "jitter": float(rng.uniform(0.01, 0.05))}

    def utterance(self, speaker: str, min_samples: int, rng: np.random.Generator) -> np.ndarray:
        prof = self._profile(speaker)
        fs = self.sample_rate
        n = int(min_samples)
        t = np.arange(n) / fs
        # slowly moving F0 with speaker-specific jitter
        f0 = prof["f0"] * (1.0 + prof["jitter"] * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * t + rng.uniform(0, 6.28)))
        phase = 2 * np.pi * np.cumsum(f0) / fs
        sig = np.zeros(n)
        n_harm = int(fs / 2 / prof["f0"]) - 1
        for h in range(1, min(n_harm, 60) + 1):
            freq = h * prof["f0"]
            gain = 1.0 / h
            for centre, bw in zip(prof["formants"], prof["bandwidths"]):
                gain += 0.9 / (1.0 + ((freq - centre) / bw) ** 2)
            sig += gain / h * np.sin(h * phase + rng.uniform(0, 6.28))
        # phone-like segmentation: voiced / unvoiced / short pauses
        env = np.zeros(n)
        pos = 0
        while pos < n:
            seg = int(rng.uniform(0.04, 0.22) * fs)
            kind = rng.random()
            end = min(n, pos + seg)
            if kind < 0.65:
                env[pos:end] = rng.uniform(0.6, 1.0)
            elif kind < 0.85:
                env[pos:end] = rng.uniform(0.15, 0.4)
                sig[pos:end] += rng.normal(0, 0.6, end - pos)  # fricative energy
            pos = end
        # smooth the envelope so onsets are not clicks
        k = int(0.01 * fs)
        env = np.convolve(env, np.hanning(k) / np.hanning(k).sum(), mode="same")
        out = sig * env
        peak = np.abs(out).max()
        return (out / max(peak, 1e-8) * 0.5).astype(np.float32)


class NoiseBank:
    """Noise from files.  Single-channel files are turned into diffuse fields."""

    def __init__(self, manifest: str, sample_rate: int = 16000, split: str = "train", ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)) -> None:
        import soundfile as sf

        self._sf = sf
        self.sample_rate = sample_rate
        files = [line.strip() for line in Path(manifest).read_text().splitlines() if line.strip()]
        buckets: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
        for f in files:
            h = (abs(hash(Path(f).stem)) % 1000) / 1000.0
            if h < ratios[0]:
                buckets["train"].append(f)
            elif h < ratios[0] + ratios[1]:
                buckets["val"].append(f)
            else:
                buckets["test"].append(f)
        self.files = buckets[{"dev": "val"}.get(split, split)]
        if not self.files:
            raise ValueError(f"noise split {split} is empty")

    def sample(self, n_channels: int, n_samples: int, mic_pos: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        path = self.files[int(rng.integers(0, len(self.files)))]
        wav, sr = self._sf.read(path, dtype="float32", always_2d=True)
        if sr != self.sample_rate:
            wav = np.stack([_resample_poly(wav[:, c], sr, self.sample_rate) for c in range(wav.shape[1])], axis=-1)
        while wav.shape[0] < n_samples:
            wav = np.concatenate([wav, wav], axis=0)
        start = int(rng.integers(0, wav.shape[0] - n_samples + 1))
        wav = wav[start : start + n_samples]
        if wav.shape[1] >= n_channels:
            return wav[:, :n_channels].T.copy()
        return diffuse_noise(wav[:, 0], n_channels, mic_pos, self.sample_rate, rng)


class SyntheticNoiseBank:
    """Coloured, spatially diffuse noise; used when no noise corpus is available."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def sample(self, n_channels: int, n_samples: int, mic_pos: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        slope = rng.uniform(-1.5, 0.0)  # from pink-ish to white
        mono = _colored_noise(n_samples, slope, rng)
        # occasional stationary hum plus transients, both label independent
        if rng.random() < 0.3:
            f = rng.uniform(45, 130)
            mono += 0.3 * np.sin(2 * np.pi * f * np.arange(n_samples) / self.sample_rate)
        if rng.random() < 0.3:
            for _ in range(int(rng.integers(1, 5))):
                pos = int(rng.integers(0, max(1, n_samples - 800)))
                mono[pos : pos + 800] += rng.normal(0, 1.0, 800) * np.hanning(800)
        return diffuse_noise(mono.astype(np.float32), n_channels, mic_pos, self.sample_rate, rng)


def _colored_noise(n: int, slope: float, rng: np.random.Generator) -> np.ndarray:
    spec = rng.normal(0, 1, n // 2 + 1) + 1j * rng.normal(0, 1, n // 2 + 1)
    freqs = np.maximum(np.arange(spec.size), 1.0)
    spec *= freqs ** (slope / 2.0)
    out = np.fft.irfft(spec, n=n)
    return out / (np.abs(out).max() + 1e-8)


def diffuse_noise(
    mono: np.ndarray,
    n_channels: int,
    mic_pos: Optional[np.ndarray],
    sample_rate: int = 16000,
    rng: Optional[np.random.Generator] = None,
    n_fft: int = 512,
) -> np.ndarray:
    """Generate an ideal diffuse field with ``sinc`` inter-channel coherence.

    Independent noise realisations are mixed per frequency with the Cholesky
    factor of the theoretical coherence matrix ``sinc(2 pi f d / c)``.  The result
    has the low-coherence-at-high-frequency behaviour of real room noise, which
    matters because coherence is one of the features the detector relies on.
    """
    rng = rng or np.random.default_rng()
    n = mono.shape[-1]
    if mic_pos is None:
        mic_pos = circular_positions(n_channels)
    dist = np.linalg.norm(mic_pos[:, None, :] - mic_pos[None, :, :], axis=-1)
    hop = n_fft // 2
    win = np.hanning(n_fft)
    pad = (-(n - n_fft) % hop) + n_fft
    src = np.stack([_colored_noise(n + pad, -1.0, rng) for _ in range(n_channels)], axis=0)
    frames = 1 + (n + pad - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    mixers = np.zeros((freqs.size, n_channels, n_channels), dtype=np.float64)
    for fi, f in enumerate(freqs):
        coh = np.sinc(2.0 * f * dist / 343.0)
        coh = coh + np.eye(n_channels) * 1e-3
        w, v = np.linalg.eigh(coh)
        mixers[fi] = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T
    out = np.zeros((n_channels, n + pad))
    norm = np.zeros(n + pad)
    for t in range(frames):
        sl = slice(t * hop, t * hop + n_fft)
        seg = src[:, sl] * win
        spec = np.fft.rfft(seg, axis=-1)  # [C, F]
        mixed = np.einsum("fcd,df->cf", mixers, spec)
        out[:, sl] += np.fft.irfft(mixed, n=n_fft, axis=-1) * win
        norm[sl] += win ** 2
    out = out[:, :n] / np.maximum(norm[:n], 1e-8)
    scale = np.abs(mono).max() / (np.abs(out).max() + 1e-8)
    return (out * scale).astype(np.float32)


def circular_positions(n_channels: int, radius: float = 0.05) -> np.ndarray:
    ang = np.arange(n_channels) * 2 * np.pi / max(n_channels, 1)
    return np.stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(n_channels)], axis=-1)
