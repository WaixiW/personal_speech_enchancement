"""Room impulse responses for multi-channel overlap simulation.

Two things matter for overlap detection and are easy to get wrong:

1. **Every speaker needs their own RIR from the same room.**  Convolving an
   already-summed mixture with a single RIR puts all speakers at one position,
   destroys the spatial cues that make multi-channel OSD work, and gives every
   overlapped frame the same reverberant colouring - a shortcut of its own.
2. **Rooms must be disjoint across train/dev/test.**  :class:`RIRBank` derives
   room parameters from a split-specific seed sequence, so a room can never leak
   from training into evaluation.

The image-source method here is self-contained (numpy only).  Measured RIRs are
supported through :class:`RealRIRBank` and should be preferred for the final
fine-tuning stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["RIRConfig", "Room", "RIRBank", "RealRIRBank", "chime3_array", "circular_array", "ism_rir"]

SPEED_OF_SOUND = 343.0


def chime3_array() -> np.ndarray:
    """6-microphone tablet array (CHiME-3 geometry), metres, centred at origin."""
    return np.array(
        [
            [-0.1, 0.095, 0.0],
            [0.0, 0.095, 0.0],
            [0.1, 0.095, 0.0],
            [-0.1, -0.095, 0.0],
            [0.0, -0.095, 0.0],
            [0.1, -0.095, 0.0],
        ]
    )


def circular_array(n_mics: int = 6, radius: float = 0.0425) -> np.ndarray:
    ang = np.arange(n_mics) * 2 * np.pi / n_mics
    return np.stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(n_mics)], axis=-1)


def _rotate_z(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T


def ism_rir(
    room_dim: Sequence[float],
    src_pos: Sequence[float],
    mic_pos: np.ndarray,
    fs: int = 16000,
    rt60: float = 0.3,
    max_order: int = 6,
    rir_len: Optional[int] = None,
    n_taps: int = 17,
    c: float = SPEED_OF_SOUND,
) -> np.ndarray:
    """Image-source-method RIR.

    Args:
        room_dim: ``(Lx, Ly, Lz)`` in metres.
        src_pos: source position in metres.
        mic_pos: ``[C, 3]`` microphone positions in metres.
        rt60: target reverberation time; the wall reflection coefficient follows
            Sabine's formula.
        max_order: image order per axis.

    Returns:
        ``[C, rir_len]`` impulse responses.
    """
    room = np.asarray(room_dim, dtype=np.float64)
    src = np.asarray(src_pos, dtype=np.float64)
    mics = np.asarray(mic_pos, dtype=np.float64).reshape(-1, 3)
    if rir_len is None:
        rir_len = int(max(0.05, rt60 * 1.2) * fs)

    volume = float(np.prod(room))
    surface = 2.0 * (room[0] * room[1] + room[0] * room[2] + room[1] * room[2])
    alpha = float(np.clip(0.161 * volume / (max(rt60, 1e-3) * surface), 1e-3, 0.99))
    refl = float(np.sqrt(1.0 - alpha))

    orders = np.arange(-max_order, max_order + 1)
    nx, ny, nz = np.meshgrid(orders, orders, orders, indexing="ij")
    n_grid = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=-1).astype(np.float64)

    positions, amps = [], []
    for px in (0, 1):
        for py in (0, 1):
            for pz in (0, 1):
                p = np.array([px, py, pz], dtype=np.float64)
                mirrored = (1.0 - 2.0 * p) * src
                pos = mirrored[None, :] + 2.0 * n_grid * room[None, :]
                order = np.abs(n_grid - p[None, :]).sum(axis=-1) + np.abs(n_grid).sum(axis=-1)
                positions.append(pos)
                amps.append(refl ** order)
    positions = np.concatenate(positions, axis=0)
    amps = np.concatenate(amps, axis=0)
    keep = amps > 1e-5
    positions, amps = positions[keep], amps[keep]

    half = n_taps // 2
    offsets = np.arange(-half, half + 1)
    win = 0.5 * (1.0 + np.cos(np.pi * offsets / (half + 1)))
    out = np.zeros((mics.shape[0], rir_len), dtype=np.float64)
    for m in range(mics.shape[0]):
        dist = np.linalg.norm(positions - mics[m][None, :], axis=-1)
        tau = dist / c * fs
        gain = amps / np.maximum(4.0 * np.pi * dist, 1e-3)
        valid = (tau < rir_len - half - 1) & (tau >= 0)
        tau, gain = tau[valid], gain[valid]
        base = np.floor(tau).astype(np.int64)
        frac = tau - base
        idx = base[:, None] + offsets[None, :]
        kern = np.sinc(offsets[None, :] - frac[:, None]) * win[None, :]
        contrib = gain[:, None] * kern
        ok = (idx >= 0) & (idx < rir_len)
        np.add.at(out[m], idx[ok], contrib[ok])
    return out.astype(np.float32)


@dataclass
class RIRConfig:
    fs: int = 16000
    room_x: Tuple[float, float] = (3.0, 8.0)
    room_y: Tuple[float, float] = (3.0, 8.0)
    room_z: Tuple[float, float] = (2.5, 3.5)
    rt60: Tuple[float, float] = (0.15, 0.7)
    mic_height: Tuple[float, float] = (0.8, 1.6)
    src_height: Tuple[float, float] = (1.1, 1.9)
    src_distance: Tuple[float, float] = (0.5, 4.0)
    min_wall_distance: float = 0.4
    min_speaker_separation: float = 0.5
    max_order: int = 6
    array: str = "chime3"
    n_mics: int = 6


@dataclass
class Room:
    dims: np.ndarray
    rt60: float
    mic_pos: np.ndarray  # [C, 3]
    mic_center: np.ndarray
    room_id: int


class RIRBank:
    """Samples rooms and per-source RIRs, with disjoint room sets per split."""

    _SPLIT_OFFSET = {"train": 0, "val": 1_000_000, "dev": 1_000_000, "test": 2_000_000}

    def __init__(self, cfg: RIRConfig, split: str = "train", n_rooms: int = 512, seed: int = 0, cache_size: int = 64) -> None:
        self.cfg = cfg
        self.split = split
        self.n_rooms = n_rooms
        self.seed = seed + self._SPLIT_OFFSET.get(split, 0)
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._cache_size = cache_size
        if cfg.array == "chime3":
            self.geometry = chime3_array()
        elif cfg.array == "circular":
            self.geometry = circular_array(cfg.n_mics)
        else:
            raise ValueError(f"unknown array geometry: {cfg.array}")
        assert self.geometry.shape[0] == cfg.n_mics, (self.geometry.shape, cfg.n_mics)

    # ------------------------------------------------------------------ rooms
    def sample_room(self, rng: np.random.Generator) -> Room:
        room_id = int(rng.integers(0, self.n_rooms))
        room_rng = np.random.default_rng(self.seed * 7919 + room_id)
        cfg = self.cfg
        dims = np.array(
            [
                room_rng.uniform(*cfg.room_x),
                room_rng.uniform(*cfg.room_y),
                room_rng.uniform(*cfg.room_z),
            ]
        )
        rt60 = float(room_rng.uniform(*cfg.rt60))
        center = np.array(
            [
                room_rng.uniform(cfg.min_wall_distance, dims[0] - cfg.min_wall_distance),
                room_rng.uniform(cfg.min_wall_distance, dims[1] - cfg.min_wall_distance),
                room_rng.uniform(*cfg.mic_height),
            ]
        )
        mics = _rotate_z(self.geometry, room_rng.uniform(0, 2 * np.pi)) + center
        return Room(dims=dims, rt60=rt60, mic_pos=mics, mic_center=center, room_id=room_id)

    def sample_source_positions(self, room: Room, n_sources: int, rng: np.random.Generator) -> np.ndarray:
        cfg = self.cfg
        positions: List[np.ndarray] = []
        for _ in range(n_sources):
            for _attempt in range(50):
                dist = rng.uniform(*cfg.src_distance)
                azi = rng.uniform(0, 2 * np.pi)
                pos = room.mic_center + np.array([dist * np.cos(azi), dist * np.sin(azi), 0.0])
                pos[2] = rng.uniform(*cfg.src_height)
                inside = np.all(pos > cfg.min_wall_distance) and np.all(pos < room.dims - cfg.min_wall_distance)
                far = all(np.linalg.norm(pos - q) > cfg.min_speaker_separation for q in positions)
                if inside and far:
                    positions.append(pos)
                    break
            else:
                positions.append(np.clip(room.mic_center + np.array([1.0, 0.0, 0.2]), cfg.min_wall_distance, room.dims - cfg.min_wall_distance))
        return np.stack(positions)

    def rir_for(self, room: Room, src_pos: np.ndarray) -> np.ndarray:
        return ism_rir(
            room.dims,
            src_pos,
            room.mic_pos,
            fs=self.cfg.fs,
            rt60=room.rt60,
            max_order=self.cfg.max_order,
        )

    def sample(self, n_sources: int, rng: np.random.Generator) -> Tuple[Room, List[np.ndarray], np.ndarray]:
        """Returns the room, one RIR per source and the source positions."""
        room = self.sample_room(rng)
        positions = self.sample_source_positions(room, n_sources, rng)
        rirs = [self.rir_for(room, p) for p in positions]
        return room, rirs, positions


class RealRIRBank:
    """Measured RIRs stored as ``[C, L]`` arrays in ``.npy`` files.

    Files are split deterministically by name hash so that a recording session
    cannot appear in two splits.
    """

    def __init__(self, root: str, split: str = "train", ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)) -> None:
        self.root = Path(root)
        files = sorted(self.root.rglob("*.npy"))
        if not files:
            raise FileNotFoundError(f"no .npy RIRs under {root}")
        buckets: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
        for f in files:
            h = (abs(hash(f.stem)) % 1000) / 1000.0
            if h < ratios[0]:
                buckets["train"].append(f)
            elif h < ratios[0] + ratios[1]:
                buckets["val"].append(f)
            else:
                buckets["test"].append(f)
        self.files = buckets[{"dev": "val"}.get(split, split)]
        if not self.files:
            raise ValueError(f"split {split} is empty")

    def sample(self, n_sources: int, rng: np.random.Generator) -> Tuple[Optional[Room], List[np.ndarray], Optional[np.ndarray]]:
        picks = rng.choice(len(self.files), size=n_sources, replace=len(self.files) < n_sources)
        rirs = [np.load(self.files[int(i)]).astype(np.float32) for i in np.atleast_1d(picks)]
        return None, rirs, None
