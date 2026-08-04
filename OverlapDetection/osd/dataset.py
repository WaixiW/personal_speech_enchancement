"""Torch datasets built on top of the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .rir import RIRBank, RIRConfig, RealRIRBank
from .simulate import SimConfig, SimulatedMixture, simulate_session
from .sources import NoiseBank, SourceBank, SyntheticNoiseBank, SyntheticVoiceBank, WavSourceBank

__all__ = ["OSDDataset", "collate_osd", "build_dataset"]


@dataclass
class DataConfig:
    split: str = "train"
    n_items: int = 2000
    seed: int = 0
    n_rooms: int = 512
    gain_perturb_db: float = 24.0  # range of the random gain used by the consistency loss
    source_manifest: Optional[str] = None
    noise_manifest: Optional[str] = None
    synthetic_speakers: int = 40
    level_policy: Optional[str] = None  # force a policy (used by the stress sets)
    n_speakers: Optional[int] = None  # force a speaker count (used by diagnostics)


class OSDDataset(Dataset):
    """Deterministic, on-the-fly simulated dataset.

    Item ``i`` of a given ``(seed, split)`` is always identical, which makes
    validation comparable across runs and lets the diagnostics re-simulate the
    exact same audio with a different level policy.
    """

    def __init__(
        self,
        sim_cfg: SimConfig,
        rir_cfg: RIRConfig,
        data_cfg: DataConfig,
        source_bank: Optional[SourceBank] = None,
        noise_bank: Optional[Any] = None,
        rir_bank: Optional[Any] = None,
    ) -> None:
        self.sim_cfg = sim_cfg
        self.data_cfg = data_cfg
        self.source_bank = source_bank or SyntheticVoiceBank(
            n_speakers=data_cfg.synthetic_speakers, sample_rate=sim_cfg.sample_rate, seed=1234 + _split_seed(data_cfg.split)
        )
        self.noise_bank = noise_bank if noise_bank is not None else SyntheticNoiseBank(sim_cfg.sample_rate)
        self.rir_bank = rir_bank or RIRBank(rir_cfg, split=data_cfg.split, n_rooms=data_cfg.n_rooms, seed=data_cfg.seed)

    def __len__(self) -> int:
        return self.data_cfg.n_items

    def simulate(self, index: int, level_policy: Optional[str] = None, n_speakers: Optional[int] = None) -> SimulatedMixture:
        rng = np.random.default_rng([self.data_cfg.seed, _split_seed(self.data_cfg.split), index])
        return simulate_session(
            self.sim_cfg,
            rng,
            self.source_bank,
            self.rir_bank,
            self.noise_bank,
            level_policy=level_policy or self.data_cfg.level_policy,
            n_speakers=n_speakers if n_speakers is not None else self.data_cfg.n_speakers,
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        mix = self.simulate(index)
        rng = np.random.default_rng([self.data_cfg.seed, 77, index])
        gain_db = float(rng.uniform(-self.data_cfg.gain_perturb_db, self.data_cfg.gain_perturb_db))
        item = {
            "wav": torch.from_numpy(mix.wav),
            "cls": torch.from_numpy(mix.cls),
            "cls_soft": torch.from_numpy(mix.cls_soft),
            "spk": torch.from_numpy(mix.spk),
            "count": torch.from_numpy(mix.count),
            "level": torch.from_numpy(mix.level),
            "gain_db": torch.tensor(gain_db, dtype=torch.float32),
            "meta": mix.meta,
        }
        return item


def _split_seed(split: str) -> int:
    return {"train": 0, "val": 1, "dev": 1, "test": 2}.get(split, 3)


def collate_osd(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad to the longest item and build a frame mask."""
    n_samples = max(b["wav"].shape[-1] for b in batch)
    n_frames = max(b["cls"].shape[0] for b in batch)
    n_cls = batch[0]["cls_soft"].shape[-1]
    n_spk = batch[0]["spk"].shape[-1]
    B, C = len(batch), batch[0]["wav"].shape[0]
    wav = torch.zeros(B, C, n_samples)
    cls = torch.zeros(B, n_frames, dtype=torch.long)
    cls_soft = torch.zeros(B, n_frames, n_cls)
    spk = torch.zeros(B, n_frames, n_spk)
    count = torch.zeros(B, n_frames, dtype=torch.long)
    level = torch.zeros(B, n_frames)
    mask = torch.zeros(B, n_frames)
    gain_db = torch.zeros(B)
    for i, b in enumerate(batch):
        L, T = b["wav"].shape[-1], b["cls"].shape[0]
        wav[i, :, :L] = b["wav"]
        cls[i, :T] = b["cls"]
        cls_soft[i, :T] = b["cls_soft"]
        spk[i, :T] = b["spk"]
        count[i, :T] = b["count"]
        level[i, :T] = b["level"]
        mask[i, :T] = 1.0
        gain_db[i] = b["gain_db"]
    # normalise the energy-probe target: the probe should be unable to recover it
    # from the trunk, so it is standardised over valid frames only
    valid = mask > 0
    if valid.any():
        mu = level[valid].mean()
        sd = level[valid].std().clamp_min(1e-4)
        level = (level - mu) / sd * mask
    return {
        "wav": wav,
        "cls": cls,
        "cls_soft": cls_soft,
        "spk": spk,
        "count": count,
        "level": level,
        "mask": mask,
        "gain_db": gain_db,
        "meta": [b["meta"] for b in batch],
    }


def build_dataset(cfg: Dict[str, Any], split: str) -> OSDDataset:
    """Build a dataset from a plain config dict (see ``configs/*.yaml``)."""
    sim_cfg = SimConfig(**cfg.get("sim", {}))
    rir_cfg = RIRConfig(**cfg.get("rir", {}))
    data_kwargs = dict(cfg.get("data", {}))
    per_split = data_kwargs.pop("splits", {}).get(split, {})
    data_cfg = DataConfig(split=split, **{**data_kwargs, **per_split})

    source_bank: Optional[SourceBank] = None
    if data_cfg.source_manifest:
        source_bank = WavSourceBank(data_cfg.source_manifest, sample_rate=sim_cfg.sample_rate)
    noise_bank: Optional[Any] = None
    if data_cfg.noise_manifest:
        noise_bank = NoiseBank(data_cfg.noise_manifest, sample_rate=sim_cfg.sample_rate, split=split)
    rir_bank: Optional[Any] = None
    real_rir_root = cfg.get("real_rir_root")
    if real_rir_root:
        rir_bank = RealRIRBank(real_rir_root, split=split)
    return OSDDataset(sim_cfg, rir_cfg, data_cfg, source_bank=source_bank, noise_bank=noise_bank, rir_bank=rir_bank)
