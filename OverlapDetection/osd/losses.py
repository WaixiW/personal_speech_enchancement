"""Training objective for the overlap detector.

Terms, in order of importance:

``ce``          class cross-entropy on the factorised posterior, with optional soft
                (boundary-ramped) targets, class weights and focal down-weighting.
``spk``         permutation-invariant BCE on the auxiliary per-speaker activity
                streams.  Predicting *who* is talking, not just *how many*, forces
                speaker-discriminative structure into the trunk; a detector that
                only tracked energy could not solve it.
``consistency`` symmetric KL between the posterior of a chunk and of the same chunk
                after a random global gain.  With the gain-invariant front-end this
                term is zero by construction, which makes it a permanent regression
                test on the invariance rather than a crutch.
``energy_adv``  a gradient-reversed probe that tries to regress frame loudness from
                the trunk.  Its loss should stay near the variance of the target;
                if it drops, loudness has leaked into the representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .model import OSDOutput

__all__ = ["LossConfig", "OSDObjective", "align_delay"]


@dataclass
class LossConfig:
    class_weights: Optional[Sequence[float]] = None
    focal_gamma: float = 0.0
    w_ce: float = 1.0
    w_spk: float = 0.3
    w_consistency: float = 1.0
    w_energy_adv: float = 0.1


def align_delay(n_frames: int, delay: int) -> Tuple[slice, slice]:
    """Slices that align model outputs with targets under ``label_delay_frames``.

    A strictly causal network that is asked to predict the label of frame
    ``t - delay`` at output step ``t`` effectively gets ``delay`` frames of
    lookahead, without any change to the streaming machinery.
    """
    if delay <= 0:
        return slice(0, n_frames), slice(0, n_frames)
    return slice(delay, n_frames), slice(0, n_frames - delay)


class OSDObjective(nn.Module):
    def __init__(self, cfg: LossConfig, n_classes: int = 3) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_classes = n_classes
        weights = torch.ones(n_classes) if cfg.class_weights is None else torch.tensor(list(cfg.class_weights), dtype=torch.float32)
        assert weights.numel() == n_classes, (weights.numel(), n_classes)
        self.register_buffer("class_weights", weights, persistent=False)

    def forward(
        self,
        out: OSDOutput,
        targets: Dict[str, Tensor],
        out_perturbed: Optional[OSDOutput] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        cfg = self.cfg
        log_probs = out.log_probs  # [B, T, K]
        soft = targets["cls_soft"]  # [B, T, K]
        hard = targets["cls"]  # [B, T]
        mask = targets.get("mask")
        if mask is None:
            mask = torch.ones_like(hard, dtype=log_probs.dtype)
        mask = mask.to(log_probs.dtype)
        denom = mask.sum().clamp_min(1.0)

        w = self.class_weights[hard.clamp(0, self.n_classes - 1)]
        ce = -(soft * log_probs).sum(-1)
        if cfg.focal_gamma > 0:
            with torch.no_grad():
                p_t = (soft * log_probs.exp()).sum(-1).clamp(1e-6, 1.0)
            ce = ce * (1.0 - p_t).pow(cfg.focal_gamma)
        ce = (ce * w * mask).sum() / denom

        parts: Dict[str, Tensor] = {"ce": ce.detach()}
        loss = cfg.w_ce * ce

        if cfg.w_spk > 0 and "spk" in targets and out.spk_logits.shape[-1] > 0:
            spk = self._pit_bce(out.spk_logits, targets["spk"], mask)
            parts["spk"] = spk.detach()
            loss = loss + cfg.w_spk * spk

        if cfg.w_consistency > 0 and out_perturbed is not None:
            cons = self._sym_kl(log_probs, out_perturbed.log_probs, mask)
            parts["consistency"] = cons.detach()
            loss = loss + cfg.w_consistency * cons

        if cfg.w_energy_adv > 0 and "level" in targets:
            tgt = targets["level"]
            adv = (((out.energy_pred - tgt) ** 2) * mask).sum() / denom
            parts["energy_adv"] = adv.detach()
            loss = loss + cfg.w_energy_adv * adv
            with torch.no_grad():
                var = (((tgt - (tgt * mask).sum() / denom) ** 2) * mask).sum() / denom
                parts["energy_probe_r2"] = (1.0 - adv / var.clamp_min(1e-8)).detach()

        parts["loss"] = loss.detach()
        return loss, parts

    @staticmethod
    def _pit_bce(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        """BCE minimised over permutations of the speaker streams."""
        best = None
        denom = mask.sum().clamp_min(1.0) * logits.shape[-1]
        for perm in permutations(range(logits.shape[-1])):
            permuted = target[..., list(perm)]
            bce = F.binary_cross_entropy_with_logits(logits, permuted, reduction="none").sum(-1)
            value = (bce * mask).sum() / denom
            best = value if best is None else torch.minimum(best, value)
        return best

    @staticmethod
    def _sym_kl(log_p: Tensor, log_q: Tensor, mask: Tensor) -> Tensor:
        p, q = log_p.exp(), log_q.exp()
        kl = (p * (log_p - log_q)).sum(-1) + (q * (log_q - log_p)).sum(-1)
        return (kl * mask).sum() / mask.sum().clamp_min(1.0) * 0.5
