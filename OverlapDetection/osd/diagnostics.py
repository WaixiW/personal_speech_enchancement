"""Shortcut audits: proving the detector does not just measure loudness.

A high F1 on an in-distribution test set is *not* evidence that a model detects
multiple speakers.  The audits below are cheap, and each one targets a specific
way the energy shortcut shows up:

``energy_only_baseline``  fits a logistic regression on scalar loudness features
                          (RMS, peak, crest factor, zero-crossing rate, spectral
                          flatness).  If it scores well, the *data* leaks the
                          label and no architecture will save you.
``gain_sweep``            applies -24..+24 dB of global gain.  The posterior must
                          not move.
``rms_stratified``        metrics inside RMS deciles, plus a histogram-matched
                          subset where the two classes have the same loudness
                          distribution.
``sir_sweep``             recall as a function of the interfering speaker's level;
                          the honest measure of "can it hear a quiet second voice".
``energy_probe``          linear probe from the trunk representation to frame
                          loudness.  A high R^2 means loudness is encoded even if
                          the head does not appear to use it.
``level_policy_report``   metrics under natural / loudness-flattened /
                          anti-correlated mixtures.  A shortcut model collapses on
                          the last one.
``clipping_audit``        checks that clipping and limiting are not class-dependent
                          artefacts in the data itself.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .dataset import OSDDataset, collate_osd
from .metrics import average_precision, best_threshold, frame_metrics, stratified_report
from .model import StreamingOSDNet

__all__ = [
    "collect",
    "energy_only_baseline",
    "gain_sweep",
    "rms_stratified",
    "sir_sweep",
    "energy_probe",
    "level_policy_report",
    "clipping_audit",
    "run_audit",
    "format_audit",
]


# --------------------------------------------------------------------------- utils
def frame_rms_torch(wav: Tensor, n_fft: int, hop_length: int) -> Tensor:
    """``[B, L] -> [B, T]`` short-time RMS on the label frame grid."""
    if wav.shape[-1] < n_fft:
        return wav.new_zeros(wav.shape[0], 0)
    frames = wav.unfold(-1, n_fft, hop_length)
    return frames.pow(2).mean(-1).clamp_min(1e-20).sqrt()


def scalar_frame_features(wav: Tensor, n_fft: int, hop_length: int) -> Tensor:
    """Loudness-ish scalars per frame: the feature set a shortcut model would use."""
    frames = wav.unfold(-1, n_fft, hop_length)  # [B, T, n_fft]
    rms = frames.pow(2).mean(-1).clamp_min(1e-20).sqrt()
    peak = frames.abs().amax(-1).clamp_min(1e-20)
    crest = peak / rms
    zcr = (frames[..., 1:] * frames[..., :-1] < 0).float().mean(-1)
    spec = torch.fft.rfft(frames * torch.hann_window(n_fft, device=wav.device), dim=-1).abs().clamp_min(1e-12)
    flatness = (spec.log().mean(-1) - spec.mean(-1).log()).exp()
    log_rms = rms.log()
    d_rms = torch.cat([log_rms[:, :1] * 0, log_rms[:, 1:] - log_rms[:, :-1]], dim=1)
    return torch.stack([log_rms, peak.log(), crest, zcr, flatness, d_rms], dim=-1)


def _batched(dataset: OSDDataset, indices: Sequence[int], batch_size: int = 4) -> Iterable[Dict[str, Any]]:
    buf: List[Dict[str, Any]] = []
    for i in indices:
        buf.append(dataset[int(i)])
        if len(buf) == batch_size:
            yield collate_osd(buf)
            buf = []
    if buf:
        yield collate_osd(buf)


@torch.no_grad()
def collect(
    model: Optional[StreamingOSDNet],
    dataset: OSDDataset,
    indices: Sequence[int],
    device: torch.device = torch.device("cpu"),
    batch_size: int = 4,
    gain_db: float = 0.0,
) -> Dict[str, Tensor]:
    """Run the model over ``indices`` and gather everything the audits need."""
    scores, logits, targets, masks, levels, rms, trunks, metas = [], [], [], [], [], [], [], []
    n_fft = dataset.sim_cfg.n_fft
    hop = dataset.sim_cfg.hop_length
    delay = model.cfg.label_delay_frames if model is not None else 0
    for batch in _batched(dataset, indices, batch_size):
        wav = batch["wav"].to(device) * (10.0 ** (gain_db / 20.0))
        target = (batch["count"] >= 2).float()
        mask = batch["mask"]
        r = frame_rms_torch(batch["wav"][:, dataset.sim_cfg.ref_channel], n_fft, hop)
        if model is not None:
            out = model(wav)
            T = min(out.log_probs.shape[1], target.shape[1])
            sl_out = slice(delay, T)
            sl_tgt = slice(0, T - delay)
            scores.append(out.overlap_prob()[:, sl_out].cpu())
            logits.append(out.overlap_logit[:, sl_out].cpu())
            trunks.append(out.trunk[:, sl_out].cpu())
            targets.append(target[:, sl_tgt])
            masks.append(mask[:, sl_tgt])
            levels.append(batch["level"][:, sl_tgt])
            rms.append(r[:, sl_tgt])
        else:
            targets.append(target)
            masks.append(mask)
            levels.append(batch["level"])
            rms.append(r[:, : target.shape[1]])
        metas.extend(batch["meta"])
    pad = lambda xs: torch.cat([F.pad(x, (0, max(t.shape[1] for t in xs) - x.shape[1])) for x in xs], dim=0)  # noqa: E731
    out: Dict[str, Any] = {
        "target": pad(targets),
        "mask": pad(masks),
        "level": pad(levels),
        "rms": pad(rms),
        "meta": metas,
    }
    if model is not None:
        out["scores"] = pad(scores)
        out["logits"] = pad(logits)
        out["trunk"] = torch.cat(
            [F.pad(t, (0, 0, 0, max(x.shape[1] for x in trunks) - t.shape[1])) for t in trunks], dim=0
        )
    return out


# ---------------------------------------------------------------------- the audits
def energy_only_baseline(
    dataset: OSDDataset,
    indices: Sequence[int],
    batch_size: int = 4,
    steps: int = 400,
    lr: float = 0.1,
) -> Dict[str, float]:
    """How far can a model get using loudness scalars alone?

    This is a property of the *dataset*, not of the detector.  On well-constructed
    data the average precision should be close to the overlap prior.
    """
    feats, labels, masks = [], [], []
    n_fft, hop = dataset.sim_cfg.n_fft, dataset.sim_cfg.hop_length
    for batch in _batched(dataset, indices, batch_size):
        f = scalar_frame_features(batch["wav"][:, dataset.sim_cfg.ref_channel], n_fft, hop)
        T = min(f.shape[1], batch["count"].shape[1])
        feats.append(f[:, :T])
        labels.append((batch["count"][:, :T] >= 2).float())
        masks.append(batch["mask"][:, :T])
    X = torch.cat([f.reshape(-1, f.shape[-1]) for f in feats])
    y = torch.cat([l.reshape(-1) for l in labels])
    m = torch.cat([mm.reshape(-1) for mm in masks]) > 0
    X, y = X[m], y[m]
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
    n_train = int(0.7 * X.shape[0])
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
    tr, te = perm[:n_train], perm[n_train:]
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    pos_weight = ((1 - y[tr]).sum() / y[tr].sum().clamp_min(1)).clamp(1e-3, 1e3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X[tr] @ w + b, y[tr], pos_weight=pos_weight)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logit = X[te] @ w + b
        prob = torch.sigmoid(logit).unsqueeze(0)
        tgt = y[te].unsqueeze(0)
        ap = average_precision(prob, tgt)
        th, f1 = best_threshold(prob, tgt)
    return {
        "average_precision": ap,
        "best_f1": f1,
        "overlap_prior": float(y[te].mean()),
        "ap_over_prior": ap / max(float(y[te].mean()), 1e-9),
    }


@torch.no_grad()
def gain_sweep(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    indices: Sequence[int],
    gains_db: Sequence[float] = (-24.0, -12.0, 0.0, 12.0, 24.0),
    device: torch.device = torch.device("cpu"),
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Posterior stability under a global gain that leaves the labels untouched."""
    ref = collect(model, dataset, indices, device, batch_size, gain_db=0.0)
    out: Dict[str, Any] = {"per_gain": {}}
    max_dev = 0.0
    for g in gains_db:
        cur = collect(model, dataset, indices, device, batch_size, gain_db=g)
        m = frame_metrics(cur["scores"], cur["target"], cur["mask"])
        m["average_precision"] = average_precision(cur["scores"], cur["target"], cur["mask"])
        valid = ref["mask"] > 0
        dev = float((cur["scores"] - ref["scores"]).abs()[valid].max()) if valid.any() else 0.0
        m["max_prob_deviation"] = dev
        max_dev = max(max_dev, dev)
        out["per_gain"][f"{g:+.0f}dB"] = m
    out["max_prob_deviation"] = max_dev
    return out


@torch.no_grad()
def rms_stratified(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    indices: Sequence[int],
    device: torch.device = torch.device("cpu"),
    batch_size: int = 4,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Metrics per loudness decile, plus a loudness-matched subset."""
    data = collect(model, dataset, indices, device, batch_size)
    valid = data["mask"] > 0
    log_rms = data["rms"].clamp_min(1e-12).log10() * 20.0
    q = torch.quantile(log_rms[valid], torch.linspace(0, 1, n_bins + 1))
    edges = [float(x) for x in q]
    report = stratified_report(data["scores"], data["target"], log_rms, edges, data["mask"].float())
    matched_mask = _histogram_match_mask(log_rms, data["target"], data["mask"], n_bins=20)
    matched = frame_metrics(data["scores"], data["target"], matched_mask)
    matched["average_precision"] = average_precision(data["scores"], data["target"], matched_mask)
    matched["kept_frames"] = int(matched_mask.sum())
    return {"by_rms_dbfs": report, "loudness_matched": matched}


def _histogram_match_mask(values: Tensor, target: Tensor, mask: Tensor, n_bins: int = 20) -> Tensor:
    """Subsample frames so both classes share the same distribution of ``values``."""
    valid = mask > 0
    out = torch.zeros_like(mask)
    v = values[valid]
    if v.numel() == 0:
        return out
    lo, hi = float(v.min()), float(v.max()) + 1e-6
    bins = ((values - lo) / (hi - lo) * n_bins).clamp(0, n_bins - 1).long()
    pos = (target > 0.5) & valid
    neg = (~(target > 0.5)) & valid
    gen = torch.Generator().manual_seed(0)
    for b in range(n_bins):
        p_idx = torch.nonzero((bins == b) & pos, as_tuple=False)
        n_idx = torch.nonzero((bins == b) & neg, as_tuple=False)
        k = min(p_idx.shape[0], n_idx.shape[0])
        if k == 0:
            continue
        for idx in (p_idx, n_idx):
            sel = torch.randperm(idx.shape[0], generator=gen)[:k]
            chosen = idx[sel]
            out[chosen[:, 0], chosen[:, 1]] = 1.0
    return out


@torch.no_grad()
def sir_sweep(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    n_items: int = 16,
    sir_values_db: Sequence[float] = (-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0),
    device: torch.device = torch.device("cpu"),
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Recall as a function of the interferer level, with two speakers forced."""
    out: Dict[str, Dict[str, float]] = {}
    for sir in sir_values_db:
        sim_cfg = replace(dataset.sim_cfg, sir_db_range=(sir, sir), sir_center_prob=0.0)
        probe = OSDDataset(
            sim_cfg,
            dataset.rir_bank.cfg if hasattr(dataset.rir_bank, "cfg") else None,
            replace(dataset.data_cfg, n_items=n_items, n_speakers=2),
            source_bank=dataset.source_bank,
            noise_bank=dataset.noise_bank,
            rir_bank=dataset.rir_bank,
        )
        data = collect(model, probe, range(n_items), device)
        m = frame_metrics(data["scores"], data["target"], data["mask"], threshold=threshold)
        m["average_precision"] = average_precision(data["scores"], data["target"], data["mask"])
        out[f"{sir:+.0f}dB"] = m
    return out


def energy_probe(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    indices: Sequence[int],
    device: torch.device = torch.device("cpu"),
    steps: int = 300,
    lr: float = 0.05,
) -> Dict[str, float]:
    """Linear probe R^2 from the trunk representation to frame loudness.

    Near zero means the representation genuinely carries no loudness information;
    a large value means the shortcut is available even if the current head ignores it.
    """
    data = collect(model, dataset, indices, device)
    H = data["trunk"]
    y = data["level"]
    m = data["mask"] > 0
    X = H[m]
    t = y[m]
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
    t = (t - t.mean()) / t.std().clamp_min(1e-6)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    n_train = int(0.7 * X.shape[0])
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
    tr, te = perm[:n_train], perm[n_train:]
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(X[tr] @ w + b, t[tr])
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = X[te] @ w + b
        r2 = 1.0 - float(F.mse_loss(pred, t[te])) / float(t[te].var().clamp_min(1e-8))
    return {"r2": r2}


@torch.no_grad()
def level_policy_report(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    indices: Sequence[int],
    device: torch.device = torch.device("cpu"),
    policies: Sequence[str] = ("natural", "flat", "anticorrelated"),
) -> Dict[str, Dict[str, float]]:
    """Same rooms and same speech, three different loudness/label correlations."""
    out: Dict[str, Dict[str, float]] = {}
    for policy in policies:
        probe = OSDDataset(
            dataset.sim_cfg,
            None,
            replace(dataset.data_cfg, level_policy=policy),
            source_bank=dataset.source_bank,
            noise_bank=dataset.noise_bank,
            rir_bank=dataset.rir_bank,
        )
        data = collect(model, probe, indices, device)
        m = frame_metrics(data["scores"], data["target"], data["mask"])
        m["average_precision"] = average_precision(data["scores"], data["target"], data["mask"])
        out[policy] = m
    return out


def clipping_audit(dataset: OSDDataset, indices: Sequence[int]) -> Dict[str, float]:
    """Clipping rate by overlap ratio: an artefact that correlates with the label."""
    clipped_overlap, clipped_single, n_overlap, n_single = 0, 0, 0, 0
    peaks: List[float] = []
    for i in indices:
        item = dataset[int(i)]
        meta = item["meta"]
        peaks.append(meta["peak"])
        heavy = meta["overlap_ratio"] > 0.1
        if heavy:
            n_overlap += 1
            clipped_overlap += int(meta["clipped"])
        else:
            n_single += 1
            clipped_single += int(meta["clipped"])
    return {
        "clip_rate_overlapped_items": clipped_overlap / max(n_overlap, 1),
        "clip_rate_single_items": clipped_single / max(n_single, 1),
        "peak_mean": float(np.mean(peaks)) if peaks else 0.0,
        "peak_max": float(np.max(peaks)) if peaks else 0.0,
    }


def run_audit(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    n_items: int = 32,
    device: torch.device = torch.device("cpu"),
    include: Sequence[str] = ("baseline", "gain", "rms", "sir", "probe", "policy", "clipping"),
) -> Dict[str, Any]:
    indices = list(range(min(n_items, len(dataset))))
    model = model.to(device).eval()
    report: Dict[str, Any] = {}
    base = collect(model, dataset, indices, device)
    m = frame_metrics(base["scores"], base["target"], base["mask"])
    m["average_precision"] = average_precision(base["scores"], base["target"], base["mask"])
    th, f1 = best_threshold(base["scores"], base["target"], base["mask"])
    m["best_threshold"], m["best_f1"] = th, f1
    report["reference"] = m
    if "baseline" in include:
        report["energy_only_baseline"] = energy_only_baseline(dataset, indices)
    if "gain" in include:
        report["gain_sweep"] = gain_sweep(model, dataset, indices, device=device)
    if "rms" in include:
        report["rms_stratified"] = rms_stratified(model, dataset, indices, device=device)
    if "sir" in include:
        report["sir_sweep"] = sir_sweep(model, dataset, n_items=max(4, n_items // 4), device=device)
    if "probe" in include:
        report["energy_probe"] = energy_probe(model, dataset, indices, device=device)
    if "policy" in include:
        report["level_policy"] = level_policy_report(model, dataset, indices, device=device)
    if "clipping" in include:
        report["clipping"] = clipping_audit(dataset, indices)
    return report


def format_audit(report: Dict[str, Any]) -> str:
    lines: List[str] = []

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}/{k}" if prefix else str(k), v)
        elif isinstance(node, float):
            lines.append(f"{prefix:<64s} {node:.4f}")
        elif isinstance(node, (int, str)):
            lines.append(f"{prefix:<64s} {node}")

    walk("", report)
    verdicts = []
    eb = report.get("energy_only_baseline", {})
    if eb:
        verdicts.append(
            f"energy-only AP {eb['average_precision']:.3f} vs prior {eb['overlap_prior']:.3f} "
            f"(ratio {eb['ap_over_prior']:.2f}; >2 means the data leaks loudness)"
        )
    gs = report.get("gain_sweep", {})
    if gs:
        verdicts.append(f"max posterior deviation over +/-24 dB gain: {gs['max_prob_deviation']:.2e} (should be ~0)")
    rs = report.get("rms_stratified", {}).get("loudness_matched", {})
    if rs:
        verdicts.append(
            f"loudness-matched subset: AP {rs['average_precision']:.3f} at prior {rs['overlap_prior']:.3f} "
            "(the only metric where loudness carries no information at all)"
        )
    ep = report.get("energy_probe", {})
    if ep:
        verdicts.append(
            f"loudness linear-probe R^2 from trunk: {ep['r2']:.3f} (watch for sudden increases; a moderate "
            "value is expected because loud frames really are more voiced)"
        )
    lp = report.get("level_policy", {})
    if lp and "anticorrelated" in lp and "natural" in lp:
        verdicts.append(
            f"F1 natural {lp['natural']['f1']:.3f} vs anti-correlated {lp['anticorrelated']['f1']:.3f} "
            "(a big drop means energy following)"
        )
    return "\n".join(lines + ["", "VERDICTS"] + [f"- {v}" for v in verdicts])
