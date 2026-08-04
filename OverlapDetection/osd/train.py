"""Training entry point for the streaming multi-channel overlap detector.

    python -m osd.train --config configs/osd_6ch_streaming.yaml --out runs/osd

Training strategy implemented here:

* **Curriculum over level policies.**  Stage 1 uses mostly loudness-flattened and
  anti-correlated mixtures with a wide SIR range, so the only way to reduce the
  loss is to model spectral and spatial structure.  Later stages reintroduce
  natural levels to fix calibration, and (when a real corpus is configured) the
  last stage fine-tunes on measured RIRs / real recordings.
* **Gain-consistency pass.**  Every step runs a second forward with a random
  global gain and penalises any posterior difference.  With the invariant
  front-end this term should stay at ~0; it is a live guard, not a crutch.
* **Gradient-reversed loudness probe** on the trunk, same purpose.
* **Model selection on the natural-prior validation set**, but promotion also
  requires the anti-correlated stress set not to collapse - a model that wins by
  following energy is rejected.
* Gradient accumulation is used instead of large batches (long sequences, and the
  H20/cuDNN instabilities documented elsewhere in this repository make giant
  batches a bad trade).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import DataConfig, OSDDataset, build_dataset, collate_osd
from .diagnostics import format_audit, run_audit
from .losses import LossConfig, OSDObjective, align_delay
from .metrics import average_precision, best_threshold, fit_temperature, frame_metrics
from .model import OSDNetConfig, StreamingOSDNet
from .rir import RIRConfig
from .simulate import SimConfig

__all__ = ["train", "main", "build_model", "evaluate"]


def build_model(cfg: Dict[str, Any]) -> StreamingOSDNet:
    model_cfg = OSDNetConfig(**cfg.get("model", {}))
    sim = cfg.get("sim", {})
    # keep the framing of the features and of the labels identical
    for key in ("sample_rate", "n_fft", "hop_length"):
        if key in sim:
            setattr(model_cfg, key, sim[key])
    return StreamingOSDNet(model_cfg)


def _targets(batch: Dict[str, Any], n_frames: int, delay: int, device: torch.device):
    """Returns the delay-aligned targets and the matching slice of the outputs."""
    out_slice, tgt_slice = align_delay(n_frames, delay)
    return {
        "cls": batch["cls"][:, tgt_slice].to(device),
        "cls_soft": batch["cls_soft"][:, tgt_slice].to(device),
        "spk": batch["spk"][:, tgt_slice].to(device),
        "level": batch["level"][:, tgt_slice].to(device),
        "mask": batch["mask"][:, tgt_slice].to(device),
        "count": batch["count"][:, tgt_slice].to(device),
    }, out_slice


def _slice_output(out, sl):
    return dataclasses.replace(
        out,
        logit_speech=out.logit_speech[:, sl],
        logit_mult=out.logit_mult[:, sl],
        log_probs=out.log_probs[:, sl],
        spk_logits=out.spk_logits[:, sl],
        energy_pred=out.energy_pred[:, sl],
        trunk=out.trunk[:, sl],
        level=out.level[:, sl],
    )


@torch.no_grad()
def evaluate(
    model: StreamingOSDNet,
    dataset: OSDDataset,
    device: torch.device,
    batch_size: int = 4,
    max_items: Optional[int] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_osd, num_workers=0)
    scores, logits, targets, masks = [], [], [], []
    seen = 0
    for batch in loader:
        out = model(batch["wav"].to(device))
        tgt, out_slice = _targets(batch, out.log_probs.shape[1], model.cfg.label_delay_frames, device)
        o = _slice_output(out, out_slice)
        n = min(o.log_probs.shape[1], tgt["cls"].shape[1])
        scores.append(o.overlap_prob()[:, :n].cpu())
        logits.append(o.overlap_logit[:, :n].cpu())
        targets.append((tgt["count"][:, :n] >= 2).float().cpu())
        masks.append(tgt["mask"][:, :n].cpu())
        seen += batch["wav"].shape[0]
        if max_items is not None and seen >= max_items:
            break
    T = max(s.shape[1] for s in scores)
    pad = lambda xs: torch.cat([torch.nn.functional.pad(x, (0, T - x.shape[1])) for x in xs], 0)  # noqa: E731
    s, lg, y, m = pad(scores), pad(logits), pad(targets), pad(masks)
    out = frame_metrics(s, y, m, threshold=threshold)
    out["average_precision"] = average_precision(s, y, m)
    th, f1 = best_threshold(s, y, m)
    out["best_threshold"], out["best_f1"] = th, f1
    out["temperature"] = fit_temperature(lg, y, m)
    return out


def train(cfg: Dict[str, Any], out_dir: Path, device: torch.device, smoke: bool = False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))

    model = build_model(cfg).to(device)
    objective = OSDObjective(LossConfig(**cfg.get("loss", {})), n_classes=model.cfg.n_classes).to(device)
    train_cfg = cfg.get("train", {})
    batch_size = 2 if smoke else train_cfg.get("batch_size", 8)
    accum = 1 if smoke else train_cfg.get("grad_accum", 2)
    lr = train_cfg.get("lr", 1e-3)
    weight_decay = train_cfg.get("weight_decay", 1e-2)
    clip = train_cfg.get("grad_clip", 5.0)
    warmup = 2 if smoke else train_cfg.get("warmup_steps", 500)
    gain_consistency = train_cfg.get("gain_consistency", True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    amp = device.type == "cuda" and train_cfg.get("amp", True)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    stages: List[Dict[str, Any]] = cfg.get("curriculum") or [{"epochs": train_cfg.get("epochs", 10)}]
    if smoke:
        stages = [{"epochs": 1, "items": 4}]

    val_sets = _build_val_sets(cfg, smoke)
    total_steps = max(1, sum(int(s.get("epochs", 1)) for s in stages) * max(1, (cfg.get("data", {}).get("n_items", 2000) // batch_size)))
    log_path = out_dir / "train_log.jsonl"
    best = {"score": -1.0, "epoch": -1}
    step = 0

    for stage_idx, stage in enumerate(stages):
        stage_cfg = _apply_stage(cfg, stage)
        dataset = build_dataset(stage_cfg, "train")
        if smoke:
            dataset.data_cfg.n_items = int(stage.get("items", 4))
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_osd,
            num_workers=train_cfg.get("num_workers", 0),
            drop_last=False,
            persistent_workers=bool(train_cfg.get("num_workers", 0)),
        )
        for epoch in range(int(stage.get("epochs", 1))):
            model.train()
            t0 = time.time()
            running: Dict[str, float] = {}
            opt.zero_grad(set_to_none=True)
            for it, batch in enumerate(loader):
                wav = batch["wav"].to(device)
                with torch.autocast(device.type, enabled=amp):
                    out = model(wav)
                    tgt, out_slice = _targets(batch, out.log_probs.shape[1], model.cfg.label_delay_frames, device)
                    o = _slice_output(out, out_slice)
                    n = min(o.log_probs.shape[1], tgt["cls"].shape[1])
                    o = _slice_output(o, slice(0, n))
                    tgt = {k: v[:, :n] for k, v in tgt.items()}
                    o_pert = None
                    if gain_consistency:
                        gain = (10.0 ** (batch["gain_db"].to(device) / 20.0)).view(-1, 1, 1)
                        pert = model(wav * gain)
                        o_pert = _slice_output(pert, out_slice)
                        o_pert = _slice_output(o_pert, slice(0, n))
                    loss, parts = objective(o, tgt, o_pert)
                loss_scaled = loss / accum
                scaler.scale(loss_scaled).backward()
                if (it + 1) % accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    _set_lr(opt, lr, step, warmup, total_steps)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                for k, v in parts.items():
                    running[k] = running.get(k, 0.0) + float(v)
            n_it = max(1, it + 1)
            record = {
                "stage": stage_idx,
                "epoch": epoch,
                "step": step,
                "seconds": round(time.time() - t0, 1),
                **{f"train/{k}": v / n_it for k, v in running.items()},
            }
            for name, ds in val_sets.items():
                metrics = evaluate(model, ds, device, batch_size=batch_size, max_items=train_cfg.get("val_items"))
                record.update({f"{name}/{k}": v for k, v in metrics.items()})
            score = _selection_score(record)
            record["selection_score"] = score
            with log_path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
            print(json.dumps(record, indent=None))
            if score > best["score"]:
                best = {"score": score, "epoch": epoch, "stage": stage_idx}
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_cfg": dataclasses.asdict(model.cfg),
                        "config": cfg,
                        "metrics": record,
                    },
                    out_dir / "best.pt",
                )
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(model.cfg), "config": cfg}, out_dir / "last.pt")

    audit_items = 4 if smoke else cfg.get("audit_items", 32)
    audit = run_audit(model, val_sets["val_natural"], n_items=audit_items, device=device)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, default=str))
    (out_dir / "audit.txt").write_text(format_audit(audit))
    return {"best": best, "audit": audit}


def _selection_score(record: Dict[str, float]) -> float:
    """Natural-prior F1, penalised when the anti-correlated stress set collapses."""
    natural = record.get("val_natural/best_f1", 0.0)
    anti = record.get("val_anticorrelated/best_f1")
    if anti is None:
        return natural
    return min(natural, anti) * 0.5 + 0.5 * natural


def _build_val_sets(cfg: Dict[str, Any], smoke: bool) -> Dict[str, OSDDataset]:
    sets: Dict[str, OSDDataset] = {}
    base = dict(cfg)
    for name, policy in (("val_natural", "natural"), ("val_flat", "flat"), ("val_anticorrelated", "anticorrelated")):
        scoped = dict(base)
        data = dict(scoped.get("data", {}))
        splits = dict(data.get("splits", {}))
        val = dict(splits.get("val", {}))
        val["level_policy"] = policy
        if smoke:
            val["n_items"] = 2
        elif "val_items" in cfg.get("train", {}):
            val["n_items"] = int(cfg["train"]["val_items"])
        splits["val"] = val
        data["splits"] = splits
        scoped["data"] = data
        sets[name] = build_dataset(scoped, "val")
    return sets


def _apply_stage(cfg: Dict[str, Any], stage: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay a curriculum stage on the base config (``sim``/``data`` keys only)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    for key in ("sim", "data", "rir"):
        if key in stage:
            merged = dict(out.get(key, {}))
            merged.update(stage[key])
            out[key] = merged
    return out


def _set_lr(opt: torch.optim.Optimizer, base_lr: float, step: int, warmup: int, total: int) -> None:
    if step < warmup:
        lr = base_lr * (step + 1) / max(warmup, 1)
    else:
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        lr = base_lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
    for group in opt.param_groups:
        group["lr"] = lr


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train the streaming overlap detector")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="runs/osd")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="tiny run used for CI and sanity checks")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    result = train(cfg, Path(args.out), torch.device(args.device), smoke=args.smoke)
    print(format_audit(result["audit"]))


if __name__ == "__main__":  # pragma: no cover
    main()
