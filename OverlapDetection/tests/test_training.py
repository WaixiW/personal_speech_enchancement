"""End-to-end wiring: dataset -> loss -> optimisation -> diagnostics."""

from dataclasses import replace

import torch
import yaml

from osd.dataset import DataConfig, OSDDataset, collate_osd
from osd.diagnostics import energy_only_baseline, format_audit, gain_sweep, run_audit
from osd.losses import LossConfig, OSDObjective, align_delay
from osd.metrics import average_precision, frame_metrics
from osd.model import StreamingOSDNet


def _dataset(tiny_sim_cfg, tiny_rir_cfg, n_items=4, **kwargs) -> OSDDataset:
    data_cfg = DataConfig(split="val", n_items=n_items, seed=0, n_rooms=4, synthetic_speakers=6, **kwargs)
    return OSDDataset(tiny_sim_cfg, tiny_rir_cfg, data_cfg)


def test_collate_and_loss_step(tiny_sim_cfg, tiny_rir_cfg, tiny_model_cfg):
    ds = _dataset(tiny_sim_cfg, tiny_rir_cfg)
    batch = collate_osd([ds[0], ds[1]])
    model = StreamingOSDNet(tiny_model_cfg)
    out = model(batch["wav"])
    out_slice, tgt_slice = align_delay(out.log_probs.shape[1], model.cfg.label_delay_frames)
    n = min(out.log_probs.shape[1], batch["cls"].shape[1])
    targets = {k: batch[k][:, :n] for k in ("cls", "cls_soft", "spk", "level", "mask")}
    objective = OSDObjective(LossConfig(), n_classes=model.cfg.n_classes)
    out = replace(
        out,
        logit_speech=out.logit_speech[:, :n],
        logit_mult=out.logit_mult[:, :n],
        log_probs=out.log_probs[:, :n],
        spk_logits=out.spk_logits[:, :n],
        energy_pred=out.energy_pred[:, :n],
        trunk=out.trunk[:, :n],
        level=out.level[:, :n],
    )
    loss, parts = objective(out, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert {"ce", "spk", "energy_adv", "energy_probe_r2"} <= set(parts)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_consistency_term_is_zero_for_invariant_model(tiny_sim_cfg, tiny_rir_cfg, tiny_model):
    ds = _dataset(tiny_sim_cfg, tiny_rir_cfg, n_items=2)
    batch = collate_osd([ds[0]])
    with torch.no_grad():
        a = tiny_model(batch["wav"])
        b = tiny_model(batch["wav"] * 10.0 ** (18.0 / 20.0))
    objective = OSDObjective(LossConfig(w_ce=0.0, w_spk=0.0, w_energy_adv=0.0), n_classes=3)
    n = min(a.log_probs.shape[1], batch["cls"].shape[1])
    targets = {k: batch[k][:, :n] for k in ("cls", "cls_soft", "spk", "level", "mask")}
    trim = lambda o: replace(  # noqa: E731
        o,
        logit_speech=o.logit_speech[:, :n],
        logit_mult=o.logit_mult[:, :n],
        log_probs=o.log_probs[:, :n],
        spk_logits=o.spk_logits[:, :n],
        energy_pred=o.energy_pred[:, :n],
        trunk=o.trunk[:, :n],
        level=o.level[:, :n],
    )
    _, parts = objective(trim(a), targets, trim(b))
    # only the VAD factor may react to loudness, so the class posterior barely moves
    assert float(parts["consistency"]) < 5e-2


def test_metrics_are_sane():
    scores = torch.tensor([[0.9, 0.8, 0.2, 0.1]])
    target = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    m = frame_metrics(scores, target, threshold=0.5)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert average_precision(scores, target) == 1.0
    assert average_precision(1 - scores, target) < 1.0


def test_energy_only_baseline_reports_leakage(tiny_sim_cfg, tiny_rir_cfg):
    natural = _dataset(tiny_sim_cfg, tiny_rir_cfg, n_items=6, level_policy="natural")
    flat = _dataset(tiny_sim_cfg, tiny_rir_cfg, n_items=6, level_policy="flat")
    nat = energy_only_baseline(natural, range(6), steps=150)
    flt = energy_only_baseline(flat, range(6), steps=150)
    assert nat["average_precision"] > 0.0 and flt["average_precision"] > 0.0
    # flattening the loudness envelope must reduce what pure energy can predict
    assert flt["ap_over_prior"] < nat["ap_over_prior"] + 1e-6


def test_gain_sweep_is_flat(tiny_sim_cfg, tiny_rir_cfg, tiny_model):
    ds = _dataset(tiny_sim_cfg, tiny_rir_cfg, n_items=2)
    report = gain_sweep(tiny_model, ds, range(2), gains_db=(-24.0, 0.0, 24.0), batch_size=2)
    assert report["max_prob_deviation"] < 1e-2


def test_audit_and_smoke_training(tmp_path, tiny_sim_cfg, tiny_rir_cfg, tiny_model_cfg):
    from osd.train import train

    cfg = {
        "seed": 0,
        "sim": {
            "duration": tiny_sim_cfg.duration,
            "n_fft": tiny_sim_cfg.n_fft,
            "hop_length": tiny_sim_cfg.hop_length,
            "n_mics": tiny_sim_cfg.n_mics,
        },
        "rir": {"array": "circular", "n_mics": 4, "max_order": 2},
        "data": {"n_items": 4, "n_rooms": 4, "synthetic_speakers": 6},
        "model": {
            "n_mics": 4,
            "n_bands": 16,
            "dim_hidden": 12,
            "dim_squeeze": 4,
            "n_tf_blocks": 2,
            "tf_dilations": [1, 2],
            "dim_temporal": 24,
            "n_conformer_blocks": 1,
            "num_heads": 2,
            "conv_kernel": 5,
            "attn_window": 16,
            "gcc_max_lag": 4,
            "msc_window": 4,
            "level_window": 20,
            "dropout": 0.0,
        },
        "loss": {"class_weights": [1.0, 1.0, 3.0]},
        "train": {"epochs": 1, "batch_size": 2, "grad_accum": 1, "val_items": 2},
    }
    result = train(cfg, tmp_path, torch.device("cpu"), smoke=True)
    assert (tmp_path / "train_log.jsonl").exists()
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "audit.txt").exists()
    assert "VERDICTS" in format_audit(result["audit"])


def test_shipped_config_parses():
    from pathlib import Path

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "osd_6ch_streaming.yaml").read_text())
    from osd.rir import RIRConfig
    from osd.simulate import SimConfig
    from osd.train import build_model

    SimConfig(**cfg["sim"])
    RIRConfig(**cfg["rir"])
    model = build_model(cfg)
    assert model.cfg.n_classes == 3
    assert model.num_parameters() > 0
    for stage in cfg["curriculum"]:
        merged = dict(cfg["sim"])
        merged.update(stage.get("sim", {}))
        SimConfig(**merged)
