#!/usr/bin/env python3
"""Run the shortcut audit suite on a trained checkpoint.

    python scripts/audit.py --ckpt runs/osd6/best.pt --split test --items 64

Prints the report and writes ``audit.json`` / ``audit.txt`` next to the checkpoint.
Use this before promoting any model: an in-distribution F1 says nothing about
whether the detector is listening for a second voice or for a louder signal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from osd.dataset import build_dataset  # noqa: E402
from osd.diagnostics import format_audit, run_audit  # noqa: E402
from osd.model import OSDNetConfig, StreamingOSDNet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--items", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = StreamingOSDNet(OSDNetConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    dataset = build_dataset(ckpt["config"], args.split)
    report = run_audit(model, dataset, n_items=args.items, device=torch.device(args.device))

    out_dir = Path(args.out) if args.out else Path(args.ckpt).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2, default=str))
    text = format_audit(report)
    (out_dir / "audit.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
