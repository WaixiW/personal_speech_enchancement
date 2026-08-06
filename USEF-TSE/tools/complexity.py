"""Measure parameters, MACs and single-thread runtime for the USEF-TSE models.

Reports the numbers an edge-deployment budget is actually written against:
parameters and bytes at a chosen precision, MACs per second of audio *and* per
output frame, a per-submodule MAC breakdown, and measured RTF. The per-submodule
split matters because these models are heterogeneous -- the STFT-domain conv
encoder/decoder is cheap in weights and expensive in compute, while CrossNet's
full-band LinearGroup mixing is the reverse -- so a parameter-based pruning
budget misallocates. See MODEL_COMPRESSION_EDGE_RESEARCH_REPORT.md sections 1
and 5.3.

Usage, from the USEF-TSE/ directory:

    python tools/complexity.py --config config/config-USEF-HybridTSE-v2.yaml
    python tools/complexity.py --config config/*.yaml --duration 1.0 --bits 8
    python tools/complexity.py --config config/config-USEF-TFGridNet.yaml --runtime

MACs are counted with torch.utils.flop_counter (PyTorch >= 2.0), which sees the
dispatched aten ops rather than the module tree, so it counts einsum, matmul and
LSTM cells that hook-based counters miss. It reports FLOPs; we halve them to get
MACs. Ops it does not model (elementwise activations, normalisations, softmax)
are excluded, so treat the result as a lower bound on arithmetic and never as a
substitute for the measured RTF.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hyperpyyaml import load_hyperpyyaml  # noqa: E402


def build_model(config_path: str):
    with open(config_path, "r") as f:
        config = load_hyperpyyaml(f.read())
    return config["modules"]["masknet"], config


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def parameters_by_submodule(model: torch.nn.Module, depth: int = 1) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for name, param in model.named_parameters():
        # Drop the trailing parameter name so the keys are module paths, matching
        # what count_macs() reports.
        module_path = name.split(".")[:-1]
        key = ".".join(module_path[:depth]) or "<root>"
        counts[key] += param.numel()
    return dict(counts)


def count_macs(model: torch.nn.Module, inputs: tuple[torch.Tensor, ...], depth: int = 2):
    """Return (total_macs, {module_path: macs}) using the aten-level flop counter."""
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False, depth=None)
    with counter:
        with torch.no_grad():
            model(*inputs)

    flops_by_module = counter.get_flop_counts()
    total_macs = sum(flops_by_module["Global"].values()) // 2

    # get_flop_counts() is hierarchical: an entry already includes its children.
    # Containers that define no forward (nn.ModuleList, nn.Sequential of blocks
    # invoked by index) get no entry at all, so aggregating by string depth alone
    # loses their subtree. Instead take each module's *own* ops -- its total minus
    # its direct children's -- and attribute that to its depth-N ancestor.
    totals = {
        path: sum(op_counts.values()) // 2
        for path, op_counts in flops_by_module.items()
        if path != "Global"
    }

    # Attribute to the nearest *tracked* ancestor, not the direct parent:
    # containers with no forward of their own leave gaps in the path chain, and
    # assuming a direct parent double-counts everything below such a gap.
    def nearest_tracked_ancestor(path: str) -> str | None:
        parts = path.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            candidate = ".".join(parts[:cut])
            if candidate in totals:
                return candidate
        return None

    descendant_totals: dict[str, int] = defaultdict(int)
    for path, total in totals.items():
        ancestor = nearest_tracked_ancestor(path)
        if ancestor is not None:
            descendant_totals[ancestor] += total

    by_submodule: dict[str, int] = defaultdict(int)
    for path, total in totals.items():
        own = total - descendant_totals[path]
        if not own:
            continue
        # Keys are qualified with the root module's class name, which
        # named_parameters() does not use; drop it so the two line up.
        parts = path.split(".")[1:]
        if not parts:
            continue
        by_submodule[".".join(parts[:depth])] += own

    return total_macs, dict(by_submodule)


def measure_runtime(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    duration_s: float,
    warmup: int = 2,
    repeats: int = 5,
) -> tuple[float, float]:
    """Return (mean seconds per forward, RTF). Single-threaded, to match how the
    DNS Challenge and every RTF number quoted in the report are measured."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            for _ in range(warmup):
                model(*inputs)
            start = time.perf_counter()
            for _ in range(repeats):
                model(*inputs)
            elapsed = (time.perf_counter() - start) / repeats
    finally:
        torch.set_num_threads(previous_threads)
    return elapsed, elapsed / duration_s


def fmt_count(n: float) -> str:
    for unit, scale in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.3f} {unit}"
    return f"{n:.0f} "


def report(config_path: str, args: argparse.Namespace) -> None:
    model, config = build_model(config_path)
    model.eval()

    sample_rate = args.sample_rate or config.get("sample_rate", 8000)
    duration = args.duration if args.duration is not None else config.get("duration", 4)
    hop = args.hop_length or _infer_hop(config)
    enroll_duration = args.enroll_duration if args.enroll_duration is not None else duration
    samples = int(sample_rate * duration)
    enroll_samples = int(sample_rate * enroll_duration)

    mixture = torch.randn(1, samples)
    enrollment = torch.randn(1, enroll_samples)
    inputs = (mixture, enrollment)

    total_params, trainable_params = count_parameters(model)
    bytes_at_precision = total_params * args.bits / 8

    print("=" * 78)
    print(config_path)
    print("=" * 78)
    print(f"  input            {duration:g} s at {sample_rate} Hz ({samples} samples)")
    print(f"  enrollment       {enroll_duration:g} s ({enroll_samples} samples)")
    print(f"  parameters       {fmt_count(total_params)} ({total_params:,})")
    if trainable_params != total_params:
        print(f"  trainable        {fmt_count(trainable_params)}")
    print(
        f"  size at {args.bits}-bit   {bytes_at_precision / 1024:.1f} kB"
        f"  ({bytes_at_precision / 1024 / 1024:.2f} MB)"
    )

    try:
        total_macs, macs_by_submodule = count_macs(model, inputs, depth=args.depth)
    except Exception as exc:  # noqa: BLE001 - report and continue with params only
        print(f"  MACs             unavailable ({type(exc).__name__}: {exc})")
        total_macs, macs_by_submodule = None, {}

    if total_macs is not None:
        macs_per_second = total_macs / duration
        print(f"  MACs / inference {fmt_count(total_macs)}MAC")
        print(f"  MACs / second    {fmt_count(macs_per_second)}MAC/s")
        if hop:
            frames = samples / hop
            print(
                f"  MACs / frame     {fmt_count(total_macs / frames)}MAC"
                f"  ({frames:.0f} frames, hop {hop} = {1000 * hop / sample_rate:.1f} ms)"
            )

    if args.runtime:
        seconds, rtf = measure_runtime(model, inputs, duration)
        print(f"  runtime (1 thr)  {1000 * seconds:.1f} ms   RTF {rtf:.3f}")

    param_counts = parameters_by_submodule(model, depth=args.depth)
    keys = sorted(
        set(param_counts) | set(macs_by_submodule),
        key=lambda k: -(macs_by_submodule.get(k, 0) or param_counts.get(k, 0)),
    )
    print()
    print(f"  {'submodule':<28} {'params':>12} {'%':>6} {'MACs':>14} {'%':>6}")
    print(f"  {'-' * 28} {'-' * 12} {'-' * 6} {'-' * 14} {'-' * 6}")
    for key in keys:
        params = param_counts.get(key, 0)
        macs = macs_by_submodule.get(key, 0)
        param_pct = 100 * params / total_params if total_params else 0
        mac_pct = 100 * macs / total_macs if total_macs else 0
        print(
            f"  {key:<28} {fmt_count(params):>12} {param_pct:>5.1f}%"
            f" {fmt_count(macs) + 'MAC':>14} {mac_pct:>5.1f}%"
        )

    if total_macs is not None:
        # Ops issued directly by modules above --depth (einsum in a parent's own
        # forward, for instance) belong to no row at this depth.
        residual = total_macs - sum(macs_by_submodule.values())
        if residual:
            print(
                f"  {'<unattributed at depth ' + str(args.depth) + '>':<28}"
                f" {'':>12} {'':>6} {fmt_count(residual) + 'MAC':>14}"
                f" {100 * residual / total_macs:>5.1f}%"
            )
    print()

    if total_macs is not None:
        _print_budget_comparison(total_macs / duration, bytes_at_precision)


def _infer_hop(config: dict) -> int | None:
    stft = config.get("STFT")
    for attr in ("hop_length", "hop_size", "hop"):
        value = getattr(stft, attr, None)
        if isinstance(value, int):
            return value
    return None


def _print_budget_comparison(macs_per_second: float, size_bytes: float) -> None:
    """Ratios against the reference budgets in report section 1.1."""
    budgets = [
        ("DCASE 2024/25 MCU (Cortex-M4)", 0.030e9, 128 * 1024),
        ("Orange Pi 5B, 8 ms deadline", 4.63e9, None),
        ("Cortex-A53 @ 1.43 GHz (ULCNet)", 0.098e9, None),
        ("Raspberry Pi 4 (DeepFilterNet2)", 0.36e9, None),
    ]
    print("  vs reference budgets (report section 1.1):")
    for name, mac_budget, byte_budget in budgets:
        line = f"    {name:<34} {macs_per_second / mac_budget:>9.1f}x MACs"
        if byte_budget:
            line += f"   {size_bytes / byte_budget:>7.1f}x size"
        print(line)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report parameters, MACs and RTF for USEF-TSE models."
    )
    parser.add_argument(
        "--config",
        nargs="+",
        default=["config/config-USEF-HybridTSE-v2.yaml"],
        help="One or more HyperPyYAML configs (globs accepted).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds of mixture audio. Defaults to the config's `duration`. "
        "Use 1.0 to compare directly against DCASE-style per-second budgets.",
    )
    parser.add_argument(
        "--enroll-duration",
        type=float,
        default=None,
        help="Seconds of enrollment audio. Defaults to --duration. The "
        "enrollment branch runs once per inference, so a long enrollment with a "
        "short mixture inflates the MACs-per-second figure.",
    )
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument(
        "--hop-length",
        type=int,
        default=None,
        help="STFT hop in samples, for the MACs-per-frame figure. Inferred from "
        "the config when possible.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=32,
        help="Bits per parameter for the size figure. DCASE counts "
        "params * bits / 8, so 16 or 8 shows the quantized budget.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=1,
        help="Module-tree depth for the per-submodule breakdown.",
    )
    parser.add_argument(
        "--runtime",
        action="store_true",
        help="Also measure single-thread wall-clock and RTF. Slow for long "
        "durations, and the only number that reflects memory traffic.",
    )
    args = parser.parse_args()

    paths: list[str] = []
    for pattern in args.config:
        expanded = sorted(glob.glob(pattern))
        paths.extend(expanded or [pattern])

    for path in paths:
        if not os.path.isfile(path):
            print(f"skipping {path}: not a file")
            continue
        report(path, args)


if __name__ == "__main__":
    main()
