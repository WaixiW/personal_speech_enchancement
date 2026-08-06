# Personal speech enhancement / target speaker extraction research

Monorepo layout:

| Directory | Contents |
|-----------|----------|
| `USEF-TSE/` | USEF-TSE training code, hybrid TSE models (`model_hybrid_tse*.py`), configs |
| `CrossNet/` | CrossNet architecture (used by hybrid models via relative import) |
| `X-TF-GridNet/` | Personalized TF-GridNet fork with streaming notes |
| `TSE_SOTA_RESEARCH_REPORT.md` | Literature notes on TSE directions |
| `SPEECH_SEPARATION_MODELS_ANALYSIS.md` | Comparison of local model families |
| `MODEL_COMPRESSION_EDGE_RESEARCH_REPORT.md` | Compressing these models for edge deployment: distillation, progressive pruning, quantization, and a staged roadmap |

## Model complexity

`python tools/complexity.py --config 'config/*.yaml' --duration 1.0 --runtime`, run from `USEF-TSE/`, reports parameters, MACs per second and per frame, a per-submodule breakdown, and single-thread RTF for each config. Measured baselines and the edge budgets they are compared against are in [MODEL_COMPRESSION_EDGE_RESEARCH_REPORT.md](MODEL_COMPRESSION_EDGE_RESEARCH_REPORT.md) §1.

## Nested Git history

Original clones had their own `.git` folders. For a single GitHub repository, those were renamed to `.git.bak` inside each subproject (local backup only; listed in `.gitignore`). To restore a standalone clone of one subfolder, rename `.git.bak` back to `.git` or re-clone the upstream repo.

## Hybrid model training

See `USEF-TSE/HYBRID_TRAINING_COMPATIBILITY.md` and `config/config-USEF-HybridTSE*.yaml`.

## Dependencies

Python 3.10+ recommended. Install per subproject (`CrossNet/requirements.txt`, etc.) plus `einops`, `hyperpyyaml`, `librosa`, PyTorch.
