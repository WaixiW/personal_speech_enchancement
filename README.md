# Personal speech enhancement / target speaker extraction research

Monorepo layout:

| Directory | Contents |
|-----------|----------|
| `USEF-TSE/` | USEF-TSE training code, hybrid TSE models (`model_hybrid_tse*.py`), configs |
| `CrossNet/` | CrossNet architecture (used by hybrid models via relative import) |
| `X-TF-GridNet/` | Personalized TF-GridNet fork with streaming notes |
| `OverlapDetection/` | Streaming multi-channel overlapped-speech detection, built so loudness cannot substitute for speaker multiplicity (see its `README.md`) |
| `TSE_SOTA_RESEARCH_REPORT.md` | Literature notes on TSE directions |
| `SPEECH_SEPARATION_MODELS_ANALYSIS.md` | Comparison of local model families |

## Nested Git history

Original clones had their own `.git` folders. For a single GitHub repository, those were renamed to `.git.bak` inside each subproject (local backup only; listed in `.gitignore`). To restore a standalone clone of one subfolder, rename `.git.bak` back to `.git` or re-clone the upstream repo.

## Hybrid model training

See `USEF-TSE/HYBRID_TRAINING_COMPATIBILITY.md` and `config/config-USEF-HybridTSE*.yaml`.

## Dependencies

Python 3.10+ recommended. Install per subproject (`CrossNet/requirements.txt`, etc.) plus `einops`, `hyperpyyaml`, `librosa`, PyTorch.
