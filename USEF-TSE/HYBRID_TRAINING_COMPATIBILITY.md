# Hybrid TSE models — training pipeline compatibility (USEF-TSE)

**Scope:** Whether `models.model_hybrid_tse.Tar_Model` and `models.model_hybrid_tse_v2.Tar_Model` run with the existing **trainer**, **DataLoader**, and **config** flow in this repo (no trainer changes required for standard SI-SNR training).

**Related configs:**

- `config/config-USEF-HybridTSE.yaml` — hybrid v1  
- `config/config-USEF-HybridTSE-v2.yaml` — hybrid v2  

---

## 1. Trainer and forward signature

`trainer/trainer.py` calls:

```python
estimate_source = self.model(mixture, embd)
```

So the module must implement **`forward(mixture, embd)`** with two positional arguments (enrollment is named `embd` in the dataloader unpack).

| Model | `forward` | Compatible? |
|--------|-----------|-------------|
| `model_hybrid_tse.Tar_Model` | `forward(self, input, aux)` | Yes — `input` ↔ mixture, `aux` ↔ embd |
| `model_hybrid_tse_v2.Tar_Model` | `forward(self, input, aux, return_spk_embedding=False)` | Yes — trainer never passes `return_spk_embedding`; default returns a single tensor `[B, L]` |

`train.py` wraps the model in `torch.nn.DataParallel`. DataParallel forwards the same positional arguments — **no change needed** for either hybrid.

---

## 2. Loss and tensor shapes

Training uses `batchMean_sisnrLoss(estimate_source, source)`, which requires **matching shapes** for the two waveforms.

Both hybrid models return **`est_source.squeeze(1)`** → shape **`[B, num_samples]`**, consistent with `model_USEF_CrossNet` / `model_USEF_TFGridNet`.

Validation uses `min_len = min(estimate_source.shape[1], source.shape[1])` and crops — same as other Tar_Model variants.

---

## 3. DataLoader

`dataset/data.py` returns:

`mix_wav, target_wav, aux_wav, source_len`

The trainer unpacks:

`mixture, source, embd, ilens`

`ilens` is unused (harmless).

PyTorch’s **default `collate_fn` stacks each field independently**, so **mixture and aux may have different lengths** in the same batch (e.g. 4 s mixture vs 3 s aux at 8 kHz → `[B, T_mix]` and `[B, T_aux]`). That matches how the original USEF CrossNet / TFGridNet setups use enrollment; it is **not specific to the hybrid models**.

---

## 4. Config and `train.py` checkpoint copy

Configs follow the existing pattern:

1. `MaskNet: !new:models....Tar_Model` with `stft`, `istft`, `real_att`, and model hyperparameters.  
2. `modules: { masknet: !ref <MaskNet> }`

`train.py` uses:

- `config['modules']['masknet']` — the actual `nn.Module` instance.  
- `config['MaskNet']` — only for copying the model source file into the checkpoint folder (`inspect.getmodule(config['MaskNet'].__class__).__file__`).

Both keys must exist in the YAML (as in `config-USEF-CrossNet.yaml`). The hybrid config files include both.

**Run training** (from the `USEF-TSE` directory, after setting real `train_path` / `valid_path` and scp files):

```bash
python train.py --config config/config-USEF-HybridTSE.yaml
# or
python train.py --config config/config-USEF-HybridTSE-v2.yaml
```

---

## 5. `eval.py`

`eval.py` builds `model = config['modules']['masknet']` and runs inference in the same way as training — **compatible** when the checkpoint was trained with a config whose `MaskNet` points to the hybrid class.

---

## 6. Dependencies

Hybrid models load **CrossNet** via `importlib` from `../CrossNet/models/arch/CrossNet.py`. That file imports **`einops`** — install it in the training environment:

```bash
pip install einops
```

Other dependencies are the same as the rest of USEF-TSE (e.g. **`librosa`**, **`hyperpyyaml`**, **`torch`**) when loading YAML that constructs `STFT` / `iSTFT` from `utils.feature`.

---

## 7. Optional: v2 speaker embedding and future losses

`model_hybrid_tse_v2.Tar_Model` supports:

```python
est, spk_emb = model(mixture, aux, return_spk_embedding=True)
```

The **current** trainer does not use this. To add speaker-consistency or speaker-ID losses later, extend `Trainer` to call with `return_spk_embedding=True` and combine with `batchMean_sisnrLoss`. **No architectural change** is required in the model for that hook.

---

## 8. Summary table

| Component | Compatible with hybrid v1 / v2? |
|-----------|----------------------------------|
| `Trainer` `forward(mix, embd)` | Yes |
| `DataParallel` | Yes |
| `batchMean_sisnrLoss` | Yes |
| Dataloader return tuple | Yes |
| Config pattern (`MaskNet` + `modules.masknet`) | Yes — use provided hybrid YAMLs |
| `eval.py` | Yes, with matching config |
| Extra deps | `einops` (+ usual USEF stack) |

---

*Last updated: 2026-04-02*
