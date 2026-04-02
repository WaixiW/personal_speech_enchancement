# Speech separation & target speaker extraction: USEF-TSE, X-TF-GridNet, CrossNet

**Workspace:** `g:\MyResearch`  
**Last updated:** 2026-04-01

This note compares three codebases in this folder: **USEF-TSE**, **X-TF-GridNet** (personalized TF-GridNet + streaming fork), and **CrossNet**. It is maintained for ongoing study; see **Document history** at the bottom for revisions.

---

## 1. Quick orientation

| Project | Folder | Primary reference | Role |
|--------|--------|-------------------|------|
| **USEF-TSE** | `USEF-TSE/` | [arXiv:2409.02615](https://arxiv.org/pdf/2409.02615) | Target speaker extraction (TSE) without a fixed speaker-embedding frontend |
| **X-TF-GridNet** | `X-TF-GridNet/` | TF-GridNet-style personalized extraction; this tree adds **streaming** | Mixture + enrollment → separated STFT/wave; aux encoder + fusion + GridNet |
| **CrossNet** | `CrossNet/` | [arXiv:2403.03411](https://arxiv.org/abs/2403.03411) | Complex spectral mapping for separation/enhancement; also used as USEF backbone |

**Integration in your tree:** `USEF-TSE/models/model_USEF_CrossNet.py` imports `CrossNet` from `CrossNet/models/arch/CrossNet.py` and swaps the TF separator stack.

---

## 2. USEF-TSE — key techniques

### 2.1 Task and data (from code)

- **Inputs:** mixture waveform, enrollment (`aux`) waveform, lengths.
- **Training data** (`USEF-TSE/dataset/data.py`): per utterance, `mix`, `ref` (target), and `aux` scps. **Auxiliary speech** is drawn randomly from files in the same directory as the scripted aux path, **excluding** the two source filenames inferred from the utt id — encouraging enrollment from the **same speaker** but not the exact mixture sources.
- **Aux segment length:** training truncates aux to `tlen - 8000` samples vs mixture `tlen` (e.g. shorter enrollment window when `tlen = 4s @ 8kHz`).
- **Output:** `estimate_source = model(mixture, embd)`; trainer uses **`batchMean_sisnrLoss`** only (negative mean SI-SNR) — **no speaker-ID cross-entropy** in this trainer (`USEF-TSE/trainer/trainer.py`, `utils/losses.py`).

### 2.2 Signal path

1. **STFT / iSTFT** via `utils.feature.STFT` / `iSTFT` (config e.g. `n_fft=128`, `hop_length=64`, `n_freqs=65`).
2. **Real/imag** stacked → `Conv2d(2 → emb_dim)` + `GroupNorm`.
3. **Mix–aux alignment — `TF_gridnet_attentionblock`** (`models/local/TFgridnet.py`):
   - **Q** from **mixture** features, **K** and **V** from **enrollment** features.
   - Attention over **time**; K is shaped so keys span enrollment time, values align to mixture length after softmax × V.
4. **Concatenation:** `torch.cat([mix_ri, aux_ri], dim=1)` → **2×emb_dim** channels.
5. **Backbone (choice A — default in `config-USEF-TFGridNet.yaml`):** stacked **`GridNetV2Block`** (`model_USEF_TFGridNet.py`):
   - **Intra-frame:** BiLSTM over frequency patches (full-band within each time frame).
   - **Inter-frame:** BiLSTM over time patches per frequency.
   - **Self-attention:** TF self-attention on the **concatenated** representation (Q/K/V from same tensor).
6. **Backbone (choice B):** **`CrossNet`** (`model_USEF_CrossNet.py`): reshape `[B,C,T,Q] → [B,Q,T,C]` then `CrossNet` then back.
7. **Decoder:** `ConvTranspose2d` to 2 channels (real/imag), iSTFT, global RMS rescale.

### 2.3 Config snapshot (`config-USEF-TFGridNet.yaml`)

- `emb_dim: 128`, `emb_ks: 1`, `emb_hs: 1`, `num_layers: 6`, `hidden_channels: 256`, `n_head: 4`, `approx_qk_dim: 512`.

---

## 3. X-TF-GridNet (`pTFGridNet`) — key techniques

### 3.1 Task

Same broad setting as personalized extraction: **mixture STFT tensor**, **aux STFT** + **aux lengths**, speaker index in minibatch for auxiliary loss.

### 3.2 Distinct modules (`X-TF-GridNet-main/nnet/pTFGridNet.py`)

1. **Shared encoder:** `Conv2d(2 → emb_dim)` on both mix and aux (same as family style).
2. **`AuxEncoder`:** Multi-stage **`EnUnetModule`** (U-Net-like 2D conv down/up over TF), then **global mean** over valid TF region → vector → **`Linear(emb_dim, num_spks)`** for **speaker classification**.
3. **`FusionModule` (per layer):** `nn.MultiheadAttention` with **query = pooled aux** `[B,1,C]`, **keys/values = flattened mixture** `[B,T*F,C]`; residual with learnable **`alpha`**; **1×1 Conv2d** on `cat(esti, aux_broadcast)`.
4. **`GridNetBlock`:** Intra-frame LSTM path, inter-frame (sub-band) LSTM path, then **cross-frame self-attention** on mixture stream only (multi-head, time attention with flattened C×F tokens).
5. **Streaming extension:** `StreamingGridNetBlock` / `StreamingpTFGridNet` — uni-directional LSTM + optional attention KV cache; see `STREAMING_*.md` in repo root.

### 3.3 Training objective (`nnet/libs/trainer.py`, `SiSnrTrainer.compute_loss`)

- **`SISDR_loss`** on reconstructed waveform vs reference (with mixture scale, STFT→wave pipeline in trainer).
- **`ce_loss = CrossEntropy(spk_pred, spk_idx)`**.
- **Total: `SISDR_loss + 0.5 * ce_loss`** — explicit **speaker-supervised** regularization on the aux encoder.

This is a concrete difference from USEF-TSE’s trainer, which uses **SI-SNR only**.

---

## 4. CrossNet — key techniques

### 4.1 Tensor layout

Default **`[B, Freq, Time, Hidden]`** (`B, F, T, H`). Encoder: **Conv1d along time** per frequency bin (`dim_input → dim_hidden`).

### 4.2 Positional encoding (implementation detail)

- **`RandomizedPositionalEncoding`:** Training samples **T** indices by taking the first T elements of a **random permutation** of `[0, Tmax)` (sorted), so positions are **non-contiguous** random integers; eval uses `arange(T)`.
- **`RandomChunkPositionalEncoding`:** Training picks a **random start** `start ∈ [0, Tmax-T]` and uses **contiguous** `arange(start, start+T)`; eval uses `arange(T)`. Intended to improve **long-utterance** robustness vs fixed PE (per paper abstract).

Both build sinusoidal embeddings over **flattened (F×H)** channels per time step, then reshape to `B,F,T,H` and **add** to `x`.

### 4.3 `CrossNetLayer` pipeline

1. **Cross-band:** Grouped **Conv1d along frequency** (with norm + PReLU), residual.
2. **Full-band:** Squeeze channels → **`LinearGroup(num_freqs, num_freqs, num_groups=dim_squeeze)`** — grouped linear mixing **across all frequency bins** at each time; unsqueeze back; optional `Dropout2d` on frequency.
3. **Cross-band** block again.
4. **`GlobalMultiheadSlefAttentionModule`:** Reshape to `[B,C,T,F]`, conv projections, flatten **(C×F)** per time, **scaled dot-product attention over T**, project back to `[B,F,T,H]`, residual.
5. **`tconvffn`:** Per-frequency **temporal** depthwise-style conv FFN (1×1 and kernel along time).

**`full_share`:** Optional sharing of the `LinearGroup` (“full”) module across layers from layer 0.

### 4.4 Decoder

`nn.Linear(dim_hidden, dim_output)` (e.g. 4 channels for two complex sources in standalone configs).

---

## 5. Comparison table

| Aspect | USEF-TSE | X-TF-GridNet | CrossNet (standalone) |
|--------|-----------|--------------|------------------------|
| **Conditioning** | Enrollment waveform → **one** TF cross-attn (mix Q, aux K/V) | **Global aux vector** + **per-layer** MHA fusion | Typically no enrollment; multi-output separation |
| **Aux processing** | Same conv as mix; attention; concat | **U-Net aux encoder** → vector | N/A for TSE |
| **Training losses (this code)** | **SI-SNR only** | **SI-SDR + 0.5 × CE** (speaker ID) | Task metrics (SI-SDR, etc. via Lightning trainer) |
| **Separator** | GridNetV2 **or** CrossNet | GridNet (intra/inter + self-attn on mix) | Fconv + full-band + GMHSA + T-Conv FFN |
| **LSTM** | **Bidirectional** in GridNetV2 | Bi-LSTM in full batch forward; **uni** in streaming | Optional LSTM-based PE only |
| **Notable extra** | “Embedding-free” TSE framing (paper) | Streaming inference + cached speaker embedding | Random / random-chunk PE |

---

## 6. File map (primary)

| Topic | Path |
|-------|------|
| USEF TSE + GridNetV2 | `USEF-TSE/models/model_USEF_TFGridNet.py` |
| USEF TSE + CrossNet | `USEF-TSE/models/model_USEF_CrossNet.py` |
| USEF mix–aux attention | `USEF-TSE/models/local/TFgridnet.py` (`TF_gridnet_attentionblock`, `GridNetV2Block`) |
| USEF config | `USEF-TSE/config/config-USEF-TFGridNet.yaml`, `config-USEF-CrossNet.yaml` |
| USEF data / loss | `USEF-TSE/dataset/data.py`, `USEF-TSE/utils/losses.py`, `USEF-TSE/trainer/trainer.py` |
| X-TF-GridNet core | `X-TF-GridNet/X-TF-GridNet-main/nnet/pTFGridNet.py` |
| X-TF-GridNet train loss | `X-TF-GridNet/X-TF-GridNet-main/nnet/libs/trainer.py` (`SiSnrTrainer`) |
| CrossNet core | `CrossNet/models/arch/CrossNet.py` |
| CrossNet README | `CrossNet/README.md` |

---

## 7. Our hybrid models

### `model_hybrid_tse.py` (v1)

Hybrid of USEF-TSE + CrossNet + minimal X-TF-GridNet ideas:

- Shared `Conv2d` encoder for both mix and aux (same weights).
- `TF_gridnet_attentionblock` (mix Q, aux K/V): frame-level alignment once.
- `AuxSummaryEncoder`: shallow 2D conv + global mean → token.
- `TokenMixtureFusion`: one MHA fusion before CrossNet.
- `CrossNet` called as a black box (speaker info dropped at the separator boundary).

**Identified gaps vs SOTA literature:**
1. Shared encoder → no speaker-specific inductive bias.
2. Single-shot conditioning: CrossNet layers see zero enrollment signal.
3. No speaker consistency hookpoint for training.
4. TokenMixtureFusion fires once on full 2D map — not per-layer.

---

### `model_hybrid_tse_v2.py` (v2) — current best

**Four concrete revisions (R1–R4):**

**R1 — Separate encoders**
`MixEncoder` (2-layer, no PReLU, task: mixture feature map) and `AuxEncoder` (3-layer, PReLU, task: speaker-rich features) no longer share weights. Lets the network learn mixture- vs speaker-specific inductive biases independently.

**R2 — Normalised global speaker token**
`SpeakerTokenExtractor`: `aux_feat → mean_pool → LayerNorm → Linear → spk_token [B, C]`. LayerNorm makes the conditioning signal robust to enrollment duration and amplitude variation.

**R3 — Per-layer FiLM injection**
`FiLMLayer(cond_dim=emb_dim, feat_dim=crossnet_dim_hidden)` inserted after every `CrossNetLayer`. Weights init to zero so FiLM starts as identity. CrossNet is **not called as a black box** — `_crossnet_conditioned_forward()` replicates the internal loop (`encoder → PE → layers → decoder`) step by step. Speaker cue is re-injected at every depth:
```
for layer, film in zip(cn.layers, self.film_layers):
    x_h, _ = layer(x_h)
    x_h = film(x_h, spk_token)
```

**R4 — Speaker head hookpoint**
`speaker_head`: `Linear + LayerNorm` on `spk_token`. Forward accepts `return_spk_embedding=True` to expose this for consistency / CE loss in training — architecture-level support for the approach in [arXiv:2507.09510](https://arxiv.org/abs/2507.09510).

---

## 8. Document history

| Date | Change |
|------|--------|
| 2026-04-01 | Initial write: comparative overview, architecture summary, and **deep read** additions — USEF dataset/aux sampling and SI-SNR-only loss; X-TF-GridNet **SISDR + 0.5×CE**; CrossNet **RandomChunk** vs **Random** PE behavior from source; `LinearGroup` / layer order; file map. |
| 2026-04-01 | Added §7 for hybrid model changelog. `model_hybrid_tse_v2.py` with R1–R4 revisions (separate encoders, normalised speaker token, per-layer FiLM, speaker head hookpoint). |

---

*To extend this note: add rows under §7, bump **Last updated**, and append subsections or tables as you read papers or additional modules.*
