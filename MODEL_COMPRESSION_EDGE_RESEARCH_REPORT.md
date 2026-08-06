# Deep research report: model compression for edge deployment — distillation, pruning, progressive pruning, and the rest of the toolbox

**Scope:** How the 2015–2026 literature actually compresses **CNN**, **LSTM/RNN**, and **transformer/attention** audio models so they run on computationally limited devices, and what that implies for the speech-enhancement / target-speaker-extraction (TSE) models in this repository.
**Companion documents:** [TSE_SOTA_RESEARCH_REPORT.md](TSE_SOTA_RESEARCH_REPORT.md) assumes *no* compute budget. This one assumes the opposite, and the two conclusions genuinely conflict — see §10.
**Date:** 2026-08-06
**Note:** All numbers are **as reported by the cited papers**, on the cited datasets and hardware. Complexity accounting is not standardized in this field (see §1.3), so cross-paper comparisons are indicative, not exact.

---

## 0. Executive summary

Seven findings that should shape any compression plan here. Each is expanded below with citations.

1. **Architecture choice dominates compression.** The largest verified cost reductions in the speech literature come from redesigning the model, not from shrinking it. [TIGER](https://arxiv.org/abs/2410.01469) cuts TF-GridNet's parameters by 94.3% and MACs by 95.3% while *improving* SDRi on its hardest test set; SepReformer-T and SepMamba-S land within ~1.5 dB of TF-GridNet at ~2.5% of its MACs. Pruning plus INT8 together bought [TinyLSTMs](https://arxiv.org/abs/2005.11138) 11.9× size and 2.9× ops. Pick the family first, then compress it — the two multiply (§9).

2. **Progressive pruning works, and the mechanism is recovery budget, not magic.** Pruning in several small steps with fine-tuning in between beats one large step because every saliency criterion (magnitude, Taylor, Fisher, OBS) is a *local* expansion of the loss whose validity you destroy if you jump too far. The anchor paper the user found demonstrates this cleanly: 96→64→32 channels beats both 96→32 and 64→32 at identical final size (§2, §4.4). The advantage grows with target sparsity, with the size of the capacity gap, and with data scarcity — and shrinks toward nothing when the retraining budget is large (§4.5).

3. **Prune-then-distill beats distilling straight to the small model.** Training a wide model and pruning down to the budget beat direct distillation into the small model by ~1.4 accuracy points on average in the anchor paper. The same result reproduces in language models ([Minitron](https://arxiv.org/abs/2407.14679)), BERT ([CoFi](https://arxiv.org/abs/2204.00408)), and speech SSL ([DPHuBERT](https://arxiv.org/abs/2305.17651)). Distillation is not an add-on; it is the *retraining objective* after each pruning step (§5).

4. **Teacher accuracy does not predict student accuracy.** In controlled acoustic-scene experiments, CP-Mobile was the better model at every scale and the worse teacher at every scale, and student quality *decreased monotonically* as that teacher grew ([arXiv:2503.11363](https://arxiv.org/abs/2503.11363)). Transformer teachers beat CNN teachers under data scarcity, and the anchor paper shows this is architectural rather than inherited from AudioSet pretraining. Select teachers by measuring the student (§3.4).

5. **Unstructured sparsity buys almost nothing on the hardware edge audio runs on.** Cortex-M has no sparse kernel at all; on mobile CPUs only XNNPACK's structured 1×1 path pays, and only above ~80% sparsity; NVIDIA's 2:4 gives ~1.2–1.7× in practice and essentially nothing at batch 1. Structured (channel / head / layer) pruning is the only granularity that reliably converts to wall-clock and energy (§4.3, §8.3).

6. **For a speaker-conditioned model, watch over-suppression, not SI-SDR.** A naively compressed personalized-enhancement student produced **51.89 s of target-speaker over-suppression — 3.6× worse than its own teacher and worse than doing no processing at all** — while its DNSMOS looked acceptable ([E3Net](https://arxiv.org/abs/2204.00771)). Distillation cut that 10×; distillation plus multi-task learning on unlabeled data cut it 86×. SI-SDR and PESQ do not catch this failure mode, and it is exactly the failure mode a compressed TSE model is prone to (§11.1).

7. **The optimal mix is a property of your budget's shape, not of your model.** DCASE changed its complexity accounting four times and each change flipped which technique the winners chose: when the rule counted non-zero parameters, unstructured sparsity was rewarded; when it counted all parameters, it became worthless overnight; in 2025 all top-5 teams chose fp16 and none chose int8, because a fixed 30 MMAC ceiling made int8's extra parameter allowance unspendable (§8.4). Decide what binds — bytes, MACs, latency, or energy — before choosing an axis.

---

## 1. The budget you are actually designing against

### 1.1 What "edge device" means, quantitatively

"Computationally limited" spans four orders of magnitude. These are the reference points from deployed systems, which is more useful than vendor spec sheets.

| Target class | Representative silicon | Observed budget | Source |
|---|---|---|---|
| Hearing aid / MCU | STM32F746VE, measured at 155 MOps/s and 0.54 W | **≤ 1.55 MOps per frame**, ≤ 0.5 MB flash, ≤ 320 kB SRAM, integer only, ≤ 30 ms total audio latency | [TinyLSTMs, Interspeech 2020](https://arxiv.org/abs/2005.11138) |
| MicroNPU | ARM Ethos-U55 / U85 | int8 weights with int8 **or int16** activations; int16 activations are ARM's designated high-precision mode *for audio*; models must be fully integer-quantized and compiled with Vela | ARM product documentation |
| Microcontroller, DCASE reference | Cortex-M4 (STM32L496 @ 80 MHz, Arduino Nano 33 @ 64 MHz) | **128 kB of parameters and 30 MMAC per 1 s of audio** | [DCASE 2024 Task 1](https://arxiv.org/abs/2405.10018), [DCASE 2025 Task 1](https://arxiv.org/abs/2505.01747) |
| Embedded Linux CPU | Cortex-A53 @ 1.43 GHz | ULCNet at 0.098 GMAC/s → RTF 0.127 on one core | [ULCNet](https://arxiv.org/abs/2312.08132) |
| Embedded Linux CPU | Orange Pi 5B (RK3588S) | **~4.6 GMAC/s achievable against a hard 8 ms deadline** — 5.47 ms per 8 ms chunk | [Look Once to Hear, CHI 2024](https://doi.org/10.1145/3613904.3642057) |
| Raspberry Pi 4 | Cortex-A72 | DeepFilterNet2 (2.31 M params, 0.36 GMAC/s) → RTF 0.42 | [DeepFilterNet2](https://arxiv.org/abs/2205.05474) |
| Challenge reference | Intel Core i5 quad @ 2.4 GHz, **single thread** | **RTF ≤ 0.5** and **algorithmic + buffering latency ≤ 20 ms** | [ICASSP 2023 DNS Challenge](https://arxiv.org/abs/2303.11510) |

The Orange Pi number is the most useful calibration for this repository: roughly **4.6 GMAC/s with a 12 ms algorithmic latency is demonstrably achievable** on an embedded Linux CPU for a TF-GridNet-derived extraction model, given ONNX Runtime and deliberate optimization.

### 1.2 Where this repo's models sit relative to that

| Model | Params | MACs | Latency structure |
|---|---|---|---|
| TF-GridNet (non-causal) | 14.43 M | **~445 GMAC/s** (also reported as 323.75 GMAC/s at 16 kHz) | Whole-utterance BiLSTM + full attention |
| TF-GridNet (causal variant) | 11.4 M | **179.2 G** | Causal |
| Look Once to Hear TSH backbone | 2.04 M | **4.63 GMAC/s** | 12 ms algorithmic, 18.24 ms end to end |
| GTCRN | 48.2 k | **~0.033–0.040 GMAC/s** | Streaming |
| DCASE budget | ≤128 kB | **0.030 GMAC/s** | 1 s clips |

TF-GridNet's cost is roughly **10,000× the DCASE budget** and **~100× what the Orange Pi absorbed**.

**Measured, on this repo's own configs.** Produced by `USEF-TSE/tools/complexity.py` (added with this report) on 1 s of 8 kHz mixture plus 1 s of enrollment, batch 1, single-threaded PyTorch 2.13 CPU on an Intel Xeon. MACs are counted at the dispatched-aten level and exclude elementwise activations, normalizations and softmax, so treat them as a lower bound on arithmetic.

| Config | Params | fp32 size | GMAC/s | MMAC/frame | RTF (1 thread) |
|---|---|---|---|---|---|
| `config-USEF-CrossNet.yaml` | 3.40 M | 12.96 MB | 26.62 | 212.96 | 0.93 |
| `config-USEF-HybridTSE-v2.yaml` | 3.88 M | 14.80 MB | 27.83 | 222.63 | 1.03 |
| `config-USEF-HybridTSE.yaml` | 4.75 M | 18.10 MB | 36.01 | 288.11 | 0.99 |
| `config-USEF-SepFormer.yaml` | 29.17 M | 111.26 MB | 74.72 | — (time domain) | 1.01 |
| `config-USEF-TFGridNet.yaml` | 15.64 M | 59.67 MB | 22.49 | 179.90 | 1.89 |

Three observations that shape everything downstream.

**Every config is 750–2500× over the DCASE microcontroller MAC budget and 5–16× over what the Orange Pi absorbed against an 8 ms deadline**, before any consideration of latency. `RTF ≈ 1` on a desktop-class Xeon core means these models are roughly 2× too slow for the DNS Challenge's RTF ≤ 0.5 criterion on far more capable hardware than the target.

**MACs are not a proxy for latency, and this repo demonstrates it internally.** `USEF-SepFormer` executes **3.3× the MACs** of `USEF-TFGridNet` and runs **1.8× faster** (RTF 1.01 versus 1.89). The time-domain SepFormer's work is concentrated in large, cache-friendly matrix multiplications; TF-GridNet's is spread across two BiLSTMs per block operating on a 65 × 125 grid, which is memory-traffic-bound. This is exactly the effect ShuffleNet V2 formalized (§6.1) and that FastEnhancer measured for enhancement models (§9.1) — and it means **any pruning target expressed purely in MACs will mispredict the speedup on these models.** Measure RTF at every stage.

**MACs per frame is the number to watch for streaming.** At an 8 ms hop, a streaming implementation gets 8 ms to produce one frame. These configs need 180–288 MMAC per frame. TinyLSTMs' hearing-aid budget was **1.55 MOps per frame** — a gap of roughly 120–190×, on top of the latency problem.

The configs themselves:

```53:74:USEF-TSE/config/config-USEF-HybridTSE-v2.yaml
MaskNet: !new:models.model_hybrid_tse_v2.Tar_Model
    stft: !ref <STFT>
    istft: !ref <iSTFT>
    real_att: !ref <real_att>
    n_freqs: 65
    hidden_channels: 256
    n_head: 4
    emb_dim: 128
    emb_ks: 1
    emb_hs: 1
    num_layers: 6
    crossnet_dim_hidden: 192
    crossnet_dim_ffn: 384
```

Two structural facts matter more than the parameter count:

- **The separator is bidirectional.** `GridNetV2Block` instantiates both its intra-frame and inter-frame recurrences as `bidirectional=True`:

```141:154:USEF-TSE/models/local/TFgridnet.py
        self.intra_rnn = nn.LSTM(
            in_channels, hidden_channels, 1, batch_first=True, bidirectional=True
        )
        if emb_ks == emb_hs:
            self.intra_linear = nn.Linear(hidden_channels * 2, in_channels)
        else:
            self.intra_linear = nn.ConvTranspose1d(
                hidden_channels * 2, emb_dim, emb_ks, stride=emb_hs
            )

        self.inter_norm = nn.LayerNorm(emb_dim, eps=eps)
        self.inter_rnn = nn.LSTM(
            in_channels, hidden_channels, 1, batch_first=True, bidirectional=True
        )
```

- **The attention is global over time.** `CrossNet`'s `GlobalMultiheadSlefAttentionModule` (`CrossNet/models/arch/CrossNet.py` L857–937, used by `CrossNetLayer` at L942–1108) attends across the entire time axis of the chunk.

With `n_fft: 128`, `hop_length: 64` at `sample_rate: 8000`, one frame is 16 ms with an 8 ms hop, so a `duration: 4` chunk is **500 frames**. A bidirectional recurrence and a global attention both consume all 500 frames before emitting the first sample. **The algorithmic latency is therefore the full 4 s chunk — 200× the DNS Challenge's 20 ms cap.** No quantization, pruning, or distillation fixes this; it is an information-flow property of the architecture. Causalization is a prerequisite, not an optimization (§9.3, §10.2).

### 1.3 Accounting traps that make published numbers incomparable

Any compression campaign needs an internally consistent metric before it starts. The literature is inconsistent in at least four ways:

- **MACs per second vs MACs per frame vs MACs per inference.** DCASE counts MACs per 1 s clip. Separation papers usually quote MACs per second of audio. Hearing-aid papers quote MOps per frame inference. TinyLSTMs' 1.55 MOps/frame at a 16 ms hop is ~97 MMAC/s — superficially similar to DCASE's 30 MMAC/s, but for a model that runs 62 times per second rather than once.
- **Whether zeros count.** DCASE 2021 budgeted *non-zero* parameters, which directly rewarded unstructured sparsity. DCASE 2022 onward counts **all** parameters, which made unstructured sparsity worthless for the metric overnight. This single definitional change is why the winning technique mix flipped (§8.4).
- **Whether fixed filterbanks count.** GTCRN's paper reports 23.7 k parameters and 39.6 MMAC/s; its official repository reports 48.2 k and 33.0 MMAC/s. The authors explain the discrepancy: the parameter count rose because the unlearnable ERB module is now counted, and MACs fell because a linear→ERB mapping was replaced with concatenation. Both numbers are honest; they answer different questions.
- **Params × bits, not params.** From DCASE 2024, the budget is `total_parameters × bits_per_parameter / 8`, so 128 k params at int8 = 64 k at fp16 = 32 k at fp32 = 128 kB. Bit-width becomes a design variable traded against capacity.

**Recommendation for this repo:** fix on three numbers reported together — (a) parameters and bytes at the deployed precision, (b) MACs per output frame *and* per second of audio, and (c) measured single-thread RTF plus algorithmic latency on the actual target. §10.1 proposes the tooling.

---

## 2. The anchor paper, in full

**Bing Han, Wen Huang, Zhengyang Chen, Anbai Jiang, Pingyi Fan, Cheng Lu, Zhiqiang Lv, Jia Liu, Wei-Qiang Zhang, Yanmin Qian — "Data-Efficient Low-Complexity Acoustic Scene Classification via Distilling and Progressive Pruning."** ICASSP 2025, [arXiv:2410.20775](https://arxiv.org/abs/2410.20775), [IEEE 10890296](https://ieeexplore.ieee.org/document/10890296). **First place, DCASE 2024 Challenge Task 1.**

Three contributions, and it is worth separating them because they are independently reusable.

### 2.1 Rep-Mobile: structural reparameterization

The training-time and inference-time architectures differ. Rep-Mobile takes [CP-Mobile](https://dcase.community/documents/workshop2023/proceedings/DCASE2023Workshop_Schmid_1.pdf) blocks (MobileNet inverted bottlenecks with receptive-field regularization) and adds parallel branches to the depthwise convolutions: a **1×1** branch for extra linear transformation, and **3×1 and 1×3** branches that extract frequency-domain and time-domain features separately. That last choice is an audio-specific prior — a spectrogram's two axes are not interchangeable the way an image's are.

At inference the branches collapse into one convolution, in two algebraic steps:

1. **Zero-pad** each branch kernel to the main branch's shape (a 1×1 becomes a 3×3 with a nonzero center; a 3×1 becomes a 3×3 with two zero columns).
2. **Fold BatchNorm**, which at inference is a per-channel affine map: `Ŵ = W'·(γ/σ)` and `b̂ = (b' − μ)·(γ/σ) + β`. Then sum the padded kernels and the biases.

The result costs *nothing* at inference — same MACs, same single kernel launch, fewer parameters than the training graph. The gain comes from the multi-branch training topology acting as an implicit ensemble of shallower paths, which mitigates gradient vanishing in the thin networks that edge budgets force on you.

| Model | Params | MACs | Accuracy |
|---|---|---|---|
| ResNet34 | 7.42 M | 4901 M | 58.32 |
| MobileNet | 3.91 M | 89 M | 58.22 |
| BC-ResNet | 23 k | 29 M | 55.80 |
| CP-ResNet | 94 k | 29 M | 57.57 |
| CP-Mobile | 126 k | 29 M | 56.15 |
| TF-SepNet | 126 k | 29 M | 57.00 |
| **Rep-Mobile** | **126 k** | **29 M** | **58.59** |

Rep-Mobile matches ResNet34's accuracy with 1/59 the parameters and 1/169 the MACs. Its own ablation confirms every branch earns its place: removing the 3×3 costs 1.53 points, removing the 1×1 costs 0.71, removing the 3×1 and 1×3 pair costs 1.12.

### 2.2 Distillation from an ensemble of transformer teachers

Loss: `L = λ·L_CE + (1−λ)·(1/K)·Σ_k KLD(δ(y_s), δ(y_{t,k}))` where `δ(y) = Softmax(y/τ)` with **τ = 0.1**. Note that τ < 1 *sharpens* rather than softens the distribution, the opposite of Hinton's original prescription — and it won the challenge. This is the clearest single illustration of why temperature values are not portable between papers (§3.5).

Teachers are an ensemble of [PaSST](https://arxiv.org/abs/2110.05069) transformers. Two practical details are worth copying:

- **Teacher logits are precomputed and cached to disk together with the augmentation that produced them**, following [CED](https://arxiv.org/abs/2308.11957), so the 85 M-parameter teachers never run during student training. This removes the dominant cost of ensemble distillation. The trade-off is that you lose fresh stochastic augmentation per step, so pre-generate enough augmented views.
- Training is deliberately plain: 150 epochs, Adam, batch 128, LR linearly warmed 0 → 0.01 over 5 epochs then cosine-annealed to 0; features are 32 kHz, STFT window 3072 / hop 512, 256 mel bins from a 4096-point FFT; augmentation is random roll ±125 ms, SpecAugment with ≤48-bin frequency masks, and Freq-MixStyle (α = 0.3, p = 0.7).

The teacher-selection result (their Tables III and IV) is the paper's most transferable finding:

| Training data | 5% | 10% | 25% | 50% | 100% | Avg |
|---|---|---|---|---|---|---|
| CP-ResNet **teacher** accuracy | 44.71 | 50.39 | 56.35 | 59.25 | **61.71** | 54.48 |
| PaSST **teacher** accuracy | **50.90** | **53.18** | 56.98 | 58.86 | 60.20 | 56.02 |
| PaSST-PT (AudioSet-pretrained) | 50.82 | 53.46 | 56.76 | 58.94 | 60.07 | 56.01 |
| Student, no KD | 43.41 | 46.76 | 51.22 | 54.04 | 58.59 | 50.80 |
| Student ← CNN ensemble | 44.48 | 48.90 | 54.75 | 57.90 | 60.65 | 53.34 |
| Student ← **transformer ensemble** | **49.06** | **52.65** | **57.27** | 58.65 | **61.13** | **55.75** |
| Student ← all architectures | 46.83 | 51.55 | 56.94 | **59.45** | 61.12 | 55.18 |

Three readings. The transformer ensemble gives **+4.6 points** of student accuracy over the CNN ensemble at 5% data while being the *worse* teacher by its own accuracy at 100% data. PaSST ≈ PaSST-PT, so the data efficiency is **architectural, not inherited from AudioSet pretraining**. And mixing all architectures is worse than transformers alone in the low-data regime.

### 2.3 Progressive pruning

The method is deliberately simple: repeat "prune a little, fine-tune" instead of pruning once. The base algorithm is **NNI's Linear pruner**, whose sparsity ratio increases linearly across rounds. The schedule walks the model's base channel width **96 → 64 → 32**, with a full distillation-based fine-tune at each stage.

| Channels | Prune | 5% | 10% | 25% | 50% | 100% | Avg |
|---|---|---|---|---|---|---|---|
| 32 | none | 49.06 | 52.65 | 57.27 | 58.65 | 61.13 | 55.75 |
| 64 → 32 | single | 50.89 | 53.92 | 58.43 | 60.42 | 62.24 | 57.18 |
| 96 → 32 | single | 50.29 | 54.29 | 57.37 | 59.45 | 62.30 | 56.74 |
| **96 → 64 → 32** | **progressive** | **51.38** | **55.26** | 58.54 | 60.07 | 62.30 | **57.51** |

Two results, and both are load-bearing. First, **train-big-then-prune beats distill-directly-to-small by ~1.4 points average** — the classic "large sparse beats small dense" finding, here for structured channel pruning. Second, **single-step 96→32 is worse than single-step 64→32** despite starting from a strictly better model, because the gap is too large to close in one step; progressive 96→64→32 recovers it and goes further. That is the parameter-gap argument demonstrated cleanly, and note the gains concentrate in the 5% and 10% data regimes, where recovery capacity is scarcest.

Final DCASE 2024 evaluation: **58.46%** versus 57.19% and 57.15% for second and third place.

### 2.4 The honest counter-evidence, from the authors' own successor

The same group's DCASE 2025 entry ([Zhang et al., THU-SJTU technical report](https://dcase.community/documents/challenge2025/technical_reports/DCASE2023_Zhang_79_t1.pdf)) switched the pruner from **Linear to AGP** and re-ran the comparison under the 2025 rules (train on the 25% subset only):

| System | Params | MMACs | Pruner | Schedule | Overall accuracy |
|---|---|---|---|---|---|
| S1 | 63,748 | 29.98 M | AGP | single, 64→32 | **59.04** |
| S3 | 63,215 | 29.22 M | AGP | progressive 96→64→32 | 58.95 |

Progressive **did not** beat single-step here. This is consistent with the original paper's own data, where the progressive margin shrinks from +1.09 points at 5% data to +0.00 at 100% data. Progressive pruning is a technique for *scarce recovery budget* — scarce data, large capacity gap, high target sparsity. Report the regime, not just the win.

### 2.5 What transfers to this repository, and what does not

| Component | Transfers? | Note |
|---|---|---|
| Structural reparameterization | **Yes, directly and cheaply** | The encoder/decoder `Conv2d`/`ConvTranspose2d` and CrossNet's grouped `Conv1d` stacks are all foldable. Free accuracy at zero inference cost. |
| Ensemble-teacher distillation with cached teacher outputs | **Partly** | Caching logits is trivial for a 10-class classifier and expensive for a waveform regressor — a cached teacher output is a full 4 s signal per augmented view. Cache *embeddings/features*, or run the teacher live. |
| τ = 0.1 sharpening, KL on logits | **No** | There are no class logits in TSE. The regression analogue is feature/relation-level distillation (§3.3, §9.5). |
| Progressive structured channel pruning with re-distillation per stage | **Yes** | This is the single most directly reusable idea. The width knobs are named in §10.3. |
| "Transformer teachers are more data-efficient" | **Probably, untested here** | Worth testing as "does the SepFormer-class teacher make a better student than the CrossNet-class teacher", since this repo has both. |

---

## 3. Knowledge distillation

### 3.1 Taxonomy

The standard reference is [Gou et al., "Knowledge Distillation: A Survey", IJCV 2021](https://arxiv.org/abs/2006.05525), which organizes the field along two axes: *what* knowledge is transferred (response / feature / relation) and *how* the schedule works (offline / online / self).

**Response-based** — match the teacher's outputs.

| Method | Venue | Contribution |
|---|---|---|
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | NIPS-W 2014 | Softened softmax with temperature τ; the transferable information lives in the non-target probabilities ("dark knowledge"); gradients scale as 1/τ², hence the τ² factor in the loss. |
| [Do Deep Nets Really Need to be Deep?](https://arxiv.org/abs/1312.6184) | NeurIPS 2014 | Shallow nets match deep ones when regressed on teacher *logits* directly (L2), not softened probabilities. |
| [Decoupled Knowledge Distillation (DKD)](https://arxiv.org/abs/2203.08679) | CVPR 2022 | Splits KD into target-class and non-target-class terms with independent weights, showing the non-target term is the useful part and is suppressed by confident teachers. [Code](https://github.com/megvii-research/mdistiller). |
| [Logit Standardization in KD](https://arxiv.org/abs/2403.01427) | CVPR 2024 | Z-score standardize logits before softmax so the student matches *relations* rather than magnitudes, removing the need for a tuned global τ. |
| [Sequence-Level KD](https://arxiv.org/abs/1606.07947) | EMNLP 2016 | Train the student on the teacher's decoded *outputs* rather than token distributions. The direct ancestor of pseudo-label distillation for ASR. |

**Feature-based** — match intermediate representations. This is the family that matters for regression tasks like enhancement and extraction, because there is no meaningful soft label.

| Method | Venue | Contribution |
|---|---|---|
| [FitNets](https://arxiv.org/abs/1412.6550) | ICLR 2015 | "Hint" layers with a learned regressor mapping student mid-layers onto teacher mid-layers, enabling thinner-and-deeper students. |
| [Attention Transfer](https://arxiv.org/abs/1612.03928) | ICLR 2017 | Match channel-pooled spatial attention maps, which is dimension-agnostic across widths. Reused directly in Distil-DCCRN. [Code](https://github.com/szagoruyko/attention-transfer). |
| [CRD: Contrastive Representation Distillation](https://arxiv.org/abs/1910.10699) | ICLR 2020 | Maximize a lower bound on teacher–student mutual information with an InfoNCE objective, capturing structure that per-dimension L2 discards. [Code](https://github.com/HobbitLong/RepDistiller). |
| [ReviewKD](https://arxiv.org/abs/2104.09044) | CVPR 2021 | Cross-stage paths so deep student stages "review" shallower teacher stages. |
| [MiniLM](https://arxiv.org/abs/2002.10957) / [v2](https://arxiv.org/abs/2012.15828) | NeurIPS 2020 | Distill attention distributions **and value–value relation matrices**, which avoids layer-mapping and width constraints entirely. The right recipe for attention blocks. |

**Relation-based** — match structure *among* examples.

| Method | Venue | Contribution |
|---|---|---|
| [RKD](https://arxiv.org/abs/1904.05068) | CVPR 2019 | Transfer pairwise distances and triplet angles instead of individual outputs. |
| [Similarity-Preserving KD](https://arxiv.org/abs/1907.09682) | ICCV 2019 | Match the batch-wise activation Gram matrix `G = ZZᵀ`; no dimensional alignment needed. **This is the loss that was adapted to tiny speech enhancement** (§9.5). |
| [Correlation Congruence](https://arxiv.org/abs/1904.01802) | ICCV 2019 | Preserve instance-level correlation so intra-class compactness survives compression. |

### 3.2 Capacity gap, ensembles, and self-distillation

| Method | Venue | Contribution |
|---|---|---|
| [On the Efficacy of Knowledge Distillation](https://arxiv.org/abs/1910.01348) | ICCV 2019 | Bigger teachers are often worse teachers; early-stopping the **teacher** helps the student. The empirical basis for the whole capacity-gap literature. |
| [Teacher Assistant KD (TAKD)](https://arxiv.org/abs/1902.03393) | AAAI 2020 | Intermediate-size assistants bridge large gaps; student accuracy is **non-monotonic** in teacher size. |
| [Born-Again Networks](https://arxiv.org/abs/1805.04770) | ICML 2018 | An identical-architecture student trained on teacher outputs beats the teacher; generations compound. |
| [Deep Mutual Learning](https://arxiv.org/abs/1706.00384) | CVPR 2018 | Online peer distillation — a cohort teaches each other from scratch, no pretrained teacher required. |
| [Ensemble Distribution Distillation](https://arxiv.org/abs/1905.00076) | ICLR 2020 | Distill the *distribution over* ensemble predictions, preserving uncertainty that mean-logit distillation destroys. |
| [Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945) | NeurIPS 2021 | Students rarely reach high *fidelity* to the teacher even with sufficient capacity — the bottleneck is optimization, not capacity — and better fidelity does not always mean better generalization. |

Note the relationship between TAKD and §2.3: **progressive pruning is the audio field's preferred capacity-gap remedy**, and it is arguably a stronger version of the teacher-assistant idea, since the intermediate model is derived from the large one rather than trained independently. Whether the two are complementary or redundant has not been tested.

### 3.3 Practical recipes that changed outcomes

- [**Knowledge distillation: A good teacher is patient and consistent**](https://arxiv.org/abs/2106.05237) (CVPR 2022) reframes KD as **function matching**: the teacher and student must see *identical* augmented views ("consistent"), augmentation should be aggressive (mixup), and schedules should be very long ("patient"). This turns KD from a regularizer into genuine function approximation, and it is the theoretical justification for the long schedules used in the DCASE recipes.
- **Cache teacher outputs with their augmentation** ([CED](https://arxiv.org/abs/2308.11957), used by the anchor paper) removes the teacher forward pass from the training loop at the cost of a fixed set of augmented views.
- **Two-step scheduling beats a fixed loss mixture at high compression.** For tiny speech enhancement, [Nathoo et al., ICASSP 2024](https://arxiv.org/abs/2309.08144) pre-train the student with *pure* KD (γ = 1, no supervision) for 100 epochs, then switch to supervised (γ = 0 or 0.5) for 300. This beat the standard weighted mixture "particularly in adverse conditions including high compression and low SNR" — exactly the regime of interest here.

### 3.4 Teacher selection: the best-documented myth in audio KD

[Schmid et al., "Creating a Good Teacher for KD in ASC" (arXiv:2503.11363)](https://arxiv.org/abs/2503.11363) ran the controlled experiment, holding the student fixed at a 128 k-parameter CP-Mobile:

| Teacher size | CP-ResNet teacher acc. | → student | CP-Mobile teacher acc. | → student |
|---|---|---|---|---|
| 128 k | 60.28 | **63.94** | 62.66 | **63.70** |
| 450 k | 62.05 | **64.60** | 62.81 | 62.48 |
| 1 M | 62.58 | 63.99 | 63.92 | 62.76 |
| 4 M | 62.74 | 63.51 | 64.28 | 62.43 |
| 8 M | 63.28 | 63.43 | 64.62 | 62.83 |
| PaSST 85 M | 62.20 | **64.65** | — | — |

Read the columns against each other. CP-Mobile is the better *model* at every scale and produces the worse *student* at every scale, and student quality decreases monotonically as that teacher grows. Their conclusions: architectural **dissimilarity** between teacher and student helps; the right teacher scale is worth over a point; heterogeneous ensembles help while homogeneous ones barely do. Their best result — a CP-ResNet + PaSST ensemble with DIR and Freq-MixStyle augmentation — gave a **65.81%** student that beat all of its individual teachers.

The same paper shows the *teacher's* augmentation propagates into the student even with the student's augmentation held fixed. A no-augmentation teacher cost the student ~1.9 points overall and ~3.7 points on unseen devices. This is the audio instantiation of the "consistent" principle: the teacher must have seen the distribution shifts the student will be scored on.

### 3.5 Temperature and loss weighting are not portable

Published, *winning* audio recipes span nearly two orders of magnitude in τ, because the loss parameterizations differ:

| Recipe | τ | Weighting | Schedule |
|---|---|---|---|
| CP-JKU DCASE22 "high" | **8** | `L_LABEL + 800·L_DIST` | 750 epochs, Adam, batch 64, mixup |
| CP-JKU DCASE22 "medium" | 3 | `L_LABEL + 100·L_DIST` | 750 epochs |
| CP-JKU DCASE22 "low" | 1 | `L_LABEL + 50·L_DIST` | 750 epochs, Freq-MixStyle |
| CP-JKU DCASE23 (rank 1) | 2 | λ = 0.02 in `λL_l + (1−λ)τ²L_kd` | + QAT to int8 |
| Han et al. DCASE24 (rank 1) | **0.1** | λ·CE + (1−λ)·mean-over-K KL | 150 epochs, Adam, batch 128, LR 0→0.01→0 |
| Karasin/JKU DCASE25 (rank 1) | 2 | λ = 0.02 general; **λ = 0.1** for device-specific fine-tuning | 150 + 50 epochs, AdamW cosine, max LR 0.005 → 0.0005 |
| Distil-Whisper | 2.0 | `0.8·L_KL + 1.0·L_PL` | 80 k steps, AdamW, batch 256 |
| Distil-DCCRN | — | `1·L_SI-SNR + 1·L_AT + **60**·L_AT-KL` | Adam, LR 1e-3 |
| Two-step tiny SE | — | γ = 1 for 100 epochs, then γ = 0 | 400 epochs × 5000 steps, Adam 6e-5 |
| DPHuBERT | — | L1 + cosine | 50 k steps (15 k warmup) at LR 2e-4 / 2e-2, then 25 k re-distill at 1e-4 |

Do not port a τ across parameterizations. Also note a genuine interaction the CP-JKU 2022 study surfaced: **mixup favors high temperature, Freq-MixStyle favors low temperature.** Augmentation and temperature are not independent knobs. The DKD and logit-standardization line exists precisely because a single global τ is the wrong abstraction, and the [ENSKD](https://arxiv.org/abs/2309.14838) result for speaker verification (**13.67% average EER improvement** from decoupling target and non-target terms, across three student architectures) is the strongest evidence this reformulation transfers to speech.

### 3.6 Distillation of speech models — the reference points

**Self-supervised speech encoders.** This subfield is the most mature and its findings are the most transferable to a speech front-end.

| Model | Venue | Mechanism | Result |
|---|---|---|---|
| [DistilHuBERT](https://arxiv.org/abs/2110.01900) | ICASSP 2022 | 2-layer student with three prediction heads regressing HuBERT layers 4/8/12; loss = L1 + cosine; heads discarded after training | 75% smaller, 73% faster |
| [FitHuBERT](https://arxiv.org/abs/2207.00555) | Interspeech 2022 | **Thinner and deeper** (keeps 12 layers, narrows attention 37.5% and FFN 84.3%) plus a trainable time-reduction conv that cuts self-attention cost by 1/k² | 23.8% of the size, 2.8× faster; fixes DistilHuBERT's phonetic weakness |
| [LightHuBERT](https://arxiv.org/abs/2203.15610) | Interspeech 2022 | Once-for-all weight-sharing supernet over embedding dim / heads / FFN ratio / depth | Beats HuBERT at teacher size; but ~2000 GPU-hours |
| [DPHuBERT](https://arxiv.org/abs/2305.17651) | Interspeech 2023 | **Joint distillation + structured pruning** via L0, student initialized *from the teacher* | 95 M → 24 M in **~24 GPU-hours**; beats pure-distillation baselines on 8/10 SUPERB tasks |
| [ARMHuBERT](https://arxiv.org/abs/2305.11685) | Interspeech 2023 | Attention-map reuse across layer pairs (removes K/Q projections) with saved parameters reinvested into wider FFNs; masking distillation | 28% of teacher params, 30% of MACs, SUPERB 78.1 |
| [RobustDistiller](https://arxiv.org/abs/2302.09437) | ICASSP 2023 | DistilHuBERT recipe + online noise/reverb contamination + a multi-task denoising head | A 23 M student matches a 95 M WavLM Base+ across noise types and RT60s. **Compression and noise robustness are obtainable jointly.** |
| [Deep vs. Wide](https://arxiv.org/abs/2207.06867) | Interspeech 2022 | Systematic student-shape study | **Deep-and-narrow wins content tasks; shallow-and-wide wins speaker tasks.** Choose the shape by downstream task. |

**ASR.** [Distil-Whisper](https://arxiv.org/abs/2311.00430) is the canonical large-scale pseudo-label distillation: freeze/copy the encoder, cut the decoder from 32 to 2 layers, train on 21,170 h of pseudo-labels **filtered by a WER heuristic** against normalized references. Result: 5.8× faster, 51% fewer parameters, within 1% WER on out-of-distribution sets, and **fewer hallucinations than the teacher**. The WER filter is the load-bearing component — it is what stops the student inheriting the teacher's failure modes. [Shrinking Bigfoot](https://arxiv.org/abs/2103.15760) reports the useful negative result that for ASR, classical KD underperformed joint teacher-student training (4.8× smaller at 7% relative WER cost, versus quantization alone at 3.6× smaller for 0.1% WER).

Speech-enhancement and TSE distillation is covered in §9.5, because it is inseparable from the architecture question.

### 3.7 Does KD help regression tasks?

Yes, but through three mechanisms that should not be conflated. Conflating them is why teams sometimes conclude "KD doesn't work for enhancement".

| Mechanism | Where it works | Evidence |
|---|---|---|
| **Feature / relation matching** | Enhancement, separation, multi-mic filtering — anywhere there is no soft label | [Distil-DCCRN](https://arxiv.org/abs/2408.04267) weights its feature-KL term at η = 60 against SI-SNR at β = 1; Gram-matrix KD gives **+1.1 dB SDR at 63× compression** ([arXiv:2309.08144](https://arxiv.org/abs/2309.08144)); a 5-mic student is reducible by **96%** with minimal PESQ loss ([arXiv:2507.19208](https://arxiv.org/abs/2507.19208)) |
| **Pseudo-targets where ground truth does not exist** | On-device personalization, unlabeled field data, unsupervised separation | Zero-shot test-time personalization with no clean user speech ([arXiv:2105.03544](https://arxiv.org/abs/2105.03544)); E3Net trained on noisy-only data ([arXiv:2204.00771](https://arxiv.org/abs/2204.00771)); teacher-student MixIT matching 10× more labelled data ([arXiv:2106.07843](https://arxiv.org/abs/2106.07843)) |
| **Curriculum / initialization** | High-compression regimes where supervised training from scratch stalls | Two-step pure-KD-then-supervised beats the fixed mixture ([arXiv:2309.08144](https://arxiv.org/abs/2309.08144)) |

Plain output-level KD on the enhanced waveform or mask is the weakest of the three, and is largely subsumed by the supervised SI-SDR loss when clean targets exist. Distil-DCCRN keeps SI-SNR at weight 1 while weighting the feature-level KL at 60, which says clearly where its authors believe the signal is.

---

## 4. Pruning and progressive pruning

### 4.1 Granularity — and which granularities are real on hardware

| Granularity | What is removed | Speedup on edge? | Representative work |
|---|---|---|---|
| **Unstructured** (element) | Individual weights, via masks | **None** on stock GEMM; 1.3–2.4× on XNNPACK's CHW path but only above ~80% sparsity | [Han et al. 2015](https://arxiv.org/abs/1506.02626), [Deep Compression](https://arxiv.org/abs/1510.00149), [State of Sparsity](https://arxiv.org/abs/1902.09574) |
| **N:M semi-structured** | 2 of every 4 contiguous weights | Peak 2× on NVIDIA Ampere+; **measured 1.2–1.7×**, and essentially nothing at batch 1 | [Pool & Yu](https://arxiv.org/abs/2104.08378), [SparseGPT](https://proceedings.mlr.press/v202/frantar23a.html) |
| **Block** | b×b tiles | Yes on FPGA / vector units; accuracy worse than fine-grained | [Block-sparse RNNs](https://arxiv.org/abs/1711.02782), [oBERT](https://arxiv.org/abs/2203.07259) |
| **Bank-balanced** | Equal non-zeros per bank per row | Yes — removes load imbalance, decoding-free CSB format | [Cao et al., FPGA 2019](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/05/FPGA2019_final.pdf) |
| **Channel / filter** | Whole conv filters or output channels | **Yes, everywhere** — the model stays dense, just smaller | [Li et al.](https://arxiv.org/abs/1608.08710), [Network Slimming](https://arxiv.org/abs/1708.06519) |
| **Head / neuron / FFN dim** | Attention heads, FFN units, embedding channels | Yes | [CoFi](https://arxiv.org/abs/2204.00408), [Minitron](https://arxiv.org/abs/2407.14679) |
| **Layer / block** | Whole transformer or conv blocks | Yes, and the largest latency win per parameter | [ShortGPT](https://arxiv.org/abs/2403.03853), Distil-Whisper's decoder layer drop |

**The single most important practical statement in this section:** for streaming, batch-1, small-model audio inference, unstructured and even 2:4 sparsity deliver close to zero latency benefit on commodity hardware. Cortex-M has no sparse kernel at all. This is why DPHuBERT, HJ-Pruning, CoFi, Minitron, and every DCASE winner use **structured** pruning.

### 4.2 Importance criteria

| Criterion | Paper | Note |
|---|---|---|
| Magnitude + retrain | [Han et al., NeurIPS 2015](https://arxiv.org/abs/1506.02626) | Established the prune→retrain→repeat loop; 9–13× on AlexNet/VGG with no loss |
| L1 filter norm | [Li et al., ICLR 2017](https://arxiv.org/abs/1608.08710) | The canonical structured baseline |
| Taylor / gradient | [Molchanov et al. 2017](https://arxiv.org/abs/1611.06440), [2019](http://jankautz.com/publications/Importance4NNPruning_CVPR19.pdf) | First-order Taylor saliency; the criterion behind NNI's `TaylorFOWeightPruner` |
| BN scale | [Network Slimming](https://arxiv.org/abs/1708.06519) | L1 on BatchNorm γ selects channels for free during training |
| Second order (OBD/OBS) | [oBERT](https://arxiv.org/abs/2203.07259) | Block-wise empirical Fisher scaled to 110 M params; 10× size at <1% drop |
| At-init | [SNIP](https://arxiv.org/abs/1810.02340), [GraSP](https://arxiv.org/abs/2002.07376), [SynFlow](https://arxiv.org/abs/2006.05467) | Prune before training; SynFlow needs no data at all and provably avoids layer collapse |
| Movement | [Sanh et al., NeurIPS 2020](https://arxiv.org/abs/2005.07683) | Score by how weights *move* during fine-tuning — the correct criterion under transfer learning |
| Activation-aware, one-shot | [Wanda](https://openreview.net/forum?id=PxoFut3dWW), [SparseGPT](https://proceedings.mlr.press/v202/frantar23a.html) | 50–60% sparsity with **no retraining**, via `|W|·‖X‖₂` or layer-wise OBS reconstruction |
| L0 regularization | [Louizos et al., ICLR 2018](https://arxiv.org/abs/1712.01312) | Hard-concrete relaxation makes discrete masks differentiable — the backbone of CoFi, DPHuBERT, Sheared LLaMA |
| Dependency-aware grouping | [DepGraph, CVPR 2023](https://arxiv.org/abs/2301.12900) | Builds a dependency graph so coupled layers (conv↔norm↔residual) are pruned as one group. **[Torch-Pruning](https://github.com/VainF/Torch-Pruning) is the most practical general structured pruner for PyTorch today**, and it handles CNNs, RNNs and transformers. |

### 4.3 Progressive and gradual schedules

| Method | Reference | Mechanics |
|---|---|---|
| **AGP — automated gradual pruning** | [Zhu & Gupta, 2017](https://arxiv.org/abs/1710.01878) | Cubic sparsity ramp `s_t = s_f + (s_i − s_f)(1 − (t−t₀)/(nΔt))³`, mask updated every Δt ∈ [100, 1000] steps, frozen once `s_f` is reached |
| Gradual threshold ramp for RNNs | [Narang et al., ICLR 2017](https://arxiv.org/abs/1704.05119) | Two-phase linear threshold ramp starting at epoch 2, slope change at 25% of epochs, stop at 50%; pruned weights may **reactivate** |
| GMP at scale | [Gale et al., 2019](https://arxiv.org/abs/1902.09574) | 4000+ runs: AGP-style magnitude pruning beats variational dropout and L0 on ResNet-50 and Transformer; sparse topologies cannot be retrained from scratch to parity |
| Dynamic sparse training | [SET](https://www.nature.com/articles/s41467-018-04316-3), [RigL](https://arxiv.org/abs/1911.11134) | Fixed sparsity with prune-and-regrow; RigL drops by magnitude, **grows by dense gradient magnitude**, ΔT = 100 steps, α = 0.3 cosine-annealed, stopping at ~¾ of training |
| Lottery tickets + rewinding | [Frankle & Carbin](https://arxiv.org/abs/1803.03635), [Frankle et al. 2020](https://arxiv.org/abs/1912.05671) | Prune 20% per iteration, rewind surviving weights to iteration k, retrain |
| **Learning-rate rewinding** | [Renda et al., ICLR 2020](https://arxiv.org/abs/2003.02389) | Keep the final weights, **rewind only the LR schedule**. Matches or beats weight rewinding everywhere and beats fine-tuning, with **zero network-specific hyperparameters**. The authors propose it as the default baseline. [Code](https://github.com/lottery-ticket/rewinding-iclr20-public). |
| Prune during pre-training | [Prune Once for All](https://arxiv.org/abs/2111.05754) | Cubic GMP + periodic LR rewinding + KD applied during pre-training, so one sparse checkpoint transfers to all downstream tasks |
| One-shot vs iterative, systematically | [Janusz et al., 2025](https://arxiv.org/abs/2508.13836) | **One-shot wins at low pruning ratios; iterative wins at high ratios.** Proposes a hybrid: one large step, then geometric refinement. Fine-tunes at 1/10 of the original LR. |

Zhu & Gupta's operational warning is worth repeating because it is the most common way to get progressive pruning wrong: the schedule must overlap the *high-learning-rate* region of training. "Pruning in the presence of an exceedingly small learning rate makes it difficult for the subsequent training steps to recover," while pruning at too high an LR removes weights that have not yet converged.

### 4.4 Why progressive beats single-step

Five mechanisms, each with evidence:

1. **The saliency surrogate is only locally valid.** Magnitude, Taylor, Fisher and OBS are all derived from a local expansion of the loss around the current weights. Remove 90% of the weights in one step and you have extrapolated that surrogate far outside its region of validity, so the ranking you computed measures the wrong function. Iterating recomputes the expansion at the actual current point. [Cheng et al.'s survey](https://arxiv.org/abs/2308.06767) states this explicitly, and it is why the gap is *largest* for second-order criteria — single-step pruning invalidates the very Hessian you used.
2. **Recovery capacity.** Zhu & Gupta observed directly that at 87.5% sparsity, "there comes a point when the model suffers a near-catastrophic degradation, but recovers nearly just as quickly with continued training," and that the effect is more pronounced at higher sparsity. Without interleaved training there is no recovery phase at all.
3. **Layer collapse.** One-shot global pruning can zero an entire layer, cutting gradient flow irrecoverably. SynFlow's central contribution is a conservation argument showing iterative application provably avoids this.
4. **Loss-landscape geometry, measured.** [Tartaglione et al.](https://arxiv.org/abs/2004.14765) interpolated the loss surface between a gradually-pruned and a one-shot-pruned solution at 99.57% sparsity and found the gradual solution sits in a strictly lower-loss region with a distinct Hessian spectrum. One-shot is efficient at moderate sparsity but has a hard ceiling.
5. **Mask mutability.** Gradual schedules let the mask change many times and let masked weights regain magnitude and reactivate — explicit in both Zhu & Gupta and Narang et al.

The anchor paper's framing is the **parameter-gap** version of (1) and (2): pruning 96→32 channels in one step opens a gap too large for fine-tuning to close, while 96→64→32 keeps each transition small enough that distillation closes it.

### 4.5 The counter-evidence, so this is not one-sided

- **[Minitron](https://arxiv.org/abs/2407.14679) found iterative *importance estimation* worthless.** Pruning the embedding dimension with T = 1, 2, 4 iterations converged to identical loss after 1.8 B tokens of retraining. Their Best Practice #3 is literally "use single-shot importance estimation; iterative provides no benefit." The reconciliation: they iterate nothing but retrain *enormously* with distillation. **Progressive pruning and a large recovery budget are partially substitutable.**
- **SparseGPT and Wanda** reach 50–60% sparsity one-shot with no retraining at all, because layer-wise reconstruction compensates for the missing recovery phase.
- **At low pruning ratios one-shot is actually better**, not merely cheaper ([arXiv:2508.13836](https://arxiv.org/abs/2508.13836)).
- **The DCASE 2025 result in §2.4:** under a 25%-data rule, progressive 96→64→32 scored 58.95 against single-step 64→32 at 59.04.

### 4.6 Pruning RNNs and LSTMs

This subsection matters because the separator in this repo is BiLSTM-based.

| Work | Contribution | Numbers |
|---|---|---|
| [ESE: Efficient Speech Recognition Engine](https://arxiv.org/abs/1612.00694) (FPGA 2017, best paper) | **Load-balance-aware pruning** — give every processing element the same sparsity quota so none stalls waiting for a denser peer — plus dynamic-precision quantization and a matching FPGA | TIMIT PER flat until **>93% pruned**; 90% sparsity on 1000 h with **no WER loss**; 20× compression; 43× faster than an i7-5930k and 3× faster than a Pascal Titan X, at 40×/11.5× better energy efficiency |
| [Exploring Sparsity in RNNs](https://arxiv.org/abs/1704.05119) (ICLR 2017) | Gradual threshold pruning **during initial training** — no separate retraining pass. Prunes recurrent and input matrices of all recurrent and linear layers; biases and norms untouched | **8×** size reduction at 90% sparsity with small accuracy loss; training time unchanged; a larger pruned model beats the dense baseline while still being smaller |
| [Learning Intrinsic Sparse Structures within LSTM (ISS)](https://arxiv.org/abs/1709.05027) (ICLR 2018) | Identifies **the one structure you can remove from an LSTM without breaking dimensional consistency**: a coordinated group spanning input gate, forget gate, cell, output gate, hidden state, and the next layer's input. Removing an ISS component is equivalent to reducing hidden size | Yields a *dense smaller* LSTM, so real speedups without sparse kernels. **This is the correct structured criterion for `hidden_channels` in `GridNetV2Block`.** |
| [Block-Sparse RNNs](https://arxiv.org/abs/1711.02782) (ICLR 2018) | Group lasso + block pruning for 4×4…32×32 blocks | ~10× compression for ~10% accuracy |
| [Bank-Balanced Sparsity](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/05/FPGA2019_final.pdf) (FPGA 2019) | Equal non-zeros per bank per row: block-sparsity's regularity with unstructured pruning's accuracy, plus a decoding-free format | **750.9 GOPS at batch size 1**; 7.0–34.4× lower latency than prior sparse-LSTM accelerators |
| [AGP on stacked LSTM / GNMT](https://arxiv.org/abs/1710.01878) | Large-sparse beats small-dense for recurrent models | PTB-Large at 90% sparse (6.6 M params, ppl 80.24) **beats** dense Medium (19.8 M, ppl 83.37); GNMT 1024-unit at 80% sparse (44 M non-zeros) BLEU 26.86 **beats** dense 211 M at 26.77 |

The consolidated lossless-sparsity picture:

| Regime | Lossless sparsity | Source |
|---|---|---|
| Unstructured, speech LSTM (TIMIT) | **93%** before PER degrades sharply; 90% on 1000 h with no WER loss | ESE |
| Unstructured, LSTM LM (PTB) | 80% *better than dense*; 90% ≈ +1.8 ppl | AGP |
| Unstructured, CNN (ImageNet) | 50% lossless; 87.5% ≈ −2% top-5 | AGP |
| Unstructured, BERT-base | 90% at <1% drop (second-order + KD) | oBERT |
| Structured, wav2vec2-base | **40–50% MAC reduction with zero degradation** | HJ-Pruning |
| Structured, Conformer-Transducer | 50% params, −28% CPU RTF, minimal WER change | [Jiang et al.](https://arxiv.org/abs/2305.19549) |
| Structured, HuBERT Base | 75% (95 M → 24 M), beats distillation baselines | DPHuBERT |
| Structured, BERT-base | 95% at 12× speedup, −4 points MNLI | CoFi |
| Structured, LSTM speech enhancement | **47% completely free** (SI-SDR 11.99 → 11.99) | TinyLSTMs |

### 4.7 Tooling

| Library | Scope | Notes |
|---|---|---|
| `torch.nn.utils.prune` | Masking only | **Does not physically remove anything.** `remove()` bakes the mask into the weights. Zero speedup by itself; a research primitive, not a deployment path. |
| `torch.sparse.to_sparse_semi_structured` | 2:4 | The native PyTorch path onto cuSPARSELt/CUTLASS |
| [**Torch-Pruning**](https://github.com/VainF/Torch-Pruning) | **Physical** structural pruning, any architecture | DepGraph-based dependency grouping; ships magnitude / Taylor / BN-scale / group-norm importance and `iterative_steps` for progressive schedules. The recommended choice for this repo. |
| [**Microsoft NNI**](https://nni.readthedocs.io/en/stable/compression/pruner.html) | Pruners + speedup + distillers | Ships `LevelPruner`, `L1NormPruner`, `L2NormPruner`, `FPGMPruner`, `SlimPruner`, `TaylorFOWeightPruner`, `MovementPruner`, and crucially the two *scheduling* pruners: **`LinearPruner`** (used by the anchor paper) and **`AGPPruner`** (used by its successor). `ModelSpeedup` performs the physical removal. |
| [Intel Neural Compressor](https://github.com/intel/neural-compressor) | Pruning + quantization + distillation | Supports `PruningType: gradual` with `start_step` / `end_step` / `pruning_frequency`; actively maintained |
| TensorFlow Model Optimization Toolkit | `prune_low_magnitude` + `PolynomialDecay(power=3)` | That schedule *is* AGP; pairs with TFLite + XNNPACK, the only fully-supported unstructured-sparsity-to-real-speedup path on mobile |
| NVIDIA [ASP](https://github.com/NVIDIA/apex/tree/master/apex/contrib/sparsity) | 2:4 + the canonical retrain recipe | Includes channel permutation |

**Warning:** Neural Magic's **SparseML, SparseZoo, DeepSparse and Sparsify were deprecated and end-of-lifed on 2 June 2025.** Cite them for method (oBERT's recipes live there); do not build a new pipeline on them.

### 4.8 Concrete progressive-pruning schedules from practice

This is the table to copy from.

| Setting | Sparsity per step | Fine-tune between steps | LR policy | Result |
|---|---|---|---|---|
| **AGP**, general | Cubic ramp, mask updated every 100–1000 steps | Continuous — pruning happens *inside* training | Must overlap the high-LR region; for MobileNet, the dense schedule at **10× smaller initial LR** | InceptionV3 50% lossless, 87.5% at −2% top-5. **Guidance: train a dense model 5–10× larger than the target and prune to it, rather than taking the biggest model and pruning 20×.** |
| **Narang RNN** (Deep Speech 2) | Monotone threshold ramp from epoch 2, slope change at 25%, stop at 50% of epochs | None — single training run; pruned weights can reactivate | Unchanged from dense | 90% sparsity, 8× smaller, small loss, no extra training time |
| **LR rewinding** | Global 20% of remaining per iteration | **Full original training length** after every step | **Rewind the LR schedule, keep the weights** | Matches network-specific SOTA with zero per-network tuning |
| **oBERT, 30-epoch** | Cubic from an initial 70% step to 90–97% target, **pruned once every 4 epochs**, epochs 2→26 | 4 epochs between steps, 4 more after the last | **Periodic LR rewind every 4 epochs**; linear decay 8e-5 → 8e-6 | 90% sparse BERT-base: 10× size at <1% drop; 29× at <7.5% when compounded with layer drop and quantization |
| **2:4 / Ampere** | **One shot to exactly 50%**, deliberately not gradual, with optional channel permutation | **Repeat the entire original training run** from the dense weights | **Reset all hyperparameters and optimizer state; reuse the identical schedule and epoch count** | Accuracy matched across many tasks with no hyperparameter search |
| **CoFi** | Continuous L0 masks at 4 granularities; a scheduler linearly ramps target sparsity, enforced by an augmented Lagrangian | 3 phases: distill-fine-tune, prune under the ramp, then 20 epochs of final fine-tune | Standard, no rewinding | 95% sparsity, 12.1× speedup, MNLI 80.6, **≤20 GPU-hours on one GPU** |
| **DPHuBERT** | Target sparsity linearly ramped over the **first 5 k steps**, then held; L0 masks over CNN channels, heads, FFN units | Step 1: 50 k steps (15 k warmup) joint distill+prune. **Step 2: a separate 25 k-step distillation-only phase on the frozen pruned architecture** | Step 1: 2e-4 for weights, **2e-2** for mask/Lagrange params. Step 2: 1e-4 | 95 M → 24 M. **Step 2 is necessary** — step 1 alone is worse on every task, because the Lagrangian term competes with distillation until sparsity is met |
| **DCASE 2024 winner** | Structured channel widths **96 → 64 → 32** via NNI `LinearPruner` | Full distillation-based fine-tune at each width, 150 epochs, batch 128 | Per stage: linear warmup 0 → 0.01 over 5 epochs, cosine to 0, Adam | 126 k params / 29 MMAC, rank 1 |
| **Minitron** (deliberately not iterative) | **Single-shot** width pruning | 1.8 B tokens for candidate ranking; **94–380 B tokens** for the final model | Cosine 2e-4 → 4.5e-7, batch 768–1152 | 15 B → 8 B/4 B with 40× fewer tokens than from scratch |
| **Hybrid few-shot** | Majority removed in one large first step, then geometric refinement | Patience-based early stopping, shorter patience for iterative steps | **1/10 of the original LR** throughout | Best across nearly all pruning rates |

---

## 5. Prune + distill pipelines

The empirical claim of this section: **prune+distill is strictly better than either alone**, now confirmed on four independent axes.

### 5.1 Language models — the Minitron line

[Muralidharan et al., "Compact Language Models via Pruning and Knowledge Distillation" (NeurIPS 2024)](https://arxiv.org/abs/2407.14679) and its follow-up [LLM Pruning and Distillation in Practice](https://arxiv.org/abs/2408.11796) produced Nemotron/Minitron models with 40× fewer training tokens than from-scratch training. Their ten best practices, condensed to the four that transfer:

1. To build a *family*, train the largest model and prune+distill **iteratively** down to the smaller ones.
2. Use single-shot importance estimation; iterative provides no benefit.
3. **Retrain exclusively with distillation loss using KL divergence instead of conventional training.**
4. Use logit-only distillation when depth is not reduced much; add intermediate-state and embedding distillation when depth is cut significantly.

Note the productive tension between (1) and (2): Minitron is progressive at the *family* level and single-shot at the *scoring* level.

Their width-vs-depth table is the field's cleanest demonstration that pre-retraining loss is a misleading signal (Nemotron-4 15B → 8B, distillation loss before → after 1.8 B tokens):

| Axes pruned | Distill loss (pre → post) | LM val loss |
|---|---|---|
| Depth + MLP + Attn + Emb | 5.35 → 0.38 | 2.062 |
| **MLP + Attn + Emb (width only)** | 6.33 → 0.37 | **2.049** |
| Depth only | 8.35 → 0.49 | 2.155 |
| Train from scratch | 12.27 → 2.34 | 3.953 |

Width pruning looks *worse* before retraining and *better* after. It replicates downstream: Llama-3.1-Minitron-4B-Width beats 4B-Depth on MMLU (60.5 vs 58.7) and dramatically on GSM8k (**41.2 vs 16.8**). Depth pruning still gives better raw latency per parameter, so it is a genuine trade-off, not a settled question. Two further findings: **teacher correction** (briefly continuing to train the teacher on the available data when the original pretraining corpus is unavailable) can run in parallel with student distillation; and depth pruning is best driven by **downstream-task accuracy over contiguous layer blocks** rather than perplexity, because perplexity-based layer ranking "fails to produce the most accurate pruned model(s) on downstream tasks."

Adjacent work worth knowing: [Sheared LLaMA](https://arxiv.org/abs/2310.06694) (targeted structured pruning to a *pre-specified* target shape plus dynamic batch loading, LLaMA2-7B → 1.3B/2.7B with 3% of the from-scratch budget), [LLM-Pruner](https://arxiv.org/abs/2305.11627), [SliceGPT](https://arxiv.org/abs/2401.15024), and [FLAP](https://doi.org/10.1609/aaai.v38i10.28960) (retraining-free, with bias compensation acting like a rank-1 adapter).

### 5.2 BERT-era pipelines — the methodological ancestors

[**CoFi**](https://arxiv.org/abs/2204.00408) (ACL 2022) is the most instructive for a small-model setting: joint **coarse** (whole MHA/FFN layers) and **fine** (heads, FFN dims, hidden dims) L0 masks under a Lagrangian constraint, plus **dynamic layerwise distillation** that *learns* the teacher→student layer mapping, since the student's architecture keeps changing during pruning. It reaches 95% sparsity at 12.1× speedup with MNLI 80.6, using **≤20 GPU-hours on one GPU** where TinyBERT's general distillation needed hundreds.

CoFi's ablation is the crispest available evidence that distillation is not optional in a pruning pipeline: at 95% sparsity, removing distillation costs **1.9 to 6.8 points** across GLUE tasks, and dynamic layer matching beats a fixed mapping.

Also relevant: [Block Pruning for Faster Transformers](https://arxiv.org/abs/2109.04838) (~2.7× real speedup, [`nn_pruning`](https://github.com/huggingface/nn_pruning)), [DynaBERT](https://arxiv.org/abs/2004.04037), [TinyBERT](https://arxiv.org/abs/1909.10351), [MobileBERT](https://arxiv.org/abs/2004.02984), and [Prune Once for All](https://arxiv.org/abs/2111.05754), which stacks 90% sparsity with 8-bit QAT for **40× encoder compression at <1% loss** on BERT-Large/SQuADv1.1.

### 5.3 Speech models

| Work | Mechanism | Result |
|---|---|---|
| [**DPHuBERT**](https://arxiv.org/abs/2305.17651) | Joint distillation + L0 structured pruning, **student initialized from the teacher** so the architecture is *discovered* rather than hand-designed; then a second distillation-only pass | 95 M → 24 M in ~24 GPU-hours; beats DistilHuBERT and FitHuBERT on 8/10 SUPERB tasks; works with only 100 h of data. [Code](https://github.com/pyf98/DPHuBERT). |
| [**HJ-Pruning**](https://arxiv.org/abs/2302.14132) | **The key audio insight:** speech models are heterogeneous — the conv frontend is tiny in parameters but huge in MACs. So allocate a **MAC** budget jointly across frontend and Transformer, not a parameter budget | 40–50% compute reduction with **no** WER degradation on LibriSpeech/SLURP |
| [Jiang et al.](https://arxiv.org/abs/2305.19549) | L0 masks over heads, FFN dims, whole conv modules and hidden dim in a Conformer-Transducer, plus layerwise distillation | 50% parameter reduction, **28% real CPU RTF reduction** |
| [**SepPrune**](https://ojs.aaai.org/index.php/AAAI/article/view/40455/44416) (AAAI 2026) | **First structured pruning framework for deep speech separation**; Gumbel-Softmax with a modified straight-through estimator for differentiable channel masks | Recovers >85% of performance with far less compute than training a small model from scratch |
| [BaldWhisper](https://arxiv.org/abs/2510.08599) | Data-scarce alternative to layer dropping: **merge** decoder layer pairs, plus activation-aware low-rank embedding decomposition and feature distillation | 48% smaller, 2.15× faster on an M1 MacBook Air, >90% of baseline, from only **32 h** of speech |

HJ-Pruning's finding deserves emphasis for this repo: **budget MACs, not parameters.** In the USEF-TSE pipeline the STFT-domain `Conv2d` encoder and the `ConvTranspose2d` decoder operate on a 65 × 500 grid at `emb_dim: 128`, so they are cheap in weights and expensive in compute, while CrossNet's `LinearGroup` full-band mixing is the reverse. A parameter-based pruning budget will misallocate badly.

### 5.4 The supernet alternative

[Once-for-All](https://arxiv.org/abs/1908.09791) and [Slimmable](https://arxiv.org/abs/1812.08928) / [Universally Slimmable](https://arxiv.org/abs/1903.05134) networks train one weight-sharing supernet with **progressive shrinking** across depth, width, kernel size and resolution, then extract per-device subnetworks with no retraining. Structurally this is progressive pruning executed at training time over a *distribution* of widths rather than as a post-hoc sequence.

The trade-off is stark in the speech domain: LightHuBERT's supernet needed ~2000 GPU-hours to compress HuBERT Base; DPHuBERT's prune+distill needed **24**. Supernets pay off when you must ship many operating points; a single deployment target does not justify them. A useful middle ground is the runtime-adjustable width of slimmable networks, which lets an always-on audio model degrade gracefully under thermal or battery pressure.

---

## 6. Per-block-type playbook: CNN, LSTM, attention

Compression advice is only actionable per block type, because the failure modes differ. This section is organized to be read against a specific model.

### 6.1 CNN blocks

**Efficient design.** The canonical progression is depthwise-separable convolution ([MobileNet](https://arxiv.org/abs/1704.04861), costing ~1/K² + 1/N of a dense conv, so ~8–9× for 3×3), then the inverted residual with linear bottleneck ([MobileNetV2](https://arxiv.org/abs/1801.04381), where the residual runs on the *narrow* tensors so peak activation memory drops), then platform-aware search ([MobileNetV3](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html)). [GhostNet](https://openaccess.thecvf.com/content_CVPR_2020/html/Han_GhostNet_More_Features_From_Cheap_Operations_CVPR_2020_paper.html) attacks feature-map redundancy directly: generate a few intrinsic maps with a real conv, then produce the rest with cheap linear ops.

**The most useful paper for anyone optimizing edge audio latency** is [ShuffleNet V2](https://arxiv.org/abs/1807.11164) (ECCV 2018), which argues FLOPs is the wrong proxy and gives four guidelines: (G1) equal input/output channel widths minimize memory access cost; (G2) excessive group convolution raises it; (G3) network fragmentation reduces parallelism; (G4) element-wise operations are non-negligible. It notes that depthwise convolution behaves like an element-wise op with a high memory-access-to-FLOP ratio, that MobileNetV2's inverted bottleneck violates G1 and G4, and that NAS-generated architectures violate G3. On ARM, MobileNetV2 is *much* slower than its FLOP count suggests.

Two corroborating measurements from the speech-enhancement literature, both of which should be applied to any student in this repo because they are nearly free:

- **Time-axis convolution kernel size 1 versus 3.** In FastEnhancer's ablation, k = 1 → 3 raised parameters 92 k → 187 k and RTF 0.022 → 0.028 with **zero** quality gain, because k > 1 requires caching and concatenating k−1 past frames every step.
- **BatchNorm versus LayerNorm.** Identical parameters and MACs, but RTF 0.022 → 0.028, because BN folds into the adjacent linear layer at inference and LN cannot.

**Structural reparameterization** is the closest thing to a free lunch on this axis, and §2.1 explains the mechanism. The convergence in 2024 is striking: the DCASE 2024 ASC winner, an Apple production wakeword model, and a KWS architecture-search paper all independently landed on it.

| Work | Venue | Contribution |
|---|---|---|
| [RepVGG](https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html) | CVPR 2021 | Train with 3×3 + 1×1 + identity branches, deploy as a plain 3×3 stack. Ablation isolating the mechanism: 72.39% → +1×1 → 74.79% → +identity → **75.14%**. Also shows it is *not* generic — adding it to ResNet-50 gains 0.03%; it matters specifically for making plain single-path nets trainable. [Code](https://github.com/DingXiaoH/RepVGG). |
| [Diverse Branch Block](https://arxiv.org/abs/2103.13425) | CVPR 2021 | Six equivalent transformations packaged as a **drop-in replacement for any K×K conv**, no macro-architecture change. Up to +1.9% ImageNet top-1 at zero inference cost. |
| [MobileOne](https://openaccess.thecvf.com/content/CVPR2023/html/Vasu_MobileOne_An_Improved_One_Millisecond_Mobile_Backbone_CVPR_2023_paper.html) | CVPR 2023 | Adds **trivial over-parameterization** (k duplicated same-shape branches), which helps specifically in the low-parameter regime edge audio lives in. MobileOne-S1: 4.8 M params at 0.89 ms versus MobileNetV2's 3.4 M at 0.98 ms — *more* parameters, *less* latency, **+3.9% accuracy**. |
| [RepViT](https://arxiv.org/abs/2307.09283) | CVPR 2024 | Separates token and channel mixers with reparameterized depthwise convs; places squeeze-excite **cross-block** rather than in every block, because SE's cost is a G3/G4 problem, not a FLOP problem. |
| **Rep-Mobile** | ICASSP 2025 | The audio instance — see §2.1. |
| [RepCNN](https://arxiv.org/abs/2406.02652) | Interspeech 2024 | Reparameterizable **1-D depthwise-separable** blocks for an always-on wakeword detector (~15 k params). **43% more accurate than an equivalent single-branch model at identical runtime**; matches BC-ResNet at 2× lower peak memory and 10× faster runtime on an iPhone Xs CPU. |
| [RepTor](https://www.isca-archive.org/interspeech_2024/park24_interspeech.pdf) | Interspeech 2024 | Combines reparameterization with search. The insight: after merging, the *largest* kernel in the block determines both latency and representational power, so choosing k_max per layer is the real decision. |

### 6.2 LSTM / RNN blocks

This is the highest-risk block type in this repository, for three separate reasons.

**(a) Bidirectionality is a latency wall, not a cost problem.** See §1.2. The replacements, with measured outcomes:

| Replaced | Replacement | Outcome |
|---|---|---|
| Inter-frame BiLSTM (TF-GridNet) | Unidirectional LSTM with explicit state cache | Enabled 12 ms algorithmic latency ([Look Once to Hear](https://doi.org/10.1145/3613904.3642057)) |
| Inter-block bidirectional state | **Cache-memory module** passing LSTM hidden and cell states between blocks | Within 0.5 dB of causal TF-GridNet at **8.8% of the parameters** ([TFACM](https://arxiv.org/abs/2505.10352)) |
| Inter-chunk BiLSTM (DPRNN) | Summarized memory passed between segments | [SkiM](https://arxiv.org/abs/2201.10800) |
| Recurrent connections | **FSMN** — feed-forward sequential memory | MossFormer2, 24.1 dB SI-SNRi |
| Deep dilated TCN stack | **S4D** state-space blocks (8 → 2 repeats) | RTF 1.67 → 0.36 with SDR preserved ([SpeakerBeam-SS](https://arxiv.org/abs/2407.01857)) |
| BiLSTM (TF-GridNet) | Bidirectional Mamba | SPMamba 6.14 M / 238.69 G; SepMamba-S 7.2 M / **12.46 G** by *also* removing attention |

**(b) Pruning must respect the gate structure.** §4.6 covers this: [ISS](https://arxiv.org/abs/1709.05027) identifies the only coordinated group whose removal is equivalent to reducing hidden size, which is what makes the result a dense smaller LSTM rather than a masked one. Unstructured LSTM pruning tolerates extraordinary sparsity (ESE: >93% on TIMIT) but buys nothing without bank-balanced hardware.

An empirical detail from Bose's sparsity study ([arXiv:2111.02351](https://arxiv.org/abs/2111.02351)) that is useful for choosing *what* to prune: in LSTM layers the **cell-candidate matrices `W_C` retain systematically less sparsity than the gate matrices**, indicating the candidate path carries more of the model's function. That study's headline trade-off is also the clearest statement of the memory-versus-latency choice: **weight (unstructured) pruning compresses an already-compact model 42×, from 3.7 MB to 87 kB, with negligible quality loss**, while **block pruning gives 6.7× computational speedup for a 0.59 dB SDR drop**. Their aggregated sparsity-to-speedup curve explains why: unit pruning is near-linear, block pruning slightly sublinear, and unstructured pruning gives *negative* speedup below ~85% sparsity because of index overhead.

**(c) Quantizing recurrence is qualitatively harder than quantizing convolution.** Three specific pitfalls:

- **Error accumulates along two axes.** [Li et al. (Google)](https://arxiv.org/abs/2101.05453) put it directly: "the stateful nature of RNN makes its quantization numerically challenging since the quantization error can accumulate in both depth dimension as well as the sequence (e.g. time) dimension." A CNN's error budget is bounded by depth; an LSTM's grows with utterance length.
- **The cell state is theoretically unbounded.** [Integer-only RNN work](https://arxiv.org/abs/2212.11791) measures cell states spanning ranges like [−17, 15], far outside the ±1 range of gate outputs, and concludes `c_t` must often stay at **16 bits** even when everything else is 8. TFLite's LSTM kernel does exactly this: int8 weights, int16 state, and three separately-scaled int32 accumulators that must be rescaled before summation.
- **Gates have heterogeneous sensitivity.** The [Shrink-and-Eliminate study](https://www.mdpi.com/2078-2489/13/4/176) quantized LSTM, GRU, LiGRU and SRU acoustic models on TIMIT and found one gate dominates the error in each cell type — for LSTM it is the **candidate-state computation**. Leaving that single path unquantized let them compress all four models by >85% with error increases of only 0.6 / 0 / 2.1 / 0.2 points.

**(d) Factorization is unusually effective on the input-to-hidden matrices.** [Kronecker products](https://arxiv.org/abs/1906.02876) (Arm) compress RNNs 16–38× with minimal loss, reaching 50× when combined with INT8, and beat both magnitude pruning and low-rank factorization on accuracy *and* measured runtime on a HiKey 960. On a KWS-LSTM at ~20× compression: small baseline 84.53%, pruning 90.2%, low-rank 89.1%, **Kronecker 92.3%**. Tensor-train goes further in ratio — a [TT-LSTM for monaural speech enhancement](https://ar5iv.labs.arxiv.org/html/1812.10095) went from 6,895,808 to **32,760** parameters (~210×) at competitive performance — but needs custom kernels.

### 6.3 Attention / transformer blocks

**What to prune.** Heads ([Michel et al.](https://arxiv.org/abs/1905.10650)), FFN intermediate dimensions, hidden dimensions, and whole layers. CoFi's finding is that combining coarse (whole-module) and fine (within-module) granularity beats either, and that the teacher→student layer mapping must be *learned* because the architecture changes during pruning. Depth-versus-width is unsettled: Minitron found width better after retraining, while [ShortGPT](https://arxiv.org/abs/2403.03853) shows simple block removal by cosine-distance importance is a strong baseline and depth cuts give better latency per parameter.

**What to distill.** [MiniLM](https://arxiv.org/abs/2002.10957)'s value–value relation matching is the right primitive, because it avoids the layer-mapping and width-alignment constraints that break FitNet-style hints when the student is much narrower. [ARMHuBERT](https://arxiv.org/abs/2305.11685)'s attention-map reuse is the complementary structural trick: remove K/Q projections in alternating layers, keep depth, and reinvest the saved parameters in wider FFNs.

**Streaming cost.** Global attention over time needs either the full sequence or an unbounded KV cache. Even *bounded* causal attention is measurably expensive: FastEnhancer's ablation replacing a time-axis GRU with time-axis attention over a 31-frame look-behind had **fewer parameters** and significantly **worse** RTF, purely from KV-cache management. Two established replacements:

- **Chunked attention** — unfold keys and values into fixed-length chunks (50 frames, stride 1) and attend from a single-frame query at the rightmost position. This is what Look Once to Hear used to causalize TF-GridNet's cross-frame attention.
- **Confine attention to the frequency axis**, where there is nothing to cache. FastEnhancer's RNNFormer (time-axis GRU + frequency-axis MHSA) and TIGER's full-frequency-frame attention both do this.

**Quantizing attention** fails for reasons CNNs do not have: activation outliers in a few channels, extreme inter-channel variation at LayerNorm inputs, and a softmax output that is nearly all mass near zero with a few values near one.

| Work | Contribution |
|---|---|
| [I-BERT](https://proceedings.mlr.press/v139/kim21d.html) (ICML 2021) | Integer-only approximations for the three hard ops: second-order polynomial i-GELU, integer softmax via i-exp, integer LayerNorm via an iterative integer square root. **No float anywhere**, +0.3/+0.5 GLUE points over FP32, 2.4–4.0× speedup on a T4. |
| [FQ-ViT](https://www.ijcai.org/proceedings/2022/164) (IJCAI 2022) | Power-of-Two Factor for LayerNorm's inter-channel variation (a bit-shift, so per-tensor cost) plus Log-Int-Softmax: log2 quantization of attention maps at **4 bits** with BitShift replacing MatMul. Directly transferable to audio spectrogram transformers. |
| [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html) (ICML 2023) | Migrates difficulty from activations to weights via a mathematically equivalent per-channel rescaling absorbed into the preceding layer, enabling true W8A8 with off-the-shelf INT8 GEMM. |
| [AWQ](https://arxiv.org/abs/2306.00978) (MLSys 2024) | Protect the ~1% salient channels identified by *activation* magnitude, not weight magnitude. Weight-only, no backprop, robust to calibration shift. |
| [GPTQ](https://arxiv.org/abs/2210.17323) (ICLR 2023) | One-shot layer-wise weight quantization with Hessian error compensation. Weight-only: reduces memory and bandwidth, not compute. |

A caution specific to speech: the [Edge-ASR benchmark](https://arxiv.org/html/2507.07877v1) finds SmoothQuant performs *poorly* on Moonshine at low weight bit-widths and only becomes effective at 8-bit weights. LLM-derived quantization methods do not transfer to speech encoders unexamined.

---

## 7. Quantization, low-rank, and weight sharing

### 7.1 PTQ versus QAT: the decision rule

| Regime | Recommendation | Evidence |
|---|---|---|
| INT8, per-channel weights + per-tensor activations | **PTQ is usually sufficient** (within ~1–2%); QAT closes the last point | [Krishnamoorthi's whitepaper](https://arxiv.org/abs/1806.08342) |
| INT4 weights | Advanced PTQ (AdaRound, BRECQ) narrows but does not close the gap; 2–10% loss and **worse for smaller nets** | Same; [AdaRound](https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf), [BRECQ](https://arxiv.org/abs/2102.05426) |
| Below 3 bits | **QAT is mandatory** | [Edge-ASR](https://arxiv.org/html/2507.07877v1) states this explicitly for speech |
| No calibration data available | [DFQ](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.pdf) (weight equalization + analytic bias correction) or [ZeroQ](https://openaccess.thecvf.com/content_CVPR_2020/html/Cai_ZeroQ_A_Novel_Zero_Shot_Quantization_Framework_CVPR_2020_paper.html) (BatchNorm-statistic-matched synthetic data, <30 s) | Recovers MobileNetV2 INT8 from near-random to within 2% of FP32 with **no data** |

The reference for the modern pipeline is Qualcomm's [White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295), which formalizes the PTQ order (cross-layer equalization → bias correction → AdaRound → range setting) and gives a decision tree. On the QAT side, [LSQ](https://arxiv.org/abs/1902.08153) (learned step size, with a correctly scaled gradient sensitive to all state transitions) supersedes [PACT](https://arxiv.org/abs/1805.06085) by 2–3% at 2 bits. Two operational requirements that are easy to get wrong: **fold BatchNorm into the convolution before simulating quantization** (otherwise the trained graph does not match the deployed one), and freeze BN statistics late in training.

**Per-channel weight scales are the highest-leverage granularity choice and cost essentially nothing.** LiteRT/TFLite's INT8 spec mandates per-axis symmetric weights with zero-point forced to 0, precisely because `int8×int8→int32` accumulation is only efficient when the weight zero-point vanishes. Depthwise-separable networks *require* per-channel, since their per-channel ranges differ by orders of magnitude.

**FP8** ([Micikevicius et al.](https://arxiv.org/abs/2209.05433)) deserves a note and a caveat. E4M3's logarithmic spacing tolerates outliers uniform INT8 cannot: BERT-Base SQuAD F1 goes 88.19 (FP32) → 76.89 (INT8) → **88.09 (E4M3)**. FP8 training also matches FP16/BF16 across CNNs, **RNNs**, and transformers with unchanged hyperparameters. But it is a datacenter format — no Cortex-M and essentially no current mobile DSP has FP8 units, so for the targets in §1.1 it is a "watch this" item, not a deployment option.

### 7.2 Quantization results for audio — the numbers that matter

| System | Scheme | Measured effect |
|---|---|---|
| [Google streaming RNN-T](https://arxiv.org/abs/1811.06621) (ICASSP 2019) | Symmetric INT8, no zero-point, forced to ±127 so two products fit under 15 bits | Asymmetric: **+0.1% absolute WER**, RT90 1.43 → 1.03. Symmetric: **RT90 1.43 → 0.51 (−64%, 2× faster than real time)**, model 4× smaller, 3× ARM speedup |
| [VoiceFilter-Lite](https://www.isca-archive.org/interspeech_2020/wang20z_interspeech.pdf) | TFLite **dynamic-range** INT8 | Shipped at 2.2 MB with no WER regression attributed to quantization. Note: dynamic-range keeps activations in float, which is why the accuracy story is easy |
| [RNN SE on a multi-core MCU](https://arxiv.org/abs/2210.07692) | uniform INT8 versus mixed FP16-INT8 | **Uniform INT8: −0.3 PESQ. Mixed FP16-INT8 (recurrent layers int8, rest fp16): −0.06 PESQ, −0.007 STOI**, 1.4–1.7× memory saving, up to 4× speedup, 2.5× power saving. **The cleanest published isolation of where INT8 hurts an audio RNN.** |
| [FQSE](https://www.isca-archive.org/interspeech_2023/cohen23_interspeech.pdf) (Interspeech 2023) | 8-bit integer-only QAT | Two enhancement-specific diagnoses: damage concentrates at **high input SNR**, and quantizing the model's **input and output signals** is the dominant error source. With SNR augmentation, an input splitter, and a residual quantization block: Conv-TasNet SI-SNR on LibriMix **14.74 float / 14.42 vanilla 8-bit QAT / 14.77 FQSE 8-bit** — quantization becomes free. [Code](https://github.com/ssi-research/FQSE). |
| [TinyLSTMs](https://arxiv.org/abs/2005.11138) | INT8 weights, activations and input; 16-bit pruning mask; QAT | 37% pruned: −0.2 dB SI-SDR; 66% pruned: −0.5 dB. **A 50-participant paired-comparison listening test found no statistically significant difference** between compressed and uncompressed |
| [Ultra-low-bit PTQ for large speech models](https://www.isca-archive.org/interspeech_2025/gu25b_interspeech.pdf) (Interspeech 2025) | K-means (distribution-aware) + outlier-density mixed precision + selective FP32 outlier retention | **Whisper-Large-V3 at 2.12 bits for +0.17% absolute WER** on LibriSpeech test-clean, 98.3% size reduction |
| [Edge-ASR](https://arxiv.org/html/2507.07877v1) | Benchmark of 8 PTQ methods × 5 models × 7 datasets | **W8A8 is reliably safe** everywhere. W4 degrades *small* models (Whisper-Tiny, Moonshine-Tiny) while Base/Small are robust. **W2 fails for every method.** |
| [demucs-onnx deployment report](https://github.com/sevagh/demucs.onnx) | ORT dynamic INT8 on a spectral separation model | **Failure case worth knowing:** MatMul-only gave no real speedup; adding Conv broke the model (max absolute difference **0.70**) and made it 2× *slower*. They shipped fp16 weight storage instead |

The pattern: **INT8 is safe for RNN- and dense-dominated audio models trained with QAT, and risky for spectral models quantized post-hoc**, especially around convolutions adjacent to the STFT/iSTFT. Mixed precision — int8 weights with int16 activations — is the reconciliation, and it is what ARM explicitly designates as the high-precision mode for audio on Ethos-U.

Two honest caveats. First, the widely-repeated claim "INT8 is free for audio" mostly rests on *weight-only* or *dynamic-range* results where activations stay float; full integer-only audio results are rarer and harder. Second, there is essentially **one** well-controlled measurement isolating uniform INT8 from mixed precision on an audio enhancer (the −0.3 versus −0.06 PESQ above). That is thin evidence for such a load-bearing claim.

### 7.3 Low-rank and tensor factorization

The oldest axis in speech compression, and it is having a revival.

| Work | Contribution |
|---|---|
| [Xue, Li & Gong (Interspeech 2013)](https://www.isca-archive.org/interspeech_2013/xue13_interspeech.pdf) | **The classic for speech.** SVD of DNN acoustic-model weight matrices with an inserted bottleneck, then fine-tuning: **>80% parameter reduction with no WER loss.** Critically, training the *same restructured topology* from scratch was **~4% relatively worse** — the low-rank structure must be *derived* from a trained dense model, not merely imposed. |
| [Sainath et al. (ICASSP 2013)](https://doi.org/10.1109/ICASSP.2013.6638949) | Factorizes the huge final softmax, the parameter-dominant layer in LVCSR |
| [Kim et al. (ICLR 2016)](https://arxiv.org/abs/1511.06530) | One-shot whole-network **Tucker-2** with ranks chosen automatically by VBMF (no rank search). On a Galaxy S6: AlexNet 5.46× weights / 2.67× FLOPs → **2.72× runtime, 3.41× energy**. Also warns that the 1×1 convolutions its own method generates hurt mobile GPU cache efficiency |
| [TT-RNN](https://proceedings.mlr.press/v70/yang17e/yang17e.pdf) (ICML 2017), [TT-LSTM for SE](https://ar5iv.labs.arxiv.org/html/1812.10095) | Tensor-train factorization of the input-to-hidden matrix; ~210× on a speech-enhancement LSTM |
| [Block-Term Tensor Decomposition](https://openaccess.thecvf.com/content_cvpr_2018/papers/Ye_Learning_Compact_Recurrent_CVPR_2018_paper.pdf) (CVPR 2018) | A middle ground between CP and Tucker that learns inter-parameter correlations and implicitly prunes |
| [Kronecker RNNs](https://arxiv.org/abs/1906.02876) (Arm) | 16–38×, 50× with INT8; beats pruning and low-rank on accuracy *and* measured runtime |
| [CirCNN](https://arxiv.org/abs/1708.08917) (MICRO 2017) | Block-**circulant** weights make matrix-vector products FFT-computable: O(n log n) compute, O(n) storage, in both training and inference, with a convergence guarantee |
| [LoSparse](https://proceedings.mlr.press/v202/li23ap.html) (ICML 2023) | `W ≈ UV + S`: the low-rank term captures coherent directions, the sparse term the incoherent residual. Each fixes the other's failure mode. Explicitly complementary to distillation. [Code](https://github.com/yxli2123/LoSparse). |
| [ASVD](https://arxiv.org/abs/2312.05821), [SVD-LLM](https://arxiv.org/abs/2403.07378) (ICLR 2025) | Weight activations before SVD (ASVD), then truncation-aware **data whitening** giving a direct singular-value-to-loss mapping (SVD-LLM). LLaMA-7B WikiText-2 at 40% compression: ASVD 1407 → **SVD-LLM 9.27** |
| [**LiteASR**](https://aclanthology.org/2025.emnlp-main.169/) (EMNLP 2025) | **The axis brought current for audio.** ASR encoder *activations* are strongly low-rank because mel spectrograms have highly correlated frequency components; PCA on a small calibration set then factorizes linear layers into rank-k chains, with self-attention operating in the reduced dimension. **Whisper large-v3 encoder −40% with ~1.4× speedup at negligible loss, no retraining.** [Code](https://github.com/efeslab/LiteASR). |

Assessment: plain truncated SVD is weak on modern architectures (SVD-LLM measures WikiText-2 perplexity of 66,275 for vanilla SVD at 20% compression). Everything useful comes from making the truncation criterion match the deployment objective — Fisher-weighted, activation-weighted, whitened, or activation-PCA. And Xue et al.'s 2013 observation still holds and is the same principle reparameterization exploits: **over-parameterize during training, collapse at inference.**

### 7.4 Weight sharing — and the caveat that is usually omitted

[ALBERT](https://arxiv.org/abs/1909.11942) shares one set of encoder weights across all L layers plus factorizes the embedding, giving **18× fewer parameters** than a comparable BERT-large. [Universal Transformers](https://research.google/pubs/universal-transformers/) add dynamic per-position halting; [Deep Equilibrium Models](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) take tying to its limit by solving for the fixed point of a single weight-tied layer with constant memory in depth.

**The caveat:** cross-layer sharing reduces *parameter storage* and nothing else. ALBERT performs exactly the same matrix multiplications as BERT — it saves **zero MACs**. Under a DCASE-style byte budget this is a pure win. Under a latency or energy budget it is a pure no-op, and DEQ is actively worse because root-finding costs more forward compute than a fixed unroll. Any table that lists "18× compression" for ALBERT beside "4× compression" for INT8 without this distinction is misleading.

TIGER exploits the useful half of this: it **shares parameters across all its FFI blocks**, so its small and large variants have identical 0.82 M parameters and differ only in MACs. For a flash-constrained target where compute is available, that is a very attractive property.

### 7.5 NAS and hardware-aware design

| Work | Contribution |
|---|---|
| [MnasNet](https://arxiv.org/abs/1807.11626) (CVPR 2019) | Puts **measured on-device latency** in the reward rather than a FLOP proxy |
| [FBNet](https://arxiv.org/abs/1812.03443) (CVPR 2019) | Differentiable NAS with a device-specific latency lookup table, ~420× cheaper search than MnasNet. Also shows per-device search matters: the iPhone-optimized model is 1.4× faster on iPhone than the Samsung-optimized one |
| [Once-for-All](https://arxiv.org/abs/1908.09791) (ICLR 2020) | Progressive shrinking across depth, width, kernel and resolution; per-device design cost becomes O(1) |
| [MicroNets](https://proceedings.mlsys.org/paper_files/paper/2021/file/c4d41d9619462c534b7b61d1f772385e-Paper.pdf) (MLSys 2021) | **The key empirical finding for MCUs: within a constrained search space, latency is linear in op count (0.95 < r² < 0.99)** — so op count *is* a valid latency proxy on microcontrollers even though it is not on phones or GPUs. KWS on an STM32F746ZG: 95.8% at 0.18 s / 163 kB flash / 103 kB SRAM |
| [MLPerf Tiny](https://arxiv.org/abs/2106.07597) | The industry TinyML suite; two of its four tasks are audio (keyword spotting, anomaly detection), and it measures **energy** as well as latency |
| [NAS for ASC](https://www.isca-archive.org/interspeech_2020/li20n_interspeech.pdf) (Interspeech 2020) | A MobileNetV2 derivative that **replaces square kernels with unidirectional ones alternating time and frequency** — the same factorization Rep-Mobile later adopts as reparameterized branches |

An honest observation: **NAS has not won DCASE**, despite that task having exactly the explicit quantified hardware constraints NAS is designed for. Every recent edition was won by hand-designed factorized CNNs with audio-specific inductive biases. The DCASE 2022 report notes almost all submissions were inverted-residual variants that participants *adapted* rather than searched. Whether this reflects a limitation of current search spaces or of search itself is open.

MicroNets also supplies the cleanest illustration that the binding constraint decides the answer: MicroNet-KWS-Large at 4 bits (375 kB, **96.3%**) beats MicroNet-KWS-Medium at 8 bits (163 kB, 95.8%) — sub-byte quantization bought accuracy at similar memory. But its latency is **0.76 s versus 0.18 s**, because the MCU has no native 4-bit datatype and must emulate in 8-bit. Same model, same hardware, opposite conclusion depending on whether memory or latency binds.

---

## 8. How the axes combine

### 8.1 Recommended ordering

```mermaid
flowchart TD
  A["1. Architecture design / NAS<br/>choose the family and operating point"] --> B["2. Train the large model and teachers"]
  B --> C["3. Knowledge distillation"]
  C --> D["4. Progressive structured pruning<br/>several small steps"]
  D --> E["5. Re-distill after each step<br/>distillation IS the retraining objective"]
  E --> D
  E --> F["6. Quantization<br/>QAT below 8 bit, PTQ at 8 bit"]
  F --> G["7. Reparameterize, fold BN, export"]
```

Three notes on the ordering. **Structural reparameterization is not a stage** — it is a property of the block chosen at step 1, cashed in at step 7. Get this wrong and you quantize the multi-branch graph, which is both slower and harder to quantize than the merged one. **BN folding must precede quantization simulation**, not follow it. And **quantization goes last** because it is the only axis whose error is not recoverable by a later stage; every other axis can be repaired by full-precision fine-tuning.

### 8.2 Pairwise interactions

**Pruning versus quantization, head to head.** [Kuzmin et al., NeurIPS 2023](https://arxiv.org/abs/2307.02973) give analytical expected-error comparisons plus fine-tuning experiments on 9 models across 4 tasks and conclude **quantization wins in most cases**, provably so post-training. Pruning only wins at compression ratios equivalent to 2–3 bits, an operating point where quality has already collapsed. This should be the default prior when only one axis is affordable. [Code](https://github.com/Qualcomm-AI-research/pruning-vs-quantization).

**Sequential versus joint.** [Deep Compression](https://arxiv.org/abs/1510.00149) is the canonical sequential pipeline (prune → retrain → trained quantization with shared centroids → Huffman), reaching 35× on AlexNet and 49× on VGG-16 with no accuracy loss. Its framing matters for edge: the point is fitting into **on-chip SRAM instead of off-chip DRAM**, which is where the energy actually goes. But joint is better: [APQ](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_APQ_Joint_Search_for_Network_Architecture_Pruning_and_Quantization_Policy_CVPR_2020_paper.pdf) (CVPR 2020) searches architecture, channel pruning and mixed precision together via a quantization-aware accuracy predictor and beats the *separate-optimization* pipeline (ProxylessNAS + AMC + HAQ) by **2.3% ImageNet accuracy at the same latency, using 600× fewer GPU hours**. [Bayesian Bits](https://arxiv.org/abs/2005.07093) makes the point structurally: with a gated power-of-two decomposition, pruning is simply the 0-bit case of quantization. [OMPQ](https://ojs.aaai.org/index.php/AAAI/article/view/26084) shows most of the mixed-precision benefit is obtainable from a linear program over an orthogonality proxy, in seconds rather than GPU-days.

**Distillation as the post-pruning objective** is now standard rather than novel: Prune Once for All, CoFi, DPHuBERT, Minitron and the DCASE winners all do it. CoFi quantifies the cost of omitting it at 1.9–6.8 GLUE points at 95% sparsity.

### 8.3 Does the hardware support sparse × quantized?

| Platform | Sparsity support | Measured |
|---|---|---|
| NVIDIA Ampere+ Sparse Tensor Cores | **2:4 only** (exactly 50%) | INT8 dense 624 TOPS → sparse 1248 TOPS on paper; end-to-end **~1.2–1.4× sparse-INT8 over dense-INT8**, up to 1.66–1.70× at large input resolutions. **Batch-1 GEMV-shaped workloads — i.e. streaming audio — get essentially nothing.** Requires dimensions that are multiples of 16 (FP16) or 32 (INT8) |
| TFLite / XNNPACK on ARM CPU | Structured, accelerates **1×1 convolutions**; needs ≥80% sparsity | ~30% latency reduction on a Pixel 4; scales with the 1×1 conv fraction. Shipped in MediaPipe hand-tracking and Meet background blur at 1.2–2.4× |
| Cortex-M / CMSIS-NN | **No sparse kernel support** | INT8 only; sub-byte must be emulated, and MicroNets' emulated 4-bit model ran **slower** than its 8-bit one |
| FPGA with bank-balanced sparsity | Yes | 7–34× lower latency than prior sparse-LSTM accelerators, **at batch 1** — which *is* the audio case, but requires custom hardware |

### 8.4 Why the budget's shape decides the answer — the DCASE natural experiment

This is the best available controlled experiment, because the organizers changed the accounting rule while holding task, dataset and community fixed.

| Edition | Rule | What the winners did |
|---|---|---|
| 2020 | 500 kB of **non-zero** parameters | — |
| 2021 | 128 kB of **non-zero** parameters | Unstructured sparsity directly and fully rewarded; sparsification was prominent |
| 2022 | 128 kB, **format fixed to INT8** (so a hard 128 k parameter cap), plus **30 MMAC** per 1 s. **All parameters count, including zeros** | Unstructured sparsity became worthless overnight. The task report records that **"quantization-aware training was the most used technique"** — with int8 mandatory, the only question left was how to lose the least getting there |
| 2023 | Size and MACs enter the *ranking metric* | KD from PaSST+CP-ResNet ensembles; QAT to int8. Winner: 58.7% at 12,310 params / 4.35 MMAC |
| 2024 | 128 kB as `params × bits / 8`, **format free** | A genuine split: "both 8-bit and 16-bit precision solutions are among the top-ranked systems". KD used by all six top teams. **Pruning used by the winner only** |
| 2025 | Same, plus device info at test time | **All top-5 used 16-bit; none used 8-bit.** KD used by 10 of 12 teams. **Pruning grew from 1 team to 3 of the top 6**, and the second-place team used pruning *exclusively, without KD* |

The DCASE 2025 top systems, which make the trade-off legible:

| Team | Eval acc. | Size | MACs | Params | Precision | Techniques |
|---|---|---|---|---|---|---|
| Karasin_JKU (1st) | 61.5 | 122 kB | 29 M | ~61 k | fp16 | KD from a CP-ResNet + BEATs + PaSST ensemble, CochlScene pre-training, device-specific fine-tuning |
| Tan_SNTLNTU (2nd) | 60.3 | ~125 kB | 29 M | — | fp16 | **pruning only, no KD** |
| Zhang_AITHU-SJTU | 59.3 | 126 kB | 29.2 M | 63,215 | fp16 | KD + pruning (§2.4) |
| Ramezanee_SUT | 57.9 | 125 kB | 28.6 M | 31,260 | — | KD + pruning + reparameterization |
| Zhou_XJTLU | 55.5 | 127 kB | 29.4 M | **126,858** | **int8** | KD, network design |
| Baseline (CP-Mobile) | 53.2 | 122 kB | 29 M | 61,148 | fp16 | — |

Note the last two rows against each other. The int8 entry spent its byte budget on **twice the parameters** of the fp16 winners and scored 6 points lower. The organizers' explanation is that 16-bit is trivially loss-free while 8-bit is not. There is a structural reason the table supports as well: **the 30 MMAC ceiling is the binding constraint and is independent of bit-width.** Going to int8 doubles your parameter allowance but not your MAC allowance, and in a convolutional network parameters and MACs both scale with channel count — so a team already at 29/30 MMAC can only spend the extra parameters in MAC-cheap places, and that capacity is worth less than what int8 QAT costs. Under a *pure* byte budget with no MAC ceiling, expect the calculus to flip.

**The general rule.** Sparsity and bit-width are substitutes only when the budget is bytes *and* the hardware can exploit both. Change the accounting from non-zero to all parameters and unstructured sparsity's value goes to zero. Add a MAC ceiling and int8's extra allowance becomes unspendable. Remove native sub-byte kernels and 4-bit becomes a latency regression. **The optimal mix is a property of the metric and the silicon, not of the model.**

### 8.5 All-in-one references

| Work | Contribution |
|---|---|
| [Deep Compression](https://arxiv.org/abs/1510.00149) (ICLR 2016) | Prune + trained quantization + Huffman; 35×/49× with no loss |
| [Prune Once for All](https://arxiv.org/abs/2111.05754) | Prune + distill during pre-training, then 8-bit QAT; 40× encoder compression at <1% loss. [Checkpoints](https://huggingface.co/Intel) |
| [APQ](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_APQ_Joint_Search_for_Network_Architecture_Pruning_and_Quantization_Policy_CVPR_2020_paper.pdf) (CVPR 2020) | Joint architecture + prune + quantize search |
| [Efficient Deep Learning: A Survey](https://dl.acm.org/doi/10.1145/3578938) (CSUR 2023) | The broadest taxonomy, with an experiment-based practitioner guide |
| [Model Compression and Hardware Acceleration for Neural Networks](https://doi.org/10.1109/jproc.2020.2976475) (Proc. IEEE 2020) | **The best single reference for "how do the axes combine"** — uniquely treats principles, metrics, sensitivity analysis, and joint use together with the hardware mapping |

---

## 9. Efficient SE / separation / TSE — the lever that dominates compression

Everything above is generic. This section is the domain-specific part, and its message is that **architecture change buys more than every compression technique combined**, so it should come first.

### 9.1 Ultra-low-complexity speech enhancement: the state of the art

Two recent papers publish comparison tables on overlapping benchmarks, which lets the numbers be cross-checked. All are 16 kHz, so at this repo's 8 kHz the frequency dimension halves and these numbers are conservative.

**Full-band SE, complexity versus quality** (from the ULCNet paper; RTF on one core of a **Cortex-A53 @ 1.43 GHz**):

| Model | Params (M) | GMACs | RTF (A53) | PESQ (VB-DMD) | SI-SDR | Code |
|---|---|---|---|---|---|---|
| Noisy | — | — | — | 1.97 | 8.41 | — |
| NSNet2 (DNS baseline) | 6.17 | 0.43 | 0.02 | 2.47 | — | yes |
| PercepNet | 8.00 | 0.80 | — | 2.73 | — | reimplementations only |
| FullSubNet+ | 8.67 | 30.06 | 0.55 | 2.88 | 18.64 | yes |
| DeepFilterNet | 1.78 | 0.35 | 0.11 | 2.81 | 16.63 | yes |
| DeepFilterNet2 | 2.31 | 0.36 | 0.04 | **3.08** | 15.71 | yes |
| **ULCNet-MS** | **0.688** | **0.098** | **0.02** | 2.87 | 16.89 | demos only |

**Sub-100 k-parameter streaming SE with measured RTF** (from FastEnhancer; all models exported to ONNX Runtime, one thread):

| Model | Params (k) | MACs | RTF Xeon | RTF M1 | DNSMOS P.808 | SI-SDR | PESQ | Code |
|---|---|---|---|---|---|---|---|---|
| GTCRN | 24 | 40 M | 0.060 | 0.042 | 3.43 | 18.8 | 2.87 | yes |
| LiSenNet (made streamable) | 37 | 56 M | 0.034 | 0.028 | 3.42 | 18.5 | 2.98 | yes |
| FSPEN (reimplementation) | 79 | 64 M | 0.046 | 0.038 | 3.40 | 18.4 | 3.00 | no |
| BSRNN (reimplementation) | 334 | 245 M | 0.059 | 0.062 | 3.44 | 18.9 | 3.06 | no |
| **FastEnhancer-T** | **22** | **55 M** | **0.012** | **0.013** | 3.42 | 18.6 | 2.99 | yes |
| FastEnhancer-B | 92 | 262 M | 0.022 | 0.026 | 3.47 | 19.0 | 3.13 | yes |

**The most important finding in that table is that parameters and MACs are not a proxy for wall-clock speed.** FastEnhancer-B has 3.8× the parameters and 6.5× the MACs of GTCRN and runs **2.7× faster** on the same CPU. The cause is memory traffic: sub-band splitting, grouped RNNs and channel-shuffle operations generate many small kernel launches and cache-unfriendly gathers. DeepFilterNet2's own ablation shows the same thing in reverse — going from its base model to "+ simplified DNN" *raised* parameters 1.78 M → 2.31 M and MACs 0.35 → 0.36 G while **cutting RTF from 0.11 to 0.04** and raising PESQ.

Individual entries worth knowing:

- [**GTCRN**](https://ieeexplore.ieee.org/document/10448310) (ICASSP 2024, [code](https://github.com/Xiaobin-Rong/gtcrn)) — the reference "~48 k parameter" enhancer: grouped simplification of DPCRN plus sub-band feature extraction and temporal recurrent attention. DNS3 blind: SI-SNR 18.83 dB, PESQ 2.87, STOI 0.940.
- [**DeepFilterNet 1**](https://arxiv.org/abs/2110.05588) / [**2**](https://arxiv.org/abs/2205.05474) / [**3**](https://arxiv.org/abs/2305.08227) ([code](https://github.com/Rikorose/DeepFilterNet)) — two-stage ERB-domain envelope enhancement plus **deep filtering** (a short complex FIR filter per T-F bin applied to the periodic component). RTF 0.42 on a Raspberry Pi 4. Ships a Rust STFT loop and a real-time LADSPA plugin.
- [**ULCNet**](https://arxiv.org/abs/2312.08132) (Fraunhofer IIS) — magnitude-only first stage then complex refinement, with **channel-wise feature reorientation** so convolutions run over a smaller effective extent. Roughly ¼ of DeepFilterNet2's MACs at comparable subjective quality.
- [**LiSenNet**](https://arxiv.org/abs/2409.13285) (ICASSP 2025) — 37 k parameters, PESQ 3.07. Caveat: as released it is *not* streamable (global input normalization plus Griffin-Lim), which is why its published SI-SDR looks low.
- **FastEnhancer** — the RNNFormer block: **time-axis GRU + frequency-axis MHSA**. Its design rationale is the cleanest statement of the streaming attention problem: MHSA along frequency is free because there is nothing to cache, while MHSA along time requires KV caching and therefore costs latency.

### 9.2 The hearing-aid budget: TinyLSTMs in full

[TinyLSTMs (Interspeech 2020)](https://arxiv.org/abs/2005.11138) is the most rigorous per-step compression accounting available for speech enhancement, so it is worth reproducing (CHiME2 dev set):

| Configuration | SI-SDR (dB) | Params (M) | Size (MB) | Working mem (kB) | MOps/inference | Latency (ms) | Energy (mJ) |
|---|---|---|---|---|---|---|---|
| Baseline FP32 | 11.99 | 0.97 | 3.70 | 26.0 | 1.94 | 12.52* | 6.76* |
| **Pruned FP32 (47%)** | **11.99** | 0.52 | 1.97 | 18.8 | 1.04 | 6.71* | 3.62* |
| Pruned + INT8 (1) | 11.80 | 0.61 | 0.58 | 5.1 | 1.22 | 7.87 | 4.25 |
| Pruned + INT8 (2) | 11.47 | 0.33 | **0.31** | 3.7 | 0.66 | **4.26** | 2.30 |
| Pruned + Skip-RNN + INT8 | 11.42 | 0.46 | 0.43 | 4.67 | **0.37** | **2.39** | **1.29** |
| Reference large model (Wilson et al. 2018) | — | 65 | 247.96 | 4472.6 | 130 | 839* | 453 |

(*estimated, not measured on the MCU.) Headline: **11.9× size reduction and 2.9× op reduction for ≈0.5 dB SI-SDR**, with a 50-participant paired-comparison listening test finding no statistically significant difference. **Structural pruning at 47% sparsity was completely free.** They also learn the pruning thresholds inside the optimization rather than searching them, which they report costs 255× fewer GPU-hours than the prior approach.

### 9.3 The TF-GridNet cost problem, and what replaces it

| Model | Params (M) | MACs | Benchmark | SI-SNRi / SDRi |
|---|---|---|---|---|
| TF-GridNet | 14.43 | **445.56 G/s** | WSJ0-2mix | 22.8 / 23.1 |
| TF-GridNet | 14.43 | 323.75 G/s (16 kHz) | Libri2Mix / EchoSet | 19.24 / 19.56 |
| TF-GridNet **causal** | 11.4 | **179.2 G** | WHAM! | 13.5 / 13.8 |

TF-GridNet's ~445 GMAC/s is roughly 4,500× GTCRN's and 13,000× ULCNet's. Even the causal variant at 179 G is far outside any edge envelope. **This is not a quantization problem; it is an architecture problem.**

**Separation architectures, cost versus quality** (WSJ0-2mix unless noted; consolidated in the [2025 separation survey](https://doi.org/10.3390/bdcc9110289)):

| Model | Year | Params (M) | MACs (G/s) | SI-SNRi (dB) | Efficiency lever | Code |
|---|---|---|---|---|---|---|
| Conv-TasNet | 2019 | 5.1 | 10.5 | 15.3 | dilated TCN, no recurrence | yes |
| DPRNN-TasNet | 2020 | 2.6 | 88.5 | 18.8 | dual-path chunking | yes |
| SepFormer | 2021 | 26.0 | 59.5 | 20.4 | dual-path transformer | yes (SpeechBrain) |
| MossFormer2 | 2024 | 55.7 | 55.7 | **24.1** | **RNN-free recurrence via FSMN** | yes |
| TF-GridNet | 2023 | 14.43 | 445.56 | 22.8 | — (reference cost) | yes (ESPnet) |
| SPMamba | 2024 | 6.14 | 238.69 | 22.5 | BiLSTM → bidirectional Mamba (keeps attention) | yes |
| **SepMamba (S)** | 2025 | 7.2 | **12.46** | **22.7** | Mamba in a U-Net, **attention removed** | yes |
| **SepReformer-T** | 2024 | **3.5** | **10.4** | **22.4** | asymmetric encoder-decoder | yes |
| SepReformer-L | 2024 | 59.4 | 155.5 | **24.2** | same, scaled | yes |
| **TIGER (small)** | 2025 | **0.82** | **7.65** | 12.58 (EchoSet) | band-split + FFI blocks | yes |
| TIGER (large) | 2025 | 0.82 | 15.27 | 13.73 (EchoSet) | same, parameter-shared blocks | yes |

**SepReformer-T and SepMamba-S both reach within ~1.5 dB of TF-GridNet at ~2.5% of its MACs.** Either is a far better starting point for a student than trying to shrink TF-GridNet directly.

**The cost-reduction levers, ranked by observed effect:**

1. **Band splitting is the highest-leverage lever in the T-F domain.** [TIGER](https://arxiv.org/abs/2410.01469) ([code](https://github.com/JusperLee/TIGER)) splits the spectrum into unequal sub-bands using prior knowledge — finer resolution at low frequencies, since speech energy concentrates in 85–1100 Hz — compresses each to a uniform channel count, and stacks them along frequency. Against TF-GridNet it cuts **parameters 94.3% and MACs 95.3%** (14.43 M → 0.82 M; 323.75 → 15.27 G/s) while *beating* it on EchoSet (SDRi 14.22 versus 13.73). Its ablation shows the gain comes from allocating capacity perceptually, not merely from having fewer bands: `LowFreqNarrowSplit` beats `EvenSplit` at the same sub-band count. Measured CPU time per second of audio: TIGER-small **351 ms** versus TF-GridNet's **2019 ms**.
2. **Attention replacement.** Three substitutes with published numbers: state-space models (SepMamba versus SPMamba shows the difference is whether you also *remove* the attention — 12.46 versus 238.69 GMAC/s), FSMN (MossFormer2), and frequency-axis-only attention (FastEnhancer, TIGER).
3. **Asymmetric encoder–decoder** ([SepReformer, NeurIPS 2024](https://arxiv.org/abs/2406.05983)) so global modeling happens only at coarse temporal resolution.
4. **Parameter sharing across blocks** (TIGER) — depth costs compute but not memory, which is attractive when flash binds.

### 9.4 Causal and streaming variants — the numbers that matter here

From [TFACM](https://arxiv.org/abs/2505.10352) (8 kHz, matching this repo's sample rate):

| Model | WHAM! SDRi/SI-SNRi | WHAMR! | LibriMix | Params (M) | MACs (G) | Inference (ms) |
|---|---|---|---|---|---|---|
| DPRNN | 11.0 / 10.6 | 7.8 / 7.2 | 9.6 / 9.0 | 1.3 | 11.2 | 33.42 |
| SkiM | 10.8 / 10.4 | 7.7 / 7.0 | 9.9 / 9.2 | 3.6 | 11.1 | 39.01 |
| ReSepFormer | 11.7 / 11.3 | 7.6 / 6.9 | 4.1 / 3.3 | 8.0 | 6.3 | 47.46 |
| TF-GridNet causal | **13.8 / 13.5** | **9.9 / 9.2** | 11.5 / 10.8 | 11.4 | **179.2** | 84.59 |
| **TFACM (Small)** | 12.0 / 10.9 | 9.6 / 9.0 | 10.2 / 9.3 | **0.5** | 19.4 | 45.17 |
| **TFACM (Large)** | 13.3 / 13.0 | 9.6 / 8.9 | **11.7 / 11.0** | 1.0 | 36.5 | 57.00 |

TFACM-Large matches causal TF-GridNet within 0.5 dB using **8.8% of the parameters and 20.4% of the compute**. Its mechanism is directly relevant to the BiLSTM problem in §1.2: a **cache-memory module** passes LSTM hidden and cell states between blocks in place of bidirectionality, plus a causal attention refinement module. The ablation shows both are load-bearing — removing either costs 1.5 dB SDRi, removing both costs 2.1 dB.

### 9.5 Target speaker extraction: quality per parameter, and the on-device work

**TSE on WSJ0-2mix** (consolidated in the [USEF-TSE paper](https://arxiv.org/abs/2409.02615), i.e. this repo's own baseline):

| Model | Domain | Needs speaker embedding? | Params (M) | SDRi | SI-SDRi |
|---|---|---|---|---|---|
| SpEx+ | Time | Yes | 11.1 | 17.6 | 17.4 |
| X-TF-GridNet | T-F | Yes | 12.7 | 21.7 | 20.7 |
| SEF-Net | Time | No | 27.0 | 17.6 | 17.2 |
| **SMMA-Net** | T-F | No | **1.6** | 20.6 | 20.4 |
| **CIENet-mDPTNet** | T-F | No | **2.9** | 21.6 | 21.4 |
| USEF-SepFormer | Time | No | 19.7 | 20.3 | 19.9 |
| **USEF-TFGridNet** | T-F | No | 15.2 | **23.5** | **23.3** |

Read the middle rows against the last. **USEF-TFGridNet's 15.2 M parameters buy 23.3 dB; CIENet-mDPTNet gets 21.4 dB with 2.9 M and SMMA-Net 20.4 dB with 1.6 M.** That is roughly 2 dB for a 5–10× parameter reduction, achieved by architecture rather than compression — which sets the bar any compression campaign on the local models has to beat. The USEF-TSE ablation also reports that the *number of cross-attention layers* matters more than separator depth, which is a useful pointer: if you distill the conditioning path, that is where the information is concentrated.

**On-device and streaming TSE:**

- [**Look Once to Hear**](https://doi.org/10.1145/3613904.3642057) (CHI 2024) is the closest precedent to this repo's target. Binaural mics into a Sony WH-1000XM4, running on an **Orange Pi 5B**: **2.04 M parameters, 4.63 GMAC/s, SI-SNRi 7.40 dB**, total end-to-end latency **18.24 ms**, 8 ms chunks with 4 ms lookahead. Its **causalization recipe for TF-GridNet is a step-by-step template**: remove the group norm after the first 2-D conv; **replace the sub-band inter-frame BiLSTM with a unidirectional LSTM**; fix the unfolding kernel and stride to I = J = 1; and replace causal-masked attention with **chunked attention** (unfold keys/values into fixed 50-frame chunks at stride 1, single-frame query at the rightmost position). It also compares alternatives at matched enrollment: Waveformer (1.6 M, 2.43 G, 4.94 dB) and DCCRN (5.54 M, 6.6 G, 6.71 dB) — TF-GridNet won on quality per MAC even after causalization.
- [**SpeakerBeam-SS**](https://arxiv.org/abs/2407.01857) is the cleanest controlled study of *which* efficiency lever pays. RTF from a hand-written C++ frame-by-frame implementation on one core:

| System | L | N | X | S4D | Latency | Params | RTF | SDR (dB) | DNSMOS OVRL |
|---|---|---|---|---|---|---|---|---|---|
| (a) baseline, non-causal | 20 | 256 | 8 | | ∞ | 8.69 M | — | **13.63** | 3.40 |
| (b1) baseline, causal | 20 | 256 | 8 | | 1.25 ms | 8.69 M | 1.67 | 11.10 | 2.82 |
| (b2) + wider window | 320 | 256 | 8 | | 20 ms | 8.84 M | 0.40 | 9.86 | 2.76 |
| (c1) + over-parameterized encoder | 320 | 2048 | 8 | | 20 ms | 10.91 M | 0.54 | 11.41 | 2.91 |
| (c2) + fewer repeats | 320 | 2048 | 2 | | 20 ms | 6.87 M | 0.22 | 9.42 | 2.64 |
| **(d1) + S4D** | 320 | 2048 | 2 | yes | 20 ms | 7.93 M | **0.36** | **11.58** | 2.95 |

Read as a recipe: widening the encoder window cuts RTF 1.67 → 0.40 but costs 1.2 dB; **over-parameterizing the encoder buys that dB back at almost no RTF cost**; naively cutting depth loses 2 dB by shrinking the receptive field; adding S4D restores the receptive field at 2 blocks. Net **78% RTF reduction with SDR and DNSMOS preserved**. And note the top two rows: **the causality penalty alone is 2.5 dB** (13.63 → 11.10). That gap is what non-causal-teacher distillation exists to close.

- [**VoiceFilter-Lite**](https://arxiv.org/abs/2009.04323) (Google, Interspeech 2020) is the most complete published account of a shipped on-device TSE-adjacent system, and every design choice is a compression lesson:
  - **Architecture deliberately minimal:** 3 LSTM layers × 512 nodes plus one sigmoid FC. *No convolutions at all*, because convolutions may only span frequency (never time, which would break streaming) — so the model is purely frame-synchronous LSTM.
  - **It never reconstructs a waveform.** It masks *ASR acoustic features* directly. Among 513-dim FFT magnitudes, 128-dim log-mel, and 512-dim log-mel stacked-by-4, they prefer stacked filterbanks — partly for context, but mainly because **frame subsampling means the network runs less often for the same parameter count**, which directly cuts CPU cost.
  - **Asymmetric loss.** Over-suppression hurts a downstream ASR more than residual noise, so the loss penalizes over-suppression with a factor α > 1.
  - **Adaptive suppression strength.** A second binary output predicts overlapped speech, and the final output blends `S_final = w·S_enh + (1−w)·S_in` with `w` smoothed over time — so filtering is effectively switched off on non-speech noise, per frame, at inference.
  - **8-bit dynamic-range quantization** into a TFLite FlatBuffer.

| Configuration | Size | Clean | Non-speech additive | Speech additive | Speech reverb |
|---|---|---|---|---|---|
| No voice filtering | — | 15.2 | 21.1 | 56.5 | 53.8 |
| L2 loss, w = 1.0 | 6.8 MB | 15.8 | 25.7 | 27.4 | 36.7 |
| **Asymmetric loss, adaptive w(t)** | 6.8 MB | **15.3** | **21.3** | **28.8** | **37.2** |
| **Same, 256 nodes** | **2.2 MB** | 15.4 | 21.1 | 31.4 | 39.1 |

The plain L2 model cuts speech-noise WER dramatically (56.5 → 27.4) but *regresses* the clean and non-speech-noise conditions. Asymmetric loss plus adaptive strength recovers essentially all of that regression while keeping most of the overlap gain. And **shrinking 512 → 256 nodes takes the model from 6.8 MB to 2.2 MB with similar WER** — 3× compression for ~2.6 WER points on the hardest condition and none elsewhere.

- [**TargetVoice**](https://www.isca-archive.org/interspeech_2025/pallala25_interspeech.pdf) (Interspeech 2025) — explicitly edge-targeted: a **10 MB speaker encoder run once per enrollment** plus a **12 MB extraction block at 6 G MACs**, 10 ms processing latency, 8–10 dB average SI-SDR improvement at SIR from −10 to 0 dB. The split matters: enrollment is a one-off cost, extraction is the continuous one.
- [**3S-TSE**](https://arxiv.org/abs/2312.10979) — multi-mic, decouples the problem into DOA estimation (recast as classification), a generalized sidelobe canceller, and an in-place CRNN post-filter. **0.19 M parameters total.** If more than one microphone is available, this decoupling is by far the cheapest route.
- [**WeSep**](https://arxiv.org/abs/2607.27436) (2026) — decouples cue modules from separator backbones (Conv-TasNet, DPCCN, BSRNN, TF-GridNet, NBC2). Converting both separator and speaker feature extractor to causal mode gives a BSRNN-based TSE with **32 ms theoretical latency**, **exported to ONNX and validated in a streaming pipeline**. A practical harness for swapping backbones under a fixed TSE interface.
- **Compress the conditioning branch too.** A 2026 own-voice-cancellation paper ([arXiv:2606.23332](https://arxiv.org/abs/2606.23332)) replaced a Conv-TasNet auxiliary/enrollment network with a **linear-RNN encoder**, cutting the auxiliary path from ~1.67 to **0.26 GMAC/s** while *improving* SDR and predicted MOS. A related 2026 result ([arXiv:2601.16235](https://arxiv.org/abs/2601.16235)) distills ECAPA-TDNN into a **150 k-parameter "TinyECAPA"** cheap enough to run *during* inference for on-the-fly embedding refinement — compression enabling a capability the uncompressed model could not afford. The speaker-conditioning path is a routinely overlooked compression target.

### 9.6 Distilling a non-causal teacher into a causal student

This is the sub-area aimed most directly at the problem in §1.2, and it has grown substantially since 2024.

| Work | Mechanism | Result |
|---|---|---|
| [**Distil-DCCRN**](https://arxiv.org/abs/2408.04267) (2024) | **AT-KL**: attention transfer plus KL on intermediate features, enabling KD across *heterogeneous* architectures (Uformer teacher → DCCRN student) despite channel/time mismatch. `L = 1·L_SI-SNR + 1·L_AT + 60·L_AT-KL`, Adam 1e-3 | 30% of DCCRN's parameters while **beating** DCCRN on PESQ and SI-SNR on the DNS test set |
| [**Two-Step KD for tiny SE**](https://arxiv.org/abs/2309.08144) (ICASSP 2024, Bose) | Fine-grained **similarity-preserving** loss matching intra-activation Gram matrices, plus the two-step schedule (γ = 1 pure KD for 100 epochs, then γ = 0) | **+0.9 dB SDR at −5 dB input SNR and +1.1 dB at 63× compression.** The gains concentrate exactly where needed: high compression, low SNR |
| [**CNNC-Distill**](https://pure.korea.ac.kr/en/publications/leveraging-non-causal-knowledge-via-cross-network-knowledge-disti/) (SPL 2024) | The core argument matches §3.4: if the teacher is the *same network type* as the student it is itself constrained and the KD ceiling is low. So use a **non-causal teacher of a different architecture**, transferring via combined feature and output distillation | Validated on VoiceBank |
| [**Cross-architecture KD, CMGAN → U-Net**](https://www.sciencedirect.com/science/article/pii/S0925231225014705) (Neurocomputing 2025) | Direct transfer across heterogeneous architectures underperforms, so they insert an **auxiliary teacher** whose representations are closer to the student's inductive bias, and distill through it | Claims the first study of KD across heterogeneous architectures for SE |
| [**Contextual KD for causal separation**](https://arxiv.org/abs/2504.02302) (2025) | The most conceptually interesting: rather than distilling outputs, distill *future context*. K-means over a non-causal teacher frontend yields cluster centers; the causal student's autoregressive predictive pattern at time t is trained to match the teacher's contextual representation at t | Pretrains a **causal frontend** droppable under any separator — attacking the 2.5 dB causality penalty at the representation level |
| [**StreamCodec2**](https://arxiv.org/abs/2509.13670) (2025) | Not SE, but the cleanest template: causalize **and** prune (reduce conv channels), then use a non-causal high-complexity teacher to compensate for **both** degradations with one KD objective | 5.4 M params, 910 MFLOPs, 20 ms latency |
| [**FT-JNF multi-mic KD comparison**](https://arxiv.org/abs/2507.19208) (2025) | Head-to-head of 5 KD methods (direct output matching versus intermediate self-similarity) for 5-mic enhancement, students from 13 k to 365 k against a 1400 k teacher | **Student reducible by up to 96% with only minimal PESQ loss.** The most useful ablation for choosing an SE KD loss |
| [**E3Net + KD**](https://arxiv.org/abs/2204.00771) (Microsoft, Interspeech 2022) | Personalized SE; KD from a large teacher using **noisy data with no clean reference** (teacher output as pseudo-target), plus multi-task learning against an ASR loss | See §11.1 — the most important table in this report for a compressed TSE model |
| [Zero-shot test-time personalization](https://arxiv.org/abs/2105.03544) (WASPAA 2021) | On-device adaptation with **no clean speech from the user**: the teacher's output is the pseudo-target for fine-tuning the small student to the user's speaker and environment | Personalized *compact* models outperform larger non-personalized baselines — personalization buys compression for free, while sidestepping the privacy problem |
| [Teacher-Student MixIT](https://arxiv.org/abs/2106.07843) (Interspeech 2021) | MixIT teacher on mixtures-of-mixtures generates separated sources; a PIT student with **fewer output channels** is trained on them, then fine-tuned and re-distilled | Semi-supervised performance matching a fully supervised system trained on **10× more** labelled data |
| Look Once to Hear's enrollment KD | Distills the **conditioning path**, not the separator: a KD-trained network predicts the target embedding from a short, very noisy binaural example | Reaches **0.85 cosine similarity** to the clean-enrollment embedding for only 0.3–0.6 dB SI-SNRi loss, versus a beamformer baseline at 0.74 similarity and 2.4–2.9 dB loss |

### 9.7 Export and runtime — budget for this before you finish training

**ONNX Runtime** is the de-facto choice for embedded Linux in this literature. Look Once to Hear documents a **65× speedup from PyTorch to ONNX Runtime on the same device** (607.93 ms → 9.28 ms for an identical cached streaming TF-GridNet), then a further 41.1% from model-level rewrites for a 1.5% SI-SNRi cost:

| Configuration | SI-SNRi (dB) | Runtime (ms) |
|---|---|---|
| Streaming TF-GridNet with caching, PyTorch | 7.12 | 607.93 |
| Same, ONNX Runtime | 7.12 | 9.28 |
| **Optimized streaming TF-GridNet, ONNX** | 7.01 | **5.47** |

Their specific rewrites are worth copying: set I = J = 1 so unfold layers disappear; **replace conv/deconv layers that now have kernel = stride = 1 with linear layers**, which lower to plain matmul; use native `torch.nn.LayerNorm` so newer converters fuse it into one kernel; and **rewrite multi-head attention's per-head Q/K/V loop as a single block per tensor with a reshape**, since the loop unrolls into many small kernels. Then run `onnxsim`.

One number that is easy to miss: **cache buffer copies cost 0.77 ms per 8 ms chunk** (5.47 ms of model time becomes 6.24 ms once updated caches are copied from outputs back to inputs). At ~12% overhead, state plumbing is part of the latency budget, not an afterthought.

**The complex-STFT export wall.** ONNX has no complex tensor type and, per [pytorch#86746](https://github.com/pytorch/pytorch/issues/86746), no plan to add one. Concretely: `torch.stft(..., return_complex=True)` raises `SymbolicValueError`; `torch.stft` is exportable only with `return_complex=False`; **`torch.istft` is in no ONNX opset and since PyTorch 2.0 *requires* complex input**, so it may never be directly exportable ([pytorch#65666](https://github.com/pytorch/pytorch/issues/65666)); `torchaudio.functional.spectrogram` hardcodes `return_complex=True` internally, so a model can fail to export even if your own code never touches complex tensors; and Dynamo is not a workaround for recurrent models (`TorchDynamo purposely graph breaks on RNN, GRU, LSTMs`).

The established fix, used by DeepFilterNet's Rust loop, NVIDIA's Jasper frontend and the demucs-onnx project: **replace STFT with a `Conv1d` whose kernels are precomputed sin/cos DFT bases**, emitting two real channels, and iSTFT with a matching `ConvTranspose1d` plus overlap-add window² normalization. demucs-onnx reports **5×10⁻⁶ max absolute difference** against `torch.stft`. Critically, everything downstream must be rewritten too — their patch overrides `_spec`, `_ispec`, `_magnitude` and `_mask` so `view_as_real` / `view_as_complex` never appear in the graph.

**ExecuTorch** offers two ways to handle streaming state. The recommended one is **state as explicit I/O** — hoist state out as model inputs and outputs so the core model is stateless. The shipped [Silero VAD example](https://github.com/pytorch/executorch/tree/main/examples/models/silero_vad) is a working template with exactly this structure: 512-sample chunks prepended with 64 samples of context, a learned STFT as `Conv1d(1, 258, 256, stride=128)` (the sin/cos trick again), LSTM state carried across chunks, and a single `forward(x, state) -> (prob, new_state)`. The alternative, **mutable buffers** via `register_buffer`, is documented as experimental with sharp edges: mutations must be in-place, buffers are not shared between methods, `index_put_` (i.e. the ring-buffer update pattern) is a documented performance bottleneck, and buffer mutation is not supported on all backends. The [ExecuTorch voice-agent post](https://pytorch.org/blog/building-voice-agents-with-executorch-a-cross-platform-foundation-for-on-device-audio/) states the principle that matches Look Once to Hear's practice: **export the model, orchestrate in C++.**

**ARM Ethos-U55 / U85 with CMSIS-NN.** Both list LSTM, RNN and GRU as hardware-accelerated, with a dedicated element-wise engine for LSTM/GRU scaling operations, and both support int8 weights with int8 or int16 activations. Models must be fully integer-quantized and compiled with **Vela**. The dispatch behavior matters more than the op list: **if an op is listed but its per-op constraints are not met, Vela silently schedules it on the CPU** rather than rejecting it, falling back to CMSIS-NN and then to reference kernels. So a model can compile "successfully" and still be an order of magnitude slower than expected — check the Vela report per layer.

**Qualcomm SNPE / QNN with AIMET** is the standard Hexagon flow (AIMET for quantization simulation, cross-layer equalization, adaptive rounding and QAT; QNN/SNPE for deployment). No published SE or TSE paper reports AIMET-quantized PESQ or SI-SDR, so treat Hexagon deployment quality as unmeasured in the open literature.

---

## 10. Mapping to this repository, and a staged roadmap

### 10.1 What exists today

| Capability | Present? | Location |
|---|---|---|
| MACs / FLOPs counting | Partly | `CrossNet/models/utils/flops.py` (`torcheval` FlopTensorDispatchMode, CLI `python -m models.utils.flops`); `torch.utils.flop_counter` in `CrossNet/models/arch/CrossNet.py` `__main__`; `ptflops` in `X-TF-GridNet/X-TF-GridNet-main/nnet/pTFGridNet.py` |
| Parameter counting | Partly | `X-TF-GridNet` trainer logs `#param: {:.2f}M` at init |
| **Complexity tooling for USEF-TSE** | **Added by this work** | `USEF-TSE/tools/complexity.py` — parameters, bytes at a chosen bit-width, MACs per second and per frame, per-submodule breakdown, single-thread RTF, and ratios against the §1.1 reference budgets. Measured output in §1.2. |
| Streaming / causal inference | Only X-TF-GridNet | `nnet/streaming_utils.py`, `streaming_decoder.py`, `UniLSTMWithCache` (L431), `StreamingGridNetBlock` (L469), `StreamingpTFGridNet` (L613), `load_non_streaming_checkpoint` (L666) |
| Causal attention with KV cache | Only X-TF-GridNet | `StreamingGridNetBlock.forward_stream` |
| ONNX export | No | Listed as future work in `X-TF-GridNet/STREAMING_IMPLEMENTATION.md` |
| Quantization | No | Listed as future work (INT8 for edge) in the same document |
| Pruning | No | — |
| Distillation / teacher-student | No | `USEF-TSE/trainer/trainer.py` L60 computes `batchMean_sisnrLoss` and nothing else |

Three training stacks coexist — USEF-TSE (pure PyTorch + HyperPyYAML), CrossNet (Lightning), X-TF-GridNet (custom PyTorch) — so any compression campaign has to pick one. **USEF-TSE is the right choice**: it is the simplest loop, it hosts the hybrid models, and its trainer is small enough that adding a distillation objective is a contained change.

### 10.2 The three things that must happen before any compression is meaningful

1. **Measure.** Done — see §1.2 for the baseline across all five configs. `USEF-TSE/tools/complexity.py` reports parameters, bytes at a chosen precision, MACs per second *and* per output frame, a per-submodule breakdown, and single-thread RTF. Without the per-submodule split you cannot apply HJ-Pruning's lesson (§5.3) that the MAC budget, not the parameter budget, is what must be allocated; without the RTF you will mispredict the speedup, as the SepFormer-versus-TF-GridNet inversion in §1.2 shows.

2. **Causalize.** As established in §1.2, the current models have ~4 s of algorithmic latency because `GridNetV2Block` is bidirectional and `CrossNet`'s attention is global over time. Compression cannot fix this. The literature's recipe, in order of evidence:
   - Replace the inter-frame BiLSTM with a **unidirectional LSTM plus explicit state cache** — this repo already has `UniLSTMWithCache` in X-TF-GridNet as a working reference.
   - Replace global attention with **chunked attention** (unfold K/V into fixed-length chunks at stride 1, single-frame query at the rightmost position), per Look Once to Hear.
   - Or replace bidirectionality with a **cache-memory module** that passes hidden and cell state between blocks, per TFACM, which reached within 0.5 dB of causal TF-GridNet at 8.8% of the parameters.
   - Budget **~2.5 dB** for the causality penalty (SpeakerBeam-SS measured 13.63 → 11.10 dB SDR) and plan to distill it back from the non-causal teacher (§9.6).

3. **Decide what binds.** §8.4 shows the optimal technique mix is a property of the budget's shape. Fix the target's byte budget, MAC-per-frame budget, algorithmic latency budget and precision support *before* choosing techniques, because those four decide whether the answer is fp16 with more capacity or int8 with less, and whether sparsity is worth anything at all.

### 10.3 The staged roadmap

```mermaid
flowchart TD
  S0["Stage 0 — Measure<br/>params, bytes, MACs/frame, RTF, latency"] --> S1
  S1["Stage 1 — Redesign<br/>causal student: uni-LSTM + cache,<br/>chunked or freq-axis attention,<br/>band-split front end"] --> S2
  S2["Stage 2 — Teacher<br/>train/keep the non-causal hybrid TSE at full width"] --> S3
  S3["Stage 3 — Distill<br/>SI-SDR + feature/Gram KD + speaker consistency<br/>into an over-wide student"] --> S4
  S4["Stage 4 — Progressive structured pruning<br/>2-3 width stages, re-distill after each"] --> S5
  S5["Stage 5 — QAT INT8<br/>spectral layers and LSTM cell state left higher precision"] --> S6
  S6["Stage 6 — Export<br/>Conv1d/ConvTranspose1d DFT basis, state as explicit I/O"]
  S4 -.->|"if quality target missed"| S1
```

**Stage 0 — measure.** Baseline recorded in §1.2. Re-run `tools/complexity.py --runtime` after every subsequent stage, on the target hardware where possible. This is also the point to pick the evaluation set for over-suppression (§11.1), because that metric has to be tracked from the first compressed checkpoint, not added at the end.

**Stage 1 — redesign, and expect this stage to dominate the gains.** §9 is unambiguous that architecture buys 10–40× where pruning plus INT8 buy ~10×. Concrete candidates, in descending order of expected payoff:
- **Band splitting** in the STFT front end, TIGER-style, with narrower bands at low frequencies. At 8 kHz with `n_freqs: 65` there is less to gain than at 16 kHz, but the principle — allocate channel capacity perceptually rather than uniformly — still applies.
- **Uni-LSTM plus cache** for the inter-frame path, **frequency-axis-only attention** for the cross-band path.
- **Time-axis convolution kernels of size 1** and **BatchNorm instead of LayerNorm** wherever the architecture permits. Both were measured as ~20% RTF reductions at zero quality cost (§6.1) and both are trivially cheap to try.
- **Reparameterizable branches** (§2.1, §6.1) on the encoder/decoder convolutions and CrossNet's grouped conv stacks. Free accuracy at zero inference cost; the only price is training time.
- Consider whether the separator should be a SepReformer- or TFACM-class backbone rather than a shrunk CrossNet at all. `WeSep`'s cue-module/backbone decoupling is a reasonable harness for that comparison.

**Stage 2 — teacher.** The current `model_hybrid_tse_v2.Tar_Model` at full width is the teacher. Two notes. First, §3.4 suggests testing more than one teacher *family* — this repo has SepFormer-class, CrossNet-class and TF-GridNet-class models, and the DCASE evidence says architectural dissimilarity to the student helps and that heterogeneous ensembles beat homogeneous ones. Second, teacher augmentation propagates into the student, so the teacher should be trained on the noise/reverb/device conditions the student will face.

**Stage 3 — distill.** The loss should be a sum, and §3.7 says where the signal is:
- `L_SI-SNR` against the clean reference, as today via `batchMean_sisnrLoss`.
- A **feature-level** term: attention transfer or a similarity-preserving Gram-matrix loss between corresponding teacher and student blocks. Distil-DCCRN's weighting (SI-SNR at 1, feature-KL at 60) and the tiny-SE Gram loss are the two published reference points.
- A **speaker-consistency** term. `model_hybrid_tse_v2` already exposes the hook — `forward(..., return_spk_embedding=True)` returns `speaker_head(spk_token)` (L318, L368–370) — so this needs no architectural change, only trainer wiring.
- Consider the **two-step schedule** (pure KD, then supervised) rather than a fixed mixture, since it was specifically better at high compression and low SNR.
- If unlabeled or noisy-only in-domain data exists, use the teacher's output as a pseudo-target on it. E3Net's result says this is where the over-suppression fix comes from.

**Stage 4 — progressive structured pruning.** The width knobs, all in `USEF-TSE/config/config-USEF-HybridTSE-v2.yaml`:

| Knob | Current | What it controls |
|---|---|---|
| `emb_dim` | 128 | TF encoder channels; sets the separator's input width and the cross-attention dimension |
| `hidden_channels` | 256 | GridNetV2 BiLSTM hidden size — the **ISS** group (§4.6) is the correct structure to remove here |
| `num_layers` | 6 | Separator depth — the depth-versus-width choice from §5.1 |
| `crossnet_dim_hidden` | 192 | CrossNet internal width |
| `crossnet_dim_ffn` | 384 | Temporal FFN width, usually the cheapest place to cut |
| `crossnet_num_heads` / `n_head` | 4 | Attention heads — head pruning granularity |
| `crossnet_dim_squeeze` | 16 | Full-band `LinearGroup` bottleneck |
| `approx_qk_dim` | 512 | Per-head QK dimension, since `E = ceil(approx_qk_dim / n_freqs)` |

Recommended mechanics, following §4.8:
- Use **[Torch-Pruning](https://github.com/VainF/Torch-Pruning)** for the physical removal — its DepGraph dependency grouping is what makes pruning `emb_dim` safe when it is coupled to the encoder, the cross-attention block, the FiLM layers and the decoder simultaneously. `torch.nn.utils.prune` will not do this; it only masks.
- Alternatively use **NNI's `LinearPruner` or `AGPPruner`** plus `ModelSpeedup`, which is literally what the anchor paper and its successor used.
- Walk the width down in **2–3 stages** (the anchor paper's 96→64→32 is a factor of 1.5 then 2), with a **full distillation-based fine-tune at each stage**, and follow DPHuBERT in adding a **final distillation-only pass on the frozen pruned architecture** — that pass was necessary there, not optional.
- Prefer **learning-rate rewinding** over ad-hoc fine-tuning LRs; it matches network-specific tuning with zero per-network hyperparameters.
- Allocate the budget in **MACs, not parameters** (HJ-Pruning), which is why Stage 0's per-submodule breakdown matters.

**Stage 5 — quantization.** INT8 QAT, with three exceptions the literature is specific about: keep the **spectral front end and output layers** at higher precision (FQSE found input/output signal quantization is the dominant error source; demucs-onnx found conv layers adjacent to the STFT break under dynamic INT8), keep the **LSTM cell state at 16 bits**, and consider leaving the **candidate-state path** unquantized, which bought >85% compression at ≤0.6 points of error in the Shrink-and-Eliminate study. Expect ~0.06 PESQ from mixed FP16-INT8 versus ~0.3 PESQ from uniform INT8. If the target is fp16-capable and the MAC ceiling binds rather than the byte ceiling, §8.4 says fp16 may simply be the better trade.

**Stage 6 — export.** Do this *early*, not last. The Conv1d/ConvTranspose1d DFT-basis rewrite touches `USEF-TSE/utils/feature.py` and every masking/magnitude path downstream, so retrofitting it after a compression campaign means re-validating everything. Hoist streaming state to explicit model inputs and outputs, and budget ~12% of the frame time for cache copies.

### 10.4 Where this contradicts the existing SOTA report

Worth stating plainly, because the two documents give opposite advice and both are correct within their own scope:

| [TSE_SOTA_RESEARCH_REPORT.md](TSE_SOTA_RESEARCH_REPORT.md) recommends | This report says |
|---|---|
| Generative / flow-matching refinement stages | Multi-stage generative pipelines are the *opposite* of edge-friendly; even one-step flows add a full network pass |
| Discrete tokens + LM + vocoder (TSELM-class) | Not deployable at these budgets; the vocoder alone exceeds them |
| SSL / foundation-model front ends (WavLM, Whisper) | Only via aggressive distillation (DistilHuBERT/DPHuBERT-class), and even then the 24 M-parameter result is ~500× the DCASE budget |
| Dual-stream fusion at every stage, more cross-attention layers | Cross-attention layers were the most valuable component in USEF-TSE's own ablation, so this is the one recommendation that survives — but it must be paid for by cutting elsewhere |
| "No compute or architecture budget assumed" | The budget is now the primary design constraint, and it inverts most of the above |

The reconciliation is the teacher/student split: **the SOTA report describes the teacher, this report describes how to get from that teacher to something deployable.** A generative or SSL-based teacher is legitimate precisely because it never ships.

---

## 11. Risks, pitfalls, and open gaps

### 11.1 The failure mode most likely to bite a compressed TSE model

[E3Net (Microsoft, Interspeech 2022)](https://arxiv.org/abs/2204.00771) measured what happens when a speaker-conditioned model is compressed naively. TS1 = target + interfering speaker + noise; TSOS = target-speaker over-suppression in seconds; RTF on one thread of a Xeon W-2133.

| Model | Params | RTF | TS1 WER | TS1 DNSMOS | **TS1 TSOS** | TS2 TSOS | TS3 TSOS |
|---|---|---|---|---|---|---|---|
| No enhancement | — | — | 43.03 | 2.92 | **0.00** | 0.00 | 0.00 |
| pDCCRN teacher | 3.96 M | 0.195 | 38.24 | 3.36 | 14.61 | 10.46 | 4.20 |
| pDCCRN student, **supervised only** | 1.50 M | 0.094 | 44.36 | 3.22 | **51.89** | 21.75 | 19.50 |
| pDCCRN student, KD on supervised data | 1.50 M | 0.094 | 38.93 | 3.37 | 4.83 | 2.70 | 3.98 |
| pDCCRN student, **KD + MTL on unlabeled** | 1.50 M | 0.094 | **37.20** | 3.37 | **0.60** | 0.58 | 0.31 |
| E3Net student (N=2), supervised only | 4.50 M | 0.036 | 42.52 | 3.38 | 3.57 | 1.68 | 1.73 |
| E3Net student (N=2), **KD on unlabeled** | 4.50 M | **0.036** | 41.83 | **3.48** | **0.56** | 0.28 | 0.16 |

Read the TSOS column. The 1.5 M student trained on supervised data alone produced **51.89 s of target-speaker over-suppression — 3.6× worse than its own teacher and vastly worse than doing nothing** — while its DNSMOS (3.22 versus the teacher's 3.36) looked merely slightly worse. KD alone cut it to 4.83 s; KD plus ASR-loss multi-task learning on *unlabeled* data cut it to 0.60 s and simultaneously produced the best WER in the table, beating both teachers.

**For a speaker-conditioned student, distillation is not an optimization — it is what stops the model learning to delete the target speaker.** And SI-SDR and PESQ will not catch this. Track an over-suppression metric from the first compressed checkpoint.

### 11.2 Other pitfalls, with mitigations

| Pitfall | What goes wrong | Mitigation |
|---|---|---|
| **Capacity gap** | Student quality is non-monotonic in teacher size; a much larger teacher can be strictly worse | TAKD assistants, teacher early-stopping, or the audio-native remedy: distill into a wide model and shrink progressively (§2.3) |
| **Teacher overconfidence** | Confident teachers suppress the non-target signal where most transferable information lives | DKD-style decoupling; ENSKD's non-target emphasis gave 13.67% EER improvement on speaker verification. Note label smoothing on the teacher actively *erases* what KD needs ([arXiv:1906.02629](https://arxiv.org/abs/1906.02629)) |
| **Domain / device mismatch** | The teacher transfers its biases; the distillation set is not the deployment set | Train the *teacher* with the deployment augmentation (worth ~1.9 points overall and ~3.7 on unseen devices in ASC); RobustDistiller's contamination + denoising head for noise/reverb shift |
| **Inherited hallucinations** | The student copies the teacher's out-of-distribution failures | Distil-Whisper's WER-heuristic pseudo-label filter; a decaying teacher-dependency curriculum |
| **Low fidelity mistaken for failure** | Teams tune toward matching the teacher's outputs and are disappointed | Students routinely fail to match teachers even with adequate capacity, and closer matching sometimes *hurts* generalization ([arXiv:2106.05945](https://arxiv.org/abs/2106.05945)). Optimize the task metric, not teacher agreement |
| **Distillation compute cost** | Running the teacher every step dominates training time | Cache teacher outputs with their augmentation — cheap for logits, expensive for waveforms, so cache *features* for a regression task (§2.5) |
| **Sparsity that does not accelerate** | Reported "10× compression" produces no measured speedup | Choose granularity by target: unstructured for bytes, block/channel for latency. On Cortex-M, structured only (§8.3) |
| **`torch.nn.utils.prune` mistaken for pruning** | Model stays exactly the same size and speed | It masks; it does not remove. Use Torch-Pruning or NNI `ModelSpeedup` |
| **Deprecated tooling** | SparseML/DeepSparse/SparseZoo/Sparsify were EOL'd 2 June 2025 | Torch-Pruning, NNI, or Intel Neural Compressor |
| **Quantizing the multi-branch graph** | Reparameterized models are slower and harder to quantize before merging | Merge branches and fold BN *before* quantization simulation (§8.1) |
| **Export discovered late** | The complex STFT/iSTFT wall touches the whole signal path | Do the Conv1d DFT-basis rewrite at design time (§9.7) |
| **Vela silently falling back to CPU** | A model "compiles successfully" and runs an order of magnitude slower | Read the per-layer Vela report, do not trust successful compilation |

### 11.3 Genuine gaps in the literature

These are opportunities as much as risks, and several are directly adjacent to this repo's models.

1. **Nobody distills cross-attention conditioning maps for TSE.** Look Once to Hear distills the *embedding function* for enrollment; no published work distills the attention distribution itself. Given that USEF-TSE's ablation found cross-attention layer count mattered more than separator depth, and given that `TF_gridnet_attentionblock` is the conditioning mechanism here, this is a concrete and well-motivated research direction.
2. **No published INT8 PESQ/SI-SDR numbers for any TSE model.** Quantization results exist for enhancement; nothing reports the delta for a speaker-conditioned extraction model. Compressed conditioning may be more quantization-sensitive than compressed enhancement, and nobody has checked.
3. **No per-step compression ablation for T-F separation models.** The clean "each step costs X dB" tables (TinyLSTMs, the Bose sparsity study) exist only for RNN-based enhancement. TF-GridNet-class papers report end-state comparisons, not per-step budgets.
4. **No controlled study of pipeline *ordering* for audio.** The anchor paper gives strong evidence on progressive-versus-single-step and teacher selection, but nobody has permuted {prune, quantize, distill} at matched budget on an audio task. APQ makes the joint-beats-sequential case, on ImageNet.
5. **No controlled study of KD × QAT interaction in audio.** DCASE systems apply them sequentially and report only the composed result, so the marginal contribution of each is unknown.
6. **Relation-based KD is nearly absent from audio** outside STaR's temporal relations, despite Gram-matrix losses being the thing that worked for tiny speech enhancement.
7. **Data-free distillation has essentially no audio presence**, despite obvious relevance to privacy-constrained or proprietary teachers.
8. **The DCASE low-complexity ASC track has ended.** DCASE 2026 Task 1 is Heterogeneous Audio Classification with no byte budget, so the community's best longitudinal benchmark for compression trade-offs stops with the 2025 edition.

---

## 12. Suggested reading order

If the goal is to execute §10.3, read in this order. Each entry is chosen because it changes a decision, not because it is famous.

1. [**Han et al., arXiv:2410.20775**](https://arxiv.org/abs/2410.20775) — the anchor. Progressive pruning, ensemble-teacher distillation, and reparameterization in one 5-page system paper.
2. [**Zhu & Gupta, arXiv:1710.01878**](https://arxiv.org/abs/1710.01878) — AGP. Short, and the source of the cubic schedule plus the "train a model 5–10× larger and prune to it" guidance.
3. [**Renda et al., ICLR 2020**](https://arxiv.org/abs/2003.02389) — learning-rate rewinding. Removes an entire class of fine-tuning hyperparameters from Stage 4.
4. [**DPHuBERT, Interspeech 2023**](https://arxiv.org/abs/2305.17651) — joint distillation + structured pruning on a speech model, with a schedule you can copy, and the finding that the second distillation-only pass is necessary.
5. [**HJ-Pruning, ICASSP 2023**](https://arxiv.org/abs/2302.14132) — why the budget must be MACs, not parameters, specifically for speech models with conv front ends.
6. [**Look Once to Hear, CHI 2024**](https://doi.org/10.1145/3613904.3642057) — the step-by-step causalization of TF-GridNet, the ONNX rewrites, and the only end-to-end on-device target-speech-hearing system with published numbers.
7. [**SpeakerBeam-SS, arXiv:2407.01857**](https://arxiv.org/abs/2407.01857) — the lever-by-lever RTF/SDR table for a TSE model, including the 2.5 dB causality penalty.
8. [**E3Net, arXiv:2204.00771**](https://arxiv.org/abs/2204.00771) — read for the TSOS column in §11.1 before compressing anything speaker-conditioned.
9. [**TIGER, arXiv:2410.01469**](https://arxiv.org/abs/2410.01469) — band splitting as the dominant T-F efficiency lever, with the ablation that shows *why* it works.
10. [**Two-Step KD for tiny SE, arXiv:2309.08144**](https://arxiv.org/abs/2309.08144) — the Gram-matrix loss and the two-step schedule, i.e. how KD actually works for a regression task.
11. [**Minitron, arXiv:2407.14679**](https://arxiv.org/abs/2407.14679) — ten best practices for prune+distill, and the depth-versus-width evidence.
12. [**ShuffleNet V2, arXiv:1807.11164**](https://arxiv.org/abs/1807.11164) — read before designing any student, so the design is memory-access-aware rather than FLOP-aware.
13. [**Nagel et al., arXiv:2106.08295**](https://arxiv.org/abs/2106.08295) and [**FQSE**](https://www.isca-archive.org/interspeech_2023/cohen23_interspeech.pdf) — quantization, generally and then for enhancement specifically.
14. [**Kuzmin et al., NeurIPS 2023**](https://arxiv.org/abs/2307.02973) — the default prior when only one axis is affordable.

---

## 13. Relation to the local codebase

| Local project | Position in this landscape |
|---|---|
| **USEF-TSE** (`models/model_USEF_*.py`) | The teacher family, and the training stack to extend. `trainer/trainer.py` computes only SI-SNR today, so KD, feature and consistency losses are greenfield there (§10.3, Stage 3). |
| **`models/model_hybrid_tse_v2.py`** | The best starting point for distillation, because `forward(..., return_spk_embedding=True)` (L318) already returns `speaker_head(spk_token)` (L368–370) — the hook for a speaker-consistency term with no architectural change. Its per-layer `FiLMLayer` conditioning (L164–183, applied at L306–308) is also a natural place to attach feature-level distillation, since it marks every depth at which the speaker cue is injected. |
| **`models/local/TFgridnet.py`** | `GridNetV2Block`'s two `bidirectional=True` LSTMs (L141–154) are the primary latency blocker, and `hidden_channels` is the ISS-structured width knob. `TF_gridnet_attentionblock` (L14–112) is the conditioning mechanism and the subject of open gap §11.3.1. |
| **CrossNet** (`models/arch/CrossNet.py`) | `GlobalMultiheadSlefAttentionModule` (L857–937) is the second latency blocker; `LinearGroup` (L352) full-band mixing is parameter-heavy and MAC-light, the reverse of the conv front end, which is exactly the heterogeneity HJ-Pruning warns about. `models/utils/flops.py` is the existing complexity tooling to reuse. |
| **X-TF-GridNet** | **The in-repo reference implementation for causalization.** `UniLSTMWithCache` (L431), `StreamingGridNetBlock` (L469), `StreamingpTFGridNet` (L613) and `load_non_streaming_checkpoint` (L666) together implement the uni-LSTM + KV-cache pattern §10.2 prescribes, and the loader shows how to initialize a streaming student from a non-streaming checkpoint — which is also how you would initialize a causal student from a non-causal teacher. |
| **`USEF-TSE/tools/complexity.py`** | Added with this report. Stage 0 of the roadmap; measured output in §1.2. |
| **`models/model_USEF_CrossNet.py`** | Fixed while measuring: `from models.arch.CrossNet import CrossNet` resolved against USEF-TSE's own top-level `models` package, so `config-USEF-CrossNet.yaml` could not be loaded at all. Now loads CrossNet by file path with `importlib`, matching what `model_hybrid_tse*.py` already did. |
| **[TSE_SOTA_RESEARCH_REPORT.md](TSE_SOTA_RESEARCH_REPORT.md)** | Describes the *teacher*. See §10.4 for where its recommendations invert under a budget. |
| **[SPEECH_SEPARATION_MODELS_ANALYSIS.md](SPEECH_SEPARATION_MODELS_ANALYSIS.md)** | The architectural inventory this report's §10.1 builds on. |

---

## 14. Document history

| Date | Change |
|---|---|
| 2026-08-06 | Initial version. Literature coverage through mid-2026; anchor paper [arXiv:2410.20775](https://arxiv.org/abs/2410.20775) read in full; roadmap targeted at the USEF-TSE hybrid models. |

---

*This document is a literature synthesis, not a guarantee of results. Every number is as reported by its cited paper on that paper's dataset and hardware; complexity accounting conventions differ across the field (§1.3), so re-verify against your own measurement harness and evaluation protocol before making a design decision on them.*




