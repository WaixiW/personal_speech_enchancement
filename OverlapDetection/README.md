# Streaming multi-channel overlapped-speech detection (OSD)

Frame-level detection of **non-overlap vs. overlap** in noisy, reverberant,
multi-microphone audio, designed so that the model *cannot* answer the question by
measuring loudness.

```
mixture [C, L]  ->  per-frame posterior over {silence, 1 speaker, 2+ speakers}
```

The third subsystem next to the target-speaker extraction (`USEF-TSE`,
`X-TF-GridNet`) and separation (`CrossNet`) parts of this repository.  Sample rate
is 16 kHz with a 10 ms frame hop; the design notes explain how to run it at 8 kHz
to match the existing TSE models.

---

## 1. Why the previous LSTM detector learned volume instead of overlap

This is not a training accident, it is the path of least resistance:

1. **Summation raises power.** Two comparable, uncorrelated sources sum to about
   **+3 dB** short-time power. Overlapped frames are therefore *systematically*
   louder than single-speaker frames in naively simulated mixtures.
2. **A single scalar solves most of the training set.** Frame energy is one
   number, available at layer 1, and it correlates strongly with the label. A
   spectral/spatial explanation of "two voices" needs many layers of structure.
   Gradient descent takes the scalar.
3. **Secondary correlates come for free.** Overlapped frames also clip more often,
   have a lower crest factor, and (if the simulation is not careful) a different
   noise floor or corpus signature. All of these are loudness-adjacent shortcuts.
4. **Per-utterance normalisation does not fix it.** Dividing a whole recording by
   its RMS removes only the *global* offset. The *local* frame-to-frame energy
   contrast between single-speaker and overlapped regions - the actual shortcut -
   survives untouched.

Evidence that this failure mode is real and not hypothetical:

- Stöter et al., on speaker counting, wrote it down explicitly: *"We found that the
  averaged energy of one bin across all frames of the input sample already is a
  solid indicator for the number of speakers"* - which is why they normalise every
  input to the average Euclidean norm of its frames
  ([arXiv:1712.04555](https://arxiv.org/abs/1712.04555), Dec 2017).
- Their follow-up CountNet shows that such normalisation is *not* gain robustness:
  applying random per-source gains of 0.5-2.0 (about 6 dB of deviation) at test time
  raised the CRNN's MAE from 0.27 to 0.43 on LibriSpeech, a 60% relative degradation
  ([TASLP 2019](https://doi.org/10.1109/TASLP.2018.2877892),
  [open access](https://hal-lirmm.ccsd.cnrs.fr/lirmm-02010805v1/document)).
- Mixture generators in the OSD literature therefore randomise per-source gains,
  e.g. Cornell et al. draw each chunk's gain from `N(mu = -16.7 dB, sigma = 4 dB)`
  ([Interspeech 2020](https://www.isca-archive.org/interspeech_2020/cornell20_interspeech.pdf)).

A secondary observation about the old model: 6 stacked LSTM layers over 8 s of
audio also hit cuDNN RNN backward instabilities on H20 (see
`../H20_LSTM_FPE_DEBUG_PLAN.md`). The architecture here is convolution and
attention only - no recurrence - which sidesteps that entirely and is easier to
cache for streaming.

## 2. What the field actually does (and what is worth copying)

| Idea | Source | Take-away for this design |
| --- | --- | --- |
| Three classes `silence / 1 spk / 2+ spk` instead of binary OSD | [Interspeech 2021](https://doi.org/10.21437/Interspeech.2021-149), [VAD+OSD benchmark, arXiv:2307.13012](https://arxiv.org/abs/2307.13012) | Adopted. A binary "not overlap" class mixes silence and single speech into one multi-modal negative. |
| Speaker counting as the objective | [Cornell et al., Interspeech 2020](https://www.isca-archive.org/interspeech_2020/cornell20_interspeech.pdf) | Adopted as an ordinal head (`max_speakers` is configurable to 3+). |
| Powerset / local speaker segmentation, PIT | [Plaquet & Bredin, Interspeech 2023](https://www.isca-archive.org/interspeech_2023/plaquet23_interspeech.pdf), [pyannote.audio](https://github.com/pyannote/pyannote-audio) | Adopted as an **auxiliary** PIT speaker-activity head: predicting *who* speaks forces speaker-discriminative structure a loudness detector cannot fake. |
| End-to-end neural diarization | [SA-EEND, ASRU 2019](http://arxiv.org/pdf/1909.06247), [EEND code](https://github.com/hitachi-speech/EEND) | Same PIT machinery; full diarization is out of scope here. |
| Streaming diarization with caches | [Streaming Sortformer, arXiv:2507.18446](https://arxiv.org/html/2507.18446v1), [model card](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | Confirms chunked encoder + explicit state is the right streaming shape; our lookahead is a label delay instead of a right-context buffer. |
| Multi-channel spatial features (GCC-PHAT, directional statistics, coherence) | [Interspeech 2021](https://www.isca-archive.org/interspeech_2021/chen21t_interspeech.pdf), [Interspeech 2022](https://www.isca-archive.org/interspeech_2022/mariotte22_interspeech.pdf), [TASLP 2025](https://doi.org/10.1109/TASLPRO.2025.3545255) | Central to this design: spatial cues are **level-free** by construction and are the strongest evidence for "two sources" in a far-field array. |
| Speaker-aware OSD with SSL front-ends | [Sun et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/sun25i_interspeech.pdf), [WavLM](https://arxiv.org/pdf/2110.13900) | Optional upgrade path (section 10); a WavLM branch can be added to the trunk once the multi-channel model is calibrated. |
| Conversation-aware simulation, per-source RIRs, disjoint rooms/noise | [NeMo speech data simulator](https://github.com/NVIDIA-NeMo/Speech/tree/main/tools/speech_data_simulator), [Yamashita et al., Odyssey 2022](https://www.isca-archive.org/odyssey_2022/yamashita22_odyssey.pdf) | Adopted: turn-taking script, one RIR per speaker from the same room, split-disjoint rooms and noise. |
| Metrics: duration-weighted P/R/F1, PR-AUC, overlap detection error, calibration | [pyannote.metrics](https://pyannote.github.io/pyannote-metrics/reference.html), [DIHARD III plan](https://dihardchallenge.github.io/dihard3/docs/third_dihard_eval_plan_v1.2.pdf) | Adopted; accuracy is deliberately not reported. |

Worth stating plainly: **no published OSD paper demonstrates that its model learned
multiplicity rather than energy.** Random gains and normalisation are common,
counterfactual verification is not. The audit suite in section 7 is our answer to
that gap, and it is the part most likely to change your conclusions about a
checkpoint.

## 3. The design in one sentence

Make loudness *unavailable* to the overlap decision (feature algebra plus a
factorised head), make loudness *useless* in the data (level policies), make the
task *require* speaker structure (PIT auxiliary head), and then *prove* it
(audits) - in that order of importance.

### Five layers of defence

| Layer | Mechanism | Where |
| --- | --- | --- |
| 1. Feature algebra | Every feature entering the multiplicity path is invariant to an arbitrary per-frame common gain | `osd/features.py` |
| 2. Architecture | `p(2+ spk)` is computed from the invariant trunk only; loudness reaches the VAD factor alone | `osd/model.py` |
| 3. Data | Loudness-flattened and anti-correlated mixtures, broad independent SIR, per-source RIRs, class-independent post-mix loudness, matched clipping | `osd/simulate.py` |
| 4. Objective | PIT speaker-activity head, gain-consistency KL, gradient-reversed loudness probe | `osd/losses.py` |
| 5. Verification | Energy-only baseline, gain sweep, RMS-matched and RMS-stratified metrics, SIR sweep, representation probe, level-policy stress set | `osd/diagnostics.py` |

## 4. Feature front-end: why the gain cancels

Let the microphones be scaled by a gain that is constant within an analysis frame,
`x_c[n] -> g_t x_c[n]`. Then `X_c(t, f) -> g_t X_c(t, f)` and:

| Feature | Definition | Effect of `g_t` |
| --- | --- | --- |
| `shape` | `log|X_c| - mean_f log|X_c|` | `log g_t` is constant over `f` and cancels **exactly** |
| `delta` | `shape(t) - shape(t-1)` | already gain free |
| `ild` | `log|X_i| - log|X_j|` | common `g_t` cancels **exactly** |
| `ipd` | `cos/sin arg(X_i X_j*)` | gain does not touch phase |
| `msc` | `|<X_i X_j*>|^2 / (<|X_i|^2><|X_j|^2>)` | ratio of second moments; exact when `g` is constant over the 80 ms coherence window |
| `gcc` | `irfft(X_i X_j* / |X_i X_j*|)` | normalised cross-spectrum; **exact** |
| `level` | `mean_f log|X_ref|` minus its 2 s running mean | **changes on purpose**; VAD branch only |

Implementation detail that makes this exact rather than approximate: each frame is
first divided by its own mean magnitude across channels and frequency. That scale
is gain-equivariant, so dividing by it removes `g_t` without any absolute epsilon
floor spoiling the algebra, and the retained `log scale` becomes the loudness
feature. `tests/test_features.py` asserts invariance to `1e-9` in float64 for
global gains between -60 and +60 dB, and to `1e-8` for arbitrary per-frame gain
envelopes of +/-20 dB.

What is *not* removed, and should not be: the shape of the spectrum, harmonic
structure, spectral-valley filling by a second voice, inter-channel time and level
*differences*, coherence loss from two spatially separated sources, and multiple
peaks in GCC-PHAT. Those are the cues we want the model to learn.

## 5. Architecture

```mermaid
flowchart TB
    wav["multi-channel waveform [B, C, L] @ 16 kHz"] --> feat["OSDFeatures<br/>causal STFT 512/160, no lookahead"]
    feat --> tf["invariant TF features [B, T, F, D_tf]"]
    feat --> gcc["GCC-PHAT [B, T, D_frame]"]
    feat --> lvl["loudness [B, T, 2]"]
    tf --> mel["mel band merge F=257 to 64 bands"]
    mel --> proj["LayerNorm + Linear to H"]
    proj --> tfb["N x TFBlock<br/>freq conv + full-band linear + causal time conv"]
    tfb --> pool["attentive pooling over frequency"]
    gcc --> pool
    pool --> conf["M x causal Conformer<br/>windowed causal MHSA + causal conv"]
    conf --> mult["multiplicity head<br/>p(2+ | speech)"]
    conf --> spkh["PIT speaker-activity head"]
    conf --> adv["loudness probe (gradient reversal)"]
    conf --> vad["VAD head p(speech)"]
    lvl --> vad
    mult --> post["factorised posterior<br/>silence / 1 spk / 2+ spk"]
    vad --> post
```

**Factorised posterior.** Instead of a 3-way softmax over one representation:

```
p(silence) = 1 - p_speech
p(1 spk)   = p_speech * (1 - p_mult)
p(2+ spk)  = p_speech * p_mult
```

`p_mult` is a function of the invariant trunk only. Loudness genuinely helps the
speech/non-speech decision, so the VAD factor gets it; the overlap factor cannot
see it at all. This is the structural difference from a conventional OSD head, and
it is what turns "please do not use energy" into "cannot use energy".
`tests/test_model.py::test_multiplicity_head_ignores_loudness` asserts that
`logit_mult` is unchanged by +/-30 dB of gain.

**Blocks.** `TFBlock` follows the cross-band/narrow-band split that CrossNet and
TF-GridNet use, made causal: a frequency convolution and a full-band linear mixer
(both operate *inside* one frame, so they cannot leak time), then a causal
depthwise temporal convolution with dilations `1, 2, 4, 8`. The frame-level trunk
is a macaron Conformer with **windowed** causal attention (default 200 frames = 2 s
per block) and causal depthwise convolutions. Nothing normalises over the time
axis - a `GroupNorm`/`BatchNorm` over `T` would silently destroy both causality and
streaming equivalence.

**Default sizes.** 6-mic config: 1.77 M parameters, 64 mel bands, `H=48`, 4 TF
blocks, 4 Conformer blocks at `d=128`, 913 frames (~9 s) of usable left context.
The CPU config is 0.22 M parameters.

**Latency budget.**

| Contribution | Default | Note |
| --- | --- | --- |
| Analysis window | 32 ms | `n_fft=512` at 16 kHz, `center=False` |
| Label delay (lookahead) | 0 ms | `model.label_delay_frames`; each frame buys 10 ms of lookahead |
| Chunk buffering | deployment choice | `StreamingOSD(chunk_frames=32)` = 320 ms |

The lookahead trick is worth highlighting: instead of a right-context buffer, the
strictly causal network is trained to predict the label of frame `t - delay` at
step `t` (`osd/losses.py::align_delay`). You get lookahead for accuracy without any
change to the caching logic. Start at 0, try 5-10 frames if overlap onsets are the
dominant error.

**Streaming.** Every stateful component carries an explicit cache: STFT sample
buffer, coherence and loudness moving-average windows, one-frame delta buffer,
per-block temporal-convolution ring buffers, and per-block attention K/V caches.
`tests/test_model.py::test_streaming_matches_offline` requires the chunked and the
offline posteriors to agree to `1e-4`, so a regression in cache handling fails CI
rather than degrading production silently.

## 6. Training strategy

### 6.1 Data engine (`osd/simulate.py`)

Per session: sample a room, one position and one RIR **per speaker** in that room,
a turn-taking script (turns, pauses, negative gaps for overlap, backchannels),
independent per-source SIR, diffuse noise after room rendering, then a level policy
and a class-independent post-mix loudness target.

The level policies are the core of the recipe. `flatten_level` divides the mixture
by its own smoothed short-time RMS envelope using a **single gain shared by all
microphones**, so spatial cues, per-frame spectral shape and coherence are
untouched while the loudness cue disappears:

| Policy | Effect | Default share |
| --- | --- | --- |
| `natural` | physical levels; overlap is ~3 dB louder | 40% |
| `flat` | overlap and single-speaker regions equally loud | 40% |
| `anticorrelated` | overlap is 6 dB **quieter** than single speech | 20% |

The anti-correlated set is the trap: a model that follows energy is actively wrong
on it, so it doubles as the stress set used for checkpoint promotion.
`tests/test_simulation.py` asserts the three policies really do produce
`overlap - single` loudness deltas that are positive, near zero and negative.

Other controls, all label independent: SIR from -15 to +15 dB with extra mass near
0 dB (quiet interferers are where recall collapses in the field), SNR 0-25 dB,
post-mix RMS target drawn from -30 to -14 dBFS, headroom management plus a limiter
applied with a fixed probability regardless of class, and same-speaker mixtures
(one voice, two positions, 5%) as hard positives. Rooms, noise files and speakers
are disjoint across splits by construction (`RIRBank` derives room parameters from a
split-specific seed sequence).

### 6.2 Objective

```
loss = 1.0 * CE(3-class, class-weighted [1, 1, 3], boundary-ramped targets)
     + 0.3 * PIT-BCE(2 speaker-activity streams)
     + 1.0 * symmetric-KL(posterior(x), posterior(gain * x))
     + 0.1 * MSE(gradient-reversed loudness probe)
```

The last two terms are instruments as much as objectives. With the invariant
front-end the consistency term sits at ~0 and the probe R^2 near 0; if either
starts to move, loudness has found a way back in and CI/logs show it immediately.
Boundary ramping (`soften_class_targets`, 3 frames) stops the loss from being
dominated by 20 ms alignment jitter at overlap onsets.

### 6.3 Curriculum

| Stage | Epochs | What changes | Purpose |
| --- | --- | --- | --- |
| 1 | 12 | 90% flattened/anti-correlated, SIR -15..+15 dB, SNR 5-25 dB | make the shortcut useless while the model is most plastic |
| 2 | 18 | 40/40/20 policy mix, SNR 0-25 dB | restore realistic statistics and calibration |
| 3 | 10 | 60% natural, measured RIRs and real corpora | close the simulation gap |

Optimisation: AdamW, `lr 1e-3`, weight decay `1e-2`, 500 warmup steps then cosine,
gradient clipping 5.0, batch 8 with 2-step accumulation (long sequences; large
batches are the wrong trade here, and gradient accumulation is what the H20 notes
recommend), AMP on CUDA.

**Checkpoint selection** deliberately is not "best natural F1":

```python
score = 0.5 * F1_natural + 0.5 * min(F1_natural, F1_anticorrelated)
```

A model that wins by following energy scores well on `natural` and collapses on
`anticorrelated`, so it cannot be promoted.

### 6.4 Real data

Synthetic pretraining then real fine-tuning; do not ship a synthetic-only model.
Point `data.source_manifest` at `{speaker_id: [wav, ...]}`, `data.noise_manifest` at
a noise file list, and `real_rir_root` at measured `[C, L]` `.npy` RIRs. For
supervised fine-tuning on real meetings (AMI array channels, AliMeeting, CHiME-6,
DIHARD), rasterise per-speaker RTTMs with `osd.labels.build_labels` at the model's
frame rate, and keep a mask for unscorable regions. Two label-policy decisions have
to be made explicitly and written down: whether laughter/backchannels count as
speech, and how speech-like background (TV, babble) is labelled - MUSAN babble as
"noise" directly contradicts a "two audible speakers" target.

## 7. Verification: the audit suite

`python -m osd.train ...` writes `audit.json` and `audit.txt` at the end of
training; `osd.diagnostics.run_audit(model, dataset)` runs it standalone.

| Audit | What it answers | Healthy result |
| --- | --- | --- |
| `energy_only_baseline` | can logistic regression on RMS/peak/crest/ZCR/flatness predict overlap? (a property of the **data**) | AP close to the overlap prior; `ap_over_prior` < ~2 |
| `gain_sweep` | does the posterior move under -24..+24 dB? | `max_prob_deviation` ~ 1e-6 |
| `rms_stratified` | metrics per loudness decile and on a loudness-matched subset | matched F1 close to pooled F1 |
| `sir_sweep` | recall vs. interferer level, two speakers forced | graceful decay, not a cliff at 0 dB |
| `energy_probe` | linear probe from trunk to loudness | small and stable; see the caveat below |
| `level_policy` | natural vs. flat vs. anti-correlated | small spread; a collapse on anti-correlated means energy following |
| `clipping` | is clipping class-dependent in the data? | equal rates |

If `energy_only_baseline` is high, fix the simulator before touching the model. If
the gain sweep moves, something non-invariant crept into the multiplicity path. If
`sir_sweep` falls off a cliff below 0 dB, the SIR distribution needs more mass on
quiet interferers.

One caveat on `energy_probe`, because it is easy to over-read: loudness is
*correlated* with legitimate spectral content (loud frames tend to be voiced and
harmonic, quiet frames noise-like), so a trunk that never sees absolute level can
still predict it to R^2 ~ 0.3 purely from spectral shape. That is not the shortcut.
The clean test is the gain sweep, which holds the content fixed and changes only the
level - it must stay flat. Use the probe to watch for *sudden increases* across
training, not as a pass/fail threshold.

## 8. What the plumbing actually produces (synthetic sanity run)

`configs/osd_4ch_cpu_small.yaml`, 0.22 M parameters, 512 simulated 4 s sessions,
6 epochs, ~80 s per epoch on 4 CPU threads. These numbers exist to show the
pipeline learns and that the anti-shortcut properties hold - **not** as accuracy
claims; the sources are synthetic and the model is tiny.

| Epoch | AP (natural) | F1 (natural) | F1 (flat) | F1 (anti-correlated) |
| --- | --- | --- | --- | --- |
| 0 | 0.219 | 0.327 | 0.311 | 0.288 |
| 2 | 0.328 | 0.415 | 0.406 | 0.365 |
| 5 | 0.415 | 0.463 | 0.465 | 0.442 |

Overlap prior is 0.135, so average precision improves from 1.6x to 3.1x chance.
The audit on the final checkpoint:

| Audit | Result | Reading |
| --- | --- | --- |
| gain sweep -24..+24 dB | max posterior deviation `3.2e-4` | the invariance holds end to end; the residual is float32 FFT rounding |
| level policy F1 | natural 0.435, flat 0.453, anti-correlated 0.417 | flat across policies - the model is not following energy |
| loudness-matched subset | AP 0.767 at prior 0.50, F1 0.55 | it discriminates overlap on a subset where loudness is uninformative |
| SIR sweep (recall) | 0.21 at -20 dB, 0.53 at 0 dB, 0.55 at +6 dB | graceful decay for quiet interferers, no cliff |
| energy-only baseline | AP 0.286 vs prior 0.136 (2.1x) | the *natural* portion of the data still leaks some loudness, as physics dictates; that is why the flat/anti-correlated policies exist |
| gain-consistency loss | ~1e-3 throughout training | the guard term stays at zero as designed |
| clipping rate | 0.0 for both classes | no clipping artefact correlated with the label |

The training log also shows the loudness probe R^2 settling around 0.25-0.44,
which is the "legitimate correlation" case discussed above rather than a leak - the
gain sweep and the level-policy spread are the discriminating tests, and both are
clean.

Throughput note: on this container (4 CPU threads, no GPU) the 6-channel default
config runs offline at roughly 1.3x real time and chunked streaming at about 4.7x
real time, i.e. **CPU-only streaming needs the smaller config** (fewer bands, 3
blocks, `dim_temporal` 96) or a GPU. No GPU was available here, so no GPU
throughput is claimed.

## 9. Reported metrics

Duration-weighted precision, recall and F1 for the overlap class; PR-AUC (average
precision); overlap detection error `(missed + false) / reference overlap`; false
overlap seconds per hour; recall at a fixed precision (the operating point that
matters when overlap triggers separation); adaptive-bin ECE and a fitted
temperature; per-class confusion. All of it stratified by SIR, SNR, RT60, loudness
and speaker count. Accuracy is not reported: overlap is under 15% of frames, so
"never fire" already looks like 85%.

## 10. Optional upgrades, in order of expected value

1. **Real-data fine-tuning** - the largest single gain, and required before trusting
   any number here.
2. **Frame-level speaker embeddings** (CAM++/ECAPA) fused into the trunk with
   cross-attention, following [Sun et al. 2025](https://www.isca-archive.org/interspeech_2025/sun25i_interspeech.pdf).
   Embeddings are level-normalised, so they do not reintroduce the shortcut.
3. **WavLM branch** on the reference channel, layer-weighted, projected into the
   frame trunk. Its pretraining explicitly mixes secondary speakers
   ([WavLM](https://arxiv.org/pdf/2110.13900)), which is exactly our task; the cost
   is a much larger streaming footprint.
4. **`max_speakers = 3`** to distinguish 2 from 3+ speakers - already supported by
   the ordinal multiplicity head.
5. **Joint training with the separation/TSE branch**, sharing the STFT front-end.

## 11. Integration with the rest of the repository

The detector emits, per 10 ms frame, `p(silence)`, `p(1 speaker)`, `p(2+ speakers)`
plus the two auxiliary speaker-activity streams. Useful consumers:

- **Streaming TSE gating** (`X-TF-GridNet/.../streaming_decoder.py`): run the
  detector on the same chunk grid; in single-speaker regions the extraction network
  can be bypassed or run in a cheap mode, which is where most of the compute saving
  is.
- **Separation routing** (`CrossNet/Trainer.py`): drive an overlap-aware loss or a
  post-processing decision about how many streams to emit.
- **Diarization/ASR downstream**: overlap regions are where segmentation and
  transcription errors concentrate; the events from `HysteresisDecoder` are a
  ready-made input for overlap-aware assignment.

Note the sample-rate difference: the existing TSE/separation configs run at 8 kHz
(`n_fft=128`, `hop=64`), this detector at 16 kHz with a 10 ms hop. To share a front
end, set `sim.sample_rate: 8000`, `model.n_fft: 256`, `model.hop_length: 64` and
reduce `gcc_max_lag` proportionally (lags scale with `fs`); the invariance
properties do not depend on the sample rate.

## 12. Usage

```bash
pip install torch numpy scipy pyyaml soundfile        # einops is not required here

cd OverlapDetection

# full 6-channel recipe (synthetic sources unless manifests are configured)
python -m osd.train --config configs/osd_6ch_streaming.yaml --out runs/osd6

# small CPU sanity run, ~10 minutes, useful to check the plumbing end to end
python -m osd.train --config configs/osd_4ch_cpu_small.yaml --out runs/cpu_small --device cpu

# tests: invariance, causality, streaming equivalence, simulator statistics
python -m pytest tests -q
```

Streaming inference:

```python
import torch
from osd import StreamingOSDNet, OSDNetConfig
from osd.streaming import StreamingOSD, HysteresisDecoder

ckpt = torch.load("runs/osd6/best.pt", map_location="cpu")
model = StreamingOSDNet(OSDNetConfig(**ckpt["model_cfg"]))
model.load_state_dict(ckpt["model"])

runner = StreamingOSD(model, chunk_frames=32)       # 320 ms chunks
decoder = HysteresisDecoder(onset=0.6, offset=0.4)  # tune on held-out real audio
for chunk in microphone_stream:                     # [1, C, 32*160] float32
    out = runner.step(chunk)
    p_overlap = out.overlap_prob()[0]               # [frames]
    events = decoder.push(p_overlap)
print(f"algorithmic latency: {runner.latency_ms:.0f} ms")
```

## 13. Limitations, stated plainly

- The bundled sources are **synthetic voice-like signals**, and the RIRs come from a
  self-contained image-source model. They exercise every code path and make the
  anti-shortcut properties testable, but numbers obtained on them say nothing about
  AMI or CHiME-6 performance. Real corpora and measured RIRs must be plugged in
  before any claim about accuracy.
- Coherence (`msc`) is invariant to gains constant over its 80 ms window, not to
  arbitrary intra-window modulation. It is the only feature with that caveat; set
  `use_msc: false` if you want the invariance to be unconditional.
- Spatial cues degenerate when speakers are co-located, when the array geometry at
  test time differs from training, or when channels are lost. Keep a single-channel
  fallback (`n_mics: 1` disables the pair features automatically since there are no
  pairs) and train it alongside.
- Removing loudness from the multiplicity path is a deliberate trade: a real
  quiet-but-overlapped frame and a loud single-speaker frame become harder to
  separate on level alone, which is the point, but it means spectral and spatial
  evidence must carry the decision. If a deployment genuinely needs level (e.g.
  single distant microphone, no spatial information), `model.level_mode` and the
  head wiring are where to relax it - and then the audits become mandatory rather
  than advisory.
- The label policy for laughter, backchannels and speech-like background is a
  product decision, not a modelling one. Decide it, write it down, and keep the
  simulator and the real-data labels consistent with each other.
