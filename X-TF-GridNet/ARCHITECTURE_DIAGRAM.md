# X-TF-GridNet Streaming Architecture

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                      X-TF-GridNet Streaming                         │
│                    (Real-Time Audio Processing)                     │
└─────────────────────────────────────────────────────────────────────┘

                           INPUT AUDIO STREAM
                                  │
                                  ▼
                          ┌───────────────┐
                          │ StreamingSTFT │ (Frame-by-frame)
                          └───────┬───────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  STFT Frames (B, F, T, 2)│
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │ Magnitude & Phase Convert  │
                    └─────────────┬──────────────┘
                                  │
                ┌─────────────────▼──────────────────┐
                │  Network Input (B, 2, T, F)       │
                └─────────────────┬──────────────────┘
                                  │
        ┌─────────────────────────▼─────────────────────────┐
        │         pTFGridNet (Streaming Mode)              │
        │                                                   │
        │  ┌──────────────┐    ┌──────────────┐            │
        │  │   Conv2d     │───▶│  Conv2d Out  │            │
        │  └──────────────┘    └──────────────┘            │
        │         │                                         │
        │  ┌──────▼──────┐                                  │
        │  │ AuxEncoder  │  (Cached after init)            │
        │  └──────┬──────┘                                  │
        │         │                                         │
        │  ┌──────▼──────────────────────────┐             │
        │  │  For each layer (n_layers):     │             │
        │  │  ┌──────────────────────────┐   │             │
        │  │  │  FusionModule            │   │             │
        │  │  │  (Speaker × Mix fusion)  │   │             │
        │  │  └──────────┬───────────────┘   │             │
        │  │             │                    │             │
        │  │  ┌──────────▼────────────────┐  │             │
        │  │  │  GridNetBlock (streaming) │  │             │
        │  │  │  ┌─────────────────────┐  │  │             │
        │  │  │  │ IntraFrame FullBand│  │  │             │
        │  │  │  │ (LSTM + cache)      │  │  │             │
        │  │  │  └──────────┬──────────┘  │  │             │
        │  │  │             │              │  │             │
        │  │  │  ┌──────────▼──────────┐  │  │             │
        │  │  │  │ SubBand Temporal   │  │  │             │
        │  │  │  │ (LSTM + cache)      │  │  │             │
        │  │  │  └──────────┬──────────┘  │  │             │
        │  │  │             │              │  │             │
        │  │  │  ┌──────────▼──────────┐  │  │             │
        │  │  │  │ Causal Attention    │  │  │             │
        │  │  │  │ (KV cache + mask)   │  │  │             │
        │  │  │  └──────────┬──────────┘  │  │             │
        │  │  │             │              │  │             │
        │  │  │  └──────────▼──────────┐  │  │             │
        │  │  │    Output Projection   │  │  │             │
        │  │  │  └─────────────────────┘  │  │             │
        │  │  └──────────┬───────────────┘  │             │
        │  │             │                    │             │
        │  └─────────────▼────────────────────┘             │
        │         │                                         │
        │  ┌──────▼──────┐                                  │
        │  │  DeConv2d   │  (Output projection)            │
        │  └──────┬──────┘                                  │
        │         │                                         │
        └─────────┼─────────────────────────────────────────┘
                  │
        ┌─────────▼──────────────┐
        │ Network Output (STFT)  │ (B, 2, T, F)
        └─────────┬──────────────┘
                  │
        ┌─────────▼──────────────┐
        │ Magnitude & Phase Rec. │
        └─────────┬──────────────┘
                  │
            ┌─────▼──────┐
            │ Complex STFT│
            └─────┬──────┘
                  │
         ┌────────▼────────┐
         │ StreamingISTFT  │
         │ (Overlap-Add)   │
         └────────┬────────┘
                  │
              OUTPUT AUDIO
              (Per chunk)
```

## Data Flow: Single Chunk Processing

```
Audio Chunk [B, L]
     │
     ▼
StreamingSTFT
     │
     ├─ Padding with previous buffer
     ├─ STFT computation
     ├─ Extract frames
     └─ Save remainder for next chunk
     │
     ▼
STFT Frames [B, F, T, 2]
     │
     ▼
Magnitude/Phase Extraction
     │
     ├─ magnitude = ||stft|| ^ beta
     └─ phase = atan2(imag, real)
     │
     ▼
Network Input [B, 2, T, F]
     │
     ├─ Real part: magnitude * cos(phase)
     └─ Imag part: magnitude * sin(phase)
     │
     ▼
pTFGridNet.step()
     │
     ├─ Conv2d(mix) → features
     ├─ [cached] AuxEncoder(speaker)
     │
     └─ For each layer:
        ├─ FusionModule(speaker, features)
        ├─ GridNetBlock:
        │  ├─ IntraFrame RNN [hidden state cached]
        │  ├─ SubBand RNN [hidden state cached]
        │  └─ Causal Attention [KV cached]
        └─ Store updated caches
     │
     ▼
Enhanced STFT [B, 2, T, F]
     │
     ▼
Magnitude/Phase Extraction
     │
     ├─ magnitude = ||enhanced|| ^ (1/beta)
     └─ phase = atan2(imag, real)
     │
     ▼
Reconstruct Complex
     │
     ├─ real = magnitude * cos(phase)
     └─ imag = magnitude * sin(phase)
     │
     ▼
Complex STFT [B, F, T]
     │
     ▼
StreamingISTFT (frame by frame)
     │
     ├─ iSTFT for each time frame
     ├─ Overlap with previous buffer
     ├─ Window blending
     └─ Extract non-overlapping output
     │
     ▼
Output Audio [B, hop_length]
```

## State Management

```
┌──────────────────────────────────────────────────────┐
│              Streaming State Management              │
└──────────────────────────────────────────────────────┘

Before Stream Starts:
  initialize()
    └─ Reset STFT buffer
    └─ Reset iSTFT overlap buffer
    └─ Init network caches
    └─ Load speaker embedding (optional)

During Processing:
  For each chunk:
    1. process_chunk(audio)
    2. StreamingSTFT maintains:
       └─ Previous frame remainder buffer
    3. Network processes with:
       ├─ LSTM hidden states [batch, n_layers, hidden_size]
       ├─ Attention K cache [batch, n_heads, seq_len, key_dim]
       └─ Attention V cache [batch, n_heads, seq_len, val_dim]
    4. StreamingISTFT maintains:
       └─ Overlap buffer [batch, win_length]

After Stream Ends:
  flush()
    └─ Process silence to drain STFT buffer
    └─ Output remaining samples from iSTFT

Between Utterances:
  reset()
    └─ Clear all buffers and caches
    └─ Ready for new stream
```

## Cache Hierarchy

```
┌─────────────────────────────────────────┐
│        Cache Management System           │
└─────────────────────────────────────────┘

Layer Cache Structure:
  layer_caches = [cache_0, cache_1, ..., cache_n]
  
  Each cache_i contains:
    {
      'intra_h': (h, c),           # LSTM hidden state
      'inter_h': (h, c),           # LSTM hidden state
      'attn_Ks': [K_head_0, ...,   # Attention K for each head
      'attn_Vs': [V_head_0, ...    # Attention V for each head
    }

Size Control:
  Original frame: K [batch, seq_len, key_dim]
  After trim: K [batch, min(seq_len, max_cache_len), key_dim]
  
  Memory Impact:
    Full cache: O(batch × seq_len × key_dim)
    Trimmed: O(batch × max_cache_len × key_dim)
```

## Attention Masking Pattern

```
Causal Attention Matrix (allowing only backward information)

Query (current):    Q₀  Q₁  Q₂  Q₃  (current frame queries)
                     │   │   │   │
Key history:    K₋₂ K₋₁ K₀  K₁  K₂  (past + current keys)

Attention:
  Q₀: [✓  ✗  ✗  ✗  ✗]  (attend to K₋₂ only)
  Q₁: [✓  ✓  ✗  ✗  ✗]  (attend to K₋₂, K₋₁)
  Q₂: [✓  ✓  ✓  ✗  ✗]  (attend to K₋₂, K₋₁, K₀)
  Q₃: [✓  ✓  ✓  ✓  ✗]  (attend to past + current)

Legend:
  ✓ = Allowed (can attend)
  ✗ = Masked (cannot attend to future)

Masking Code:
  idx_q = arange(Tq).unsqueeze(1)        # [Tq, 1]
  idx_k = arange(Tk).unsqueeze(0)        # [1, Tk]
  allowed = idx_k <= (T_prev + idx_q)    # [Tq, Tk]
  attn_mat[~allowed] = -inf
```

## Overlap-Add Synthesis

```
Overlapping Time Windows:

Input frames:
  Frame 1: |---WINDOW1---|
           └─ 50% overlap ─┘
  Frame 2:                |---WINDOW2---|
           └─ 50% overlap ─┘
  Frame 3:                           |---WINDOW3---|

Output assembly:
  Overlap Buffer: [       |window_tail|]
  Current Frame:  [current_output    ]
  ─────────────────────────────────────
  Output:         [blended_output    |window_tail|]
                                      └─stored for next─┘

Blending:
  output = overlap_buffer + current_output
  
  Example (simple Hann window):
    overlap_buffer[0:100] = [0.5, 0.5, 0.5, ...]
    current_output[0:100] = [0.5, 0.5, 0.5, ...]
    result[0:100] = [1.0, 1.0, 1.0, ...]  ← properly normalized
```

## Component Integration Points

```
StreamingSTFT
  │
  ├─ Input: raw audio [B, L]
  └─ Output: STFT frames [B, F, T, 2]
              │
              ▼
        pTFGridNet
          │
          ├─ Conv2d, AuxEncoder
          ├─ Fusion + GridNetBlock (per layer)
          │  ├─ LSTM caches
          │  └─ Attention KV caches
          └─ DeConv2d
              │
              ▼
            Enhanced STFT [B, 2, T, F]
              │
              ▼
        StreamingISTFT
          │
          ├─ iSTFT per frame
          ├─ Overlap buffer management
          └─ Output: audio [B, hop_length]
```

## Quality Assurance Points

```
Streaming Quality Checkpoints:

1. STFT Processing
   ✓ Proper window (Hann)
   ✓ Correct hop/win size ratio
   ✓ Buffer management
   → Check: No phase discontinuities

2. Network Processing
   ✓ Causal masking applied
   ✓ Cache properly maintained
   ✓ Hidden states preserved
   → Check: No information leakage

3. Audio Reconstruction
   ✓ Overlap-add blending
   ✓ Window normalization
   ✓ Phase continuity
   → Check: No artifacts at boundaries

4. State Management
   ✓ Buffers cleared between utterances
   ✓ Cache sizes controlled
   ✓ Memory stable over time
   → Check: No memory leaks
```

---

## Summary

The streaming architecture maintains three key invariants:

1. **Causality**: No query can attend to keys from future frames
2. **Continuity**: Audio reconstruction is seamless across chunk boundaries
3. **Stability**: Memory usage bounded by cache limits and buffer sizes

This enables real-time processing while maintaining audio quality equivalent to batch processing.
