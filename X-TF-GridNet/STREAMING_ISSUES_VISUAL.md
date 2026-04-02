# Streaming Quality Issues - Visual Summary

## 🔴 The 10 Suspicious Points Causing Audio Artifacts

### Critical Issues (Cause 'kada' sounds & poor separation)

#### 1️⃣ PHASE RECONSTRUCTION MISMATCH (Most Critical)
```
WRONG APPROACH:                    CORRECT APPROACH:
─────────────────                  ───────────────

Input → Est Mag/Phase         Input → Est Real/Imag
from network output               (network output format)
         ↓                               ↓
Use estimated phase           Use input phase + network magnitude
         ↓                               ↓
Reconstructed STFT            Correct STFT
(WRONG PHASE!)                (Correct phase)
         ↓                               ↓
Audio artifacts               Clear audio
```

**Location**: `streaming_decoder.py:195-205`  
**Fix**: Use original input phase, not phase computed from network output

---

#### 2️⃣ MISSING INPUT PHASE PRESERVATION
```
What should happen:
───────────────────
Phase_input = extract_phase(STFT_input)  ← SAVE THIS
Mag_input = extract_magnitude(STFT_input)
        ↓
Network modifies magnitude only
        ↓
Mag_output = network(Mag_input)
        ↓
Reconstruct using: Phase_input + Mag_output ← USE SAVED PHASE
```

**Location**: `streaming_decoder.py:175-187`  
**Fix**: Save input phase before network processing

---

#### 3️⃣ RECOMPUTING PHASE FROM NETWORK OUTPUT
```
Current code flow:        Why it's wrong:
──────────────           ──────────────

Network out: [2,T,F]     These 2 channels are real/imag in
(Real, Imag)             ORIGINAL SPACE
    ↓
Compute Phase            Computing phase loses the original phase
from (Real, Imag)        information that network preserved!
    ↓
Use computed phase       This is NOT what the network processed
for reconstruction
    ↓
❌ ARTIFACTS
```

**Location**: `streaming_decoder.py:199-205`  
**Fix**: Don't recompute phase, use it directly from input

---

#### 4️⃣ WRONG OUTPUT FORMAT ASSUMPTION
```
Assumed (WRONG):          Actual (CORRECT):
────────────────          ──────────────────
"Network outputs          "Network outputs
 magnitude & phase        Real & Imaginary
 separately"              components"
      ↓                         ↓
Extract both          Can convert directly to complex
      ↓                         ↓
Reconstruct          Use for iSTFT
      ↓
❌ Fundamental error
```

**Location**: `streaming_decoder.py:180-205`  
**Fix**: Understand the actual network output format

---

#### 5️⃣ FRAME-BY-FRAME iSTFT (Fundamentally Wrong)
```
Current approach (WRONG):          Correct approach:
──────────────────────          ──────────────────

Frame 1 → iSTFT → audio_1       Accumulate frames 1,2,3,4
  ↓      ❌ Artifact!          (Multiple frames)
Frame 2 → iSTFT → audio_2              ↓
  ↓                             All together → iSTFT
Frame 3 → iSTFT → audio_3              ↓
...                             ✅ Correct audio

Problem: iSTFT(single frame) undefined!
         Each frame creates boundary artifacts
         Overlap-add can't fix this properly
```

**Location**: `streaming_decoder.py:207-215`  
**Fix**: Accumulate multiple frames before iSTFT

---

#### 6️⃣ DOUBLE MAGNITUDE SCALING
```
Current (WRONG):                Correct:
────────────────               ────────

Input:  mag = ||STFT||^beta     Input:  mag = ||STFT||^beta
        (scale down for net)           (scale down for net)
          ↓                              ↓
Output: mag = ||out||^beta      Output: use mag directly
        (applying beta again!)           from ||real^2+imag^2||
          ↓                              ↓
        ❌ Distorted                   ✅ Correct magnitude
        magnitude
```

**Location**: `streaming_decoder.py:195-205`  
**Fix**: Don't apply beta to output magnitude

---

### Secondary Issues (Causes boundary artifacts & degradation)

#### 7️⃣ WRONG BOUNDARY PADDING
```
Current: Pad start with ZEROS      Better: Pad with edge values
         [0, 0, 0, real_audio]             [a, a, a, real_audio]
                  ↓                                 ↓
         Discontinuity             Smooth transition
         at boundary               at boundary
         ❌ Edge artifact          ✅ Natural
```

**Location**: `streaming_utils.py:60-78`  
**Impact**: First frames have edge artifacts

---

#### 8️⃣ MISSING WINDOW NORMALIZATION
```
Hann Window overlap (50%):

Frame 1:  |---HANN---|
          └─overlap─┘
Frame 2:           |---HANN---|

Simple addition:   1.0 + 1.0 = 2.0 ❌ Amplitude spike!

Correct:           0.75 + 0.25 = 1.0 ✅ Proper blend

Current code doesn't normalize!
```

**Location**: `streaming_utils.py:147-178`  
**Impact**: Amplitude fluctuations at overlaps

---

#### 9️⃣ INSUFFICIENT TEMPORAL CONTEXT
```
Original training:     Streaming inference:
─────────────────      ───────────────────

Full sequence         Single frame
[T=100 frames]  ←→   [T=1 frame]
                      ❌ Network sees different context
Network trained on    Even with causal attention:
full temporal context Limited context → worse separation
```

**Location**: `streaming_decoder.py:207-215` and overall design  
**Impact**: Speaker separation quality drops

---

#### 🔟 STFT BUFFER FRAME COUNT ERROR
```
With center padding:

Frames = (len - win) / hop + 1

But with initial padding:
Should account for: (len - win + padding) / hop + 1

Current code calculates wrong frame count
causing frame misalignment
```

**Location**: `streaming_utils.py:82-93`  
**Impact**: Subtle frame boundary shifts

---

## 📊 Comparison Table

| Issue | Type | Severity | Effect | Location |
|-------|------|----------|--------|----------|
| #1 Phase mismatch | Phase | CRITICAL | 'kada' artifacts | line 195-205 |
| #2 Missing input phase | Phase | CRITICAL | Poor separation | line 175-187 |
| #3 Phase recomputation | Phase | CRITICAL | Wrong reconstruction | line 199-205 |
| #4 Format assumption | Architecture | CRITICAL | Fundamental error | line 180-205 |
| #5 Frame-by-frame iSTFT | Algorithm | CRITICAL | Audio artifacts | line 207-215 |
| #6 Double scaling | Magnitude | CRITICAL | Distorted output | line 195-205 |
| #7 Wrong padding | Boundary | MAJOR | Edge artifacts | 60-78 |
| #8 No window norm | Overlap-add | MAJOR | Amplitude spikes | 147-178 |
| #9 Low context | Temporal | MAJOR | Poor separation | Overall |
| #10 Buffer frame count | STFT | MINOR | Frame misalign | 82-93 |

---

## 🎯 Fix Priority Order

```
PHASE FIXES (Fix first - determines correct output):
├─ #2 Save input phase        (Must do)
├─ #1 Use correct phase       (Must do)
├─ #3 Don't recompute phase   (Must do)
└─ #4 Understand format       (Must do)

ALGORITHM FIXES (Fix second - enables correct processing):
├─ #5 Multi-frame iSTFT       (Must do)
├─ #6 Remove double scaling   (Must do)
└─ #9 Add time context        (Should do)

OPTIMIZATION FIXES (Fix third - improves quality):
├─ #8 Window normalization    (Should do)
├─ #7 Better padding          (Nice to do)
└─ #10 Buffer frame count     (Nice to do)
```

---

## 🔧 Before and After Code Snippets

### ❌ Current (Broken)
```python
# Extract phase from output (WRONG!)
est_mag, est_phase = compute_stft_magnitude_phase(
    torch.view_as_complex(est_stft),
    beta=self.beta
)
est_stft_complex = torch.view_as_complex(
    reconstruct_stft_complex(est_mag, est_phase, beta=self.beta)  # Wrong!
)

# Process frame-by-frame (WRONG!)
for t in range(est_stft_complex.shape[2]):
    frame = est_stft_complex[:, :, t:t+1]
    audio_frame = self.istft_processor.process_frame(frame)  # iSTFT on 1 frame!
```

### ✅ Should Be (Fixed)
```python
# Use INPUT phase, not output phase
# stft_complex and original_phase should be saved from input

est_stft_complex = torch.view_as_complex(est_stft)  # Already correct!

# Process multiple frames together
audio_output = torch.istft(
    est_stft_complex,  # All frames together
    n_fft=self.n_fft,
    hop_length=self.hop_length,
    win_length=self.win_length,
    window=self.window
)
# Then apply overlap-add with proper window compensation
```

---

## 🧠 Key Insights

1. **Phase is Sacred** - The network learns to preserve and work with the input phase. Modifying it breaks everything.

2. **Real/Imag are Pre-phased** - The network output [B,2,T,F] already encodes the correct phase information. Don't throw it away by recomputing.

3. **iSTFT Needs Context** - You can't reliably iSTFT a single STFT frame. It needs neighboring frames for proper reconstruction.

4. **Magnitude is Modified, Phase Preserved** - Network typically reduces magnitude (suppresses noise) but keeps phase for speaker identification.

5. **Overlap-Add is Tricky** - Simply adding overlapping regions doesn't work. Need proper window function compensation.

---

## 💡 Root Cause Summary

The 'kada' artifacts and poor separation are caused by:

1. **Primary**: Using WRONG PHASE (from network output instead of input) → destroys speaker information
2. **Secondary**: Processing iSTFT frame-by-frame → creates artifacts at every frame boundary  
3. **Tertiary**: Double magnitude scaling → distorts loudness

All three must be fixed together for quality restoration.

---

## ✅ After-Fix Expected Results

Once all fixes applied:

- ✅ No more 'kada' voice artifacts
- ✅ Speaker separation quality matches batch mode  
- ✅ Smooth audio at all chunk boundaries
- ✅ Correct phase continuity across frames
- ✅ Proper magnitude reconstruction
- ✅ Seamless audio streaming

---

## 📖 See Also

For detailed fixes and code corrections, see:
- [STREAMING_ISSUES_ANALYSIS.md](STREAMING_ISSUES_ANALYSIS.md) - Detailed technical analysis
- [streaming_decoder.py](nnet/streaming_decoder.py) - Code to modify
- [streaming_utils.py](nnet/streaming_utils.py) - Utility functions to fix
