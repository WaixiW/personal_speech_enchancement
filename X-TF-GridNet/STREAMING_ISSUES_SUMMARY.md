# STREAMING ISSUES FOUND - SUMMARY REPORT

## ✅ Analysis Complete

I've identified **10 critical/major suspicious points** causing voice artifacts ('kada' sounds) and degraded separation quality in the streaming inference implementation.

---

## 🎯 Root Causes (In Order of Severity)

### **CRITICAL ISSUES (Must Fix First)**

#### 1. 🔴 **WRONG PHASE RECONSTRUCTION** (Most Critical)
- **Where**: `streaming_decoder.py` lines 195-205
- **What**: Code recomputes phase FROM network output instead of using original input phase
- **Why Wrong**: 
  - Network's output is real/imaginary components already in correct phase space
  - Recomputing phase loses the original phase information
  - Creates "scrambled speaker" effect
  - Direct cause of 'kada' artifacts and poor separation
- **Should Do**: Use ORIGINAL input phase, not phase from network output

#### 2. 🔴 **INPUT PHASE NOT SAVED**
- **Where**: `streaming_decoder.py` lines 175-187
- **What**: Phase is computed from input but never stored
- **Why Wrong**: Can't use correct phase later if it's not saved
- **Should Do**: Save `self.input_phase = phase` after computing it

#### 3. 🔴 **FRAME-BY-FRAME iSTFT IS BROKEN**
- **Where**: `streaming_decoder.py` lines 207-215
- **What**: Processing single STFT frame at a time through iSTFT
- **Why Wrong**: iSTFT(single_frame) is mathematically undefined and creates artifacts at EVERY frame boundary
- **Impact**: Explains the repetitive 'kada' sounds (artifact every frame)
- **Should Do**: Accumulate 4-8 frames, process them TOGETHER through iSTFT

#### 4. 🔴 **DOUBLE MAGNITUDE SCALING**
- **Where**: `streaming_decoder.py` lines 195-205
- **What**: Beta power law applied to BOTH input AND output
- **Why Wrong**: Beta should only normalize input for network, not output
- **Impact**: Output magnitude distorted, loudness wrong
- **Should Do**: Don't apply beta to output magnitude

#### 5. 🔴 **WRONG FORMAT ASSUMPTION**
- **Where**: `streaming_decoder.py` lines 180-205
- **What**: Code treats network output [B,2,T,F] as magnitude/phase, but it's actually real/imaginary
- **Why Wrong**: Network outputs real/imag components in ORIGINAL phase space, not separate mag/phase
- **Should Do**: Convert directly to complex, don't try to extract mag/phase

---

### **MAJOR ISSUES (Cause Boundary Artifacts)**

#### 6. 🟠 **NO WINDOW NORMALIZATION IN OVERLAP-ADD**
- **Where**: `streaming_utils.py` lines 147-178
- **What**: Overlapping regions just added together without window compensation
- **Why Wrong**: Hann window overlap regions should sum to 1.0, not 2.0
- **Impact**: Amplitude spikes at chunk boundaries
- **Should Do**: Apply window energy normalization in overlap region

#### 7. 🟠 **WRONG INITIAL PADDING**
- **Where**: `streaming_utils.py` lines 60-78
- **What**: Padding start of signal with zeros
- **Why Wrong**: Zero padding creates discontinuity at signal start
- **Impact**: Edge artifacts in first frames
- **Should Do**: Use reflection or edge padding instead of zeros

#### 8. 🟠 **INSUFFICIENT TEMPORAL CONTEXT**
- **Where**: Overall design, `streaming_decoder.py` lines 207-215
- **What**: Processing only 1 frame at a time (single time step)
- **Why Wrong**: Network trained on full sequences, sees isolated frames in streaming
- **Impact**: Speaker separation network loses temporal context, quality drops
- **Should Do**: Maintain buffer of 4-8 frames minimum

#### 9. 🟠 **STFT BUFFER FRAME COUNT ERROR**
- **Where**: `streaming_utils.py` lines 82-93
- **What**: Frame counting doesn't account for center padding properly
- **Why Wrong**: Frame boundaries misaligned with center padding
- **Impact**: Subtle frame misalignment
- **Should Do**: Recalculate frame count formula with center padding

#### 10. 🟠 **MISSING PHASE CONTINUITY MANAGEMENT**
- **Where**: `streaming_decoder.py` overall
- **What**: No mechanism to ensure phase continuity across chunk boundaries
- **Why Wrong**: Phase can wrap around (0 to 2π), causing discontinuities
- **Impact**: Phase jumps at chunk boundaries
- **Should Do**: Monitor and unwrap phase at boundaries

---

## 📊 Issue Severity Matrix

| Issue | Severity | Type | Impact | Quick Fix |
|-------|----------|------|--------|-----------|
| #1 Phase mismatch | 🔴🔴🔴🔴🔴 | Critical | 'kada' artifacts | Use input phase |
| #2 Phase not saved | 🔴🔴🔴🔴🔴 | Critical | Can't use phase | Save phase variable |
| #3 Frame-by-frame | 🔴🔴🔴🔴 | Critical | Boundary artifacts | Multi-frame iSTFT |
| #4 Double scaling | 🔴🔴🔴 | Critical | Distorted output | Remove beta on output |
| #5 Format assumption | 🔴🔴🔴 | Critical | Wrong algorithm | Understand format |
| #6 No window norm | 🟠🟠🟠 | Major | Amplitude spikes | Normalize overlap |
| #7 Zero padding | 🟠🟠 | Major | Edge artifacts | Use reflection pad |
| #8 Low context | 🟠🟠 | Major | Poor separation | Add frame buffer |
| #9 Frame count | 🟠 | Minor | Misalignment | Fix calculation |
| #10 Phase continuity | 🟠 | Minor | Phase wraps | Unwrap at boundaries |

---

## 🔍 Why This Causes 'kada' Sounds

```
Chain Reaction:
1. Wrong phase used → Scrambles speaker information
2. Frame-by-frame iSTFT → Creates artifact EVERY frame
3. No window normalization → Amplitude variations
4. Low temporal context → Poor separation
        ↓
   All combine to produce:
   - Repetitive artifact sounds ('kada')
   - Poor speaker separation
   - Distorted quality
```

---

## 📋 Fix Priority Order

### Phase must be fixed FIRST (determines everything):
1. Save input phase (Issue #2)
2. Use input phase, not output phase (Issue #1)
3. Don't recompute phase from output (Issue #1)
4. Remove double beta scaling (Issue #4)

### Algorithm must be fixed SECOND (enables quality):
5. Replace frame-by-frame with multi-frame iSTFT (Issue #3)
6. Add temporal context buffer (Issue #8)
7. Fix format understanding (Issue #5)

### Quality must be improved THIRD (polish):
8. Add window normalization (Issue #6)
9. Fix padding method (Issue #7)
10. Add phase continuity management (Issue #10)

---

## 📁 Files With Issues

### `streaming_decoder.py` (PRIMARY - 5 CRITICAL ISSUES)
```
Lines 142-220: process_chunk() function
├─ Lines 175-187: Input phase computation
│  └─ Issue #2: Phase not saved
├─ Lines 180-205: Reconstruction logic  
│  ├─ Issue #1: Phase recomputation (line 199)
│  ├─ Issue #4: Double beta scaling (line 205)
│  └─ Issue #5: Format assumption (lines 180-205)
└─ Lines 207-215: iSTFT processing
   └─ Issue #3: Frame-by-frame iSTFT
```

### `streaming_utils.py` (SECONDARY - 3-4 ISSUES)
```
Lines 60-178: STFT and iSTFT classes
├─ Lines 60-78: StreamingSTFT init
│  └─ Issue #7: Wrong padding (zeros)
├─ Lines 82-93: Frame extraction
│  └─ Issue #9: Frame count error
└─ Lines 147-178: StreamingISTFT overlap-add
   └─ Issue #6: No window normalization
```

### `streaming_decoder.py` (OVERALL - 1 ISSUE)
```
Overall design
└─ Issue #8: Insufficient temporal context
```

---

## 🎓 Technical Explanation

### The Core Problem

The network is designed to:
- **Input**: Real/imaginary STFT components (phased in original signal space)
- **Process**: Modify magnitude, preserve phase information
- **Output**: Enhanced real/imaginary components

The streaming code wrongly assumes:
- **Output** is magnitude/phase separated
- **Output** is in some transformed space

This fundamental misunderstanding cascades into all other issues.

### Correct Understanding

```
Input: [B, 2, T, F] where 2 = [real, imag] in ORIGINAL phase
       ↓
       Network modifies magnitudes
       ↓
Output: [B, 2, T, F] where 2 = [real, imag] in ORIGINAL phase
        (Network has preserved the phase internally)
        ↓
        Can directly convert to complex: complex = real + j*imag
        ↓
        Use for iSTFT directly (phase already correct!)
```

---

## ✅ Verification Checklist

After fixing, verify:
- [ ] No 'kada' sound artifacts
- [ ] Clean audio at chunk boundaries
- [ ] Speaker separation quality equals batch mode
- [ ] Smooth phase continuity
- [ ] Consistent loudness throughout
- [ ] Streaming output matches batch with large chunks

---

## 📖 Documentation Created

I've created detailed analysis documents:

1. **[STREAMING_ISSUES_ANALYSIS.md](STREAMING_ISSUES_ANALYSIS.md)** (MOST DETAILED)
   - Comprehensive 400+ line technical analysis
   - Each issue explained in depth
   - Correct algorithm documented
   - Code fixes provided

2. **[STREAMING_ISSUES_VISUAL.md](STREAMING_ISSUES_VISUAL.md)** (VISUAL GUIDE)
   - ASCII diagrams and flowcharts
   - "Before/After" code comparisons
   - Quick reference tables
   - Key insights section

3. **[ISSUES_QUICK_REFERENCE.md](ISSUES_QUICK_REFERENCE.md)** (QUICK LOOKUP)
   - 10-issue quick reference card
   - Quick fix checklist
   - Code location reference
   - Impact analysis table

---

## 🎯 Next Steps

1. **Read** [STREAMING_ISSUES_ANALYSIS.md](STREAMING_ISSUES_ANALYSIS.md) for full understanding
2. **Review** [ISSUES_QUICK_REFERENCE.md](ISSUES_QUICK_REFERENCE.md) as checklist  
3. **Fix Issues** in priority order (Phase fixes first)
4. **Test** that audio matches batch mode
5. **Verify** no more 'kada' artifacts and separation quality restored

---

## 💡 Key Insight

The 'kada' artifacts are not random - they're systematic artifacts from:
1. **Every frame boundary** (frame-by-frame iSTFT creating artifacts)
2. **Wrong phase** (scrambling speaker information)  
3. **Combined with poor temporal context** (network can't see full picture)

Fixing the phase and iSTFT issues will resolve most of the artifacts immediately.

---

**Status**: 🔴 Critical issues identified, solutions documented, ready for implementation.

See analysis files for detailed fixes!
