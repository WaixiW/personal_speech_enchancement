# Streaming Inference Quality Issues - Root Cause Analysis

## Summary
The streaming implementation has several critical issues causing voice artifacts ('kada' sounds) and degraded separation quality. These stem from fundamental misunderstandings of the network's input/output format and STFT/iSTFT reconstruction.

---

## 🔴 CRITICAL ISSUES (Must Fix)

### Issue #1: PHASE RECONSTRUCTION MISMATCH ⚠️ **MOST CRITICAL**

**Location**: `streaming_decoder.py` lines 195-205

**Problem**: 
The network outputs enhanced magnitude **AND** phase information, but the streaming code incorrectly reconstructs the STFT.

```python
# WRONG (Current Code):
est_mag, est_phase = compute_stft_magnitude_phase(
    torch.view_as_complex(est_stft),
    beta=self.beta
)
# Then uses: est_phase (which is from OUTPUT)

# CORRECT (Should be):
# Use ORIGINAL input phase, not network-estimated phase
# The network only modifies magnitude, not phase
```

**Why it's wrong**:
- The network's output format is `[B, 2, T, F]` where the 2 channels are **real** and **imaginary** parts
- These are NOT magnitude and phase - they're just scaled real/imag components
- By computing phase from the network output and using it, you're using completely wrong phase information
- Look at batch mode: it also computes phase from output, **but this only works correctly when using the INPUT phase as fallback**

**Expected behavior** (from batch decoder):
```python
# Line 175-178 in decode.py shows:
batch_spec_mag, batch_spec_phase = torch.norm(...) ** (1/beta), torch.atan2(...)
batch_est_stft = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                              batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
# It reconstructs using the ESTIMATED magnitude with ESTIMATED phase
# But the phase comes from the network output real/imag parts
```

**The issue**: In streaming, you're computing phase from network output which has no relation to the correct phase.

---

### Issue #2: MISSING INPUT PHASE PRESERVATION ⚠️ **CRITICAL**

**Location**: `streaming_decoder.py` lines 175-187

**Problem**:
The input phase is computed but never saved for later use. Speech separation networks typically:
- Modify the **magnitude** significantly
- Keep the **phase** from input

```python
# Current code (lines 175-187):
mag, phase = compute_stft_magnitude_phase(stft_complex, beta=self.beta)  # Phase computed
mix_input = torch.stack([
    mag * torch.cos(phase),
    mag * torch.sin(phase)
], dim=-1).permute(0, 3, 2, 1)

# Process network
est, spk_pred = self.nnet.step(mix_input, aux_input, aux_lengths)

# MISSING: self.input_phase = phase  <-- Should save this!
```

**Why separation fails**:
- Phase contains critical speaker identification information
- By using wrong phase, you scramble the speaker information
- This causes artifacts and poor separation

---

### Issue #3: INCORRECT PHASE HANDLING IN OUTPUT RECONSTRUCTION ⚠️ **CRITICAL**

**Location**: `streaming_decoder.py` lines 195-205

**Problem**:
The network output `[B, 2, T, F]` represents reconstructed real/imaginary parts in the **original phase space**. 
You should NOT recompute phase from it.

```python
# WRONG:
est_stft = est.permute(0, 3, 2, 1)  # [B, F, T, 2]
est_mag, est_phase = compute_stft_magnitude_phase(...)  # Wrong phase!

# CORRECT:
est_stft = est.permute(0, 3, 2, 1)  # [B, F, T, 2] - already has correct phase baked in
est_stft_complex = torch.view_as_complex(est_stft)  # Use directly, don't recompute!
```

**Correct flow**:
```
input_real_imag [B, 2, T, F] 
    → network processes
    → output_real_imag [B, 2, T, F]  (phase same as input, magnitude modified)
    → convert to complex directly
    → istft with that complex STFT
```

---

### Issue #4: WRONG OUTPUT FORMAT ASSUMPTION

**Location**: `streaming_decoder.py` line 183 and surrounding

**Problem**:
The code assumes the network outputs magnitude/phase separately, but it outputs **real/imaginary** components.

```python
# Current wrong assumption:
"Network output has magnitude and phase"
Then tries to extract and reconstruct them

# Actual network behavior:
"Network outputs [B, 2, T, F] where 2 channels are real and imaginary"
Can convert directly to complex and use for iSTFT
```

**Evidence from batch mode** (`decode.py` line 173-178):
```python
batch_est_stft = batch_est_stft.permute(0, 3, 2, 1)  # [B, F, T, 2]
batch_spec_mag, batch_spec_phase = torch.norm(...), torch.atan2(...)
batch_est_stft = torch.stack((batch_spec_mag * torch.cos(batch_spec_phase),
                              batch_spec_mag * torch.sin(batch_spec_phase)), dim=-1)
batch_est_stft = torch.view_as_complex(batch_est_stft)
batch_est_wav = torch.istft(batch_est_stft, ...)
```

The batch mode extracts phase from the output STFT for display/analysis, but then just converts to complex and uses it directly.

---

## 🟠 SECONDARY ISSUES

### Issue #5: STFT BUFFER INITIALIZATION & BOUNDARY HANDLING

**Location**: `streaming_utils.py` lines 60-78

**Problem**:
```python
# Initial padding for center=True
if self.buffer is None:
    pad_len = self.padding  # = n_fft // 2
    self.buffer = torch.zeros(batch_size, pad_len, ...)  # Padding with zeros

# Issue: Center padding should use REFLECTION or EDGE padding, not zeros
# Zeros at boundaries can cause discontinuities
```

**Effect**: Creates artificial edge effects in the first frames

**Fix needed**:
```python
# Should pad with edge values or reflection, not zeros
if self.buffer is None:
    pad_len = self.padding
    # Option 1: Edge padding (replicate first sample)
    if chunk_len > 0:
        self.buffer = chunk[:, :1].expand(batch_size, pad_len)
    # Option 2: Zero padding (current) - acceptable but less optimal
```

---

### Issue #6: OVERLAP-ADD WINDOW NORMALIZATION ⚠️ **IMPORTANT**

**Location**: `streaming_utils.py` lines 147-178

**Problem**:
The overlap-add blending doesn't account for window normalization:

```python
# Current (line 152-153):
output = self.overlap_buffer[:, :output_len]
output = output + audio[:, :output_len]  # Simple addition

# Issue: With Hann window, overlapping regions should sum to 1.0
# But simple addition doesn't guarantee this without proper analysis window
```

**Effect**: Amplitude fluctuations, artifacts at chunk boundaries

**Mathematical issue**:
- Hann window: `window^2 + shifted_window^2 = 1.0` (for 50% overlap)
- But PyTorch istft already applies the window
- So you're adding istft(frame_i) + istft(frame_i+1)
- Without proper window compensation, this amplifies the overlap region

---

### Issue #7: INSUFFICIENT TIME CONTEXT IN STREAMING MODE

**Location**: `streaming_decoder.py` and `pTFGridNet.py`

**Problem**:
```python
# Frame-by-frame processing loses temporal context
for t in range(est_stft_complex.shape[2]):
    frame = est_stft_complex[:, :, t:t+1]  # Process one frame at a time
    audio_frame = self.istft_processor.process_frame(frame)
```

**Effect**: 
- Network trained on full sequences sees only 1 frame at a time in streaming
- Context from neighboring frames lost
- Separation quality degradation
- The causal attention helps, but single-frame iSTFT is problematic

**Real issue**: Should process multiple frames together, not frame-by-frame

---

### Issue #8: MISSING MAGNITUDE SCALING ⚠️ **IMPORTANT**

**Location**: `streaming_decoder.py` lines 175-187

**Problem**:
```python
# Input phase computation:
mag, phase = compute_stft_magnitude_phase(stft_complex, beta=self.beta)
# beta controls magnitude scaling for the network

# BUT in network output reconstruction (line 199):
est_mag, est_phase = compute_stft_magnitude_phase(
    torch.view_as_complex(est_stft),
    beta=self.beta  # Applying beta again!
)
```

**Issue**: Beta (power law) is applied to both input AND output, but:
- Input: `mag = ||stft||^beta` (scale down for network training)
- Output: Should be `mag_out = est_real^2 + est_imag^2` (no beta needed)
- Then reconstruct as complex directly

**Effect**: Double application of power law distorts magnitudes

---

### Issue #9: FRAME-BY-FRAME iSTFT IS FUNDAMENTALLY WRONG

**Location**: `streaming_decoder.py` lines 207-215

**Problem**:
```python
# Attempting to process one frame at a time:
for t in range(est_stft_complex.shape[2]):
    frame = est_stft_complex[:, :, t:t+1]  # [B, F, 1]
    audio_frame = self.istft_processor.process_frame(frame)  # [B, hop_length]
```

**Why it's wrong**:
- iSTFT expects at least 2-4 frames for proper reconstruction
- Single frame iSTFT is undefined/produces artifacts
- Each call to istft() with single frame creates boundary artifacts
- The "1 frame → hop_length samples" conversion is mathematically incorrect

**Correct approach**: 
- Accumulate multiple STFT frames
- Process them together through istft()
- Then apply overlap-add

---

### Issue #10: MISSING PROPER STFT BUFFER MANAGEMENT FOR CENTER PADDING

**Location**: `streaming_utils.py` lines 82-93

**Problem**:
```python
# Buffer management (lines 82-93):
n_frames = (x.shape[1] - self.win_length) // self.hop_length + 1
n_samples_used = self.hop_length * (n_frames - 1) + self.win_length
self.buffer = x[:, n_samples_used - self.win_length + self.hop_length:]

# Issue: With center padding, the frame shift calculation is wrong
# Should account for the center padding in frame counting
```

**Effect**: Slight shifts in frame boundaries, causing alignment issues

---

## 📋 PRIORITY FIX LIST

### Priority 1 (MUST FIX FIRST):
1. **Fix phase handling** - Use input phase, not output phase (Issue #1, #3)
2. **Remove frame-by-frame iSTFT** - Process multiple frames together (Issue #9)
3. **Fix magnitude scaling** - Don't apply beta to output (Issue #8)

### Priority 2 (SHOULD FIX):
4. Fix overlap-add window normalization (Issue #6)
5. Add proper time context accumulation (Issue #7)
6. Fix boundary padding (Issue #5)

### Priority 3 (NICE TO FIX):
7. Improve STFT buffer management (Issue #10)

---

## ✅ CORRECT ALGORITHM

Here's what the streaming should do:

```
Input Chunk (audio)
    ↓
StreamingSTFT (frame by frame, with buffering)
    ↓
STFT frames [B, F, T, 2]
    ↓
Convert to complex [B, F, T]
    ↓
Extract magnitude [B, F, T] and SAVE original phase [B, F, T]
    ↓
Normalize magnitude with beta: mag_normalized = mag^beta
    ↓
Reconstruct with original phase:
    input_real_imag = stack(mag_norm*cos(phase), mag_norm*sin(phase))
    ↓
Network processes: output_real_imag = network(input_real_imag)
    ↓
Convert output directly to complex (NO phase recomputation)
    output_complex = complex(output_real_imag)
    ↓
Accumulate MULTIPLE frames (not frame-by-frame!)
    ↓
iSTFT on accumulated frames [B, F, T] → [B, L]
    ↓
Overlap-add with proper window normalization
    ↓
Output audio
```

---

## 🔍 DEBUG CHECKLIST

When fixing, verify:
- [ ] Input phase is correctly extracted and saved
- [ ] Input phase is used in reconstruction, not output phase
- [ ] Beta power law applied only to magnitude normalization, not output
- [ ] Multiple frames accumulated before iSTFT (not frame-by-frame)
- [ ] iSTFT applied to full frame set, not individual frames
- [ ] Overlap-add buffer properly maintained with window normalization
- [ ] Batch mode produces identical output to streaming with large chunks
- [ ] No audio artifacts at chunk boundaries
- [ ] Speaker separation quality matches non-streaming mode

---

## 🧪 VALIDATION TEST

```python
# Compare batch vs streaming with same audio
batch_output, _ = batch_decoder.estimate(egs)
stream_output, _ = streaming_decoder.forward(...)  # with large chunk_size

# Should produce nearly identical output (except possibly edges)
difference = np.mean(np.abs(batch_output - stream_output))
assert difference < 0.01, f"Large difference: {difference}"
```

---

## EXPECTED OUTCOME AFTER FIXES

✅ No more 'kada' artifacts  
✅ Speaker separation quality matches batch mode  
✅ Smooth audio at chunk boundaries  
✅ Proper phase continuity  
✅ Correct magnitude processing  
