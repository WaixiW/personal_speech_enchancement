# To-Do List for Streaming X-TF-GridNet

## Checklist

### ✅ Completed Items

- ✅ **Convolution part** - VERIFIED
  - Conv/deconv padding and boundary handling verified
  - Gradient preservation through conv layers working correctly
  - No explicit cache needed as stateless operations

- ✅ **Layer Normalization** - FULLY COMPATIBLE
  - LayerNormalization4D: Stateless, fully stream-compatible
  - LayerNormalization4DCF: Stateless, fully stream-compatible
  - Per-channel normalization works across chunks

- ✅ **Multi-Head Self-Attention (MHSA)** - FULLY IMPLEMENTED
  - Causal attention masking implemented with future token blocking
  - KV cache with proper temporal management
  - Supports streaming with `_trim_cache` for cache size control
  - Prevents information leakage from future frames

- ✅ **LSTM Streaming** - FULLY IMPLEMENTED
  - UniLSTMWithCache: Unidirectional LSTM for streaming
  - BiLSTM verified: NOT used in streaming mode
  - Hidden state caching across chunks working
  - State preservation in `forward_stream` method

- ✅ **STFT/iSTFT Streaming** - FULLY IMPLEMENTED
  - StreamingSTFT: Frame-by-frame STFT with windowing
  - StreamingISTFT: Overlap-add synthesis for artifact-free reconstruction
  - FrameBuffer: Temporal frame management
  - Phase reconstruction and magnitude scaling
  - Integrated into StreamingDecoder with proper state management

## New Implementations

### New Files Created:
1. **streaming_utils.py**
   - StreamingSTFT: Frame-by-frame STFT processor
   - StreamingISTFT: Overlap-add iSTFT processor
   - FrameBuffer: Temporal frame buffering
   - Helper functions for magnitude/phase computation

2. **streaming_decoder.py**
   - StreamingDecoder: Complete streaming inference pipeline
   - Handles chunk-based audio processing
   - Manages speaker embedding caching
   - Implements proper audio reconstruction

### Modified Files:
1. **decode.py**
   - Added StreamingDecoderWrapper for streaming inference
   - Updated run() function to support both batch and streaming modes
   - Added CLI arguments for streaming mode and chunk size
   - Maintains backward compatibility with batch mode

## Usage Examples

### Batch Mode (Original):
```bash
python decode.py --config configs/train_config.toml --data_type wsj0_2mix_extr
```

### Streaming Mode (New):
```bash
python decode.py --config configs/train_config.toml --data_type wsj0_2mix_extr --streaming
python decode.py --config configs/train_config.toml --data_type wsj0_2mix_extr --streaming --chunk_size 4096
```

## Technical Details

### Streaming Architecture:
- **Chunk-based processing** with overlapping windows
- **KV cache** in attention layers for temporal context
- **Hidden state caching** in LSTM modules
- **Overlap-add synthesis** for seamless audio reconstruction
- **Causal masking** to prevent future information leakage

### Performance Characteristics:
- Low latency: Process samples as they arrive
- Memory efficient: Only store necessary cache (configurable via max_cache_len)
- Quality preservation: Artifact-free audio via proper overlap-add
- Phase continuity: Maintained across chunk boundaries, in the decode.py estimate().