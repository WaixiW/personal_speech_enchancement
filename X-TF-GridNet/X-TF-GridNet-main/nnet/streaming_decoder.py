"""
Streaming decoder for real-time audio processing with pTFGridNet.
Supports frame-by-frame inference with proper audio reconstruction.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from streaming_utils import StreamingSTFT, StreamingISTFT, FrameBuffer, \
    compute_stft_magnitude_phase, reconstruct_stft_complex
from pTFGridNet import StreamingpTFGridNet


class StreamingDecoder(nn.Module):
    """
    Streaming decoder that processes audio in chunks for low-latency inference.
    
    Handles:
    - Frame-by-frame STFT
    - Network inference with state caching
    - Overlap-add synthesis via iSTFT
    - Proper phase and magnitude reconstruction
    """
    
    def __init__(self,
                 nnet: StreamingpTFGridNet,
                 n_fft: int = 256,
                 hop_length: Optional[int] = None,
                 win_length: Optional[int] = None,
                 sr: float = 8000,
                 beta: float = 0.5,
                 device: torch.device = torch.device('cpu')):
        """
        Initialize streaming decoder.
        
        Args:
            nnet: StreamingpTFGridNet model
            n_fft: FFT size
            hop_length: Hop length (default: n_fft // 4)
            win_length: Window length (default: n_fft)
            sr: Sample rate
            beta: Power law exponent for magnitude scaling
            device: Device to run on
        """
        super().__init__()
        
        self.nnet = nnet
        self.device = device
        
        self.n_fft = n_fft
        self.hop_length = hop_length or (n_fft // 4)
        self.win_length = win_length or n_fft
        self.sr = sr
        self.beta = beta
        
        # STFT/iSTFT processors
        self.stft_processor = StreamingSTFT(
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            device=device,
            center=True
        )
        
        self.istft_processor = StreamingISTFT(
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            device=device,
            center=True
        )
        
        # Frame buffer for network processing
        self.frame_buffer = FrameBuffer(n_fft, self.hop_length, device=device)
        
        # State tracking
        self.initialized = False
        self.aux_emb = None
        self.spk_pred = None
    
    def init_with_aux(self,
                     aux: torch.Tensor,
                     aux_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize streaming state with auxiliary speaker signal.
        Pre-computes speaker embedding for all subsequent chunks.
        
        Args:
            aux: Auxiliary audio signal [B, L]
            aux_lengths: Length of auxiliary signal per batch [B]
            
        Returns:
            aux_emb: Precomputed auxiliary embedding [B, C]
            spk_pred: Speaker prediction [B, num_spks]
        """
        # Compute STFT of auxiliary signal
        aux_stft = torch.stft(
            aux,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            return_complex=True,
            window=torch.hann_window(self.win_length).to(self.device)
        )
        aux_stft = torch.view_as_real(aux_stft)
        
        # Compute magnitude and phase
        aux_mag, aux_phase = compute_stft_magnitude_phase(
            torch.view_as_complex(aux_stft),
            beta=self.beta
        )
        
        # Normalize and stack for network input
        aux_input = torch.stack([
            aux_mag * torch.cos(aux_phase),
            aux_mag * torch.sin(aux_phase)
        ], dim=-1).permute(0, 3, 2, 1)  # [B, 2, T, F]
        
        # Process through auxiliary encoder
        self.nnet.init_streaming(
            max_cache_len=1000,
            aux=aux_input,
            aux_lengths=aux_lengths
        )
        
        self.aux_emb = self.nnet._streaming_aux_emb
        self.spk_pred = self.nnet._streaming_spk_pred
        self.initialized = True
        
        return self.aux_emb, self.spk_pred
    
    def reset(self):
        """Reset streaming state for a new utterance."""
        self.stft_processor.reset()
        self.istft_processor.reset()
        self.frame_buffer.reset()
        self.nnet.reset_streaming_cache()
        self.initialized = False
        self.aux_emb = None
        self.spk_pred = None
    
    def process_chunk(self,
                     chunk: torch.Tensor,
                     return_raw: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Process a chunk of audio and return enhanced audio.
        
        Args:
            chunk: Input audio chunk [B, L] or [L]
            return_raw: Whether to return raw network output
            
        Returns:
            output: Enhanced audio via overlap-add [B, hop_length] or [hop_length]
            raw_output: Raw network output if return_raw=True, else None
        """
        if not self.initialized:
            raise RuntimeError("Decoder not initialized. Call init_with_aux() first.")
        
        squeeze_batch = chunk.dim() == 1
        if squeeze_batch:
            chunk = chunk.unsqueeze(0)
            squeeze_aux = True
        else:
            squeeze_aux = False
        
        batch_size = chunk.shape[0]
        
        # Get STFT frames from input chunk
        stft_frames = self.stft_processor.process_chunk(chunk)  # [B, F, T, 2]
        
        if stft_frames.shape[2] == 0:
            # Not enough samples yet
            return None, None
        
        # Compute magnitude and phase
        stft_complex = torch.view_as_complex(stft_frames)
        mag, phase = compute_stft_magnitude_phase(stft_complex, beta=self.beta)
        
        # Prepare network input
        mix_input = torch.stack([
            mag * torch.cos(phase),
            mag * torch.sin(phase)
        ], dim=-1).permute(0, 3, 2, 1)  # [B, 2, T, F]
        
        # Compute auxiliary input lengths (frames)
        aux_lengths = torch.full((batch_size,), mix_input.shape[2], 
                                dtype=torch.int, device=self.device)
        
        # Create dummy auxiliary input (not used if initialized with init_with_aux)
        aux_input = torch.zeros_like(mix_input)
        
        # Process through network in streaming mode
        est, spk_pred = self.nnet.step(mix_input, aux_input, aux_lengths)
        
        # Extract magnitude and phase from network output
        est_stft = est.permute(0, 3, 2, 1)  # [B, F, T, 2]
        est_mag, est_phase = compute_stft_magnitude_phase(
            torch.view_as_complex(est_stft),
            beta=self.beta
        )
        
        # Reconstruct complex STFT
        est_stft_complex = torch.view_as_complex(
            reconstruct_stft_complex(est_mag, est_phase, beta=self.beta)
        )
        
        # Process frame-by-frame through iSTFT with overlap-add
        output_frames = []
        for t in range(est_stft_complex.shape[2]):
            frame = est_stft_complex[:, :, t:t+1]  # [B, F, 1]
            audio_frame = self.istft_processor.process_frame(frame)
            if audio_frame is not None:
                output_frames.append(audio_frame)
        
        # Concatenate output frames
        if output_frames:
            output = torch.cat(output_frames, dim=1)
        else:
            output = torch.zeros(batch_size, 0, device=self.device, dtype=chunk.dtype)
        
        if squeeze_aux:
            output = output.squeeze(0)
        
        raw_output = est if return_raw else None
        
        return output, raw_output
    
    def flush(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Flush remaining audio from buffers at end of stream.
        
        Returns:
            output: Final audio samples
            spk_pred: Speaker prediction
        """
        # Flush STFT buffer by processing silence
        silence_len = self.win_length
        silence = torch.zeros(1, silence_len, device=self.device)
        
        final_audio = []
        
        # Process silence to flush STFT buffer
        output, _ = self.process_chunk(silence, return_raw=False)
        if output is not None:
            final_audio.append(output)
        
        # Flush iSTFT overlap buffer
        final_samples = self.istft_processor.flush()
        if final_samples is not None:
            final_audio.append(final_samples)
        
        if final_audio:
            result = torch.cat(final_audio, dim=1)
        else:
            result = torch.zeros(1, 0, device=self.device)
        
        return result.squeeze(0), self.spk_pred
    
    def forward(self,
               audio: torch.Tensor,
               aux: torch.Tensor,
               aux_lengths: torch.Tensor,
               chunk_size: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process audio in streaming chunks.
        
        Args:
            audio: Input audio [B, L] or [L]
            aux: Auxiliary audio [B, L_aux]
            aux_lengths: Auxiliary lengths [B]
            chunk_size: Chunk size in samples (default: hop_length)
            
        Returns:
            output: Enhanced audio [B, L] or [L]
            spk_pred: Speaker prediction [B, num_spks]
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False
        
        chunk_size = chunk_size or self.hop_length
        
        # Initialize with auxiliary signal
        self.init_with_aux(aux, aux_lengths)
        
        # Process audio in chunks
        output_chunks = []
        batch_size = audio.shape[0]
        num_samples = audio.shape[1]
        
        for start_idx in range(0, num_samples, chunk_size):
            end_idx = min(start_idx + chunk_size, num_samples)
            chunk = audio[:, start_idx:end_idx]
            
            output, _ = self.process_chunk(chunk, return_raw=False)
            if output is not None:
                if output.dim() == 1:
                    output = output.unsqueeze(0)
                output_chunks.append(output)
        
        # Flush remaining audio
        final_output, spk_pred = self.flush()
        if final_output.dim() == 1:
            final_output = final_output.unsqueeze(0)
        if final_output.shape[1] > 0:
            output_chunks.append(final_output)
        
        # Concatenate all chunks
        if output_chunks:
            result = torch.cat(output_chunks, dim=1)
        else:
            result = torch.zeros_like(audio)
        
        # Match input length
        result = result[:, :num_samples]
        
        if squeeze_batch:
            result = result.squeeze(0)
        
        return result, spk_pred
