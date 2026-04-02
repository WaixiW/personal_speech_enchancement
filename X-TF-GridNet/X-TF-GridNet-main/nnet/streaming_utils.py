"""
Streaming utilities for real-time audio processing with overlap-add synthesis.
Handles frame-by-frame STFT/iSTFT for streaming inference.
"""

import torch
import numpy as np
from typing import Tuple, Optional


class StreamingSTFT:
    """Streaming STFT processor with proper windowing and overlap management."""
    
    def __init__(self, 
                 n_fft: int,
                 hop_length: int,
                 win_length: int,
                 device: torch.device = torch.device('cpu'),
                 center: bool = True):
        """
        Initialize streaming STFT processor.
        
        Args:
            n_fft: FFT size
            hop_length: Hop length for STFT
            win_length: Window length
            device: Device to run on
            center: Whether to center pad the input
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.device = device
        self.center = center
        
        self.window = torch.hann_window(win_length).to(device)
        self.padding = (n_fft // 2) if center else 0
        
        # State buffer for overlap
        self.buffer = None
        self.buffer_length = 0
    
    def reset(self):
        """Reset internal buffer state."""
        self.buffer = None
        self.buffer_length = 0
    
    def process_chunk(self, chunk: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """
        Process a chunk of audio and return STFT frames.
        
        Args:
            chunk: Input audio chunk [B, L] or [L]
            
        Returns:
            stft: STFT magnitude and phase [B, F, T, 2] or [F, T, 2]
            is_final: Whether this is the final chunk
        """
        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = chunk.shape[0]
        chunk_len = chunk.shape[1]
        
        # Initialize buffer on first call
        if self.buffer is None:
            # Pre-pad with zeros for center=True
            pad_len = self.padding
            self.buffer = torch.zeros(batch_size, pad_len, device=self.device, dtype=chunk.dtype)
        
        # Concatenate with buffer
        x = torch.cat([self.buffer, chunk], dim=1)
        
        # Compute number of frames we can extract
        n_frames = (x.shape[1] - self.win_length) // self.hop_length + 1
        
        if n_frames <= 0:
            # Not enough samples, store in buffer and return empty
            self.buffer = x
            self.buffer_length = x.shape[1]
            stft_frames = torch.empty(batch_size, self.n_fft // 2 + 1, 0, 2, 
                                     device=self.device, dtype=chunk.dtype)
            if squeeze_output:
                stft_frames = stft_frames.squeeze(0)
            return stft_frames, False
        
        # Extract frames
        n_samples_used = self.hop_length * (n_frames - 1) + self.win_length
        frames_data = x[:, :n_samples_used]
        
        # Keep remainder in buffer for next call
        self.buffer = x[:, n_samples_used - self.win_length + self.hop_length:]
        self.buffer_length = self.buffer.shape[1]
        
        # Compute STFT
        stft_result = torch.stft(
            frames_data,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            return_complex=True,
            window=self.window,
            pad_mode='reflect'
        )
        
        stft_real_imag = torch.view_as_real(stft_result)  # [B, F, T, 2]
        
        if squeeze_output:
            stft_real_imag = stft_real_imag.squeeze(0)
        
        return stft_real_imag, False


class StreamingISTFT:
    """Streaming iSTFT processor with overlap-add synthesis."""
    
    def __init__(self,
                 n_fft: int,
                 hop_length: int,
                 win_length: int,
                 device: torch.device = torch.device('cpu'),
                 center: bool = True):
        """
        Initialize streaming iSTFT processor.
        
        Args:
            n_fft: FFT size
            hop_length: Hop length
            win_length: Window length
            device: Device to run on
            center: Whether padding was used in STFT
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.device = device
        self.center = center
        
        self.window = torch.hann_window(win_length).to(device)
        self.padding = (n_fft // 2) if center else 0
        
        # Overlap-add state
        self.overlap_buffer = None
        self.output_buffer = []
    
    def reset(self):
        """Reset internal state."""
        self.overlap_buffer = None
        self.output_buffer = []
    
    def process_frame(self, stft_complex: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Process a single STFT frame and return reconstructed audio via overlap-add.
        
        Args:
            stft_complex: Complex STFT [B, F, T] or [F, T]
            
        Returns:
            audio: Reconstructed audio chunk [B, L] or [L], or None if not ready
        """
        if stft_complex.dim() == 2:
            stft_complex = stft_complex.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = stft_complex.shape[0]
        
        # Inverse STFT
        audio = torch.istft(
            stft_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            return_complex=False,
            window=self.window
        )  # [B, L]
        
        # Overlap-add blending
        if self.overlap_buffer is None:
            self.overlap_buffer = torch.zeros(batch_size, self.win_length, 
                                             device=self.device, dtype=audio.dtype)
        
        output_len = audio.shape[1]
        output = self.overlap_buffer[:, :output_len]
        output = output + audio[:, :output_len]
        
        # Update overlap buffer
        new_overlap_start = max(0, output_len - self.hop_length)
        if output_len > self.hop_length:
            new_overlap = audio[:, self.hop_length:]
            if new_overlap.shape[1] < self.win_length:
                padding = self.win_length - new_overlap.shape[1]
                new_overlap = torch.cat([
                    new_overlap,
                    torch.zeros(batch_size, padding, device=self.device, dtype=audio.dtype)
                ], dim=1)
            self.overlap_buffer = new_overlap
        else:
            self.overlap_buffer = self.overlap_buffer[:, output_len:]
            if self.overlap_buffer.shape[1] < self.win_length:
                padding = self.win_length - self.overlap_buffer.shape[1]
                self.overlap_buffer = torch.cat([
                    self.overlap_buffer,
                    torch.zeros(batch_size, padding, device=self.device, dtype=audio.dtype)
                ], dim=1)
        
        # Return only the non-overlapping part (hop_length samples)
        result = output[:, :self.hop_length]
        
        if squeeze_output:
            result = result.squeeze(0)
        
        return result
    
    def flush(self) -> Optional[torch.Tensor]:
        """
        Flush remaining audio from overlap buffer.
        Call at the end of stream to get final samples.
        
        Returns:
            Final audio samples or None
        """
        if self.overlap_buffer is not None:
            result = self.overlap_buffer
            self.overlap_buffer = None
            return result
        return None


class FrameBuffer:
    """Manages frame buffering for spectrogram processing."""
    
    def __init__(self,
                 n_fft: int,
                 hop_length: int,
                 device: torch.device = torch.device('cpu')):
        """
        Initialize frame buffer.
        
        Args:
            n_fft: FFT size (determines frequency bins)
            hop_length: Hop length (determines time frames per chunk)
            device: Device to run on
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.device = device
        self.n_freqs = n_fft // 2 + 1
        
        self.frames = []
        self.max_frames = 1  # Can adjust for multi-frame buffering
    
    def reset(self):
        """Reset frame buffer."""
        self.frames = []
    
    def add_frame(self, frame: torch.Tensor) -> bool:
        """
        Add a frame to buffer.
        
        Args:
            frame: STFT frame [B, F, T, 2] or [F, T, 2]
            
        Returns:
            ready: Whether buffer is ready for processing
        """
        self.frames.append(frame)
        return len(self.frames) >= self.max_frames
    
    def get_frames(self) -> torch.Tensor:
        """
        Get buffered frames concatenated in time dimension.
        
        Returns:
            frames: Concatenated frames [B, F, T_total, 2] or [F, T_total, 2]
        """
        if not self.frames:
            return None
        
        if len(self.frames) == 1:
            return self.frames[0]
        
        # Concatenate along time dimension (dim=2 or dim=1 if no batch)
        concat_dim = 2 if self.frames[0].dim() == 4 else 1
        return torch.cat(self.frames, dim=concat_dim)
    
    def clear_frames(self):
        """Clear processed frames."""
        self.frames = []


def compute_stft_magnitude_phase(stft_complex: torch.Tensor,
                                 beta: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute magnitude and phase from complex STFT.
    
    Args:
        stft_complex: Complex STFT tensor
        beta: Power law exponent for magnitude scaling
        
    Returns:
        magnitude: Scaled magnitude spectrum
        phase: Phase spectrum
    """
    stft_real_imag = torch.view_as_real(stft_complex) if stft_complex.is_complex() else stft_complex
    magnitude = torch.norm(stft_real_imag, dim=-1) ** beta
    phase = torch.atan2(stft_real_imag[..., -1], stft_real_imag[..., 0])
    
    return magnitude, phase


def reconstruct_stft_complex(magnitude: torch.Tensor,
                            phase: torch.Tensor,
                            beta: float = 0.5) -> torch.Tensor:
    """
    Reconstruct complex STFT from magnitude and phase.
    
    Args:
        magnitude: Magnitude spectrum
        phase: Phase spectrum
        beta: Power law exponent (inverse of encoding)
        
    Returns:
        stft_real_imag: Real-imaginary representation [F, T, 2] or [B, F, T, 2]
    """
    # Invert power law
    magnitude_linear = magnitude ** (1.0 / beta)
    
    # Reconstruct real and imaginary parts
    real = magnitude_linear * torch.cos(phase)
    imag = magnitude_linear * torch.sin(phase)
    
    stft_real_imag = torch.stack([real, imag], dim=-1)
    
    return stft_real_imag
