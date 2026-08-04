"""Chunk-wise streaming inference and event decoding.

The network is strictly causal and every stateful component keeps an explicit
cache, so streaming reproduces the offline result frame for frame (see
``tests/test_streaming.py``).  Latency has exactly three contributions:

    analysis window            n_fft / sample_rate            (32 ms by default)
    label delay (lookahead)    label_delay_frames * hop       (0 by default)
    chunk buffering            chunk_frames * hop             (deployment choice)

Nothing else in the model looks ahead, so the numbers above are the whole budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .model import OSDOutput, StreamingOSDNet

__all__ = ["StreamingOSD", "HysteresisDecoder", "OverlapEvent"]


class StreamingOSD:
    """Feed audio in chunks, get frame posteriors out.

    Example:
        >>> runner = StreamingOSD(model, chunk_frames=32)          # 320 ms chunks
        >>> for chunk in stream:                                    # [1, C, k*hop]
        ...     probs = runner.step(chunk)                           # [1, t, K]
    """

    def __init__(self, model: StreamingOSDNet, chunk_frames: int = 32, device: Optional[torch.device] = None) -> None:
        self.model = model.eval()
        self.cfg = model.cfg
        self.chunk_frames = chunk_frames
        self.device = device or next(model.parameters()).device
        self.cache: Optional[Dict[str, Any]] = None
        self._pending = 0

    @property
    def chunk_samples(self) -> int:
        return self.chunk_frames * self.cfg.hop_length

    @property
    def latency_ms(self) -> float:
        """Total algorithmic latency including chunk buffering."""
        return self.cfg.latency_ms + 1000.0 * (self.chunk_frames - 1) * self.cfg.hop_length / self.cfg.sample_rate

    def reset(self) -> None:
        self.cache = None

    @torch.no_grad()
    def step(self, chunk: Tensor) -> OSDOutput:
        """Process one chunk ``[B, C, L]`` and return the newly available frames."""
        chunk = chunk.to(self.device)
        cache = self.cache if self.cache is not None else {}
        out, self.cache = self.model(chunk, cache=cache, return_cache=True)
        return out

    @torch.no_grad()
    def run(self, wav: Tensor) -> OSDOutput:
        """Convenience: stream a whole utterance and concatenate the outputs."""
        self.reset()
        outs: List[OSDOutput] = []
        step = self.chunk_samples
        for start in range(0, wav.shape[-1], step):
            piece = wav[..., start : start + step]
            if piece.shape[-1] == 0:
                break
            out = self.step(piece)
            if out.log_probs.shape[1] > 0:
                outs.append(out)
        return _concat_outputs(outs)


def _concat_outputs(outs: List[OSDOutput]) -> OSDOutput:
    if not outs:
        raise ValueError("no frames were produced")
    cat = lambda name: torch.cat([getattr(o, name) for o in outs], dim=1)  # noqa: E731
    return OSDOutput(
        logit_speech=cat("logit_speech"),
        logit_mult=cat("logit_mult"),
        log_probs=cat("log_probs"),
        spk_logits=cat("spk_logits"),
        energy_pred=cat("energy_pred"),
        trunk=cat("trunk"),
        level=cat("level"),
    )


@dataclass
class OverlapEvent:
    start_frame: int
    end_frame: int
    score: float

    def seconds(self, frame_rate: float, window_seconds: float = 0.0) -> Tuple[float, float]:
        return (self.start_frame / frame_rate, self.end_frame / frame_rate + window_seconds)


class HysteresisDecoder:
    """Onset/offset thresholds plus duration constraints, usable online.

    Separate onset and offset thresholds stop the output from flickering around a
    single decision boundary, which is the dominant source of spurious short
    overlap events in practice.  ``min_duration`` and ``min_gap`` are applied with
    a bounded delay so the decoder stays streaming-compatible.
    """

    def __init__(
        self,
        onset: float = 0.6,
        offset: float = 0.4,
        min_duration_frames: int = 8,
        min_gap_frames: int = 5,
    ) -> None:
        assert offset <= onset
        self.onset = onset
        self.offset = offset
        self.min_duration = min_duration_frames
        self.min_gap = min_gap_frames
        self.reset()

    def reset(self) -> None:
        self._active = False
        self._start = 0
        self._frame = 0
        self._score_sum = 0.0
        self._score_n = 0
        self._events: List[OverlapEvent] = []

    def push(self, probs: Tensor) -> List[OverlapEvent]:
        """Consume a 1-D tensor of overlap probabilities; return finalised events."""
        finalised: List[OverlapEvent] = []
        for p in probs.tolist():
            if not self._active and p >= self.onset:
                self._active = True
                self._start = self._frame
                self._score_sum, self._score_n = 0.0, 0
            if self._active:
                self._score_sum += p
                self._score_n += 1
                if p < self.offset:
                    self._active = False
                    dur = self._frame - self._start
                    if dur >= self.min_duration:
                        ev = OverlapEvent(self._start, self._frame, self._score_sum / max(self._score_n, 1))
                        finalised.extend(self._merge(ev))
            self._frame += 1
        return finalised

    def flush(self) -> List[OverlapEvent]:
        out: List[OverlapEvent] = []
        if self._active and (self._frame - self._start) >= self.min_duration:
            out.extend(self._merge(OverlapEvent(self._start, self._frame, self._score_sum / max(self._score_n, 1))))
        self._active = False
        return out

    def _merge(self, ev: OverlapEvent) -> List[OverlapEvent]:
        if self._events and ev.start_frame - self._events[-1].end_frame <= self.min_gap:
            last = self._events[-1]
            merged = OverlapEvent(last.start_frame, ev.end_frame, max(last.score, ev.score))
            self._events[-1] = merged
            return [merged]
        self._events.append(ev)
        return [ev]
