"""Streaming multi-channel overlapped-speech detection.

Public entry points:

    from osd import StreamingOSDNet, OSDNetConfig, StreamingOSD
    from osd import OSDDataset, SimConfig, RIRConfig
    from osd import OSDObjective, LossConfig, run_audit
"""

from .dataset import DataConfig, OSDDataset, build_dataset, collate_osd
from .diagnostics import format_audit, run_audit
from .features import OSDFeatures
from .labels import build_labels
from .losses import LossConfig, OSDObjective
from .model import OSDNetConfig, OSDOutput, StreamingOSDNet
from .rir import RIRBank, RIRConfig
from .simulate import SimConfig, simulate_session
from .sources import SyntheticNoiseBank, SyntheticVoiceBank, WavSourceBank
from .streaming import HysteresisDecoder, StreamingOSD

__all__ = [
    "DataConfig",
    "OSDDataset",
    "OSDFeatures",
    "OSDNetConfig",
    "OSDObjective",
    "OSDOutput",
    "LossConfig",
    "RIRBank",
    "RIRConfig",
    "SimConfig",
    "StreamingOSD",
    "StreamingOSDNet",
    "SyntheticNoiseBank",
    "SyntheticVoiceBank",
    "HysteresisDecoder",
    "WavSourceBank",
    "build_dataset",
    "build_labels",
    "collate_osd",
    "format_audit",
    "run_audit",
    "simulate_session",
]
