import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from osd.model import OSDNetConfig, StreamingOSDNet  # noqa: E402
from osd.rir import RIRConfig  # noqa: E402
from osd.simulate import SimConfig  # noqa: E402


@pytest.fixture(scope="session")
def tiny_model_cfg() -> OSDNetConfig:
    """Small enough for CPU tests, structurally identical to the real thing."""
    return OSDNetConfig(
        n_mics=4,
        n_fft=256,
        hop_length=128,
        n_bands=16,
        dim_hidden=12,
        dim_squeeze=4,
        n_tf_blocks=2,
        tf_dilations=(1, 2),
        dim_temporal=24,
        n_conformer_blocks=2,
        num_heads=2,
        conv_kernel=5,
        attn_window=16,
        dropout=0.0,
        gcc_max_lag=4,
        msc_window=4,
        level_window=20,
    )


@pytest.fixture(scope="session")
def tiny_model(tiny_model_cfg) -> StreamingOSDNet:
    torch.manual_seed(0)
    return StreamingOSDNet(tiny_model_cfg).eval()


@pytest.fixture(scope="session")
def tiny_sim_cfg() -> SimConfig:
    return SimConfig(
        duration=2.0,
        n_fft=256,
        hop_length=128,
        n_mics=4,
        turn_seconds=(0.3, 0.8),
        pause_seconds=(0.05, 0.3),
        overlap_seconds=(0.1, 0.4),
        backchannel_prob=0.3,
    )


@pytest.fixture(scope="session")
def tiny_rir_cfg() -> RIRConfig:
    return RIRConfig(array="circular", n_mics=4, max_order=2, rt60=(0.2, 0.4))
