"""Values that must not change with respect to the paper."""
import pytest
import torch
from encoder_cost import encoder_macs
from reproduce import METHODS, WEIGHTS

from sslseis import pipeline
from sslseis.config import load_config
from sslseis.models import build_encoder
from sslseis.tasks import SEED_INDEX


def test_encoder_cost():
    encoder = build_encoder(load_config(), n_channels=3, n_samples=1000)
    assert encoder.n_parameters() == 4_783_104
    assert sum(encoder_macs(encoder).values()) == 101_213_184

    flop_counter = pytest.importorskip("torch.utils.flop_counter")
    with flop_counter.FlopCounterMode(display=False) as counter:
        encoder.train().represent(torch.randn(1, 3, 1000))
    assert counter.get_total_flops() == 2 * 101_213_184


@pytest.mark.parametrize("method", METHODS)
def test_weights(method):
    encoder, name, source = pipeline._load_encoder(load_config(), str(WEIGHTS / f"{method}_seed0.pt"), (3, 1000))
    assert name == method and source is None
    assert encoder.eval().represent(torch.randn(2, 3, 1000)).shape == (2, 256)


def test_window_seeds():
    assert SEED_INDEX == {"event_noise_trig": 3, "distance_trig": 5, "trigger_class": 6, "magnitude_trig": 7}
