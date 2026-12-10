import pytest
import torch

from src.model.discriminator import Discriminator
from src.model.generator import Generator
from src.model.mpd import MPD
from src.model.msd import MSD


@pytest.fixture
def mel():
    return torch.randn(2, 80, 32)


@pytest.fixture
def audio():
    return torch.randn(2, 1, 8192)


def test_generator_output_shape(mel):
    g = Generator()
    out = g(mel)
    assert out.shape == (2, 1, 8192)


def test_generator_output_range(mel):
    g = Generator()
    out = g(mel)
    assert out.min() >= -1 and out.max() <= 1


def test_generator_num_params():
    g = Generator()
    n_params = sum(p.numel() for p in g.parameters()) / 1e6
    assert abs(n_params - 13.9) < 0.1


def test_generator_v2_is_smaller():
    g = Generator(hidden_dim=128)
    n_params = sum(p.numel() for p in g.parameters()) / 1e6
    assert n_params < 1.0


def test_mpd_outputs(audio):
    mpd = MPD()
    scores, fmaps = mpd(audio)
    assert len(scores) == 5
    assert len(fmaps) == 5
    for score, fmap in zip(scores, fmaps):
        assert score.dim() == 2 and score.shape[0] == 2
        assert len(fmap) == 6


@pytest.mark.parametrize("length", [8192, 8191, 8000])
def test_mpd_any_length(length):
    mpd = MPD()
    scores, _ = mpd(torch.randn(2, 1, length))
    assert len(scores) == 5


def test_mpd_backward(audio):
    mpd = MPD()
    audio.requires_grad_(True)
    scores, _ = mpd(audio)
    sum(s.mean() for s in scores).backward()
    assert audio.grad is not None


def test_msd_outputs(audio):
    msd = MSD()
    scores, fmaps = msd(audio)
    assert len(scores) == 3
    assert len(fmaps) == 3
    for score, fmap in zip(scores, fmaps):
        assert score.shape[0] == 2
        assert len(fmap) == 8


def test_msd_backward(audio):
    msd = MSD()
    audio.requires_grad_(True)
    scores, _ = msd(audio)
    sum(s.mean() for s in scores).backward()
    assert audio.grad is not None


def test_discriminator_outputs(audio):
    d = Discriminator()
    scores, fmaps = d(audio)
    assert len(scores) == 8  # 5 MPD + 3 MSD
    assert len(fmaps) == 8


def test_discriminator_num_params():
    def count(m):
        return sum(p.numel() for p in m.parameters())

    assert count(Discriminator()) == count(MPD()) + count(MSD())


def test_discriminator_backward(audio):
    d = Discriminator()
    audio.requires_grad_(True)
    scores, _ = d(audio)
    sum(s.mean() for s in scores).backward()
    assert audio.grad is not None
