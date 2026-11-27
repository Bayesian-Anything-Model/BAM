"""Check the Gaussian presets against their densities and spatial convolution."""

from pathlib import Path
import sys

import deepinv as dinv
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
from scipy.stats import norm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.physics.forward_models import get_physics_model


PRESETS = [
    ("deb_gaussian_imagenet", 5, 10.0, 10.0),
    ("deb_gaussian_imagenet_25", 25, 10.0, 10.0),
    ("deb_gaussian_lsun", 9, 20.0, 1.0),
]


def make_config(preset, status="eval", sigma_y=0.025):
    return OmegaConf.create({
        "problems": OmegaConf.load(ROOT / "configs/v2/problems" / f"{preset}.yaml"),
        "data": {"name": "ffhq", "im_channels": 3, "im_size": 32},
        "noise": {"type": "gaussian", "sigma_y": sigma_y},
        "status": status,
    })


@pytest.mark.parametrize("preset,size,sigma_x,sigma_y", PRESETS)
def test_kernel_and_circular_operator(preset, size, sigma_x, sigma_y):
    cfg = make_config(preset)
    physics = get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))
    coords = np.arange(size) - size // 2
    if preset.startswith("deb_gaussian_imagenet"):
        expected = np.zeros((size, size))
        expected[size // 2, :] = norm.pdf(coords, scale=np.sqrt(10.0))
    else:
        expected = np.outer(norm.pdf(coords, scale=sigma_y), norm.pdf(coords, scale=sigma_x))
    expected = torch.tensor(expected / expected.sum(), dtype=torch.float32)[None, None]
    assert physics.filter.shape == (1, 1, size, size)
    torch.testing.assert_close(physics.filter, expected)

    # A spatial convolution checks FFT centering and wraparound independently.
    rng = torch.Generator().manual_seed(2026)
    x = torch.randn(2, 3, 32, 32, generator=rng)
    z = torch.randn(x.shape, generator=rng)
    padding = size // 2
    spatial = F.conv2d(
        F.pad(x, (padding,) * 4, mode="circular"),
        expected.expand(3, 1, size, size),
        groups=3,
    )
    torch.testing.assert_close(physics.A(x), spatial, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(physics.A(torch.ones_like(x)), torch.ones_like(x))
    torch.testing.assert_close(
        (physics.A(x) * z).sum(), (x * physics.A_adjoint(z)).sum(),
        atol=2e-5, rtol=1e-5,
    )
    torch.testing.assert_close(physics.AT(z), physics.A_adjoint(z))


@pytest.mark.parametrize("preset,size,sigma_x,sigma_y", PRESETS)
@pytest.mark.parametrize("status", ["train", "debug", "eval"])
def test_fixed_kernel_and_observation_noise(preset, size, sigma_x, sigma_y, status):
    cfg = make_config(preset, status=status, sigma_y=0.0)
    physics = get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))
    x = torch.ones(1, 3, 32, 32)
    before = physics.A(x)
    torch.testing.assert_close(physics(x), before, rtol=0, atol=0)
    physics.set_noise_model(sigma=0.05)
    assert not torch.equal(physics(x), before)
    torch.testing.assert_close(physics.A(x), before, rtol=0, atol=0)


@pytest.mark.parametrize("config_name", ["config", "config_sample"])
@pytest.mark.parametrize("preset,size,sigma_x,sigma_y", PRESETS)
def test_hydra_presets(config_name, preset, size, sigma_x, sigma_y):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs/v2")):
        cfg = compose(config_name=config_name, overrides=[
            f"problems={preset}", "data.im_size=32",
        ])
    physics = get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))
    assert physics.filter.shape[-2:] == (size, size)


@pytest.mark.parametrize("preset", [preset for preset, *_ in PRESETS])
def test_general_problem_bank_matches_standalone_presets(preset):
    bank = OmegaConf.load(ROOT / "configs/v2/problems/general_config.yaml")
    cfg = make_config(preset, status="train")
    assert bank[preset] == cfg.problems
    cfg.problems = bank[preset]
    physics = get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))
    assert torch.isfinite(physics.A(torch.ones(1, 3, 32, 32))).all()


@pytest.mark.parametrize("field,value", [
    ("kernel_size", 0), ("kernel_size", 4), ("kernel_size", 5.5),
    ("kernel_size", True), ("kernel_size", 33),
    ("sigma_kernel", 0), ("sigma_kernel", -1),
    ("sigma_kernel", float("nan")), ("sigma_kernel", float("inf")),
    ("sigma_kernel", [20, 0]), ("sigma_kernel", [20]),
])
def test_invalid_kernel_parameters(field, value):
    cfg = make_config("deb_gaussian_imagenet")
    cfg.problems[field] = value
    with pytest.raises(ValueError, match=field):
        get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))


def test_original_gaussian_operator_is_unchanged():
    cfg = make_config("deb")
    cfg.data.im_size = 64
    physics = get_physics_model(cfg.problems.name, cfg, torch.device("cpu"))
    expected = dinv.physics.blur.gaussian_blur(sigma=cfg.problems.sigma_kernel)
    torch.testing.assert_close(physics.filter, expected, rtol=0, atol=0)
