"""JPEG observations, pre-quantization noise, and the linear RAM operator."""

from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.physics.forward_models import get_physics_model
from src.v2.physics.jpeg import JPEGCodec
from src.v2.physics.stacked_sbm_physics import StackedJointPhysics


def config(sigma=0.01, transformed=True):
    return OmegaConf.create({
        "problems": {"name": "jpeg", "jpeg_quality": 10, "sigma_JPEG": sigma},
        "data": {"im_channels": 3, "im_size": 32, "im_transform": transformed},
        "noise": {"type": "gaussian", "sigma_y": 0.0},
        "diffusion": {"sigma_data": 0.1},
        "conditioning": {"input_normalization": "none"},
        "status": "train",
    })


@pytest.mark.parametrize("input_value,decoded", [(-1., -1.0156862745), (0., 0.0039215686), (1., 1.0235294118)])
def test_dc_quantization_matches_ud2m(input_value, decoded):
    # QF10: luma's DC step is 80. This also checks UD2M's unclipped output.
    codec = JPEGCodec(10)
    image = torch.full((1, 3, 32, 32), input_value)
    torch.testing.assert_close(codec(image), torch.full_like(image, decoded), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("transformed", [True, False])
@pytest.mark.parametrize("call", ["A", "__call__"])
def test_noise_is_applied_once_before_quantization(transformed, call):
    cfg = config(transformed=transformed)
    physics = get_physics_model("jpeg", cfg, "cpu")
    x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(7))
    if transformed:
        x = 2 * x - 1
    sigma = 0.02 if transformed else 0.01
    torch.manual_seed(123)
    noise = torch.randn_like(x) * sigma
    expected = physics.compress(x + noise)
    torch.manual_seed(123)
    actual = getattr(physics, call)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.allclose(actual, physics.compress(x) + noise)
    # The JPEG default is independent of the other tasks' global noise setting.
    assert physics.noise_model.sigma == sigma


def test_zero_noise_and_image_scale_conversion():
    x = torch.rand(1, 3, 32, 32)
    normalized = get_physics_model("jpeg", config(sigma=0), "cpu")
    unit_range = get_physics_model("jpeg", config(sigma=0, transformed=False), "cpu")
    torch.testing.assert_close(normalized.A(2*x-1), normalized.compress(2*x-1))
    torch.testing.assert_close(unit_range.A(x), (normalized.A(2*x-1)+1)/2)


def test_linearization_is_relaxed_codec_jacobian_and_has_true_adjoint():
    codec = JPEGCodec(10).double()
    x = torch.randn(2, 3, 32, 48, dtype=torch.float64)
    y = torch.randn_like(x)
    relaxed = codec(x, quantize=False) - codec(torch.zeros_like(x), quantize=False)
    torch.testing.assert_close(codec.linear(x), relaxed, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(codec.linear(2*x-y), 2*codec.linear(x)-codec.linear(y))
    torch.testing.assert_close((codec.linear(x)*y).sum(), (x*codec.adjoint(y)).sum())
    _, tangent = torch.func.jvp(lambda v: codec(v, quantize=False), (x,), (y,))
    torch.testing.assert_close(tangent, codec.linear(y), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(codec.linear(x), x)  # Chroma sampling is retained.


def test_stacked_ram_uses_linearization_and_supports_gradients():
    cfg = config()
    physics = get_physics_model("jpeg", cfg, "cpu")
    stacked = StackedJointPhysics(physics, cfg, "cpu")
    assert stacked.physics is physics.linearized
    x = torch.randn(1, 3, 32, 32, requires_grad=True)
    y = physics(x.detach())
    observation = stacked(t=torch.tensor([0.5]), y=y, xt=x.detach(), x_shape=x.shape)
    first = stacked.A(x)
    second = stacked.A(x)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    lhs = sum((a*b).sum() for a, b in zip(first, observation))
    rhs = (x * stacked.A_adjoint(observation)).sum()
    torch.testing.assert_close(lhs, rhs, atol=1e-4, rtol=1e-5)
    grad = torch.autograd.grad(sum(v.square().mean() for v in first), x)[0]
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


@pytest.mark.parametrize("name", ["config", "config_sample"])
def test_hydra_and_general_problem_bank(name):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs/v2")):
        cfg = compose(config_name=name, overrides=["problems=jpeg", "data=ffhq", "data.im_size=32"])
    bank = OmegaConf.load(ROOT / "configs/v2/problems/general_config.yaml")
    assert bank.jpeg == cfg.problems
    physics = get_physics_model(cfg.problems.name, cfg, "cpu")
    assert physics.quality == 10 and physics.noise_model.sigma == 0.02
    assert physics.A(torch.zeros(1, 3, 32, 32)).shape == (1, 3, 32, 32)


@pytest.mark.parametrize("field,value", [("jpeg_quality", 0), ("jpeg_quality", 101),
                                        ("jpeg_quality", 10.5), ("sigma_JPEG", -1),
                                        ("sigma_JPEG", float("nan"))])
def test_invalid_parameters(field, value):
    cfg = config()
    cfg.problems[field] = value
    with pytest.raises(ValueError):
        get_physics_model("jpeg", cfg, "cpu")
