"""Known motion deblurring: kernels are redrawn per observation only, on CPU."""

from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.physics.forward_models import get_physics_model


def config():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs/v2")):
        cfg = compose(config_name="config_sample", overrides=[
            "problems=deb", "problems.kernel_name=motion", "data=ffhq", "data.im_size=64", "noise.sigma_y=0.0",
        ])
    OmegaConf.set_struct(cfg, False)
    cfg.status = "eval"
    return cfg


@pytest.mark.parametrize("resample", [True, False])
def test_known_motion_resamples_per_image_only_at_observation(resample):
    cfg = config()
    cfg.problems.resample_kernel = resample
    physics = get_physics_model("deblurring", cfg, "cpu")
    forward = physics.forward_model
    x = torch.rand(1, 3, 64, 64).repeat(3, 1, 1, 1)
    y = physics(x)
    assert physics.forward_model is forward  # RAM's saved reference stays valid.
    torch.testing.assert_close(y, physics.A(x))
    kernels = physics.filter.clone()
    adjoint = physics.A_adjoint(y)
    for _ in range(2):
        torch.testing.assert_close(physics.A(x), y)
        torch.testing.assert_close(physics.A_adjoint(y), adjoint)
    if resample:
        assert kernels.shape[0] == 3
        assert not torch.equal(kernels[0], kernels[1])
    else:
        assert kernels.shape[0] == 1
        torch.testing.assert_close(y[0], y[1])
    next_y = physics(x)
    assert torch.equal(next_y, y) != resample
    assert torch.equal(physics.filter, kernels) != resample


@pytest.mark.parametrize("status", ["train", "debug"])
def test_resampling_does_not_change_bam_training(status):
    cfg = config()
    cfg.status = status
    physics = get_physics_model("deblurring", cfg, "cpu")
    x = torch.rand(2, 3, 64, 64)
    before = physics.A(x)
    torch.testing.assert_close(physics(x), before)
    torch.testing.assert_close(physics.A(x), before)
