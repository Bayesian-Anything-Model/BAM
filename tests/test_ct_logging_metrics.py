"""CT omits LPIPS logging while other active operators retain it."""
from pathlib import Path
import ast
import sys
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2.tools import evaluation


def log_lpips_metric(trainer):
    # Load the trainer's pure predicate without importing its GPU/GUI training
    # dependencies (OpenCV needs libGL, absent on the CPU test node).
    path = Path(__file__).resolve().parents[1] / "src/v2/tools/trainer_CMs_general.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_log_lpips_metric")
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name](trainer)


class FakeLPIPS(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.calls = 0

    def forward(self, x, y):
        self.calls += 1
        assert x.shape[1] == y.shape[1] == 3
        return (x - y).square().mean()


@pytest.mark.parametrize("operator,channels,enabled", [
    ("tomography", 1, False), ("ct", 1, False),
    ("deblurring", 3, True), ("inpainting", 3, True),
])
def test_operator_specific_metric_logging(monkeypatch, operator, channels, enabled):
    monkeypatch.setattr(evaluation, "LearnedPerceptualImagePatchSimilarity", FakeLPIPS)
    evaluator = evaluation.MetricsEvaluator("cpu")
    trainer = SimpleNamespace(cfg=OmegaConf.create({"problems": {"name": operator}}))
    x, y = torch.rand(2, channels, 16, 16), torch.rand(2, channels, 16, 16)
    out = evaluator.run(x, y, compute_lpips=log_lpips_metric(trainer))
    assert ("lpips" in out) == enabled
    assert evaluator.loss_fn_vgg.calls == int(enabled)
    assert {"psnr", "mse", "ssim"} <= out.keys()
    # CT must not win the trainer's BestLPIPS comparison.
    if not enabled:
        assert not out.get("lpips", float("inf")) < float("inf")
    else:
        default_out = evaluator.run(x, y)
        for key in default_out:
            assert out[key] == pytest.approx(default_out[key])
    # Decisions follow a switched operator, not the initial dataset/config.
    trainer.cfg.problems.name = "super_resolution_bicubic"
    assert log_lpips_metric(trainer)
