"""CMMD math/protocol and CLI coverage without downloading pretrained weights."""

import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import cmmd_backend as cmmd
import compute_fid as fid
from test_compute_fid import make_run, make_ram_run, RecordingBackend


@pytest.mark.parametrize("estimator", ["biased", "unbiased"])
@pytest.mark.parametrize("block_size", [1, 3, 1024])
def test_kernel_matches_dense_equations(estimator, block_size):
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(7, 8)), rng.normal(size=(5, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)

    def kernel(a, b):
        return np.exp(-np.sum((a[:, None] - b[None, :])**2, axis=-1) / 200)

    kxx, kyy, kxy = kernel(x, x), kernel(y, y), kernel(x, y)
    if estimator == "biased":
        expected = 1000 * (kxx.mean() + kyy.mean() - 2 * kxy.mean())
    else:
        expected = 1000 * ((kxx.sum() - np.trace(kxx)) / (7 * 6)
                           + (kyy.sum() - np.trace(kyy)) / (5 * 4) - 2 * kxy.mean())
    actual = cmmd.cmmd_distance(x, y, estimator, block_size)
    assert actual == pytest.approx(expected, abs=1e-10)
    assert cmmd.cmmd_distance(y[::-1], x[::-1], estimator, block_size) == pytest.approx(actual, abs=1e-10)


def test_squared_scaled_distance_and_unbiased_negative():
    x, y = np.tile([1., 0.], (3, 1)), np.tile([0., 1.], (2, 1))
    assert cmmd.cmmd_distance(x, y) == pytest.approx(2000 * (1 - np.exp(-0.01)))
    x = np.eye(2)
    assert cmmd.cmmd_distance(x, x) == pytest.approx(0., abs=1e-10)
    assert cmmd.cmmd_distance(x, x, "unbiased") == pytest.approx(1000 * (np.exp(-0.01) - 1))


@pytest.mark.parametrize("bad", [np.ones((1, 2)), np.ones((2, 3)), np.ones(2), np.full((2, 2), np.nan)])
def test_invalid_embeddings_fail(bad):
    with pytest.raises(ValueError, match="finite 2D"):
        cmmd.cmmd_distance(np.eye(2), bad)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_preprocessing_crops_before_resizing_and_normalizes(tmp_path, mode):
    # Odd dimensions exercise the reference crop rounding. Broad color bands
    # make crop-before-resize differ visibly from CLIP's default transform.
    pixels = np.random.default_rng(3).integers(0, 256, size=(9, 14, 3), dtype=np.uint8)
    source = Image.fromarray(pixels).convert(mode)
    path = tmp_path / "image.png"
    source.save(path)
    expected = source.convert("RGB").crop((2, 0, 11, 9)).resize((336, 336), Image.Resampling.BICUBIC)
    expected = (np.asarray(expected).astype(np.float32) / 255 - np.array(cmmd.CLIP_MEAN, dtype=np.float32))
    expected /= np.array(cmmd.CLIP_STD, dtype=np.float32)
    actual = cmmd.CMMDImages([(0, str(path), 0, 0)])[0]
    np.testing.assert_allclose(actual.numpy(), expected.transpose(2, 0, 1), rtol=0, atol=0)


def test_backend_loads_correct_model_and_retains_partial_batch(tmp_path, monkeypatch):
    import torch

    batches, creation = [], []

    class Model:
        def eval(self):
            return self

        def encode_image(self, images, normalize):
            assert normalize is True
            assert images.dtype == torch.float32 and images.shape[1:] == (3, 336, 336)
            batches.append(len(images))
            output = torch.zeros((len(images), 768))
            output[:, 0] = 1
            return output

    def create_model(name, **kwargs):
        creation.append((name, kwargs))
        return Model()

    def get_cfg(name, tag):
        assert (name, tag) == ("ViT-L-14-336", "openai")
        return {"url": "official"}

    def download(cfg, prefer_hf_hub):
        assert cfg == {"url": "official"} and prefer_hf_hub is False
        return "/cache/ViT-L-14-336px.pt"

    monkeypatch.setitem(sys.modules, "open_clip", SimpleNamespace(create_model=create_model))
    monkeypatch.setitem(sys.modules, "open_clip.pretrained", SimpleNamespace(
        download_pretrained=download, get_pretrained_cfg=get_cfg))
    monkeypatch.setattr(cmmd, "version", lambda _: "test")
    backend = cmmd.CMMDBackend("cpu", 2, 0)
    assert creation[0][0] == "ViT-L-14-336"
    assert creation[0][1]["force_quick_gelu"] is True
    assert creation[0][1]["require_pretrained"] is True
    assert creation[0][1]["pretrained"] == "/cache/ViT-L-14-336px.pt"
    assert backend.metadata["estimator"] == "biased"
    run = fid.inspect_run(make_run(tmp_path / "run"))
    assert backend.statistics(run.clean).shape == (3, 768)
    assert batches == [2, 1]


class RecordingCMMD(RecordingBackend):
    metric_name = "cmmd"
    metadata = {"protocol": "CMMD", "estimator": "biased"}


@pytest.mark.parametrize("layout", ["bam", "bam_one", "ram", "LATINO", "LATINO-PRO", "TReg", "SILO"])
def test_cmmd_summary_aliases_and_existing_fid_preserved(tmp_path, layout):
    if layout == "ram":
        path = make_ram_run(tmp_path / layout)
    else:
        path = make_run(tmp_path / layout, bam=layout.startswith("bam"), steps=1 if layout == "bam_one" else 3)
    fid.evaluate_run(fid.inspect_run(path), RecordingBackend())
    before = json.loads((path / fid.SUMMARY).read_text())
    fid.evaluate_run(fid.inspect_run(path), RecordingCMMD())
    after = json.loads((path / fid.SUMMARY).read_text())
    assert all(after[key] == value for key, value in before.items())
    for key, value in before.items():
        if key.startswith("fid") and key != "fid_details":
            assert after[key.replace("fid", "cmmd")] == value
    assert after["cmmd_details"]["comparisons"]
    assert after["cmmd_details"]["estimator"] == "biased"


def test_cmmd_cli_ignores_ud2m_restrictions_and_reuses_model(tmp_path, monkeypatch):
    paths = [make_run(tmp_path / "BAM"), make_ram_run(tmp_path / "RAM")]
    Image.new("RGB", (14, 9)).save(paths[0] / "clean" / "x_00000.png")
    initializations = []

    def backend(device, batch, workers, estimator):
        initializations.append(estimator)
        result = RecordingCMMD()
        result.metadata = {"protocol": "CMMD", "estimator": estimator}
        return result

    monkeypatch.setattr(cmmd, "CMMDBackend", backend)
    assert fid.main([str(tmp_path), "--metric", "cmmd", "--fid-mode", "UD2M",
                     "--cmmd-estimator", "unbiased"]) == 0
    assert initializations == ["unbiased"]
    for path in paths:
        summary = json.loads((path / fid.SUMMARY).read_text())
        assert summary["cmmd_final"] == 30.0 and "fid_final" not in summary
        assert summary["cmmd_details"]["estimator"] == "unbiased"


def test_cmmd_dry_run_does_not_load_model(tmp_path, monkeypatch):
    path = make_run(tmp_path / "BAM")
    before = (path / fid.SUMMARY).read_bytes()
    monkeypatch.setattr(cmmd, "CMMDBackend", lambda *args: pytest.fail("No model in dry-run"))
    assert fid.main([str(path), "--metric", "CMMD", "--dry-run"]) == 0
    assert (path / fid.SUMMARY).read_bytes() == before


def test_cmmd_failure_does_not_write_partial_scores(tmp_path):
    path = make_run(tmp_path / "BAM")
    before = (path / fid.SUMMARY).read_bytes()

    class FailingCMMD(RecordingCMMD):
        def distance(self, reference, reconstructed):
            if reconstructed == "3_steps":
                raise ValueError("bad embeddings")
            return 0.2

    with pytest.raises(ValueError, match="bad embeddings"):
        fid.evaluate_run(fid.inspect_run(path), FailingCMMD())
    assert (path / fid.SUMMARY).read_bytes() == before
