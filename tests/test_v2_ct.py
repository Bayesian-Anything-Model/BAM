"""CT adjoint/JVP, real DICOM HU decoding, splits, and downloader restart tests."""
from pathlib import Path
import csv
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.physics.forward_models import get_physics_model
from src.v2.physics.stacked_sbm_physics import StackedJointPhysics
from src.v2.datasets.datasets import get_datasets
from scripts.download_lidc_idri import extract_series, is_complete, write_metadata, series_path


def config(preset="ct"):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs/v2")):
        return compose(config_name="config", overrides=[
            f"problems={preset}", "data=lidc_idri", "noise=ct", "data.im_size=16",
        ])


@pytest.mark.parametrize("preset,angles,sigma", [("ct", 51, 2e-4), ("ct_train", 10, 0.01)])
def test_ct_physics(preset, angles, sigma):
    cfg = config(preset)
    assert cfg.noise.sigma_y == sigma
    p = get_physics_model(cfg.problems.name, cfg, "cpu")
    assert len(p.forward_model.theta) == angles
    assert p.forward_model.theta.min() == 0
    assert p.forward_model.theta.max() < 180
    x = torch.randn(2, 1, 16, 16)
    y = p.A(x)
    assert y.ndim == 4 and y.shape[:2] == (2, 1) and angles in y.shape[2:]
    z = torch.randn_like(y)
    torch.testing.assert_close((y*z).sum(), (x*p.A_adjoint(z)).sum(), atol=2e-5, rtol=1e-5)
    p.set_noise_model(sigma=0)
    torch.testing.assert_close(p(x), y)
    p.set_noise_model(sigma=0.05)
    torch.manual_seed(42)
    noisy = p(x)
    torch.manual_seed(42)
    torch.testing.assert_close(noisy, y + 0.05*torch.randn_like(y))
    variable = x.clone().requires_grad_()
    score = torch.autograd.grad(p.logpyx(variable, noisy).sum(), variable)[0]
    torch.testing.assert_close(p.grad_logpyx(x, noisy), score, atol=2e-5, rtol=1e-5)
    # BAM's LSD loss uses autograd.functional.jvp (double backward).
    tangent = torch.randn_like(x)
    normal = lambda v: p.A_adjoint(p.A(v))
    _, derivative = torch.autograd.functional.jvp(normal, x, tangent, create_graph=True)
    torch.testing.assert_close(derivative, normal(tangent), atol=2e-5, rtol=1e-5)
    stacked = StackedJointPhysics(p, cfg, "cpu")
    stacked.set_noise_model(t=torch.tensor([0.2, 0.6]), x_shape=x.shape)
    measurement = stacked.A(x)
    assert measurement[0].shape == y.shape and measurement[1].shape == x.shape
    assert stacked.A_adjoint(measurement).shape == x.shape


def make_dicom(path):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    dcm = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    dcm.Rows = dcm.Columns = 16
    dcm.SamplesPerPixel = 1
    dcm.PhotometricInterpretation = "MONOCHROME2"
    dcm.BitsAllocated = dcm.BitsStored = 16
    dcm.HighBit = 15
    dcm.PixelRepresentation = 1
    dcm.RescaleSlope = 2
    dcm.RescaleIntercept = -1200
    pixels = np.tile(np.array([-100, 0, 500, 1000], dtype=np.int16), (16, 4))
    dcm.PixelData = pixels.tobytes()
    dcm.save_as(path, enforce_file_format=True)


def test_dicom_loading_and_splits(tmp_path):
    folder = tmp_path / "scan"
    folder.mkdir()
    for i in range(100):
        make_dicom(folder / f"{i:03}.dcm")
    with (tmp_path / "metadata.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Modality", "Subject ID", "File Location"])
        writer.writerow(["CT", "LIDC-IDRI-0001", "scan"])
    cfg = config()
    cfg.data.root = str(tmp_path)
    cfg.data.im_transform = False
    datasets = [get_datasets(cfg, s) for s in ("train", "val", "test")]
    assert [len(d) for d in datasets] == [95, 4, 1]
    assert len(set.union(*(set(d.indices) for d in datasets))) == 100
    assert np.array_equal(datasets[0].indices, get_datasets(cfg, "train").indices)
    image, label = datasets[2][0]
    assert image.shape == (1, 16, 16) and label == 0
    torch.testing.assert_close(image[0, 0, :4], torch.tensor([0., 0., 0.5, 1.]))
    cfg.data.im_transform = True
    transformed, _ = get_datasets(cfg, "test")[0]
    torch.testing.assert_close(transformed, image*2 - 1)


def test_download_archive_and_metadata(tmp_path):
    series = {"PatientID": "LIDC-IDRI-0001", "StudyInstanceUID": "1.2.3", "SeriesInstanceUID": "1.2.3.4", "ImageCount": 1}
    archive = tmp_path / "series.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("nested/001.dcm", b"synthetic dicom")
        z.writestr("LICENSE", "TCIA terms")
    folder = tmp_path / series_path(series)
    extract_series(archive, folder, 1)
    assert is_complete(folder, series)
    write_metadata(tmp_path, [series])
    rows = list(csv.DictReader((tmp_path / "metadata.csv").open()))
    assert len(rows) == 1 and rows[0]["File Location"] == str(series_path(series))
    (folder / "001.dcm").write_bytes(b"truncated")
    assert not is_complete(folder, series)
    write_metadata(tmp_path, [series])
    assert not list(csv.DictReader((tmp_path / "metadata.csv").open()))


def test_download_main_resumes_without_network(tmp_path, monkeypatch):
    import json
    from scripts import download_lidc_idri as downloader
    series = {"PatientID": "LIDC-IDRI-0001", "StudyInstanceUID": "1.2.3", "SeriesInstanceUID": "1.2.3.4", "ImageCount": 1, "Modality": "CT", "Collection": "LIDC-IDRI"}
    (tmp_path / "series.json").write_text(json.dumps([series]))
    calls = []
    def fetch(url, target, retries=5):
        calls.append(url)
        with ZipFile(target, "w") as z:
            z.writestr("1.dcm", b"DICOM fixture")
    monkeypatch.setattr(downloader, "fetch", fetch)
    monkeypatch.setattr(sys, "argv", ["download_lidc_idri", "--root", str(tmp_path)])
    downloader.main()
    downloader.main()
    assert len(calls) == 1
    assert len(list(csv.DictReader((tmp_path / "metadata.csv").open()))) == 1
