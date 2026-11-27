"""Test result routing and summary updates without downloading model weights."""

import json
from pathlib import Path

from PIL import Image
import pytest

import compute_fid as fid


def make_run(path, steps=3, bam=True, count=3):
    path.mkdir(parents=True)
    summary = {"psnr_final": {"mean": 25.0, "n": count}, "custom_metadata": "keep"}
    if bam:
        summary["lpips_1step"] = {"mean": 0.3, "n": count}
    (path / fid.SUMMARY).write_text(json.dumps(summary, indent=2))
    (path / "metrics.csv").write_text(
        "sample_idx,num_steps\n" + "".join(f"{i},{steps}\n" for i in range(count))
    )
    directories = ["clean", f"{steps}_steps"] + (["one_step"] if bam else [])
    for directory in directories:
        (path / directory).mkdir()
        for i in range(count):
            Image.new("RGB", (8, 8), (i * 20, 40, 60)).save(path / directory / f"x_{i:05d}.png")
    # These must never be sent to Inception.
    (path / "grids").mkdir()
    Image.new("RGB", (8, 8)).save(path / "grids" / "grid.png")
    return path


class RecordingBackend:
    version = "test"

    def __init__(self):
        self.seen = []

    def statistics(self, images):
        directory = Path(images[0][1]).parent.name
        self.seen.append(directory)
        return directory

    def distance(self, clean, reconstruction):
        assert clean == "clean"
        return 10.0 if reconstruction == "one_step" else 30.0


def test_bam_evaluates_both_steps_preserving_other_metrics(tmp_path):
    path = make_run(tmp_path / "BAM")
    before = json.loads((path / fid.SUMMARY).read_text())
    backend = RecordingBackend()
    fid.evaluate_run(fid.inspect_run(path), backend)
    after = json.loads((path / fid.SUMMARY).read_text())
    assert all(after[key] == value for key, value in before.items())
    assert after["fid_1step"] == 10.0
    assert after["fid_3step"] == after["fid_final"] == 30.0
    assert backend.seen == ["clean", "one_step", "3_steps"]
    assert after["fid_details"]["comparisons"]["fid_1step"]["n_clean"] == 3
    assert after["fid_details"]["comparisons"]["fid_final"]["reconstruction_dir"] == "3_steps"


@pytest.mark.parametrize("method,steps", [("LATINO", 8), ("LATINO-PRO", 8), ("TReg", 200), ("SILO", 999)])
def test_baseline_methods_get_individual_summaries(tmp_path, method, steps):
    path = make_run(tmp_path / method / "deb" / "sigma_y_0.1", steps, bam=False)
    fid.evaluate_run(fid.inspect_run(path), RecordingBackend())
    summary = json.loads((path / fid.SUMMARY).read_text())
    assert summary["fid"] == summary["fid_final"] == summary[f"fid_{steps}step"] == 30.0
    assert "fid_1step" not in summary


def test_discovery_includes_all_methods_and_deduplicates_overlaps(tmp_path):
    bam = make_run(tmp_path / "BAM")
    baseline = make_run(tmp_path / "baselines" / "TReg", 200, bam=False)
    paths, errors = fid.discover_runs([tmp_path, bam, tmp_path / "baselines"])
    assert paths == sorted([bam, baseline])
    assert errors == []


def test_multiple_step_folders_follow_csv_for_final(tmp_path):
    path = make_run(tmp_path / "BAM", steps=2)
    (path / "3_steps").mkdir()
    for file in (path / "2_steps").iterdir():
        (path / "3_steps" / file.name).write_bytes(file.read_bytes())
    backend = RecordingBackend()
    fid.evaluate_run(fid.inspect_run(path), backend)
    summary = json.loads((path / fid.SUMMARY).read_text())
    assert set(backend.seen) == {"clean", "one_step", "2_steps", "3_steps"}
    assert summary["fid_details"]["comparisons"]["fid_final"]["reconstruction_dir"] == "2_steps"
    (path / "metrics.csv").unlink()
    with pytest.raises(ValueError, match="Multiple step folders"):
        fid.inspect_run(path)


def test_bam_final_one_step_does_not_overwrite_one_step_prediction(tmp_path):
    path = make_run(tmp_path / "BAM", steps=1)
    fid.evaluate_run(fid.inspect_run(path), RecordingBackend())
    summary = json.loads((path / fid.SUMMARY).read_text())
    assert summary["fid_1step"] == 10.0
    assert summary["fid_final"] == 30.0


@pytest.mark.parametrize("problem", ["wrong_id", "missing_clean", "missing_one_step", "wrong_count", "stale_csv", "too_few"])
def test_bad_inputs_leave_summary_untouched(tmp_path, problem):
    path = make_run(tmp_path / "BAM", count=1 if problem == "too_few" else 3)
    if problem == "wrong_id":
        (path / "3_steps" / "x_00002.png").rename(path / "3_steps" / "x_00009.png")
    elif problem == "missing_clean":
        (path / "clean").rename(path / "missing")
    elif problem == "missing_one_step":
        (path / "one_step").rename(path / "missing")
    elif problem == "wrong_count":
        data = json.loads((path / fid.SUMMARY).read_text())
        data["psnr_final"]["n"] = 2
        (path / fid.SUMMARY).write_text(json.dumps(data))
    elif problem == "stale_csv":
        (path / "metrics.csv").write_text("sample_idx,num_steps\n0,3\n1,3\n")
    before = (path / fid.SUMMARY).read_bytes()
    with pytest.raises(ValueError):
        fid.inspect_run(path)
    assert (path / fid.SUMMARY).read_bytes() == before


def test_failed_second_comparison_does_not_write_partial_fid(tmp_path):
    path = make_run(tmp_path / "BAM")
    before = (path / fid.SUMMARY).read_bytes()

    class FailingBackend(RecordingBackend):
        def distance(self, clean, reconstruction):
            if reconstruction == "3_steps":
                raise RuntimeError("bad image")
            return super().distance(clean, reconstruction)

    with pytest.raises(RuntimeError, match="bad image"):
        fid.evaluate_run(fid.inspect_run(path), FailingBackend())
    assert (path / fid.SUMMARY).read_bytes() == before


def test_run_changed_during_computation_is_not_overwritten(tmp_path):
    path = make_run(tmp_path / "BAM")
    run = fid.inspect_run(path)
    updated = {"psnr_final": {"mean": 26.0, "n": 3}}
    (path / fid.SUMMARY).write_text(json.dumps(updated))
    with pytest.raises(RuntimeError, match="Run changed"):
        fid.evaluate_run(run, RecordingBackend())
    assert json.loads((path / fid.SUMMARY).read_text()) == updated


def test_batch_continues_after_failure_and_returns_nonzero(tmp_path, monkeypatch):
    bad = make_run(tmp_path / "a_bad")
    good = make_run(tmp_path / "z_good", bam=False, steps=200)
    (bad / "clean" / "x_00002.png").unlink()
    monkeypatch.setattr(fid, "FIDBackend", lambda *args: RecordingBackend())
    assert fid.main([str(tmp_path)]) == 1
    assert "fid_final" not in json.loads((bad / fid.SUMMARY).read_text())
    assert "fid_final" in json.loads((good / fid.SUMMARY).read_text())


def test_dry_run_never_initializes_backend_or_changes_summary(tmp_path, monkeypatch):
    path = make_run(tmp_path / "BAM")
    before = (path / fid.SUMMARY).read_bytes()

    def fail(*args):
        pytest.fail("Dry run must not initialize Inception")

    monkeypatch.setattr(fid, "FIDBackend", fail)
    assert fid.main([str(path), "--dry-run"]) == 0
    assert (path / fid.SUMMARY).read_bytes() == before


def test_atomic_write_failure_preserves_original_and_cleans_tempfile(tmp_path):
    path = make_run(tmp_path / "BAM") / fid.SUMMARY
    before = path.read_bytes()
    with pytest.raises(ValueError):
        fid.atomic_write_summary(path, {"fid_final": float("nan")})
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".metrics_summary_fid_*"))


def make_ram_run(path):
    path = make_run(path, steps=1, bam=False)
    (path / "1_steps").rename(path / "reconstruction")
    for directory, prefix in (("clean", "x_clean"), ("reconstruction", "x_hat_ram")):
        for file in (path / directory).iterdir():
            file.rename(file.with_name(f"{prefix}_{file.stem.split('_')[-1]}.png"))
    summary = json.loads((path / fid.SUMMARY).read_text())
    summary["psnr_1step"] = summary["psnr_final"].copy()
    summary["lpips_1step"] = {"mean": 0.3, "n": 3}
    summary["lpips_final"] = summary["lpips_1step"].copy()
    (path / fid.SUMMARY).write_text(json.dumps(summary))
    return path


@pytest.mark.parametrize("with_csv", [True, False])
def test_ram_reconstruction_is_evaluated_once_with_all_aliases(tmp_path, with_csv):
    path = make_ram_run(tmp_path / "RAM_original" / "results" / "deb" / "sigma_y_0.1")
    if not with_csv:
        (path / "metrics.csv").unlink()
    before = json.loads((path / fid.SUMMARY).read_text())
    backend = RecordingBackend()
    fid.evaluate_run(fid.inspect_run(path), backend)
    summary = json.loads((path / fid.SUMMARY).read_text())
    assert backend.seen == ["clean", "reconstruction"]
    assert summary["fid"] == summary["fid_final"] == summary["fid_1step"] == 30.0
    assert all(summary[key] == value for key, value in before.items())
    comparisons = summary["fid_details"]["comparisons"]
    assert set(comparisons) == {"fid", "fid_final", "fid_1step"}
    for comparison in comparisons.values():
        assert comparison == {"reference_dir": "clean", "reconstruction_dir": "reconstruction",
                              "n_clean": 3, "n_reconstructed": 3}


@pytest.mark.parametrize("problem", ["wrong_id", "wrong_num_steps", "mixed_layout"])
def test_ram_invalid_inputs_are_rejected(tmp_path, problem):
    path = make_ram_run(tmp_path / "RAM")
    if problem == "wrong_id":
        (path / "reconstruction" / "x_hat_ram_00002.png").rename(
            path / "reconstruction" / "x_hat_ram_00009.png"
        )
    elif problem == "wrong_num_steps":
        (path / "metrics.csv").write_text("sample_idx,num_steps\n0,3\n1,3\n2,3\n")
    else:
        (path / "3_steps").mkdir()
    before = (path / fid.SUMMARY).read_bytes()
    with pytest.raises(ValueError):
        fid.inspect_run(path)
    assert (path / fid.SUMMARY).read_bytes() == before


def test_mixed_bam_ram_and_baseline_batch(tmp_path, monkeypatch):
    bam = make_run(tmp_path / "BAM")
    ram = make_ram_run(tmp_path / "RAM_original")
    baseline = make_run(tmp_path / "TReg", steps=200, bam=False)
    monkeypatch.setattr(fid, "FIDBackend", lambda *args: RecordingBackend())
    assert fid.main([str(tmp_path), str(ram)]) == 0
    for path in (bam, ram, baseline):
        assert json.loads((path / fid.SUMMARY).read_text())["fid_final"] == 30.0


def test_ud2m_cli_routes_to_patch_backend_and_records_protocol(tmp_path, monkeypatch):
    path = make_run(tmp_path / "BAM")

    class PatchBackend(RecordingBackend):
        protocol = "UD2M"

        def __init__(self, device, batch_size, workers, num_patches):
            super().__init__()
            self.num_patches = num_patches

        def statistics(self, images):
            self.last_num_features = 25 * len(images)
            return super().statistics(images)

    monkeypatch.setattr(fid, "UD2MFIDBackend", PatchBackend)
    assert fid.main([str(path), "--fid-mode", "ud2m"]) == 0
    summary = json.loads((path / fid.SUMMARY).read_text())
    assert summary["fid_1step"] == 10.0
    assert summary["fid_3step"] == summary["fid_final"] == 30.0
    metadata = summary["fid_details"]
    assert metadata["protocol"] == "UD2M"
    assert metadata["backend"] == "pyiqa"
    assert metadata["resize"] == "clean"
    assert metadata["image_unit"] == "patch"
    assert metadata["num_patches_per_axis"] == 4
    for comparison in metadata["comparisons"].values():
        assert comparison["n_clean"] == comparison["n_reconstructed"] == 3
        assert comparison["n_clean_patches"] == comparison["n_reconstructed_patches"] == 75


def test_ud2m_dry_run_requires_no_backend(tmp_path, monkeypatch):
    path = make_run(tmp_path / "BAM")
    before = (path / fid.SUMMARY).read_bytes()

    def fail(*args):
        pytest.fail("Dry run must not load pyiqa")

    monkeypatch.setattr(fid, "UD2MFIDBackend", fail)
    assert fid.main([str(path), "--fid-mode", "UD2M", "--dry-run"]) == 0
    assert (path / fid.SUMMARY).read_bytes() == before


@pytest.mark.parametrize("size,mode,num_patches", [((8, 7), "RGB", 4), ((9, 9), "RGB", 4),
                                                    ((8, 8), "L", 4), ((8, 8), "RGB", 9)])
def test_ud2m_rejects_incompatible_image_shapes_and_formats(tmp_path, size, mode, num_patches):
    path = make_run(tmp_path / "BAM")
    Image.new(mode, size).save(path / "3_steps" / "x_00000.png")
    with pytest.raises(ValueError, match="UD2M requires"):
        fid.validate_ud2m_run(fid.inspect_run(path), num_patches)


@pytest.fixture
def original_patch_writer(monkeypatch):
    """Run the real helper; emulate only OpenCV PNG I/O on libGL-free hosts."""
    import runpy
    import sys
    from types import SimpleNamespace

    def imwrite(path, bgr):
        Image.fromarray(bgr[..., ::-1]).save(path)
        return True

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        COLOR_RGB2BGR=1, cvtColor=lambda rgb, _: rgb[..., ::-1], imwrite=imwrite,
    ))
    source = Path(fid.__file__).parent / "src/evaluations/utils.py"
    return runpy.run_path(str(source))["create_batches"]


@pytest.mark.parametrize("size,divisions", [(8, 4), (9, 4), (8, 2)])
def test_ud2m_original_grid_and_offset_patches_and_cleanup(tmp_path, original_patch_writer, size, divisions):
    import numpy as np

    directory = tmp_path / "clean"
    directory.mkdir()
    arrays = []
    for i in range(2):
        array = (np.arange(size * size * 3).reshape(size, size, 3) + i).astype(np.uint8)
        Image.fromarray(array).save(directory / f"x_clean_{i:05d}.png")
        arrays.append(array)
    captured = []
    temporary_paths = []

    def get_features(folder):
        temporary_paths.append(Path(folder))
        for p in sorted(Path(folder).glob("*.png")):
            with Image.open(p) as image:
                captured.append(np.array(image))
        return np.zeros((len(captured), 2048), dtype=np.float32)

    stats, count = fid.ud2m_statistics(fid.image_snapshot(directory), divisions,
                                     original_patch_writer, get_features, np)
    step = size // divisions
    positions = [(x, y) for x in range(0, size, step) for y in range(0, size, step)]
    positions += [(x, y) for x in range(step // 2, size - step // 2, step)
                  for y in range(step // 2, size - step // 2, step)]
    expected = [array[x:x+step, y:y+step] for array in arrays for x, y in positions]
    # File enumeration order may differ; compare all patch pixel contents.
    assert sorted((a.shape, a.tobytes()) for a in captured) == sorted((a.shape, a.tobytes()) for a in expected)
    assert count == len(expected)
    if size == 8 and divisions == 4:
        assert count == 50  # 2 * (16 grid + 9 overlapping patches)
    assert stats[0].dtype == np.float32  # Same mean precision as pyiqa.
    assert all(not p.exists() for p in temporary_paths)
    assert not (tmp_path / "clean_patch").exists()


def test_ud2m_cleans_patches_when_extraction_fails(tmp_path, original_patch_writer):
    import numpy as np

    path = make_run(tmp_path / "BAM")
    folders = []

    def fail(folder):
        folders.append(Path(folder))
        raise RuntimeError("feature extraction failed")

    with pytest.raises(RuntimeError, match="feature extraction failed"):
        fid.ud2m_statistics(fid.image_snapshot(path / "clean"), 4, original_patch_writer, fail, np)
    assert folders and all(not folder.exists() for folder in folders)
