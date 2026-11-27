"""Offline regressions for interrupted CT transfers and resumable downloads."""
import csv
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import download_lidc_idri as downloader


class Response(io.BytesIO):
    headers = {}


class BrokenResponse(Response):
    def read(self, size=-1):
        raise IncompleteRead(b"partial chunk")


def test_incomplete_chunk_is_retried(tmp_path, monkeypatch):
    responses = iter([BrokenResponse(), Response(b"complete transfer")])
    monkeypatch.setattr(downloader, "urlopen", lambda *a, **k: next(responses))
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    target = tmp_path / "series.zip"
    downloader.fetch("https://unused.invalid", target, retries=2)
    assert target.read_bytes() == b"complete transfer"
    assert not target.with_suffix(".zip.part").exists()


def test_exhausted_retries_do_not_publish_partial_file(tmp_path, monkeypatch):
    calls = []
    def open_response(*args, **kwargs):
        calls.append(1)
        return BrokenResponse()
    monkeypatch.setattr(downloader, "urlopen", open_response)
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    target = tmp_path / "series.zip"
    with pytest.raises(IncompleteRead):
        downloader.fetch("https://unused.invalid", target, retries=3)
    assert len(calls) == 3
    assert not target.exists()
    assert not target.with_suffix(".zip.part").exists()


@pytest.mark.parametrize("continue_on_error", [False, True])
def test_failed_series_resume_and_metadata(tmp_path, monkeypatch, continue_on_error):
    series = [dict(PatientID=f"LIDC-IDRI-{i:04}", StudyInstanceUID="1.2",
                   SeriesInstanceUID=f"1.2.{i}", ImageCount=1,
                   Modality="CT", Collection="LIDC-IDRI") for i in range(1, 4)]
    (tmp_path / "series.json").write_text(json.dumps(series))
    calls = []
    fail = True
    def fetch(url, target, retries=5):
        calls.append(url)
        assert retries == 2
        if fail and url.endswith("1.2.2"):
            raise IncompleteRead(b"truncated")
        with ZipFile(target, "w") as archive:
            archive.writestr("1.dcm", b"test DICOM")
    monkeypatch.setattr(downloader, "fetch", fetch)
    argv = ["download_lidc_idri", "--root", str(tmp_path), "--retries", "2"]
    if continue_on_error:
        argv.append("--continue-on-error")
    monkeypatch.setattr(sys, "argv", argv)
    if continue_on_error:
        assert downloader.main() == 1
    else:
        with pytest.raises(IncompleteRead):
            downloader.main()
    assert len(calls) == (3 if continue_on_error else 2)
    with (tmp_path / "metadata.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == (2 if continue_on_error else 1)
    failures = json.loads((tmp_path / "download_failures.json").read_text())
    assert [f["SeriesInstanceUID"] for f in failures] == ["1.2.2"]
    assert not list(tmp_path.glob(".download-*"))
    fail = False
    calls.clear()
    assert downloader.main() == 0
    assert len(calls) == (1 if continue_on_error else 2)
    assert calls[0].endswith("1.2.2")
    with (tmp_path / "metadata.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    assert json.loads((tmp_path / "download_failures.json").read_text()) == []
