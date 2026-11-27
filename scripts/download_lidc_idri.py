#!/usr/bin/env python3
"""Download public LIDC-IDRI CT DICOM series and DeepInv's metadata.csv.

Uses TCIA's public NBIA API; Python standard library only. Restarting skips
verified complete series. No images are downloaded with --catalog-only.
https://wiki.cancerimagingarchive.net/display/Public/NBIA+Search+REST+API+Guide
"""

import argparse
import csv
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def fetch(url, target, retries=5):
    """Retry failed transfers; publish only a fully received file."""
    if retries < 1:
        raise ValueError("retries must be positive")
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(retries):
        try:
            with urlopen(url, timeout=180) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
                length = response.headers.get("Content-Length")
            if length and partial.stat().st_size != int(length):
                raise IOError("Incomplete HTTP response")
            partial.replace(target)
            return
        except (OSError, ValueError, HTTPException) as error:
            # IncompleteRead (truncated chunked HTTP response) is an
            # HTTPException, not an OSError. Restart the partial transfer.
            partial.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            delay = min(2 ** attempt, 30)
            print(f"Transfer failed ({type(error).__name__}: {error}); "
                  f"retrying in {delay}s ({attempt + 2}/{retries})", file=sys.stderr, flush=True)
            time.sleep(delay)


def series_path(series):
    parts = [series["PatientID"], series["StudyInstanceUID"], series["SeriesInstanceUID"]]
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in (".", "..") for part in parts):
        raise ValueError("Unexpected path component in TCIA catalogue")
    return Path("LIDC-IDRI", *parts)


def is_complete(folder, series):
    marker = folder / ".complete.json"
    if not marker.exists():
        return False
    try:
        sizes = json.loads(marker.read_text())
        return len(sizes) == int(series["ImageCount"]) and all(
            (folder / name).is_file() and (folder / name).stat().st_size == size
            for name, size in sizes.items()
        )
    except (ValueError, OSError):
        return False


def extract_series(archive, folder, expected_count):
    """Flatten DICOM members, retaining ancillary files and checking ZIP CRCs."""
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {}
    seen = set()
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if member.is_dir():
                continue
            # Never trust paths supplied inside downloaded archives.
            name = Path(member.filename.replace("\\", "/")).name
            if name in ("", ".", "..", ".complete.json") or name in seen:
                raise ValueError(f"Unsafe or duplicate ZIP member: {member.filename}")
            seen.add(name)
            destination = folder / name
            with zipped.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target) # ZipFile checks CRC on read
            if name.lower().endswith(".dcm"):
                # DeepInv expects lowercase .dcm extensions.
                normalized = destination.with_suffix(".dcm")
                if normalized != destination:
                    destination.rename(normalized)
                sizes[normalized.name] = normalized.stat().st_size
    if len(sizes) != expected_count:
        raise ValueError(f"Expected {expected_count} DICOM slices, received {len(sizes)}")
    (folder / ".complete.json").write_text(json.dumps(sizes, indent=2) + "\n")


def write_metadata(root, series):
    """Expose only complete scans, including after an interrupted download."""
    partial = root / "metadata.csv.part"
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "Subject ID", "Study UID", "Series UID", "Modality", "File Location", "Number of Images",
        ])
        writer.writeheader()
        for item in series:
            relative = series_path(item)
            if is_complete(root / relative, item):
                writer.writerow({
                    "Subject ID": item["PatientID"], "Study UID": item["StudyInstanceUID"],
                    "Series UID": item["SeriesInstanceUID"], "Modality": "CT",
                    "File Location": str(relative), "Number of Images": item["ImageCount"],
                })
    partial.replace(root / "metadata.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("DATASETS_PATH", "./data")) / "LIDC-IDRI")
    parser.add_argument("--catalog-only", action="store_true", help="Fetch catalogue and print size; no DICOM downloads")
    parser.add_argument("--max-series", type=int, help="Download only the first N CT series for a smoke test")
    parser.add_argument("--retries", type=int, default=5, help="HTTP transfer attempts per file (default: 5)")
    parser.add_argument("--continue-on-error", action="store_true", help="Skip failed series and continue; rerun to retry missing series")
    args = parser.parse_args()
    if args.max_series is not None and args.max_series < 1:
        parser.error("--max-series must be positive")
    if args.retries < 1:
        parser.error("--retries must be positive")
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    catalogue = root / "series.json"
    if not catalogue.exists():
        fetch(API + "/getSeries?" + urlencode({"Collection": "LIDC-IDRI", "Modality": "CT", "format": "json"}), catalogue, retries=args.retries)
    series = sorted(json.loads(catalogue.read_text()), key=lambda x: (x["PatientID"], x["SeriesInstanceUID"]))
    if not series or any(x["Modality"] != "CT" or x["Collection"] != "LIDC-IDRI" for x in series):
        raise ValueError("Catalogue must contain LIDC-IDRI CT series only")
    for item in series:
        series_path(item)
    selected = series[:args.max_series]
    print(f"{len(selected)} CT series, {sum(int(x['ImageCount']) for x in selected):,} slices, "
          f"{sum(int(x.get('FileSize', 0)) for x in selected) / 2**30:.1f} GiB uncompressed", flush=True)
    (root / "SOURCE.txt").write_text(
        "LIDC-IDRI, TCIA. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX\n"
        "Armato et al. (2011), Medical Physics 38(2):915-931.\n"
        "Licensing information is in series.json and the downloaded archives.\n"
    )
    if args.catalog_only:
        return
    failures = []
    try:
        for number, item in enumerate(selected, 1):
            folder = root / series_path(item)
            if is_complete(folder, item):
                print(f"[{number}/{len(selected)}] already complete: {item['PatientID']}", flush=True)
                continue
            print(f"[{number}/{len(selected)}] downloading {item['PatientID']} / {item['SeriesInstanceUID']}", flush=True)
            try:
                with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as staging:
                    staging = Path(staging)
                    archive = staging / "series.zip"
                    fetch(API + "/getImage?" + urlencode({"SeriesInstanceUID": item["SeriesInstanceUID"]}), archive, retries=args.retries)
                    extracted = staging / "extracted"
                    extract_series(archive, extracted, int(item["ImageCount"]))
                    folder.parent.mkdir(parents=True, exist_ok=True)
                    if folder.exists():
                        raise FileExistsError(f"Incomplete directory {folder}; move it aside before retrying")
                    extracted.replace(folder)
            except (OSError, ValueError, HTTPException, BadZipFile, EOFError) as error:
                failures.append({"PatientID": item["PatientID"], "SeriesInstanceUID": item["SeriesInstanceUID"], "error": f"{type(error).__name__}: {error}"})
                print(f"FAILED {item['PatientID']} / {item['SeriesInstanceUID']}: {error}", file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    print("Rerun to resume, or add --continue-on-error to skip failed series.", file=sys.stderr)
                    raise
    finally:
        write_metadata(root, series)
        report = root / "download_failures.json"
        partial_report = report.with_suffix(".json.part")
        partial_report.write_text(json.dumps(failures, indent=2) + "\n")
        partial_report.replace(report)
    if failures:
        print(f"Finished with {len(failures)} failed series; see {report}. "
              "Rerun the same command to retry them; complete series will be skipped.", file=sys.stderr)
        print(f"Completed scans are available in {root / 'metadata.csv'}", flush=True)
        return 1
    print(f"Ready for DeepInv/BAM: {root / 'metadata.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
