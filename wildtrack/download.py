"""Download and extract the WILDTRACK annotated dataset (~7 GB).

Usage::

    python -m wildtrack.download --dst C:/data/Wildtrack

Design notes
------------
- Downloads to a ``.part`` file with HTTP Range resume, so an interrupted
  transfer (or a killed process) never loses progress.
- Verifies only that the zip is *structurally* complete (valid central
  directory), never a full CRC check. The original EPFL archive trips CRC
  checkers (``testzip``/``unzip -t``) on a harmless entry, which would otherwise
  make us discard a perfectly good download.
- Retries with backoff and tries both HTTP and HTTPS mirrors.

Manual mirrors (if EPFL is unreachable):
- https://www.epfl.ch/labs/cvlab/data/data-wildtrack/  (original)
- https://www.kaggle.com/datasets/aryashah2k/large-scale-multicamera-detection-dataset
- https://academictorrents.com/details/6d5542b0d245ff4d37680f67f2fb96750e6d8c60  (repack)

Download the zip to ``<dst>/Wildtrack_dataset_full.zip`` (or ``.part``) and re-run
this script; it will resume/verify/extract.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile

DEFAULT_URLS = [
    "http://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip",
    "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip",
]

CHUNK = 1024 * 1024  # 1 MB


def _structurally_valid_zip(path: str) -> bool:
    """True if ``path`` has a complete zip structure (not truncated/corrupt).

    Deliberately avoids ``ZipFile.testzip()``, which reports false failures on
    WILDTRACK's original archive.
    """
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def _expected_size(url: str, timeout: tuple) -> int:
    import requests

    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        return int(r.headers.get("content-length", 0))


def _download_one(url: str, part_path: str, timeout: tuple) -> int:
    import requests

    existing = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

    with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
        r.raise_for_status()
        if r.status_code == 206:
            total = existing + int(r.headers.get("content-range", "").split("/")[-1])
            mode = "ab"
        elif r.status_code == 200:
            # Server ignored Range (should not happen for EPFL). Restart.
            total = int(r.headers.get("content-length", 0))
            mode = "wb"
            existing = 0
        else:
            raise RuntimeError(f"Unexpected status {r.status_code} from {url}")

        done = existing
        with open(part_path, mode) as f:
            for chunk in r.iter_content(chunk_size=CHUNK):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    sys.stdout.write(
                        f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB "
                        f"({done * 100 // total}%)   "
                    )
                    sys.stdout.flush()
    sys.stdout.write("\n")
    sys.stdout.flush()
    return total


def download(urls: list[str], dst_zip: str, retries: int = 6, timeout: tuple = (30, 600)) -> None:
    import requests

    part = dst_zip + ".part"

    # If we already have a complete archive, use it.
    if _structurally_valid_zip(dst_zip):
        print(f"Archive {dst_zip} is already complete; skipping download.")
        return

    # A leftover .part file is resumed, never discarded.
    if os.path.isfile(part):
        print(f"Resuming from partial download ({os.path.getsize(part) / 1e9:.2f} GB).")

    last_error: Exception | None = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading from {url} (attempt {attempt}/{retries})")
                _download_one(url, part, timeout)
                if _structurally_valid_zip(part):
                    if os.path.isfile(dst_zip):
                        os.remove(dst_zip)
                    os.replace(part, dst_zip)
                    print("Download complete and verified.")
                    return
                print("Downloaded data is not a complete zip; retrying (will resume).")
            except (requests.exceptions.RequestException, RuntimeError, OSError) as e:
                last_error = e
                print(f"  attempt {attempt} failed: {e}")
            if attempt < retries:
                wait = min(2 ** attempt, 60)
                print(f"  retrying in {wait}s ...")
                time.sleep(wait)

    raise RuntimeError(f"All download attempts failed. Last error: {last_error}")


def extract(zip_path: str, dst_dir: str) -> None:
    if not _structurally_valid_zip(zip_path):
        raise zipfile.BadZipFile(
            f"{zip_path} is not a valid zip (truncated or corrupted). "
            "Delete it (and any .part file) and re-run the download."
        )
    print(f"Extracting to {dst_dir} ...")
    os.makedirs(dst_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        infos = z.infolist()
        for info in infos:
            try:
                z.extract(info, dst_dir)
            except (zipfile.BadZipFile, OSError, NotImplementedError) as e:
                print(f"  warning: skipped {info.filename}: {e}")
    print("Done.")


def verify_layout(dst_dir: str) -> None:
    """Sanity-check the expected WILDTRACK folder layout after extraction."""
    required = [
        os.path.join(dst_dir, "Image_subsets"),
        os.path.join(dst_dir, "calibrations"),
        os.path.join(dst_dir, "annotations_positions"),
    ]
    missing = [p for p in required if not os.path.isdir(p)]
    if missing:
        print("WARNING: expected folders missing after extraction:")
        for p in missing:
            print(f"  - {p}")
        print("The archive may use a different top-level layout. Inspect the extracted "
              "contents and point dataset.root at the folder containing Image_subsets/.")
    else:
        print(f"Layout OK: Image_subsets/, calibrations/, annotations_positions/ under {dst_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WILDTRACK dataset")
    parser.add_argument("--dst", default="data/Wildtrack", help="destination directory")
    parser.add_argument("--url", action="append", default=None, help="mirror URL (repeatable)")
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    zip_path = os.path.join(args.dst, "Wildtrack_dataset_full.zip")

    urls = args.url if args.url else DEFAULT_URLS
    download(urls, zip_path)
    extract(zip_path, args.dst)
    verify_layout(args.dst)
    print(f"Dataset ready at {args.dst}. Set dataset.root in config/config.yaml to this path.")


if __name__ == "__main__":
    main()
