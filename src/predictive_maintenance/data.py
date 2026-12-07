"""Download the original CSV from the UCI repository and verify its checksum."""

import argparse
import hashlib
import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import load_params
from .features import select_features

SOURCE = "https://archive.ics.uci.edu/static/public/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip"
DEFAULT_OUTPUT = Path("data/raw/ai4i2020.csv")
ATTEMPTS = 3


def _fetch(url=SOURCE, attempts=ATTEMPTS, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts:
                raise
            sleep(2 ** (attempt - 1))


def download(output: Path = DEFAULT_OUTPUT, expected_sha256=None) -> Path:
    output = Path(output)
    if expected_sha256 is None:
        expected_sha256 = load_params()["data"]["sha256"]
    archive = _fetch()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        with zipped.open("ai4i2020.csv") as csv_file:
            content = csv_file.read()
    actual = hashlib.sha256(content).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"Checksum mismatch for ai4i2020.csv: expected {expected_sha256}, got {actual}")
    frame = pd.read_csv(io.BytesIO(content))
    select_features(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content)
    print(f"Downloaded {len(frame)} rows to {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
