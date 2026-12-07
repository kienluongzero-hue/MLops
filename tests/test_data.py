import hashlib
import io
import urllib.error
import zipfile

import pandas as pd
import pytest

from predictive_maintenance import data

ROW = {
    "Type": "L",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 10,
    "Machine failure": 0,
}


def _zip(name="ai4i2020.csv"):
    csv = pd.DataFrame([ROW]).to_csv(index=False).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, csv)
    return buffer.getvalue(), csv


def test_download_writes_verified_file(monkeypatch, tmp_path):
    archive, csv = _zip()
    monkeypatch.setattr(data, "_fetch", lambda: archive)
    out = data.download(tmp_path / "x.csv", expected_sha256=hashlib.sha256(csv).hexdigest())
    assert out.read_bytes() == csv


def test_download_rejects_checksum_mismatch(monkeypatch, tmp_path):
    archive, _ = _zip()
    monkeypatch.setattr(data, "_fetch", lambda: archive)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download(tmp_path / "x.csv", expected_sha256="0" * 64)
    assert not (tmp_path / "x.csv").exists()


def test_download_rejects_archive_without_csv(monkeypatch, tmp_path):
    archive, _ = _zip("other.csv")
    monkeypatch.setattr(data, "_fetch", lambda: archive)
    with pytest.raises(KeyError):
        data.download(tmp_path / "x.csv", expected_sha256="")


def test_fetch_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"ok"

    def fake_urlopen(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("boom")
        return Response()

    monkeypatch.setattr(data.urllib.request, "urlopen", fake_urlopen)
    delays = []
    assert data._fetch(sleep=delays.append) == b"ok"
    assert delays == [1, 2]


def test_fetch_gives_up_after_attempts(monkeypatch):
    def fail(url, timeout):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    with pytest.raises(urllib.error.URLError):
        data._fetch(sleep=lambda s: None)
