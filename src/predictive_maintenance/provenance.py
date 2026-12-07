"""Facts that tie a trained model back to its code, data and environment."""

import hashlib
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ("scikit-learn", "xgboost", "numpy", "pandas", "joblib")


def git_state():
    """Return (commit sha, dirty flag); ('unknown', True) outside a git checkout."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, dirty


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def installed_version(package):
    """Installed version, accepting the CPU-only wheel name (xgboost-cpu); None if absent."""
    for name in (package, f"{package}-cpu"):
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return None


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        **{name: installed_version(name) for name in PACKAGES},
    }


def model_version(sha, data_md5):
    return f"{sha[:8]}-{data_md5[:8]}"
