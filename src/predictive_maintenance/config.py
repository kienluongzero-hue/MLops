"""Load tunable settings from params.yaml so DVC can track them."""

import os
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PARAMS = Path("params.yaml")
REPOSITORY_PARAMS = Path(__file__).resolve().parents[2] / "params.yaml"


@lru_cache(maxsize=4)
def _read(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_params(path: Path | None = None) -> dict:
    """Return the parsed params (cached; do not mutate the result).

    Resolution order: explicit path, $PARAMS_FILE (CI uses it for a fast run), ./params.yaml, then the
    params.yaml at the repository root (so commands work from any directory of a source checkout).
    """
    chosen = path or os.getenv("PARAMS_FILE")
    if chosen:
        return _read(str(chosen))
    if DEFAULT_PARAMS.is_file():
        return _read(str(DEFAULT_PARAMS))
    return _read(str(REPOSITORY_PARAMS))
