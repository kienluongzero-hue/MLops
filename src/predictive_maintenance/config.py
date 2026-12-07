"""Load tunable settings from params.yaml so DVC can track them."""

import os
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PARAMS = Path("params.yaml")


@lru_cache(maxsize=4)
def _read(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_params(path: Path | None = None) -> dict:
    """Return the parsed params (cached; do not mutate the result).

    The PARAMS_FILE environment variable selects an alternative file (used by CI for a fast run).
    """
    return _read(str(path or os.getenv("PARAMS_FILE") or DEFAULT_PARAMS))
