"""Load tunable settings from params.yaml so DVC can track them."""

from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PARAMS = Path("params.yaml")


@lru_cache(maxsize=4)
def _read(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_params(path: Path = DEFAULT_PARAMS) -> dict:
    """Return the parsed params (cached; do not mutate the result)."""
    return _read(str(path))
