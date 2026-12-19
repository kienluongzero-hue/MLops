"""Read pipeline parameters shared by DVC stages and command-line tools."""

from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PARAMS = Path("params.yaml")


@lru_cache(maxsize=4)
def _load(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_params(path=DEFAULT_PARAMS):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Parameter file not found: {path}. Run from the repository root.")
    return _load(str(path.resolve()))
