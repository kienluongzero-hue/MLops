"""Load the serialized model and refuse bundles that do not match this code."""

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from .features import FEATURES
from .provenance import installed_version


class BundleError(RuntimeError):
    """The model artifact is missing, malformed, or incompatible with this environment."""


def _major_minor(text):
    return tuple(text.split(".")[:2])


@dataclass
class ModelBundle:
    model: object
    threshold: float
    features: list
    card: dict = field(default_factory=dict)

    @property
    def version(self):
        return self.card.get("model_version", "unknown")

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file():
            raise BundleError(f"Model artifact not found at {path}. Run training first.")
        raw = joblib.load(path)
        missing = {"model", "threshold", "features"} - set(raw)
        if missing:
            raise BundleError(f"Bundle is missing keys: {sorted(missing)}")
        if raw["features"] != FEATURES:
            raise BundleError(f"Bundle features {raw['features']} do not match the serving contract {FEATURES}")
        card_path = path.parent / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
        bundle = cls(raw["model"], float(raw["threshold"]), list(raw["features"]), card)
        bundle._check_environment()
        return bundle

    def _check_environment(self):
        trained = self.card.get("environment", {})
        for package in ("scikit-learn", "xgboost"):
            if package not in trained:
                continue
            installed = installed_version(package)
            if installed is None:
                raise BundleError(f"{package} is required by this model but is not installed")
            if _major_minor(trained[package]) == _major_minor(installed):
                continue
            message = f"{package} {trained[package]} trained vs {installed} installed"
            if trained[package].split(".")[0] != installed.split(".")[0]:
                raise BundleError("Incompatible library major version: " + message)
            warnings.warn("Library minor version differs: " + message, stacklevel=2)

    def out_of_range(self, row):
        """Names of numeric inputs outside the range seen in training (a flag, not a rejection)."""
        flagged = []
        for name, (low, high) in self.card.get("input_ranges", {}).items():
            if name in row and not low <= row[name] <= high:
                flagged.append(name)
        return flagged
