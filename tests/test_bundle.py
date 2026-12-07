import json

import joblib
import pytest

from predictive_maintenance.bundle import BundleError, ModelBundle
from predictive_maintenance.features import FEATURES
from predictive_maintenance.package import build_card


def test_trained_bundle_loads_with_card(trained, synthetic_frame, tmp_path):
    root, _ = trained
    data = tmp_path / "d.csv"
    synthetic_frame.to_csv(data, index=False)
    card = build_card(data, root / "model.joblib", root / "metrics.json", root / "reference.csv")
    (root / "model_card.json").write_text(json.dumps(card))
    bundle = ModelBundle.load(root / "model.joblib")
    assert bundle.version == card["model_version"]
    assert set(card["input_ranges"]) == set(FEATURES[1:])
    assert card["environment"]["scikit-learn"]
    assert bundle.out_of_range({"Torque [Nm]": 10_000.0}) == ["Torque [Nm]"]


def test_missing_artifact_is_rejected(tmp_path):
    with pytest.raises(BundleError, match="not found"):
        ModelBundle.load(tmp_path / "nope.joblib")


def test_wrong_features_are_rejected(tmp_path):
    joblib.dump({"model": object(), "threshold": 0.5, "features": ["a", "b"]}, tmp_path / "m.joblib")
    with pytest.raises(BundleError, match="do not match"):
        ModelBundle.load(tmp_path / "m.joblib")


def test_incompatible_major_version_is_rejected(tmp_path):
    joblib.dump({"model": object(), "threshold": 0.5, "features": FEATURES}, tmp_path / "m.joblib")
    (tmp_path / "model_card.json").write_text(json.dumps({"environment": {"scikit-learn": "0.24.0"}}))
    with pytest.raises(BundleError, match="major version"):
        ModelBundle.load(tmp_path / "m.joblib")


def test_minor_version_difference_only_warns(tmp_path):
    from predictive_maintenance.provenance import installed_version

    major, minor = installed_version("scikit-learn").split(".")[:2]
    other = f"{major}.{int(minor) + 1}.0"
    joblib.dump({"model": object(), "threshold": 0.5, "features": FEATURES}, tmp_path / "m.joblib")
    (tmp_path / "model_card.json").write_text(json.dumps({"environment": {"scikit-learn": other}}))
    with pytest.warns(UserWarning, match="minor version"):
        ModelBundle.load(tmp_path / "m.joblib")


def test_xgboost_cpu_distribution_name_is_accepted(monkeypatch):
    from importlib import metadata

    from predictive_maintenance import provenance

    def fake_version(name):
        if name == "xgboost-cpu":
            return "3.4.1"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(provenance, "version", fake_version)
    assert provenance.installed_version("xgboost") == "3.4.1"
    assert provenance.installed_version("not-a-package") is None


def test_package_writes_card_and_markdown(trained, synthetic_frame, tmp_path):
    from predictive_maintenance.package import package

    root, _ = trained
    data = tmp_path / "d.csv"
    synthetic_frame.to_csv(data, index=False)
    card = package(
        data,
        root / "model.joblib",
        root / "metrics.json",
        root / "reference.csv",
        tmp_path / "card.json",
        tmp_path / "CARD.md",
    )
    text = (tmp_path / "CARD.md").read_text()
    assert card["model_version"] in text and "Intended use and limits" in text
    assert (
        "Torque [Nm]" in text
        and json.loads((tmp_path / "card.json").read_text())["model_version"] == card["model_version"]
    )
