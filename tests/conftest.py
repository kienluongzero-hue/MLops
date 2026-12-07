import copy

import pytest

from predictive_maintenance.config import load_params
from predictive_maintenance.synthetic import make_frame


@pytest.fixture(scope="session")
def synthetic_frame():
    return make_frame(rows=1500, seed=0)


@pytest.fixture(scope="session")
def fast_params():
    params = copy.deepcopy(load_params())
    params["cv"] = {"folds": 3, "repeats": 1}
    params["search"]["n_iter"] = 2
    params["search"]["cv_folds"] = 2
    params["bootstrap"]["n"] = 50
    params["calibration"]["folds"] = 3
    params["models"]["random_forest"]["n_estimators"] = 30
    params["models"]["xgboost"]["n_estimators"] = 30
    params["search"]["space"]["random_forest"]["n_estimators"] = [20, 30]
    params["search"]["space"]["xgboost"]["n_estimators"] = [20, 30]
    return params


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_frame, fast_params, monkeypatch_session):
    from predictive_maintenance.train import train

    root = tmp_path_factory.mktemp("train")
    data = root / "data.csv"
    synthetic_frame.to_csv(data, index=False)
    monkeypatch_session.chdir(root)  # mlflow.db is written to the working directory
    result = train(data, root / "model.joblib", root / "metrics.json", root / "reference.csv", params=fast_params)
    return root, result


@pytest.fixture(scope="session")
def monkeypatch_session():
    with pytest.MonkeyPatch.context() as mp:
        yield mp
