from predictive_maintenance.config import load_params
from predictive_maintenance.train import candidates


def test_candidates_follow_params():
    params = load_params()
    models = candidates()
    assert set(models) == set(params["models"])
    assert models["xgboost"].get_params()["max_depth"] == params["models"]["xgboost"]["max_depth"]
