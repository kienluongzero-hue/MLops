"""Reproducible train, validation, and test partitions."""

from sklearn.model_selection import train_test_split

from .config import load_params


def split_dataset(features, target, params=None):
    """Stratified 64/16/20 split by failure state, driven by params.yaml."""
    params = params or load_params()
    seed = params["seed"]
    split = params["split"]
    develop_x, test_x, develop_y, test_y = train_test_split(
        features, target, test_size=split["test_size"], stratify=target, random_state=seed
    )
    train_x, validation_x, train_y, validation_y = train_test_split(
        develop_x, develop_y, test_size=split["validation_size"], stratify=develop_y, random_state=seed
    )
    return train_x, validation_x, test_x, train_y, validation_y, test_y
