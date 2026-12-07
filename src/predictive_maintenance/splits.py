"""Reproducible partitions: a held-out test set plus the development data."""

from sklearn.model_selection import train_test_split

from .config import load_params

SEED = load_params()["seed"]


def develop_split(features, target, params=None):
    """Hold out the test set; everything else is used for CV, tuning and threshold choice."""
    params = params or load_params()
    return train_test_split(
        features, target, test_size=params["split"]["test_size"], stratify=target, random_state=params["seed"]
    )  # develop_x, test_x, develop_y, test_y


def split_dataset(features, target, params=None):
    """Legacy three-way split; the test partition equals develop_split's test partition."""
    params = params or load_params()
    develop_x, test_x, develop_y, test_y = develop_split(features, target, params)
    train_x, validation_x, train_y, validation_y = train_test_split(
        develop_x,
        develop_y,
        test_size=params["split"]["validation_size"],
        stratify=develop_y,
        random_state=params["seed"],
    )
    return train_x, validation_x, test_x, train_y, validation_y, test_y
