"""Turn class probabilities into a failure state. Shared by training, evaluation and serving."""

import numpy as np


def failure_probability(probabilities):
    """P(any failure) = 1 - P(No Failure); class 0 is always "No Failure"."""
    return 1.0 - np.asarray(probabilities)[:, 0]


def decide(probabilities, threshold):
    """Alert when P(any failure) >= threshold; an alert names the most likely failure mode.

    Returns integer state codes (0 = "No Failure").
    """
    probabilities = np.asarray(probabilities)
    alert = failure_probability(probabilities) >= threshold
    failure_mode = 1 + np.argmax(probabilities[:, 1:], axis=1)
    return np.where(alert, failure_mode, 0)
