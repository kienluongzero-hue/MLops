"""Synthetic data with the AI4I schema, for tests and CI (no network needed)."""

import numpy as np
import pandas as pd


def make_frame(rows=1500, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], size=rows, p=[0.6, 0.3, 0.1]),
            "Air temperature [K]": rng.normal(300, 2, rows).round(1),
            "Process temperature [K]": rng.normal(310, 1.5, rows).round(1),
            "Rotational speed [rpm]": rng.normal(1500, 150, rows).round().astype(int),
            "Torque [Nm]": rng.normal(40, 10, rows).clip(3, None).round(1),
            "Tool wear [min]": rng.integers(0, 250, rows),
        }
    )
    risk = 0.08 * (frame["Torque [Nm]"] - 40) + 0.015 * (frame["Tool wear [min]"] - 120) - 5.2
    frame["Machine failure"] = (rng.random(rows) < 1 / (1 + np.exp(-risk))).astype(int)
    frame.insert(0, "UDI", range(1, rows + 1))
    return frame
