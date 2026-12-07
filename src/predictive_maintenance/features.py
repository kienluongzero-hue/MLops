"""The prediction contract shared by training and serving."""

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = FEATURES[1:]
TARGET = "Machine failure"


def select_features(frame):
    """Use an explicit allowlist so failure mode labels cannot leak into X."""
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Required features and target must not contain nulls")
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Machine failure must be binary")
    if not set(frame["Type"].unique()).issubset({"L", "M", "H"}):
        raise ValueError("Type must be L, M or H")
    return frame[FEATURES].copy(), frame[TARGET].astype(int).copy()


# Physically motivated quantities computed from the raw sensors only (never from labels), following the
# dataset documentation: heat dissipation depends on the temperature difference, power failure on
# torque x speed, overstrain on tool wear x torque.
DERIVED_FEATURES = ["Temperature difference [K]", "Power [W]", "Wear x torque [min Nm]"]


def add_physical_features(frame):
    """Return a copy of the six raw features plus the derived ones (the serving contract is unchanged)."""
    out = frame.copy()
    out["Temperature difference [K]"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power [W]"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * 3.141592653589793 / 60
    out["Wear x torque [min Nm]"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out
