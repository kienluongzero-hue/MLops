"""The prediction contract and failure-state labelling shared by training and serving."""

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = FEATURES[1:]
PRODUCT_TYPES = ("L", "M", "H")

RAW_FAILURE = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET = "failure_state"

NO_FAILURE = "No Failure"
# Class index order is part of the model contract: index 0 is always "No Failure".
STATES = [NO_FAILURE, "TWF", "HDF", "PWF", "OSF"]
STATE_DESCRIPTIONS = {
    NO_FAILURE: "No failure",
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
}
# A record with several failure modes keeps the first one in this order.
MODE_PRIORITY = ["TWF", "HDF", "PWF", "OSF"]


def _require(frame, columns):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _check_inputs(frame):
    if frame[FEATURES].isna().any().any():
        raise ValueError("Required features must not contain nulls")
    if not set(frame["Type"].unique()).issubset(PRODUCT_TYPES):
        raise ValueError("Type must be L, M or H")


def assign_failure_states(raw):
    """Turn the raw AI4I flags into one failure state per record.

    Rules (documented in the report):
    - no failure mode and Machine failure = 0 -> "No Failure";
    - one or more of TWF/HDF/PWF/OSF -> the first mode in MODE_PRIORITY;
    - RNF without another mode -> "No Failure": RNF is random by design, cannot be
      learned from the inputs, and these rows carry Machine failure = 0;
    - Machine failure = 1 with no mode flag -> excluded, because no state can be named.

    Returns the labelled frame (UDI, FEATURES, TARGET) and a summary of the rules applied.
    """
    _require(raw, FEATURES + FAILURE_MODES + [RAW_FAILURE])
    _check_inputs(raw)
    flags = raw[FAILURE_MODES + [RAW_FAILURE]]
    if flags.isna().any().any() or not set(flags.stack().unique()).issubset({0, 1}):
        raise ValueError("Machine failure and failure mode flags must be binary")

    mode_count = raw[MODE_PRIORITY].sum(axis=1)
    state = raw[RAW_FAILURE].map(lambda _: NO_FAILURE)
    for mode in reversed(MODE_PRIORITY):
        state = state.mask(raw[mode] == 1, mode)
    rnf_only = (raw["RNF"] == 1) & (mode_count == 0)
    unexplained = (raw[RAW_FAILURE] == 1) & (mode_count == 0)
    keep = ~unexplained

    columns = (["UDI"] if "UDI" in raw.columns else []) + FEATURES
    labelled = raw.loc[keep, columns].copy()
    labelled[TARGET] = state[keep]
    summary = {
        "raw_rows": int(len(raw)),
        "labelled_rows": int(len(labelled)),
        "multi_mode_rows": int((mode_count > 1).sum()),
        "rnf_only_rows_as_no_failure": int(rnf_only.sum()),
        "excluded_unexplained_failures": int(unexplained.sum()),
        "excluded_udi": raw.loc[unexplained, "UDI"].astype(int).tolist() if "UDI" in raw.columns else [],
        "mode_priority": MODE_PRIORITY,
        "state_counts": {name: int((labelled[TARGET] == name).sum()) for name in STATES},
    }
    return labelled.reset_index(drop=True), summary


def select_features(frame):
    """Return the six inputs and integer state codes. The allowlist keeps flags out of X."""
    _require(frame, FEATURES + [TARGET])
    _check_inputs(frame)
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset(STATES):
        raise ValueError(f"{TARGET} must be one of {STATES}")
    codes = frame[TARGET].map({name: index for index, name in enumerate(STATES)}).astype(int)
    return frame[FEATURES].copy(), codes.rename(TARGET)
