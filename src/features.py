import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_MAP = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "Target": "machine_failure",
    "Failure Type": "failure_type",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
ID_COLS = ["udi", "product_id"]
LEAK_COLS = ["twf", "hdf", "pwf", "osf", "rnf", "failure_type"]
TARGET = "machine_failure"
NUM_COLS = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
CAT_COLS = ["type"]
FEAT_COLS = CAT_COLS + NUM_COLS
ENG_COLS = ["temp_diff_k", "power_w", "overstrain_proxy"]
VALID_TYPES = ("L", "M", "H")
BOUNDS = {
    "air_temp_k": (250.0, 350.0, 295.0, 305.0),
    "process_temp_k": (250.0, 380.0, 305.0, 315.0),
    "rotational_speed_rpm": (1.0, 10000.0, 1168.0, 2886.0),
    "torque_nm": (0.1, 200.0, 3.8, 76.6),
    "tool_wear_min": (0.0, 500.0, 0.0, 253.0),
}
LABELS = {
    "type": "Product Type (L/M/H)",
    "air_temp_k": "Air Temp (K)",
    "process_temp_k": "Process Temp (K)",
    "rotational_speed_rpm": "Speed (RPM)",
    "torque_nm": "Torque (Nm)",
    "tool_wear_min": "Tool Wear (min)",
    "temp_diff_k": "Temp Diff (K)",
    "power_w": "Power (W)",
    "overstrain_proxy": "Overstrain (Nm*min)",
}

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, add_eng=True):
        self.add_eng = add_eng
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        d = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEAT_COLS)
        if self.add_eng:
            d["temp_diff_k"] = d["process_temp_k"] - d["air_temp_k"]
            d["power_w"] = d["torque_nm"] * (d["rotational_speed_rpm"] * 2.0 * np.pi / 60.0)
            d["overstrain_proxy"] = d["torque_nm"] * d["tool_wear_min"]
        return d
    def get_feature_names_out(self, input_features=None):
        return np.array(FEAT_COLS + (ENG_COLS if self.add_eng else []), dtype=object)

def standardize_cols(df):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out.rename(columns={k: v for k, v in RAW_MAP.items() if k in out.columns})

def validate_df(df):
    if df is None or df.empty:
        return False, ["Input data is empty."], [], None
    w = standardize_cols(df)
    miss = [c for c in FEAT_COLS if c not in w.columns]
    if miss:
        return False, [f"Missing required columns: {', '.join(miss)}"], [], None
    w, errs, warns = w[FEAT_COLS].copy(), [], []
    if w["type"].isna().any():
        errs.append(f"Missing 'type' values. Allowed: {VALID_TYPES}.")
    else:
        w["type"] = w["type"].astype(str).str.strip().str.upper()
        bad = sorted(set(w["type"]) - set(VALID_TYPES))
        if bad:
            errs.append(f"Unknown type(s): {bad}. Allowed: {VALID_TYPES}.")
    for c in NUM_COLS:
        num = pd.to_numeric(w[c], errors="coerce")
        if (num.isna() & w[c].notna()).any():
            errs.append(f"Non-numeric values in '{c}'.")
        if w[c].isna().any():
            errs.append(f"Missing values in '{c}'.")
        w[c] = num
        if not num.isna().any():
            hmin, hmax, tmin, tmax = BOUNDS[c]
            if (~np.isfinite(num)).any() or (num < hmin).any() or (num > hmax).any():
                errs.append(f"'{c}' out of physical range [{hmin}, {hmax}].")
            elif (num < tmin).any() or (num > tmax).any():
                warns.append(f"'{c}' outside training range [{tmin}, {tmax}].")
    if not errs and (w["process_temp_k"] < w["air_temp_k"]).any():
        errs.append("Process temperature cannot be lower than Air temperature.")
    return (False, errs, warns, None) if errs else (True, [], warns, w)
