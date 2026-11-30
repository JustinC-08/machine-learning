"""Score target hours from completed hourly counts and a holiday calendar."""
import argparse

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import ROOT
from .features import make_features

MODEL = ROOT / "models" / "day_ahead.joblib"


def score_features(bundle, features):
    count = np.maximum(0, bundle["regressor"].predict(features[bundle["reg_columns"]]))
    risk = bundle["classifier"].predict_proba(features[bundle["clf_columns"]])[:, 1]
    return pd.DataFrame({
        "expected_rentals": count,
        "surge_score": risk,
        "alert": risk >= bundle["threshold"],
    }, index=features.index.rename("timestamp"))


def forecast(history, targets, model_path=MODEL):
    """Use the evaluated bundle with the same feature builder used in training."""
    bundle = joblib.load(model_path)
    with threadpool_limits(limits=1):
        return score_features(bundle, make_features(history, targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, help="CSV with timestamp,count")
    parser.add_argument("--targets", required=True, help="CSV with timestamp,holiday")
    parser.add_argument("--model", default=MODEL, help="Trusted local joblib artifact")
    args = parser.parse_args()
    history = pd.read_csv(args.history, index_col="timestamp")["count"]
    targets = pd.read_csv(args.targets, index_col="timestamp")["holiday"]
    print(forecast(history, targets, args.model).to_csv(float_format="%.4f"), end="")


if __name__ == "__main__":
    main()
