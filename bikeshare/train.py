"""Run chronological model selection, freeze a decision rule and evaluate the holdout."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .data import ROOT, load_data
from .features import CALENDAR, FEATURES, HORIZON, LAGS, SURGE, make_features
from .predict import MODEL, score_features

REPORTS = ROOT / "reports"
VALID = pd.Timestamp("2012-08-01")
TEST = pd.Timestamp("2012-10-01")
CV_STARTS = pd.to_datetime(["2011-10-01", "2012-02-01", "2012-06-01"])
NAMES = {
    "reg": ["linear", "calendar_tree", "tree_7", "tree_15", "tree_31"],
    "clf": ["linear", "balanced_linear", "calendar_tree", "tree_7", "tree_15", "tree_31"],
}


def columns(name):
    return CALENDAR if name == "calendar_tree" else FEATURES


def estimator(task, name):
    if "linear" in name:
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        preprocess = ColumnTransformer([
            ("calendar", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CALENDAR),
            ("history", numeric, LAGS),
        ])
        model = Ridge(alpha=1.0) if task == "reg" else LogisticRegression(
            C=1, max_iter=1000, class_weight="balanced" if name == "balanced_linear" else None,
        )
        return make_pipeline(preprocess, model)
    leaves = 15 if name == "calendar_tree" else int(name.split("_")[-1])
    cls = HistGradientBoostingRegressor if task == "reg" else HistGradientBoostingClassifier
    return cls(max_leaf_nodes=leaves, learning_rate=0.075, max_iter=160,
               early_stopping=False, random_state=42)


def fit(task, name, X, counts):
    y = counts if task == "reg" else counts >= SURGE
    return estimator(task, name).fit(X[columns(name)], y)


def scores(task, name, model, X):
    data = X[columns(name)]
    if task == "reg":
        return np.maximum(0, model.predict(data))
    return model.predict_proba(data)[:, 1]


def best_threshold(y, score):
    precision, recall, cutoffs = precision_recall_curve(y, score)
    # The last PR point has no threshold. Prefer the higher cutoff for tied F1.
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cutoffs[np.flatnonzero(f1 == f1.max())[-1]])


def regression_metrics(y, pred):
    return {"mae": mean_absolute_error(y, pred), "rmse": root_mean_squared_error(y, pred)}


def alert_metrics(y, score, threshold):
    alert = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[False, True]).ravel()
    return {
        "threshold": threshold, "average_precision": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score), "precision": precision_score(y, alert, zero_division=0),
        "recall": recall_score(y, alert, zero_division=0), "f1": f1_score(y, alert, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def training_mask(index, first_target):
    return index < first_target - HORIZON


def weekly_forecast(X, train_y):
    return X["lag_168h"].fillna(train_y.median()).to_numpy()


def cross_validate(X, y):
    rows = []
    for start in CV_STARTS:
        train = training_mask(X.index, start)
        valid = (X.index >= start) & (X.index < start + pd.Timedelta(days=28))
        for task, names in NAMES.items():
            for name in ["last_week", *names]:
                if name == "last_week":
                    pred = weekly_forecast(X[valid], y[train])
                else:
                    model = fit(task, name, X[train], y[train])
                    pred = scores(task, name, model, X[valid])
                metric = (mean_absolute_error(y[valid], pred) if task == "reg" else
                          average_precision_score(y[valid] >= SURGE, pred))
                rows.append(dict(task=task, model=name, start=str(start.date()), n_train=int(train.sum()),
                                 n_eval=int(valid.sum()), metric=metric))
    return pd.DataFrame(rows)


def run():
    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    df = load_data()
    X = make_features(df.cnt, df.holiday)
    y = df.cnt
    cv = cross_validate(X, y)
    cv.to_csv(REPORTS / "cross_validation.csv", index=False)
    means = cv[cv.model != "last_week"].groupby(["task", "model"]).metric.mean()
    winners = {"reg": means["reg"].idxmin(), "clf": means["clf"].idxmax()}
    train = training_mask(X.index, VALID)
    valid = (X.index >= VALID) & training_mask(X.index, TEST)
    test = X.index >= TEST
    cuts = {}
    reg_rows, clf_rows = [], []
    bundle = {"surge_rentals": SURGE}
    for task, names in NAMES.items():
        for name in ["last_week", *names]:
            model = None if name == "last_week" else fit(task, name, X[train], y[train])
            for split, mask in [("validation", valid), ("test", test)]:
                if split == "test" and name not in ["last_week", winners[task]]:
                    continue
                pred = (weekly_forecast(X[mask], y[train]) if name == "last_week" else
                        scores(task, name, model, X[mask]))
                row = dict(split=split, model=name, n=int(mask.sum()))
                if task == "reg":
                    reg_rows.append(row | regression_metrics(y[mask], pred))
                    if name == winners["reg"]:
                        clf_rows.append((row | {"model": "count_forecast_at_400"}) |
                                        alert_metrics(y[mask] >= SURGE, pred, SURGE))
                else:
                    if split == "validation":
                        cuts[name] = best_threshold(y[mask] >= SURGE, pred)
                    clf_rows.append(row | alert_metrics(y[mask] >= SURGE, pred, cuts[name]))
            if name == winners[task]:
                key = "regressor" if task == "reg" else "classifier"
                bundle[key] = model
                bundle[f"{task}_columns"] = columns(name)
    bundle["threshold"] = cuts[winners["clf"]]
    joblib.dump(bundle, MODEL, compress=3)
    pd.DataFrame(reg_rows).to_csv(REPORTS / "regression.csv", index=False)
    pd.DataFrame(clf_rows).to_csv(REPORTS / "alerts.csv", index=False)
    result = score_features(bundle, X[test])
    result["actual"] = y[test]
    result["last_week"] = weekly_forecast(X[test], y[train])
    result["weather_code"] = df.weathersit[test]  # diagnostic only, observed after issue time
    result["workingday"] = X.workingday[test]
    result.to_csv(REPORTS / "test_predictions.csv", float_format="%.8f")
    metadata = {
        "models": winners, "alert_threshold": bundle["threshold"], "event_rentals": SURGE,
        "source_hours": len(df), "missing_clock_hours": len(pd.date_range(df.index.min(), df.index.max(), freq="h")) - len(df),
        "splits": {k: {"start": str(y[m].index.min()), "end": str(y[m].index.max()),
                       "hours": int(m.sum()), "surges": int((y[m] >= SURGE).sum())}
                   for k, m in [("train", train), ("validation", valid), ("test", test)]},
    }
    (REPORTS / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from .diagnostics import summarize
    summarize(result)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
