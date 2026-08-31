#!/usr/bin/env python3
"""Leakage-resistant fixed-horizon analysis for the SoutheastCon paper."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "data/processed/section17/section17_dataset.csv"
OUT_DIR = Path(__file__).resolve().parent / "generated"
HORIZONS = (0.10, 0.25, 0.50, 1.00, 2.00)

VISUAL = ["sharpness", "feature_count", "inlier_ratio", "tracking_state"]
CONTEXT = ["brightness", "linear_speed", "angular_speed_proxy"]
DISTURBANCE = ["predicted_disturbance"]
BLUR = ["blur_surrogate"]
FEATURE_SETS = {
    "disturbance_only": DISTURBANCE,
    "visual_only": VISUAL,
    "context_only": CONTEXT,
    "visual_context": VISUAL + CONTEXT,
    "visual_context_disturbance": VISUAL + CONTEXT + DISTURBANCE,
    "full_with_blur": VISUAL + CONTEXT + DISTURBANCE + BLUR,
}


def degraded(frame: pd.DataFrame) -> np.ndarray:
    return (
        (frame["inlier_ratio"].to_numpy() < 0.985)
        | (frame["tracking_state"].to_numpy() < 0.5)
        | (frame["feature_count"].to_numpy() < 250.0)
        | (frame["sharpness"].to_numpy() < 350.0)
    )


def make_horizon_data(source: pd.DataFrame, horizon: float) -> pd.DataFrame:
    parts = []
    for run_name, run in source.groupby("run_name", sort=True):
        run = run.sort_values("t_sec").reset_index(drop=True)
        times = run["t_sec"].to_numpy()
        state = degraded(run)
        rows = []
        for i, now in enumerate(times):
            if state[i]:
                continue
            stop = np.searchsorted(times, now + horizon, side="right")
            if stop <= i + 1:
                continue
            # Require observations close to the complete requested horizon.
            if times[stop - 1] < now + 0.8 * horizon:
                continue
            future = state[i + 1:stop]
            row = run.iloc[i].copy()
            row["label_onset"] = int(future.any())
            row["horizon_s"] = horizon
            rows.append(row)
        if rows:
            parts.append(pd.DataFrame(rows))
    return pd.concat(parts, ignore_index=True)


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    z = (x - mean) / std

    def objective(beta):
        scores = z @ beta[:-1] + beta[-1]
        probs = expit(scores)
        eps = 1e-12
        loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
        penalty = 0.5 * l2 * np.sum(beta[:-1] ** 2) / len(y)
        grad_score = (probs - y) / len(y)
        grad = np.r_[z.T @ grad_score + l2 * beta[:-1] / len(y), grad_score.sum()]
        return loss + penalty, grad

    initial = np.zeros(x.shape[1] + 1)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B")
    return mean, std, result.x


def predict(x, model):
    mean, std, beta = model
    return expit(((x - mean) / std) @ beta[:-1] + beta[-1])


def roc_auc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=float)
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_p[end] == sorted_p[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, p):
    y = np.asarray(y, dtype=int)
    order = np.argsort(-np.asarray(p), kind="mergesort")
    ys = y[order]
    n_pos = ys.sum()
    if n_pos == 0:
        return np.nan
    precision = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / n_pos)


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    eps = 1e-12
    return {
        "roc_auc": roc_auc(y, p),
        "pr_auc": average_precision(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))),
    }


def leave_one_run_out(data: pd.DataFrame, features):
    predictions = np.full(len(data), np.nan)
    for run_name in sorted(data["run_name"].unique()):
        test = data["run_name"] == run_name
        train = ~test
        y_train = data.loc[train, "label_onset"].to_numpy(dtype=int)
        if len(np.unique(y_train)) < 2:
            predictions[test] = y_train.mean()
            continue
        model = fit_logistic(data.loc[train, features].to_numpy(float), y_train)
        predictions[test] = predict(data.loc[test, features].to_numpy(float), model)
    return predictions


def main():
    OUT_DIR.mkdir(exist_ok=True)
    source = pd.read_csv(IN_CSV)
    summary_rows = []
    per_run_rows = []
    datasets = []

    for horizon in HORIZONS:
        data = make_horizon_data(source, horizon)
        datasets.append(data)
        y = data["label_onset"].to_numpy(dtype=int)
        prevalence = y.mean()

        majority = np.full(len(data), prevalence)
        row = {"horizon_s": horizon, "model": "prevalence", "n": len(data),
               "n_runs": data.run_name.nunique(), "positive_rate": prevalence}
        row.update(metrics(y, majority))
        summary_rows.append(row)

        for model_name, features in FEATURE_SETS.items():
            p = leave_one_run_out(data, features)
            row = {"horizon_s": horizon, "model": model_name, "n": len(data),
                   "n_runs": data.run_name.nunique(), "positive_rate": prevalence}
            row.update(metrics(y, p))
            summary_rows.append(row)
            for run_name, idx in data.groupby("run_name").groups.items():
                idx = np.asarray(list(idx), dtype=int)
                run_y = y[idx]
                run_metrics = metrics(run_y, p[idx])
                per_run_rows.append({"horizon_s": horizon, "model": model_name,
                                     "run_name": run_name, "n": len(idx),
                                     "positive_rate": run_y.mean(), **run_metrics})

    summary = pd.DataFrame(summary_rows)
    per_run = pd.DataFrame(per_run_rows)
    all_data = pd.concat(datasets, ignore_index=True)
    summary.to_csv(OUT_DIR / "horizon_model_summary.csv", index=False)
    per_run.to_csv(OUT_DIR / "horizon_model_per_run.csv", index=False)
    all_data[["run_name", "condition", "speed_mps", "t_sec", "horizon_s", "label_onset"]].to_csv(
        OUT_DIR / "horizon_onset_manifest.csv", index=False)

    primary = summary[summary.horizon_s == 0.50].copy()
    primary.to_csv(OUT_DIR / "primary_050s_results.csv", index=False)
    payload = {
        "source_rows": int(len(source)),
        "source_runs": int(source.run_name.nunique()),
        "primary_horizon_s": 0.5,
        "primary_results": primary.to_dict(orient="records"),
    }
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(payload, indent=2))
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
