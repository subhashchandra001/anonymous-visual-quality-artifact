#!/usr/bin/env python3
"""Diagnostics requested by the sixth independent reviewer."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_reviewer_revision as core

OUT = HERE / "generated_revision"
SOURCE = pd.read_csv(core.SOURCE)


def tracking_free_state(run, limits):
    eta, feat, sharp = limits
    t = run.t_sec.to_numpy()
    raw = ((run.inlier_ratio.to_numpy() < eta) |
           (run.feature_count.to_numpy() < feat) |
           (run.sharpness.to_numpy() < sharp))
    state = np.zeros(len(run), dtype=bool)
    for i in range(len(run)):
        j = np.searchsorted(t, t[i] - .25)
        state[i] = t[i] - t[j] >= .20 and raw[j:i+1].mean() >= .70
    return state


def make_tracking_free(source, horizon=2.0):
    pieces, events = [], []
    for name, run in source.groupby("run_name", sort=True):
        run = run.sort_values("t_sec").reset_index(drop=True).copy()
        t = run.t_sec.to_numpy()
        run["elapsed_fraction"] = (t-t[0]) / max(t[-1]-t[0], 1e-9)
        run["surface_binary"] = (run.condition == "uneven_disturbance").astype(float)
        state = tracking_free_state(run, core.DEFINITIONS["sensitive"])
        onset = state & ~np.r_[False, state[:-1]]
        valid = np.zeros(len(run), dtype=bool)
        for i in np.flatnonzero(onset):
            j = np.searchsorted(t, t[i]-.5)
            if t[i]-t[j] >= .4 and not state[j:i].any():
                valid[i] = True
                events.append((name, t[i]))
        keep = []
        for i in range(len(run)):
            j = np.searchsorted(t, t[i]-.5)
            if t[i]-t[j] < .4 or state[j:i+1].any():
                continue
            stop = np.searchsorted(t, t[i]+horizon, side="right")
            if stop <= i+1 or t[stop-1] < t[i] + .8*horizon:
                continue
            row = run.iloc[i].copy()
            row["label_onset"] = int(valid[i+1:stop].any())
            keep.append(row)
        if keep:
            pieces.append(pd.DataFrame(keep))
    return pd.concat(pieces, ignore_index=True), events


def evaluate_pair(data, baseline, fused, analysis):
    rows = []
    for name, fs in [("baseline", baseline), ("fused", fused)]:
        p = core.grouped_predictions(data, fs)
        rows.append(dict(analysis=analysis, model=name, n=len(data),
                         events=np.nan, positive_rate=data.label_onset.mean(),
                         **core.scores(data.label_onset, p)))
    return rows


def residualize(values, design):
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def main():
    OUT.mkdir(exist_ok=True)
    data, events = core.make_data(SOURCE, 2.0, core.DEFINITIONS["sensitive"])
    data["surface_binary"] = (data.condition == "uneven_disturbance").astype(float)

    # Eligible class counts and definition of the pooled versus per-run estimands.
    per_run = data.groupby(["run_name", "condition", "speed_mps"]).label_onset.agg(
        eligible="size", positives="sum").reset_index()
    per_run["negatives"] = per_run.eligible - per_run.positives
    per_run["both_classes"] = (per_run.positives > 0) & (per_run.negatives > 0)
    per_run.to_csv(OUT / "eligible_counts_per_run.csv", index=False)

    base = core.FEATURES["visual_context"]
    fused = core.FEATURES["visual_context_disturbance"]
    p0, p1 = core.grouped_predictions(data, base), core.grouped_predictions(data, fused)
    metric_rows = []
    for name, p in [("visual_context", p0), ("visual_context_disturbance", p1)]:
        run_aucs = []
        for run, idx in data.groupby("run_name").groups.items():
            run_aucs.append(core.auc(data.loc[idx, "label_onset"], p[np.asarray(list(idx))]))
        metric_rows.append(dict(model=name, pooled_oof_auc=core.auc(data.label_onset, p),
                                mean_run_auc=np.nanmean(run_aucs), valid_auc_runs=np.isfinite(run_aucs).sum(),
                                total_runs=len(run_aucs)))
    pd.DataFrame(metric_rows).to_csv(OUT / "auc_estimand_audit.csv", index=False)

    results = evaluate_pair(data, base + ["surface_binary"], fused + ["surface_binary"],
                            "surface_explicit")
    tf, tf_events = make_tracking_free(SOURCE)
    tf_base = ["sharpness", "feature_count", "inlier_ratio", "brightness", "linear_speed", "angular_speed_proxy"]
    tf_fused = tf_base + ["predicted_disturbance"]
    tf_rows = evaluate_pair(tf, tf_base, tf_fused, "tracking_free_target_and_predictor")
    for row in tf_rows:
        row["events"] = len(tf_events)
    results.extend(tf_rows)
    pd.DataFrame(results).to_csv(OUT / "surface_and_tracking_sensitivity.csv", index=False)

    # Run-level association after linearly removing surface and nominal speed.
    summary = SOURCE.groupby(["run_name", "condition", "speed_mps"]).agg(
        disturbance=("predicted_disturbance", "mean"), inlier=("inlier_ratio", "mean")).reset_index()
    design = np.c_[np.ones(len(summary)), (summary.condition == "uneven_disturbance").astype(float), summary.speed_mps]
    rd = residualize(summary.disturbance.to_numpy(), design)
    ri = residualize(summary.inlier.to_numpy(), design)
    pd.DataFrame([{"n_runs": len(summary), "partial_pearson_r": np.corrcoef(rd, ri)[0, 1],
                   "adjusted_for": "surface_binary+nominal_speed"}]).to_csv(
                       OUT / "condition_adjusted_correlation.csv", index=False)

    print(per_run.to_string(index=False))
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.read_csv(OUT / "condition_adjusted_correlation.csv").to_string(index=False))


if __name__ == "__main__":
    main()
