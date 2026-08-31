#!/usr/bin/env python3
"""Additional diagnostics requested in the September manuscript review.

This script uses only frozen processed artifacts.  It reports rank correlation,
delete-one-run stability, and operational alarm burden over complete recorded
traversal time; it does not reconstruct unavailable sensor channels.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "Paper/SC2027/generated_revision"
OUT = ROOT / "Paper/SC2027/generated_acceptance"
sys.path.insert(0, str(ROOT / "Paper/SC2027"))
import analysis_reviewer_revision as core


def rank_average(values):
    return pd.Series(values).rank(method="average").to_numpy(float)


def corr(a, b):
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def association_summary():
    src = pd.read_csv(ROOT / "data/tables/section16/section16_run_summary.csv")
    piv = src.pivot_table(index=["run_name", "condition", "speed_mps"],
                          columns="topic", values="mean").reset_index()
    pairs = [
        ("disturbance_vs_inlier", "/disturbance/predicted", "/slam_monitor/inlier_ratio"),
        ("blur_vs_inlier", "/perception/blur_surrogate", "/slam_monitor/inlier_ratio"),
        ("blur_vs_tracking", "/perception/blur_surrogate", "/slam_monitor/tracking_state"),
    ]
    rows = []
    for name, x, y in pairs:
        rows.append({"relationship": name, "n_runs": len(piv),
                     "pearson_r": corr(piv[x], piv[y]),
                     "spearman_rho": corr(rank_average(piv[x]), rank_average(piv[y]))})
    pd.DataFrame(rows).to_csv(OUT / "run_level_rank_correlations.csv", index=False)


def jackknife_summary():
    d = pd.read_csv(GEN / "causal_per_run_auc_deltas.csv")
    vals = d.roc_delta.to_numpy(float)
    delete_one = np.array([np.delete(vals, i).mean() for i in range(len(vals))])
    mean = vals.mean()
    pseudo = len(vals) * mean - (len(vals) - 1) * delete_one
    se = pseudo.std(ddof=1) / np.sqrt(len(vals))
    pd.DataFrame([{
        "runs": len(vals), "mean_run_auc_delta": mean,
        "delete_one_mean_min": delete_one.min(),
        "delete_one_mean_max": delete_one.max(),
        "jackknife_se": se,
        "normal_95_low": mean - 1.96 * se,
        "normal_95_high": mean + 1.96 * se,
    }]).to_csv(OUT / "delete_one_run_stability.csv", index=False)


def alarm_burden():
    causal = pd.read_csv(GEN / "section17_causal_past_only.csv")
    durations = causal.groupby("run_name").t_sec.agg(lambda x: x.max() - x.min())
    total_minutes = durations.sum() / 60.0
    ops = pd.read_csv(GEN / "one_to_one_alarm_per_run.csv")
    rows = []
    for key, g in ops.groupby(["model", "quantile", "merge_s"]):
        rows.append({
            "model": key[0], "quantile": key[1], "merge_s": key[2],
            "runs": g.run_name.nunique(), "total_traversal_minutes": total_minutes,
            "alarms": int(g.alarms.sum()), "false_alarms": int(g.false_alarms.sum()),
            "alarms_per_traversal": g.alarms.sum() / g.run_name.nunique(),
            "false_alarms_per_traversal": g.false_alarms.sum() / g.run_name.nunique(),
            "false_alarms_per_total_minute": g.false_alarms.sum() / total_minutes,
        })
    pd.DataFrame(rows).to_csv(OUT / "alarm_burden_complete_time.csv", index=False)


def per_run_calibration():
    """Report held-out Brier change per traversal for the primary task."""
    causal = pd.read_csv(GEN / "section17_causal_past_only.csv")
    data, _ = core.make_data(causal, 2.0, core.DEFINITIONS["sensitive"])
    base = core.grouped_predictions(data, core.FEATURES["visual_context"])
    fused = core.grouped_predictions(data, core.FEATURES["visual_context_disturbance"])
    rows = []
    for run, idx in data.groupby("run_name").groups.items():
        ii = np.asarray(list(idx)); y = data.loc[ii, "label_onset"].to_numpy(float)
        b0 = float(np.mean((base[ii] - y) ** 2))
        b1 = float(np.mean((fused[ii] - y) ** 2))
        rows.append({"run_name": run, "n": len(ii), "positive_rate": y.mean(),
                     "visual_context_brier": b0, "fused_brier": b1,
                     "brier_delta_fused_minus_base": b1 - b0})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(OUT / "per_run_calibration.csv", index=False)
    pd.DataFrame([{
        "runs": len(per_run),
        "runs_with_lower_fused_brier": int((per_run.brier_delta_fused_minus_base < 0).sum()),
        "mean_brier_delta": per_run.brier_delta_fused_minus_base.mean(),
        "median_brier_delta": per_run.brier_delta_fused_minus_base.median(),
        "minimum_brier_delta": per_run.brier_delta_fused_minus_base.min(),
        "maximum_brier_delta": per_run.brier_delta_fused_minus_base.max(),
    }]).to_csv(OUT / "per_run_calibration_summary.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    association_summary()
    jackknife_summary()
    alarm_burden()
    per_run_calibration()
    for path in sorted(OUT.glob("*.csv")):
        print(f"\n=== {path.name} ===")
        print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    main()
