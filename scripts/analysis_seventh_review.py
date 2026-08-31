#!/usr/bin/env python3
"""Causal-alignment, visual-trend, condition-holdout, and multiplicity audits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analysis_reviewer_revision as core

OUT = HERE / "generated_revision"
S16 = ROOT / "data/processed/section16"
TOPIC_MAP = {
    "/perception/brightness": "brightness",
    "/disturbance/predicted": "predicted_disturbance",
    "/perception/blur_surrogate": "blur_surrogate",
    "/perception/sharpness": "sharpness",
    "/slam_monitor/feature_count": "feature_count",
    "/slam_monitor/inlier_ratio": "inlier_ratio",
    "/slam_monitor/tracking_state": "tracking_state",
}


def speed_from_name(name):
    return .05 if "_s05_" in name else (.10 if "_s10_" in name else .15)


def build_causal_table():
    rows, audits = [], []
    for path in sorted(S16.glob("*_section16_samples.csv")):
        raw = pd.read_csv(path)
        name = raw.run_name.iloc[0]
        series = {topic: raw[raw.topic == topic].sort_values("t_sec") for topic in TOPIC_MAP}
        base = series["/slam_monitor/inlier_ratio"]
        arrays = {topic: (q.t_sec.to_numpy(), q.value.to_numpy()) for topic, q in series.items()}
        for t in base.t_sec.to_numpy()[:-1]:
            row = {"run_name": name,
                   "condition": "uneven_disturbance" if name.startswith("uneven") else "smooth_reference",
                   "speed_mps": speed_from_name(name), "t_sec": t}
            valid = True
            for topic, col in TOPIC_MAP.items():
                ts, vals = arrays[topic]
                past = np.searchsorted(ts, t, side="right") - 1
                nearest = np.argmin(np.abs(ts-t))
                if past < 0:
                    valid = False
                    break
                row[col] = vals[past]
                audits.append((name, topic, ts[nearest]-t, t-ts[past]))
            if valid:
                row["linear_speed"] = row["speed_mps"]
                row["angular_speed_proxy"] = row["speed_mps"]/.25
                rows.append(row)
    causal = pd.DataFrame(rows)
    causal.to_csv(OUT / "section17_causal_past_only.csv", index=False)
    audit = pd.DataFrame(audits, columns=["run_name", "topic", "nearest_offset_s", "past_age_s"])
    summary = audit.groupby("topic").agg(
        comparisons=("nearest_offset_s", "size"),
        future_nearest_fraction=("nearest_offset_s", lambda x: (x > 0).mean()),
        nearest_abs_p95_s=("nearest_offset_s", lambda x: np.quantile(np.abs(x), .95)),
        nearest_abs_max_s=("nearest_offset_s", lambda x: np.max(np.abs(x))),
        causal_past_age_p95_s=("past_age_s", lambda x: np.quantile(x, .95)),
        causal_past_age_max_s=("past_age_s", "max")).reset_index()
    summary.to_csv(OUT / "alignment_timing_audit.csv", index=False)
    return causal, summary


def add_visual_slopes(source, lag=.5):
    source = source.copy()
    cols = ["sharpness", "feature_count", "inlier_ratio"]
    for col in cols:
        source[col + "_slope_0p5s"] = np.nan
    for _, idx in source.groupby("run_name").groups.items():
        ii = np.asarray(list(idx)); q = source.loc[ii].sort_values("t_sec")
        t = q.t_sec.to_numpy()
        for col in cols:
            v = q[col].to_numpy(float); slope = np.zeros(len(q))
            for i in range(len(q)):
                j = max(0, np.searchsorted(t, t[i]-lag, side="right")-1)
                slope[i] = (v[i]-v[j])/max(t[i]-t[j], 1e-9)
            source.loc[q.index, col+"_slope_0p5s"] = slope
    return source


def model_row(data, name, features, scheme="leave_one_run_out", group="run_name"):
    p = core.grouped_predictions(data, features, group)
    return dict(analysis=scheme, model=name, n=len(data), groups=data[group].nunique(),
                positive_rate=data.label_onset.mean(), **core.scores(data.label_onset, p)), p


def main():
    OUT.mkdir(exist_ok=True)
    causal, timing = build_causal_table()
    causal = add_visual_slopes(causal)
    data, events = core.make_data(causal, 2.0, core.DEFINITIONS["sensitive"])
    base = core.FEATURES["visual_context"]
    fused = core.FEATURES["visual_context_disturbance"]
    trends = base + ["sharpness_slope_0p5s", "feature_count_slope_0p5s", "inlier_ratio_slope_0p5s"]
    rows = []
    predictions = {}
    for name, fs in [("visual_context", base), ("visual_context+slopes", trends),
                     ("visual_context+slopes+disturbance", trends+["predicted_disturbance"]),
                     ("visual_context+disturbance", fused)]:
        row, p = model_row(data, name, fs)
        rows.append(row); predictions[name] = p
    pd.DataFrame(rows).to_csv(OUT / "causal_alignment_and_trend_results.csv", index=False)

    # Hold out each entire surface-speed condition (three repetitions).
    data["condition_group"] = data.condition + "_" + data.speed_mps.astype(str)
    cond_rows = []
    for name, fs in [("visual_context", base), ("visual_context_disturbance", fused),
                     ("visual_context+slopes", trends),
                     ("visual_context+slopes+disturbance", trends+["predicted_disturbance"])]:
        row, _ = model_row(data, name, fs, "leave_one_surface_speed_condition_out", "condition_group")
        cond_rows.append(row)
    pd.DataFrame(cond_rows).to_csv(OUT / "leave_one_condition_out_results.csv", index=False)

    # Per-run effect distribution under the strictly causal reconstruction.
    p0, p1 = predictions["visual_context"], predictions["visual_context+disturbance"]
    deltas = []
    for run, idx in data.groupby("run_name").groups.items():
        ix = np.asarray(list(idx)); y = data.loc[ix, "label_onset"].to_numpy(int)
        deltas.append({"run_name": run, "condition": data.loc[ix[0], "condition"],
                       "speed_mps": data.loc[ix[0], "speed_mps"], "eligible": len(ix),
                       "positives": int(y.sum()), "roc_delta": core.auc(y,p1[ix])-core.auc(y,p0[ix])})
    d = pd.DataFrame(deltas); d.to_csv(OUT / "causal_per_run_auc_deltas.csv", index=False)
    rng_ci = np.random.default_rng(2027)
    boot_ci = d.roc_delta.to_numpy()[rng_ci.integers(0, len(d), (20000, len(d)))].mean(1)
    pd.DataFrame([{"runs": len(d), "positive_delta_runs": int((d.roc_delta>0).sum()),
                   "mean_delta": d.roc_delta.mean(), "std_delta": d.roc_delta.std(ddof=1),
                   "min_delta": d.roc_delta.min(), "max_delta": d.roc_delta.max(),
                   "bootstrap_95_low": np.quantile(boot_ci, .025),
                   "bootstrap_95_high": np.quantile(boot_ci, .975)}]).to_csv(
                       OUT / "causal_per_run_delta_summary.csv", index=False)

    # Bonferroni simultaneous interval across all five horizons examined during
    # the project, including 0.10 s and 0.25 s exploratory analyses that are not
    # shown in the compact main-paper table.
    original = add_visual_slopes(causal)
    rng = np.random.default_rng(2027); ci_rows = []
    horizons = [.1, .25, .5, 1., 2.]
    tail = .05 / (2 * len(horizons))
    for h in horizons:
        q, _ = core.make_data(original, h, core.DEFINITIONS["sensitive"])
        a = core.grouped_predictions(q, base); b = core.grouped_predictions(q, fused)
        run_d = []
        for _, idx in q.groupby("run_name").groups.items():
            ix=np.asarray(list(idx)); y=q.loc[ix,"label_onset"].to_numpy(int)
            run_d.append(core.auc(y,b[ix])-core.auc(y,a[ix]))
        run_d=np.asarray(run_d); boot=run_d[rng.integers(0,len(run_d),(20000,len(run_d)))].mean(1)
        ci_rows.append({"horizon_s":h,"mean_run_delta":run_d.mean(),
                        "bonferroni_99_low":np.quantile(boot,tail),
                        "bonferroni_99_high":np.quantile(boot,1-tail)})
    pd.DataFrame(ci_rows).to_csv(OUT / "horizon_bonferroni_intervals.csv", index=False)

    print(timing.to_string(index=False))
    print("causal rows/events", len(data), len(events))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(cond_rows).to_string(index=False))
    print(pd.read_csv(OUT/'causal_per_run_delta_summary.csv').to_string(index=False))
    print(pd.read_csv(OUT/'horizon_bonferroni_intervals.csv').to_string(index=False))


if __name__ == "__main__":
    main()
