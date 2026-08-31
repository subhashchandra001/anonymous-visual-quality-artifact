#!/usr/bin/env python3
"""Generate the evidence figures used by the SoutheastCon manuscript."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = HERE / "generated_revision"
IMG = HERE / "Image"
IMG.mkdir(exist_ok=True)

COLORS = {"baseline": "#3B6FB6", "disturbance": "#D1495B"}


def save(fig, stem):
    fig.savefig(IMG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(IMG / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def horizon_plot():
    d = pd.read_csv(GEN / "model_results.csv")
    d = d[(d.definition == "sensitive") & (d.scheme == "leave_one_run_out")]
    names = {
        "visual_context": "Visual + context",
        "visual_context_disturbance": "+ disturbance",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for model, label in names.items():
        x = d[d.model == model].sort_values("horizon_s")
        color = COLORS["baseline" if model == "visual_context" else "disturbance"]
        marker = "o" if model == "visual_context" else "s"
        for ax, metric, title in zip(
            axes,
            ["roc_auc", "pr_auc", "brier"],
            ["ROC-AUC", "PR-AUC", "Brier (lower is better)"],
        ):
            ax.plot(x.horizon_s, x[metric], marker=marker, linewidth=1.6,
                    markersize=4, color=color, label=label)
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("Horizon (s)")
            ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_horizon_performance")


def paired_plot():
    d = pd.read_csv(GEN / "paired_run_deltas.csv", index_col=0)
    delta = d.roc_delta.sort_values()

    labels = []
    colors = []
    markers = []
    for run in delta.index:
        uneven = run.startswith("uneven")
        speed = "0.05" if "_s05_" in run else ("0.10" if "_s10_" in run else "0.15")
        rep = run.rsplit("run", 1)[-1]
        labels.append(("U" if uneven else "S") + speed[-2:] + "-" + rep)
        colors.append("#D1495B" if uneven else "#3B6FB6")
        markers.append({"0.05": "o", "0.10": "s", "0.15": "^"}[speed])

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for i, (value, color, marker) in enumerate(zip(delta, colors, markers)):
        ax.scatter(i, value, color=color, marker=marker, s=24, zorder=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(delta.mean(), color="#333333", linestyle="--", linewidth=1.0,
               label=f"Mean = {delta.mean():.3f}")
    ax.set_xticks(range(len(delta)))
    ax.set_xticklabels(labels, rotation=70, fontsize=6)
    ax.set_ylabel("ROC-AUC change")
    ax.set_xlabel("Held-out run (S=smooth, U=uneven)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_paired_run_ablation")


def persistence_plot():
    d = pd.read_csv(GEN / "persistence_sensitivity.csv")
    histories = sorted(d.history_s.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05), sharex=True, sharey=True)
    image_obj = None
    for ax, history in zip(axes, histories):
        q = d[d.history_s == history].pivot(index="fraction", columns="window_s", values="auc_gain")
        q = q.sort_index(ascending=False)
        image_obj = ax.imshow(q.to_numpy(), vmin=0.04, vmax=0.10, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(q.columns)), [f"{x:.2f}" for x in q.columns])
        ax.set_yticks(range(len(q.index)), [f"{x:.1f}" for x in q.index])
        ax.set_title(f"Stable history {history:.2f} s", fontsize=8)
        ax.set_xlabel("Persistence window (s)")
        for i in range(len(q.index)):
            for j in range(len(q.columns)):
                ax.text(j, i, f"{q.iloc[i,j]:.3f}", ha="center", va="center", fontsize=6)
    axes[0].set_ylabel("Required degraded fraction")
    cbar = fig.colorbar(image_obj, ax=axes, fraction=.025, pad=.025)
    cbar.set_label("ROC-AUC gain")
    fig.subplots_adjust(left=.08, right=.91, bottom=.22, top=.86, wspace=.15)
    save(fig, "fig_persistence_sensitivity")


def timeline_plot():
    source = pd.read_csv(ROOT / "data/processed/section17/section17_dataset.csv")
    events = pd.read_csv(GEN / "event_manifest.csv")
    events = events[(events.definition == "sensitive") & events.run_name.str.startswith("uneven")]
    anchor = events.iloc[len(events)//2]
    run = source[source.run_name == anchor.run_name].sort_values("t_sec").copy()
    raw = (
        (run.inlier_ratio < 0.985)
        | (run.tracking_state < 0.5)
        | (run.feature_count < 250.0)
        | (run.sharpness < 350.0)
    ).to_numpy()
    t = run.t_sec.to_numpy(); sustained = np.zeros(len(run), dtype=bool)
    for i in range(len(run)):
        j = np.searchsorted(t, t[i] - .25)
        sustained[i] = t[i] - t[j] >= .20 and raw[j:i+1].mean() >= .70
    run["degraded_state"] = sustained.astype(int)
    event_time = float(anchor.event_time); center = event_time - 2.0
    view = run[(run.t_sec >= center - 1.0) & (run.t_sec <= event_time + 1.0)].copy()
    x = view.t_sec - center

    fig, axes = plt.subplots(4, 1, figsize=(3.45, 3.25), sharex=True)
    series = [
        ("predicted_disturbance", "Disturbance"),
        ("sharpness", "Sharpness"),
        ("inlier_ratio", "Inlier ratio"),
        ("degraded_state", "Degraded state"),
    ]
    for ax, (column, label) in zip(axes, series):
        drawstyle = "steps-post" if column == "degraded_state" else "default"
        ax.plot(x, view[column], color="#3B6FB6", linewidth=1.0,
                drawstyle=drawstyle)
        ax.axvspan(0, 2.0, color="#D1495B", alpha=0.14)
        ax.axvline(0, color="#D1495B", linestyle="--", linewidth=0.9)
        ax.axvline(2.0, color="#222222", linestyle=":", linewidth=0.9)
        ax.set_ylabel(label, fontsize=7)
        ax.grid(True, alpha=0.2)
    axes[-1].set_xlabel("Time relative to warning observation (s)")
    axes[0].set_title("Sustained episode and preceding 2-s warning window", fontsize=8)
    fig.tight_layout(h_pad=0.25)
    save(fig, "fig_onset_timeline")


def pipeline_plot():
    fig, ax = plt.subplots(figsize=(3.45, 1.65))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = [
        (0.2, 3.7, 2.0, 1.3, "Surface contact\n+ robot motion", "#D9EAF7"),
        (0.2, 1.0, 2.0, 1.3, "OAK-D images", "#D9EAF7"),
        (3.0, 3.7, 2.3, 1.3, "Aggregate inertial\n disturbance", "#E6F2D8"),
        (3.0, 1.0, 2.3, 1.3, "Brightness and\n visual state", "#E6F2D8"),
        (6.1, 2.35, 1.8, 1.5, "Run-held-out\n predictor", "#FFF0C7"),
        (8.6, 2.35, 1.2, 1.5, "Future\n warning", "#F7D9DD"),
    ]
    for x, y, w, h, label, color in boxes:
        patch = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#555555",
                              linewidth=0.8, joinstyle="round")
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7)
    arrows = [((2.2, 4.35), (3.0, 4.35)), ((2.2, 1.65), (3.0, 1.65)),
              ((5.3, 4.35), (6.1, 3.25)), ((5.3, 1.65), (6.1, 2.95)),
              ((7.9, 3.1), (8.6, 3.1))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="#444444"))
    ax.text(5.0, 5.55, "18 runs: 2 surfaces × 3 speeds × 3 repetitions",
            ha="center", va="center", fontsize=7, fontweight="bold")
    fig.tight_layout(pad=0.15)
    save(fig, "fig_evidence_flow")


def main():
    pipeline_plot()
    horizon_plot()
    paired_plot()
    persistence_plot()
    timeline_plot()
    print(f"Wrote figures to {IMG}")


if __name__ == "__main__":
    main()
