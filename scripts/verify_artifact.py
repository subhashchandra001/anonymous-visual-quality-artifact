#!/usr/bin/env python3
"""Fast integrity and provenance checks for the anonymous artifact."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
dataset = ROOT / "data" / "section17_dataset.csv"
rows = 0
runs = set()
conditions = set()
with dataset.open(newline="") as f:
    reader = csv.DictReader(f)
    required = {"run_name", "condition", "speed_mps", "predicted_disturbance",
                "blur_surrogate", "sharpness", "feature_count", "inlier_ratio",
                "tracking_state"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    for row in reader:
        rows += 1
        runs.add(row["run_name"])
        conditions.add(row["condition"])

if rows != 28133:
    raise SystemExit(f"Unexpected synchronized-table row count: {rows}")
if len(runs) != 18:
    raise SystemExit(f"Unexpected run count: {len(runs)}")

model = ROOT / "results" / "generated_revision" / "model_results.csv"
if not model.exists():
    raise SystemExit("Missing generated model results")

summary = {
    "dataset_rows": rows,
    "dataset_runs": len(runs),
    "conditions": sorted(conditions),
    "model_results_present": True,
    "status": "verified",
}
(ROOT / "reproduced").mkdir(exist_ok=True)
(ROOT / "reproduced" / "integrity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
