# Anonymous reproducibility artifact

This double-blind artifact supports the quantitative analyses reported in the
manuscript **Early Prediction of Visual Front-End Degradation from
Proprioceptive Disturbance**. It contains only de-identified processed data,
analysis programs, generated numerical outputs, and paper figures. It contains
no author names, affiliations, laboratory identifiers, raw-robot login paths,
or submission manuscript.

## Contents

- `data/section17_dataset.csv` — frozen synchronized table (28,133 rows) used
  as the starting point for the reported next-step analysis.
- `results/generated_revision/` — model, event, alignment, sensitivity,
  calibration, and robustness outputs.
- `results/generated_acceptance/` — additional robustness and calibration
  outputs used for the final analysis audit.
- `scripts/` — the analysis and figure-generation programs used to produce the
  reported outputs.
- `figures/` — vector figures used to inspect the main analysis results.
- `SHA256SUMS` — checksums for the frozen input, scripts, and result files.

## Reproduction

The artifact is intentionally anchored to the frozen synchronized table so
that reviewers can reproduce the reported analysis without the original large
rosbags. Use Python 3.10 or later and install the dependencies in
`requirements.txt`.

From this directory, run:

```bash
./run_analysis.sh
```

The script verifies the frozen table schema, row count, run count, and presence
of the reported model outputs, then writes an integrity summary under
`reproduced/`. The checked-in `results/` directory preserves the numerical
outputs used for the manuscript. The full analysis programs are included for
inspection and can be run individually when a Python scientific environment is
available.

The source table contains the historical field name
`predicted_disturbance`; the manuscript refers to this quantity as the
smoothed disturbance score. `angular_speed_proxy` and `linear_speed` are
condition-derived quantities, not direct angular-rate or achieved-speed
measurements. The artifact therefore does not claim axis-level disturbance
reconstruction or closed-loop speed actuation.

Raw rosbags and raw image frames are not included because of size and privacy
constraints. They can be supplied to reviewers through the conference's
supplementary-file or secure-transfer mechanism when requested.

## Anonymous repository note

The repository containing this artifact should remain anonymous during review.
The public archival repository, author information, and permanent DOI should
be added only after the review decision.
