#!/usr/bin/env bash
set -euo pipefail

artifact_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$artifact_dir/scripts/verify_artifact.py"
printf 'Checked-in numerical results are in: %s\n' "$artifact_dir/results"
printf 'The full analysis programs are available in: %s\n' "$artifact_dir/scripts"
