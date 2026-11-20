#!/usr/bin/env bash
# Prompts for the checkpoint if --checkpoint was not supplied.
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ISAACLAB_SH:-}" ]]; then
    exec bash "$ISAACLAB_SH" -p "$experiment_dir/compare_checkpoint.py" "$@"
else
    exec "${PYTHON:-python}" "$experiment_dir/compare_checkpoint.py" "$@"
fi
