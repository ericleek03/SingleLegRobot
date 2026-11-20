#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ISAACLAB_SH:-}" ]]; then
    exec bash "$ISAACLAB_SH" -p "$experiment_dir/play_trained_dc.py" "$@"
else
    exec "${PYTHON:-python}" "$experiment_dir/play_trained_dc.py" "$@"
fi
