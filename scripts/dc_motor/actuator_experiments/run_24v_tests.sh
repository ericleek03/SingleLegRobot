#!/usr/bin/env bash
# Run with: bash /absolute/path/to/actuator_experiments/run_24v_tests.sh
# Activate Eric's working Isaac environment first. For a bundled installation:
# ISAACLAB_SH=/absolute/path/to/IsaacLab/isaaclab.sh bash run_24v_tests.sh
set -euo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ISAACLAB_SH:-}" ]]; then
    runner=(bash "$ISAACLAB_SH" -p)
else
    runner=("${PYTHON:-python}")
fi

if [[ "${1:-}" == "--describe" && $# -eq 1 ]]; then
    exec "${runner[@]}" "$experiment_dir/single_leg_dc_motor.py" \
        --motor-spec "$experiment_dir/motor_24v.json" --describe
fi
if [[ $# -ne 0 ]]; then
    printf 'Usage: bash %s [--describe]\n' "$0" >&2
    exit 2
fi

batch_dir="$(mktemp -d "$experiment_dir/dc_24v_tests_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
cp "$experiment_dir/motor_24v.json" "$batch_dir/motor_24v.json"
printf '24 V simulation probes: Kp=42, Kd=3.5, step=0.10 rad\nResults: %s\n' "$batch_dir"
for joint in hip_joint knee_joint; do
    printf '\nStarting %s probe...\n' "$joint"
    "${runner[@]}" "$experiment_dir/single_leg_dc_motor.py" \
        --motor-spec "$batch_dir/motor_24v.json" \
        --mode probe --joint "$joint" --kp 42 --kd 3.5 --step-rad 0.10 \
        --headless --out "$batch_dir/$joint" 2>&1 | tee "$batch_dir/${joint}_console.log"
done
printf '\nBoth probes completed. Return this whole results folder: %s\n' "$batch_dir"
