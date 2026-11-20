#!/usr/bin/env bash
# Full hopping task with explicit DC hip/knee actuators; starts fresh PPO training.
# Run in Eric's existing working Isaac Lab + SingleLegRobot environment.
set -euo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ISAACLAB_SH:-}" ]]; then
    runner=(bash "$ISAACLAB_SH" -p)
else
    runner=("${PYTHON:-python}")
fi

headless=true
auto_play=true
describe=false
for arg in "$@"; do
    case "$arg" in
        --headless) headless=true ;;
        --gui) headless=false ;;
        --no-play) auto_play=false ;;
        --describe) describe=true ;;
        --help|-h)
            printf '%s\n' \
                'Usage: bash run_24v_hopping.sh [--headless|--gui] [--no-play] [--describe]' \
                'Default: full hopping task, NO WINDOW, 64 environments, 1200 PPO iterations.' \
                'After successful training, automatically open the final saved DC policy in a window.' \
                '--headless controls training only. Use --no-play on a machine without a display.' \
                'Optional environment variables: NUM_ENVS, MAX_ITERATIONS, KP, KD, SEED, PLAY_SECONDS.' \
                'Use PYTHON=/path/to/python or ISAACLAB_SH=/path/to/isaaclab.sh if needed.' \
                'This starts fresh training, not playback of an existing checkpoint.'
            exit 0 ;;
        *) printf 'Unknown option: %s. Use --help.\n' "$arg" >&2; exit 2 ;;
    esac
done

training_args=(--mode train --num-envs "${NUM_ENVS:-64}" \
    --max-iterations "${MAX_ITERATIONS:-1200}" --kp "${KP:-42}" --kd "${KD:-3.5}" \
    --seed "${SEED:-42}")
if "$headless"; then
    training_args+=(--headless)
fi
printf 'Windowless training: %s\n' "$headless"
printf 'Automatic windowed playback after training: %s\n' "$auto_play"
printf 'Full hopping task: fresh PPO training, 24 V datasheet approximation.\n'
printf 'Environments=%s; iterations=%s; Kp=%s; Kd=%s; seed=%s\n' \
    "${NUM_ENVS:-64}" "${MAX_ITERATIONS:-1200}" "${KP:-42}" "${KD:-3.5}" "${SEED:-42}"

if "$describe"; then
    exec "${runner[@]}" "$experiment_dir/single_leg_dc_motor.py" \
        --motor-spec "$experiment_dir/motor_24v.json" \
        "${training_args[@]}" --describe
fi

run_dir="$(mktemp -d "$experiment_dir/dc_24v_hopping_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
cp "$experiment_dir/motor_24v.json" "$run_dir/motor_24v.json"
cp "$experiment_dir/single_leg_dc_motor.py" "$run_dir/single_leg_dc_motor_snapshot.py"
cp "$experiment_dir/run_24v_hopping.sh" "$run_dir/run_24v_hopping_snapshot.sh"
printf 'Results and console log: %s\n' "$run_dir"
if "${runner[@]}" "$experiment_dir/single_leg_dc_motor.py" \
    --motor-spec "$run_dir/motor_24v.json" \
    "${training_args[@]}" \
    --out "$run_dir/training" 2>&1 | tee "$run_dir/console.log"; then
    printf '\nTraining completed. Results: %s\n' "$run_dir"
    if "$auto_play"; then
        printf 'Opening the final saved DC policy. No checkpoint path needs to be entered.\n'
        if "${runner[@]}" "$experiment_dir/play_trained_dc.py" \
            --training-dir "$run_dir/training" --out "$run_dir" \
            --seed "${SEED:-42}" --seconds "${PLAY_SECONDS:-60}"; then
            printf '\nTraining and playback completed. Results: %s\n' "$run_dir"
        else
            result=$?
            printf '\nTraining succeeded, but playback failed (exit %s). Saved training results: %s\n' \
                "$result" "$run_dir" >&2
            printf 'Retry playback with: bash "%s/play_trained_dc.sh"\n' "$experiment_dir" >&2
            exit "$result"
        fi
    else
        printf 'To watch later: bash "%s/play_trained_dc.sh"\n' "$experiment_dir"
    fi
else
    result=$?
    printf '\nTraining stopped with exit code %s. Console log: %s/console.log\n' \
        "$result" "$run_dir" >&2
    exit "$result"
fi
