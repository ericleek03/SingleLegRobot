"""Single-objective Optuna tuning of the reward weights.

Each trial: train a policy with suggested reward weights, TEST the finished policy with eval_policy.py
(no exploration noise, fixed commanded speeds), and score it with walking_score (0 to 1, higher is better).

    python scripts/tuningoptuna.py --trials 30
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys

import optuna

TASK = "Template-Singlelegrobot-Direct-v0"
TRAIN = "scripts/rsl_rl/train.py"
EVAL = "scripts/rsl_rl/eval_policy.py"
LOG_ROOT = "logs/rsl_rl/single_leg_direct"
ITERATION = 300
NUM_ENVS = 512
SEED = 42
VEL_SCALE = 0.10        # m/s: a speed error this big multiplies the score by 0.37
VEL_SCALE = 0.10
TORQUE_LIMIT = 5.46     # N·m, motor continuous rating
TORQUE_SCALE = 2.0      # N·m over the limit that multiplies the score by 0.37


# Optuna changes these cfg values. (low, high, log scale)
# Penalties are searched as positive numbers and made negative before training.
SEARCH = {
    "height_sigma": (0.01, 0.04, False),
    "rew_gait": (0.5, 5.0, False),
    "rew_clearance": (0.0, 3.0, False),
    "rew_track_vel": (1.0, 8.0, True),     # follow the commanded speed (cfg default 3.0)
    "vel_sigma": (0.07, 0.25, True),       # [m/s] how strict the speed reward is (cfg default 0.15)
    "rew_energy": (0.005, 0.05, True),
    "rew_impact": (0.01, 1.0, True),
    "rew_foot_slip": (2.0, 50.0, True),
    "rew_action_rate": (0.002, 0.05, True),
    "rew_action_rate": (0.002, 0.05, True),
    "rew_torque_rms": (0.005, 0.5, True),
}

PENALTIES = {"rew_energy", "rew_impact", "rew_foot_slip", "rew_action_rate", "rew_torque_rms"}

# short name -> TensorBoard / eval.json tag
TAGS = {"height_err": "Episode/body_height_error_cm",
        "contact": "Episode/contact_match",
        "balanced_acc": "Episode/balanced_acc",
        "clear_err": "Episode/clearance_error_cm",
        "torque_rms": "Episode/torque_rms_max_Nm",
        "impact": "Episode/impact_peak_bw",
        "power": "Episode/mean_power_W",
        "vel_err": "Episode/vel_error_ms",        # only logged on the boom / rails rig
        "cot": "Episode/cost_of_transport",}      # only logged on the boom / rails rig


def walking_score(m):
    score = m["balanced_acc"]
    if "vel_err" in m:
        score *= math.exp(-m["vel_err"] / VEL_SCALE)
    if "torque_rms" not in m:
        raise KeyError("eval.json has no Episode/torque_rms_max_Nm, so the torque limit can't be checked")
    score *= math.exp(-max(0.0, m["torque_rms"] - TORQUE_LIMIT) / TORQUE_SCALE)
    return score

def latest_checkpoint(run_dir):
    """The model file with the highest iteration number, e.g. model_299.pt."""
    files = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not files:
        raise RuntimeError(f"no checkpoint in {run_dir}, training probably crashed (see the trial log)")
    return max(files, key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))


def evaluate(run_dir, trial_number):
    """Run eval_policy.py on the trained policy and return its measurements by short name."""
    out = os.path.join(run_dir, "eval.json")
    cmd = [sys.executable, EVAL, f"--task={TASK}", "--headless", f"--checkpoint={latest_checkpoint(run_dir)}",
           f"--out={out}", f"--seed={SEED}"]
    with open(f"logs/optuna/eval_{trial_number:03d}.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    with open(out) as f:
        raw = json.load(f)
    m = {key: raw[tag] for key, tag in TAGS.items() if tag in raw}
    m["ep_len_s"] = raw["ep_len_s"]
    return m


def objective(trial):
    # 1. pick this trial's reward weights
    overrides = []
    for name, (lo, hi, log) in SEARCH.items():
        value = trial.suggest_float(name, lo, hi, log=log)
        
        if name in PENALTIES:
            value = -value
        overrides.append(f"env.{name}={value}")

    # 2. train
    run_name = f"optuna_t{trial.number:03d}"
    cmd = [sys.executable, TRAIN, f"--task={TASK}", "--headless", f"--max_iterations={ITERATION}",
           f"--num_envs={NUM_ENVS}", f"--run_name={run_name}", f"--seed={SEED}"] + overrides
    print(f"\n[trial {trial.number}] {' '.join(overrides)}")
    with open(f"logs/optuna/trial_{trial.number:03d}.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)

    runs = glob.glob(os.path.join(LOG_ROOT, f"*_{run_name}"))
    if not runs:
        raise RuntimeError(f"trial {trial.number} produced no run folder, see logs/optuna/trial_{trial.number:03d}.log")

    # 3. test the finished policy and score it
    m = evaluate(max(runs, key=os.path.getmtime), trial.number)
    for k, v in m.items():
        trial.set_user_attr(k, round(v, 4))        # saved in the CSV for your thesis tables
    s = walking_score(m)
    print(f"[trial {trial.number}] score {s:.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()

    os.makedirs("logs/optuna/plots", exist_ok=True)
    study = optuna.create_study(study_name="walk_score_torque", storage="sqlite:///logs/optuna/walk_score_torque.db",
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.RandomSampler(seed=SEED))
    study.optimize(objective, n_trials=args.trials,
                   catch=(RuntimeError, KeyError, subprocess.CalledProcessError))   # one bad trial doesn't stop the study

    best = study.best_trial
    print(f"\nbest trial {best.number}: score {best.value:.3f}")
    print("measurements:", best.user_attrs)
    print("settings:")
    for name, value in best.params.items():
        print(f"   env.{name}={-value if name in PENALTIES else value:.5g}")

    n_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if n_done >= 3:
        optuna.visualization.plot_optimization_history(study).write_html("logs/optuna/plots/history.html")
        optuna.visualization.plot_param_importances(study).write_html("logs/optuna/plots/importance.html")
        optuna.visualization.plot_slice(study).write_html("logs/optuna/plots/slice.html")
        optuna.visualization.plot_contour(study).write_html("logs/optuna/plots/contour.html")
        optuna.visualization.plot_parallel_coordinate(study).write_html("logs/optuna/plots/parallel_coordinate.html")
        print("graphs: logs/optuna/plots/*.html")

    study.trials_dataframe().to_csv("logs/optuna/hyperparameter_torque_tuned_data.csv", index=False)


if __name__ == "__main__":
    main()