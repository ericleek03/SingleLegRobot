"""Graphs from your TensorBoard logs for the single leg on the radial boom.

Reads the event files rsl_rl writes and makes PNG pages + a summary:
    01_training.png       is training healthy?    reward, episode length, collapses, noise, losses
    02_task.png           is it doing the job?    speed vs the (curriculum) command, laps, height, gait, clearance
    03_gait_timing.png    is it hopping cleanly?  landing / liftoff timing, landing speed, foot placement, impacts
    04_motor_limits.png   can the motor take it?  running RMS torque vs 5.46 Nm, cap check, power, cost of transport
    05_rewards.png        what is it paid for?    every reward term that is switched on, in its own panel
    06_randomization.png  what did DR sample?     action delay, Kp / Kd per joint (only if logged)
    summary.txt           last-20-iteration averages vs the stage gates of the tuning guide (also printed)
    <run>_scalars.csv     every logged curve of each run: one row per iteration, one column per tag

    python tbplots.py                                          # latest run
    python tbplots.py --runs 2026-12-17_16-46-08               # a specific run (folder name, part of it, or path)
    python tbplots.py --runs stage2_dir stage3_dir --labels "mild DR" "full DR"   # overlay up to 3 runs
    python tbplots.py --smooth 0.95                            # smoother lines (0 = raw)

Plots go to logs/plots/<first run name>/.
"""

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_ROOT = "logs/rsl_rl/single_leg_direct"
OUT_ROOT = "logs/plots"
BOOM_RADIUS = 1.3843        # [m] pz_level origin in the URDF (used for laps)
TORQUE_LIMIT = 5.46         # [Nm] GIM8108-6 continuous rating
LAST_N = 20                 # iterations averaged for the summary

# ---- look: one hue per run (fixed order), quiet grey for grids and limit lines ----
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK_2, INK_3, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
    "xtick.color": INK_3, "ytick.color": INK_3, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 9, "font.size": 9,
})

# short name -> TensorBoard tag (the env logs everything under Episode/, Curriculum/, DR/)
TAGS = {
    "reward": "Train/mean_reward",
    "ep_len": "Train/mean_episode_length",
    "noise": "Policy/mean_noise_std",
    "value_loss": "Loss/value_function",
    "lr": "Loss/learning_rate",
    "collapsed": "Episode_Termination/collapsed",
    "speed": "Episode/mean_speed_ms",
    "vel_err": "Episode/vel_error_ms",
    "height_err": "Episode/body_height_error_cm",
    "balanced_acc": "Episode/balanced_acc",
    "contact": "Episode/contact_match",
    "clear_err": "Episode/clearance_error_cm",
    "td_late": "Episode/touchdown_late_ms",
    "lo_late": "Episode/liftoff_late_ms",
    "td_speed": "Episode/touchdown_speed_ms",
    "land_ahead": "Episode/foot_land_ahead_cm",
    "lift_behind": "Episode/foot_liftoff_behind_cm",
    "impact": "Episode/impact_peak_bw",
    "torque_run_peak": "Episode/torque_rms_run_peak_Nm",
    "torque_rms": "Episode/torque_rms_max_Nm",
    "torque_over": "Episode/torque_over_frac",
    "power": "Episode/mean_power_W",
    "cot": "Episode/cost_of_transport",
    "speed_level": "Curriculum/speed_level",
    "cmd_slow": "Curriculum/speed_cmd_slow_ms",
    "cmd_fast": "Curriculum/speed_cmd_fast_ms",
    "delay": "DR/action_delay_steps",
}

# ---- stage gates from the tuning guide: (metric, direction, value). "<" = should stay below, ">" = above ----
GATES = {
    "1 hop on the clock": [("balanced_acc", ">", 0.85), ("clear_err", "<", 1.5), ("ep_len_s", ">", 9.5)],
    "2 full speed range": [("speed_level", ">", 0.99), ("vel_err", "<", 0.15), ("balanced_acc", ">", 0.85)],
    "4 hardware polish": [("td_speed", "<", 0.5), ("torque_over", "<", 0.001),
                          ("torque_run_peak", "<", TORQUE_LIMIT)],
}


# ------------------------------------------------------------------------------------------------- reading
def find_run(name):
    """Folder of a run: the latest one, a path, or the newest folder whose name contains `name`."""
    if name is None:
        runs = [d for d in glob.glob(os.path.join(LOG_ROOT, "*")) if glob.glob(os.path.join(d, "events.out.*"))]
        if not runs:
            raise SystemExit(f"no runs with TensorBoard files in {LOG_ROOT}")
        return max(runs, key=os.path.getmtime)
    if os.path.isdir(name):
        return name
    hits = glob.glob(os.path.join(LOG_ROOT, f"*{name}*"))
    if not hits:
        raise SystemExit(f"run '{name}' not found in {LOG_ROOT}")
    return max(hits, key=os.path.getmtime)


def read_scalars(run_dir):
    """Every scalar in the run: {tag: (iterations, values)}."""
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})     # 0 = keep every point
    acc.Reload()
    data = {}
    for tag in acc.Tags()["scalars"]:
        ev = acc.Scalars(tag)
        data[tag] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return data


class _Loader(yaml.SafeLoader):
    """Isaac Lab writes tuples as !!python/tuple; read them as lists and ignore other python tags."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: l.construct_sequence(n))
_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda l, s, n: None)


def read_env_cfg(run_dir):
    """The env cfg the run was trained with (params/env.yaml), or {} if missing."""
    try:
        with open(os.path.join(run_dir, "params", "env.yaml")) as f:
            return yaml.load(f, Loader=_Loader) or {}
    except Exception:
        return {}


def smooth(y, a):
    """TensorBoard-style exponential smoothing (a = 0 gives the raw line)."""
    if a <= 0 or len(y) < 2:
        return y
    out, last = np.empty_like(y, dtype=float), y[0]
    for i, v in enumerate(y):
        last = a * last + (1 - a) * v
        out[i] = last
    return out


# older / newer rsl_rl versions name a few tags differently
ALIASES = {"Policy/mean_noise_std": "Policy/mean_std", "Loss/value_function": "Loss/value"}


def get(run, key):
    """(iterations, values) for a short name or a full tag, or None if this run didn't log it."""
    tag = TAGS.get(key, key)
    return run["data"].get(tag, run["data"].get(ALIASES.get(tag, "")))


def last(run, key):
    """Mean of the last LAST_N values, or None."""
    if key == "ep_len_s":
        s = get(run, "ep_len")
        return None if s is None else float(np.mean(s[1][-LAST_N:])) * run["dt"]
    s = get(run, key)
    return None if s is None else float(np.mean(s[1][-LAST_N:]))


# ------------------------------------------------------------------------------------------------- drawing
def draw(ax, runs, key, title, ylabel, a, transform=None, logy=False):
    """One metric, every run in its own colour: faint raw line + smoothed line. Returns True if anything drawn."""
    found = False
    for run in runs:
        s = get(run, key)
        if s is None:
            continue
        x, y = s
        if transform is not None:
            y = transform(y, run)
        ax.plot(x, y, color=run["color"], lw=0.8, alpha=0.22)
        ax.plot(x, smooth(y, a), color=run["color"], lw=2.0, label=run["label"])
        found = True
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if logy and found:
        ax.set_yscale("log")
    if not found:
        ax.text(0.5, 0.5, "not logged in this run", transform=ax.transAxes, ha="center", va="center", color=INK_3)
    return found


def ref_line(ax, y, text, style="--"):
    """A grey limit / target line with its label at the right end."""
    ax.axhline(y, color=INK_3, lw=1.2, ls=style, zorder=1)
    ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK_2)


def ok_band(ax, lo, hi, text):
    """A grey band where the metric should sit."""
    ax.axhspan(lo, hi, color=GRID, alpha=0.7, zorder=0, lw=0)
    ax.annotate(text, xy=(1.0, hi), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK_2)


def finish(fig, axes, runs, title, subtitle, path):
    for ax in np.ravel(axes):
        if ax.get_visible():
            ax.set_xlabel("iteration")
    fig.suptitle(title, x=0.012, y=0.995, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.012, 0.952, subtitle, ha="left", fontsize=9.5, color=INK_2)
    if len(runs) > 1:
        handles = [plt.Line2D([], [], color=r["color"], lw=2.0) for r in runs]
        fig.legend(handles, [r["label"] for r in runs], loc="upper right", ncol=len(runs),
                   bbox_to_anchor=(0.995, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("  wrote", path)


# ------------------------------------------------------------------------------------------------- pages
def page_training(runs, a, out):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    draw(ax[0, 0], runs, "reward", "Mean reward", "reward per episode", a)
    if draw(ax[0, 1], runs, "ep_len", "Episode length", "seconds", a, transform=lambda y, r: y * r["dt"]):
        ref_line(ax[0, 1], runs[0]["ep_max_s"], f"full episode {runs[0]['ep_max_s']:.0f} s")
    draw(ax[0, 2], runs, "collapsed", "Collapses", "robots collapsed per log step", a)
    draw(ax[1, 0], runs, "noise", "Policy noise (exploration)", "action std", a)
    draw(ax[1, 1], runs, "value_loss", "Value loss", "loss (log)", a, logy=True)
    draw(ax[1, 2], runs, "lr", "Learning rate", "lr (log)", 0.0, logy=True)
    finish(fig, ax, runs, "Training health",
           "Healthy: reward and episode length rise and level off, collapses fall to ~0, noise shrinks slowly.",
           os.path.join(out, "01_training.png"))


def page_task(runs, a, out):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))

    # speed: the env logs |speed|, and the command is negative (= the leg's forward), so compare magnitudes.
    # The grey band is the command range the curriculum allowed at each iteration.
    if draw(ax[0, 0], runs, "speed", "Forward speed vs command", "|speed| [m/s]", a):
        slow, fast = get(runs[0], "cmd_slow"), get(runs[0], "cmd_fast")
        if slow is not None and fast is not None:
            ax[0, 0].fill_between(slow[0], np.abs(slow[1]), np.abs(np.interp(slow[0], *fast)),
                                  color=GRID, alpha=0.8, lw=0, zorder=0, label="commanded")
            ax[0, 0].annotate("grey = commanded range (curriculum)", xy=(0.01, 0.97), xycoords="axes fraction",
                              va="top", fontsize=8, color=INK_2)
        else:
            lo, hi = sorted(abs(v) for v in runs[0]["speed_cmd"])
            ok_band(ax[0, 0], lo, hi, f"commanded {lo:g} to {hi:g} m/s")
    if draw(ax[0, 1], runs, "vel_err", "Speed error", "|speed - command| [m/s]", a):
        ref_line(ax[0, 1], 0.15, "gate 0.15 m/s")
    lap = 2 * np.pi * BOOM_RADIUS

    def laps(y, run):        # mean |speed| x mean episode length / circumference
        ep = get(run, "ep_len")
        if ep is None:
            return y * run["ep_max_s"] / lap
        return y * np.interp(get(run, "speed")[0], ep[0], ep[1]) * run["dt"] / lap

    draw(ax[0, 2], runs, "speed", f"Laps per episode (circle {lap:.1f} m)", "laps", a, transform=laps)
    draw(ax[1, 0], runs, "height_err", "Body height error", "cm off standing height", a)
    key = "balanced_acc" if any(get(r, "balanced_acc") is not None for r in runs) else "contact"
    if draw(ax[1, 1], runs, key, "Gait on the clock (balanced)", "0.5 = standing still, 1 = perfect", a):
        ax[1, 1].set_ylim(0.4, 1.02)
        ref_line(ax[1, 1], 0.85, "gate 0.85")
        ref_line(ax[1, 1], 0.5, "standing still", ":")
    if draw(ax[1, 2], runs, "clear_err", "Swing clearance error", "cm short of swing height", a):
        ref_line(ax[1, 2], 1.5, "gate 1.5 cm")
    finish(fig, ax, runs, "Doing the job",
           "Speed inside the grey band, error under its gate, gait match above 0.85, height and clearance error low.",
           os.path.join(out, "02_task.png"))


def page_gait(runs, a, out):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for i, (key, title) in enumerate((("td_late", "Landing timing"), ("lo_late", "Liftoff timing"))):
        if draw(ax[0, i], runs, key, title, "ms after the clock (+ = late)", a):
            ok_band(ax[0, i], -20, 20, "within ±20 ms")
            ax[0, i].axhline(0, color=INK_3, lw=0.8)
    if draw(ax[0, 2], runs, "td_speed", "Landing speed", "foot speed down at contact [m/s]", a):
        ref_line(ax[0, 2], 0.5, "stage 4 gate 0.5 m/s")
    draw(ax[1, 0], runs, "land_ahead", "Foot lands ahead of hip", "cm (+ = ahead)", a)
    draw(ax[1, 1], runs, "lift_behind", "Foot lifts off behind hip", "cm (+ = behind)", a)
    if draw(ax[1, 2], runs, "impact", "Peak foot force", "x static load on the foot", a):
        ref_line(ax[1, 2], 5.0, "impact penalty starts at 5x")
    finish(fig, ax, runs, "Gait quality",
           "Timing inside ±20 ms, soft landings, foot lands ahead and lifts off behind the hip (a real stride).",
           os.path.join(out, "03_gait_timing.png"))


def page_motor(runs, a, out):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    key = "torque_run_peak" if any(get(r, "torque_run_peak") is not None for r in runs) else "torque_rms"
    if draw(ax[0, 0], runs, key, "Torque heating (worst joint, peak 1 s RMS)", "Nm", a):
        ref_line(ax[0, 0], TORQUE_LIMIT, f"continuous limit {TORQUE_LIMIT} Nm")
    if draw(ax[0, 1], runs, "torque_over", "Over the cap outside stance", "share of time (want 0)", a):
        ref_line(ax[0, 1], 0.0, "0 = swing cap works", ":")
    draw(ax[1, 0], runs, "power", "Mean electrical power", "W", a)
    draw(ax[1, 1], runs, "cot", "Cost of transport", "energy / (weight x distance)", a)
    finish(fig, ax, runs, "Motor limits and energy",
           "Stay under the dashed lines. Power and cost of transport: lower is better, once the leg is moving.",
           os.path.join(out, "04_motor_limits.png"))


def page_rewards(runs, a, out):
    # skip terms that are exactly 0 in every run (weight set to 0 = parked)
    terms = sorted({t for r in runs for t, (_, v) in r["data"].items()
                    if t.startswith("Episode_Reward/") and np.any(v != 0)})
    if not terms:
        print("  (no active Episode_Reward/* tags, skipping 05_rewards.png)")
        return
    cols = 3
    rows = int(np.ceil(len(terms) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(14, 2.9 * rows + 0.9), squeeze=False)
    for i, tag in enumerate(terms):
        a_ = ax[i // cols, i % cols]
        draw(a_, runs, tag, tag.split("/", 1)[1], "per second", a)
        a_.axhline(0, color=INK_3, lw=0.8)
    for j in range(len(terms), rows * cols):
        ax[j // cols, j % cols].set_visible(False)
    finish(fig, ax, runs, "Reward terms (switched-on terms only)",
           "Penalties (below 0) should shrink toward 0 and stay smaller in size than track_vel.",
           os.path.join(out, "05_rewards.png"))


def page_randomization(runs, a, out):
    tags = sorted({t for r in runs for t in r["data"] if t.startswith("DR/")})
    if not tags:
        print("  (no DR/* tags, skipping 06_randomization.png)")
        return
    cols = 3
    rows = int(np.ceil(len(tags) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(14, 2.9 * rows + 0.9), squeeze=False)
    for i, tag in enumerate(tags):
        draw(ax[i // cols, i % cols], runs, tag, tag.split("/", 1)[1], "mean over resets", a)
    for j in range(len(tags), rows * cols):
        ax[j // cols, j % cols].set_visible(False)
    finish(fig, ax, runs, "Domain randomization samples",
           "Flat lines in the middle of your ranges = the randomization is on and centred where you set it.",
           os.path.join(out, "06_randomization.png"))


# ------------------------------------------------------------------------------------------------- summary
def tune_score(run):
    """Same score as tuningoptuna.py (lower is better), so a hand run can be compared with the Optuna trials."""
    g = lambda k, d: d if last(run, k) is None else last(run, k)          # noqa: E731
    return (g("height_err", 10) + 20 * (1 - g("contact", 0)) + g("clear_err", 10)
            + 3 * max(0, g("torque_rms", 0) - TORQUE_LIMIT) + 2 * max(0, g("impact", 0) - 3.0) + g("power", 0) / 20)


def summary(runs, out):
    lines = [f"last {LAST_N} iterations, averaged", ""]
    for run in runs:
        lines.append(f"== {run['label']}  ({run['dir']})")
        for stage, checks in GATES.items():
            parts, passed = [], True
            for key, d, v in checks:
                m = last(run, key)
                if m is None:
                    parts.append(f"{key} -")
                    passed = False
                    continue
                ok = m < v if d == "<" else m > v
                passed &= ok
                parts.append(f"{key} {m:.3g} {d} {v:g} {'ok' if ok else 'MISS'}")
            lines.append(f"  stage {stage:<20} {'PASS' if passed else 'not yet'}   " + " | ".join(parts))
        extra = {k: last(run, k) for k in ("speed", "height_err", "td_late", "lo_late", "power", "cot")}
        lines.append("  also: " + "  ".join(f"{k} {v:.3g}" for k, v in extra.items() if v is not None))
        lines.append(f"  tune score (tuningoptuna.py formula, lower = better): {tune_score(run):.2f}")
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text + "\n")


# ------------------------------------------------------------------------------------------------- csv
def export_csv(runs, out):
    """One CSV per run: an `iteration` column, then one column per TensorBoard tag (empty where not logged)."""
    for run in runs:
        tags = sorted(run["data"])
        steps = sorted({int(x) for t in tags for x in run["data"][t][0]})
        cols = {t: dict(zip(run["data"][t][0].astype(int), run["data"][t][1])) for t in tags}
        name = re.sub(r"[^\w.-]", "_", run["label"])
        path = os.path.join(out, f"{name}_scalars.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["iteration"] + tags)
            for step in steps:
                w.writerow([step] + [f"{cols[t][step]:.6g}" if step in cols[t] else "" for t in tags])
        print(f"  wrote {path} ({len(steps)} rows x {len(tags)} tags)")


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="run folder names or paths (default: latest), max 3")
    ap.add_argument("--labels", nargs="*", default=None, help="legend names for --runs")
    ap.add_argument("--smooth", type=float, default=0.9, help="0..0.99, like TensorBoard's slider")
    ap.add_argument("--out", default=None, help="output folder (default logs/plots/<first run name>)")
    args = ap.parse_args()

    names = args.runs or [None]
    if len(names) > 3:
        raise SystemExit("compare at most 3 runs at a time (more colours stop being easy to tell apart)")
    runs = []
    for i, name in enumerate(names):
        d = find_run(name)
        cfg = read_env_cfg(d)
        sim = cfg.get("sim") or {}
        dt = float(sim.get("dt", 1 / 200)) * int(cfg.get("decimation", 4))      # policy step [s]
        label = args.labels[i] if args.labels and i < len(args.labels) else os.path.basename(os.path.normpath(d))
        print(f"reading {d}")
        runs.append({"dir": d, "data": read_scalars(d), "label": label, "color": RUN_COLORS[i], "dt": dt,
                     "ep_max_s": float(cfg.get("episode_length_s", 10.0)),
                     "speed_cmd": [float(v) for v in (cfg.get("fwd_speed_range") or [-1.2, -0.6])]})

    first = os.path.basename(os.path.normpath(runs[0]["dir"]))
    out = args.out or os.path.join(OUT_ROOT, re.sub(r"[^\w.-]", "_", first))
    os.makedirs(out, exist_ok=True)
    page_training(runs, args.smooth, out)
    page_task(runs, args.smooth, out)
    page_gait(runs, args.smooth, out)
    page_motor(runs, args.smooth, out)
    page_rewards(runs, args.smooth, out)
    page_randomization(runs, args.smooth, out)
    summary(runs, out)
    export_csv(runs, out)


if __name__ == "__main__":
    main()
