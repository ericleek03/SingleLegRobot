"""Replay one RSL-RL checkpoint with implicit and DC actuators; never train.

Parent process prompts for a checkpoint and starts a fresh Isaac process for
each model. --worker is internal. Run through compare_checkpoint.sh on Linux.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

from single_leg_dc_motor import JOINTS, MotorSpec, configure_dc_motor


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_playback_summary(out):
    """A process exit code alone does not prove Isaac finished playback."""
    status_path = out / "run_status.json"
    if not status_path.is_file():
        raise RuntimeError(f"Playback exited without recording completion. See {out / 'console.log'}")
    status = json.loads(status_path.read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"Playback failed: {status.get('error', status.get('status', 'unknown'))}. "
                           f"See {status_path} and {out / 'console.log'}")
    summary_path = out / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Playback produced no summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    duration = summary.get("seconds_per_env", 0)
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Playback recorded no simulated time. See {summary_path}")
    return summary


def local_path(value):
    return Path(os.path.expandvars(str(value).strip().strip("\"'"))).expanduser().resolve()


def discover_config(checkpoint, name):
    for path in (checkpoint.parent / "params" / name, checkpoint.parent / name):
        if path.is_file():
            return path
    return None


def read_config(path):
    """Read Isaac YAML, allowing only standard values, tuples, and slices.

    Do not use yaml.unsafe_load just to accommodate Isaac's serialized slices.
    """
    import yaml
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("tag:yaml.org,2002:python/tuple",
                           lambda loader, node: tuple(loader.construct_sequence(node, deep=True)))
    Loader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                           lambda loader, node: slice(*loader.construct_sequence(node, deep=True)))
    data = yaml.load(Path(path).read_text(), Loader=Loader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a configuration dictionary: {path}")
    return data


def restore_dc_config_type(cfg, saved):
    """Create the correct config schema before merging a DC-trained env.yaml.

    The installed task normally starts with ImplicitActuatorCfg, which does not
    have saturation_effort. Never substitute today's motor JSON at playback.
    """
    from isaaclab.actuators import DCMotorCfg
    leg = saved["robot_cfg"]["actuators"]["leg_motors"]
    if str(leg.get("class_type", "")).rsplit(":", 1)[-1].rsplit(".", 1)[-1] != "DCMotor":
        raise ValueError("This playback command requires a checkpoint trained with DCMotor. "
                         "Use compare_checkpoint.sh for an old implicit-policy comparison.")
    # Isaac 2.3.2's from_dict rejects None/MISSING -> numeric and scalar ->
    # mapping updates. Initialize ALL saved motor fields through its typed
    # constructor, which also rejects unknown fields from incompatible versions.
    values = copy.deepcopy(leg)
    values.pop("class_type")  # The constructor supplies the actual DCMotor class.
    cfg.robot_cfg.actuators["leg_motors"] = DCMotorCfg(**values)


def restore_saved_environment(cfg, saved, model):
    """Restore saved values while preserving Isaac's strict schema checks."""
    old_groups = set(saved["robot_cfg"]["actuators"])
    if old_groups != set(cfg.robot_cfg.actuators):
        raise ValueError("Saved and installed rig actuator groups differ. Use the project checkout/URDF "
                         "that trained this checkpoint; do not substitute a slider policy for a boom task.")
    # DirectRLEnvCfg declares these fields as optional and defaults them to None.
    # The training script assigns them before saving. from_dict cannot perform
    # None -> int/str itself, even though those are valid declared field types.
    for name, expected in (("seed", int), ("log_dir", str)):
        if name in saved:
            value = saved[name]
            if value is not None and type(value) is not expected:
                raise ValueError(f"Invalid saved {name}: expected {expected.__name__} or None.")
            if not hasattr(cfg, name):
                raise ValueError(f"Installed environment has no {name} field.")
            setattr(cfg, name, value)
    if model == "trained_dc":
        restore_dc_config_type(cfg, saved)
    try:
        cfg.from_dict(saved)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot restore saved env.yaml: {type(exc).__name__}: {exc}. "
                         "Keep the matching project and Isaac version; no saved settings were discarded.") from exc


def prepare_evaluation(cfg, model, spec, match_cap=False):
    """Same deterministic nominal-load evaluation changes in both processes."""
    cfg = copy.deepcopy(cfg)
    original = cfg.robot_cfg.actuators["leg_motors"]
    for name in ("motor_gains", "armature", "foot_friction"):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)
    # The task constructor requires the carriage_mass event. Fix its load range.
    cfg.payload_range = (1.0, 1.0)
    cfg.push_vel = 0.0
    for name in ("gait_freq_range", "swing_height_range", "fwd_speed_range"):
        lo, hi = getattr(cfg, name)
        mid = (lo + hi) / 2
        setattr(cfg, name, (mid, mid))
    for name in ("action_noise_model", "observation_noise_model"):
        if hasattr(cfg, name):
            setattr(cfg, name, None)
    if model == "dc":
        cfg = configure_dc_motor(cfg, spec)
        # Keep the checkpoint's gains, including per-joint dictionaries.
        drive = cfg.robot_cfg.actuators["leg_motors"]
        drive.stiffness = copy.deepcopy(original.stiffness)
        drive.damping = copy.deepcopy(original.damping)
    elif match_cap:
        original.effort_limit_sim = spec.effort_limit_nm
        original.effort_limit = None
    return cfg


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=local_path, help="RSL-RL model_*.pt; prompts if omitted.")
    p.add_argument("--env-config", type=local_path)
    p.add_argument("--agent-config", type=local_path)
    p.add_argument("--use-current-config", action="store_true",
                   help="Explicit fallback if saved YAMLs are missing. Not a recovered training baseline.")
    p.add_argument("--asset-path", type=local_path, help="Relocate the SAME training URDF on this computer.")
    p.add_argument("--task", default="Template-Singlelegrobot-Direct-v0")
    p.add_argument("--motor-spec", type=local_path, default=Path(__file__).resolve().with_name("motor_24v.json"))
    p.add_argument("--seconds", type=float, default=60.0, help="Simulated seconds PER model (default 60).")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--fast", action="store_true", help="Do not pace GUI playback to real time.")
    p.add_argument("--match-torque-cap", action="store_true",
                   help="Also cap implicit at the DC profile's limit; otherwise preserve its original cap.")
    p.add_argument("--out", type=local_path, default=Path(__file__).resolve().parent)
    p.add_argument("--worker", choices=("implicit", "dc", "trained_dc"), help=argparse.SUPPRESS)
    return p


def worker_command(args, model, out):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", model,
               "--checkpoint", str(args.checkpoint), "--motor-spec", str(args.motor_spec),
               "--task", args.task, "--seconds", str(args.seconds), "--num-envs", str(args.num_envs),
               "--seed", str(args.seed), "--device", args.device, "--out", str(out)]
    for option, value in (("--env-config", args.env_config), ("--agent-config", args.agent_config),
                          ("--asset-path", args.asset_path)):
        if value is not None:
            command.extend((option, str(value)))
    for option, enabled in (("--headless", args.headless), ("--fast", args.fast),
                            ("--match-torque-cap", args.match_torque_cap),
                            ("--use-current-config", args.use_current_config)):
        if enabled:
            command.append(option)
    return command


def compare(args):
    if args.checkpoint is None:
        args.checkpoint = local_path(input("Paste the full path to Eric's trained model_*.pt, then Enter:\n> "))
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    args.env_config = args.env_config or discover_config(args.checkpoint, "env.yaml")
    args.agent_config = args.agent_config or discover_config(args.checkpoint, "agent.yaml")
    for kind, path in (("environment", args.env_config), ("agent", args.agent_config)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Missing {kind} config: {path}")
        if path is None and not args.use_current_config:
            raise FileNotFoundError(
                f"No saved {kind} YAML found. Keep params/env.yaml and params/agent.yaml beside the "
                "checkpoint, or supply --env-config/--agent-config. Use --use-current-config only "
                "if the installed task and policy settings match the checkpoint.")
    MotorSpec(**json.loads(args.motor_spec.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="checkpoint_comparison_", dir=args.out))
    source_checkpoint = args.checkpoint
    before_hash = file_hash(source_checkpoint)
    # All version-conversion helpers see only copies; the original is never a load target.
    inputs = batch / "inputs"
    inputs.mkdir()
    for attr, name in (("checkpoint", source_checkpoint.name), ("motor_spec", "motor.json"),
                       ("env_config", "env.yaml"), ("agent_config", "agent.yaml")):
        source = getattr(args, attr)
        if source is not None:
            shutil.copy2(source, inputs / name)
            setattr(args, attr, inputs / name)
    manifest = dict(checkpoint_source=str(source_checkpoint), checkpoint_sha256=before_hash,
                    seconds_per_model=args.seconds, num_envs=args.num_envs, seed=args.seed,
                    match_torque_cap=args.match_torque_cap, status="started",
                    note="Frozen policy; same standardized evaluation settings; no training.")
    summaries = []
    try:
        print(f"\nResults: {batch}\nImplicit playback runs first, then DC. No training.\n", flush=True)
        for model in ("implicit", "dc"):
            out = batch / model
            out.mkdir()
            command = worker_command(args, model, out)
            print(f"Starting {model} playback...", flush=True)
            with (out / "console.log").open("w") as log:
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                try:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    result = proc.wait()
                except BaseException:
                    proc.terminate()
                    proc.wait()
                    raise
                finally:
                    proc.stdout.close()
            if result:
                raise RuntimeError(f"{model} playback failed (exit {result}). See {out / 'console.log'}")
            summaries.append(verified_playback_summary(out))
        a = json.loads((batch / "implicit" / "settings.json").read_text())
        b = json.loads((batch / "dc" / "settings.json").read_text())
        for key in ("checkpoint_sha256", "asset_sha256", "env_code_sha256", "joint_order", "kp", "kd",
                    "masses_kg", "seed", "physics_dt", "policy_dt", "rig"):
            if a[key] != b[key]:
                raise RuntimeError(f"Comparison inputs differ between runs: {key}. Inspect settings.json.")
        with (batch / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        manifest["status"] = "complete"
        print(f"\nBoth replays complete. Send back this whole folder:\n{batch}")
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["original_checkpoint_unchanged"] = file_hash(source_checkpoint) == before_hash
        (batch / "comparison_status.json").write_text(json.dumps(manifest, indent=2))


def capture_state(base, ids):
    """Called after physics, BEFORE automatic reset by DirectRLEnv.step."""
    d = base.robot.data
    sole_pos, _ = base.sole_state()
    return {
        "q": d.joint_pos[:, ids].clone(), "qd": d.joint_vel[:, ids].clone(),
        "target": d.joint_pos_target[:, ids].clone(),
        "tau": d.applied_torque[:, ids].clone(),
        "requested": d.computed_torque[:, ids].clone(),
        "mount_z": base.mount_state()[0][:, 2].clone(),
        "vz": base.slider_vz().clone(), "vx": base.slider_vx().clone(),
        "foot_h": sole_pos[:, 2].clone(), "force": base.foot_force().clone(),
        "contact": base.foot_contact().clone(), "stance": base.stance_phase().clone(),
        "cmd": base.fwd_cmd.clone(),
    }


def reset_policy_state(policy, runner, dones):
    if callable(getattr(policy, "reset", None)):
        policy.reset(dones)
        return
    for name in ("policy", "actor_critic", "actor"):
        network = getattr(runner.alg, name, None)
        if callable(getattr(network, "reset", None)):
            network.reset(dones)
            return


def evaluate(wrapped, runner, app, args, out):
    import torch
    base = wrapped.unwrapped
    ids = [base.robot.find_joints(j)[0][0] for j in JOINTS]
    policy = runner.get_inference_policy(device=base.device)
    wrapped.reset()
    obs = wrapped.get_observations()
    if isinstance(obs, tuple):  # older RSL-RL wrapper
        obs = obs[0]
    reset_policy_state(policy, runner, torch.ones(args.num_envs, device=base.device, dtype=torch.bool))
    latest = {}
    get_dones = base._get_dones
    def observed_dones():
        terminated, truncated = get_dones()
        latest.update(capture_state(base, ids))
        latest.update(terminated=terminated.clone(), truncated=truncated.clone())
        return terminated, truncated
    base._get_dones = observed_dones
    dt = float(base.step_dt)
    steps = math.ceil(args.seconds / dt)
    episode_ids = [0] * args.num_envs
    returns = [0.0] * args.num_envs
    lengths = [0] * args.num_envs
    totals = dict(reward=0.0, force=0.0, foot_h=0.0, max_foot_h=-math.inf,
                  vx=0.0, speed_error=0.0, contact=0, torque_sq=0.0,
                  terminated=0, truncated=0, samples=0)
    completed_returns = []
    clock_start = float(base.sim.current_time)
    try:
        with (out / "trace.csv").open("w", newline="") as trace, (out / "episodes.csv").open("w", newline="") as episodes, torch.inference_mode():
            writer = None
            ep_writer = csv.DictWriter(episodes, fieldnames=["env_id", "episode", "return", "steps", "terminated", "truncated", "complete"])
            ep_writer.writeheader()
            for step in range(steps):
                wall = time.monotonic()
                if not app.is_running() or not base.sim.is_playing():
                    raise RuntimeError("Playback stopped/paused before requested comparison duration.")
                before = float(base.sim.current_time)
                actions = policy(obs)
                latest.clear()
                obs, reward, dones, _ = wrapped.step(actions)
                after = float(base.sim.current_time)
                if not math.isclose(after - before, dt, rel_tol=1e-4, abs_tol=1e-6):
                    raise RuntimeError("Physics clock differs from step_dt; repeat --headless and inspect timing.")
                if not latest:
                    raise RuntimeError("No pre-reset telemetry captured; incompatible task step implementation.")
                state = {k: v.detach().cpu().tolist() for k, v in latest.items()}
                rewards = reward.detach().cpu().reshape(-1).tolist()
                for i in range(args.num_envs):
                    terminated, truncated = bool(state["terminated"][i]), bool(state["truncated"][i])
                    r = float(rewards[i])
                    returns[i] += r
                    lengths[i] += 1
                    row = dict(step=step + 1, time_s=after-clock_start, env_id=i, episode=episode_ids[i],
                               reward=r, terminated=int(terminated), truncated=int(truncated),
                               mount_z_m=state["mount_z"][i], mount_vz_m_s=state["vz"][i],
                               forward_speed_m_s=state["vx"][i], command_speed_m_s=state["cmd"][i],
                               foot_height_m=state["foot_h"][i], foot_force_N=state["force"][i],
                               contact=int(state["contact"][i]), desired_stance=int(state["stance"][i]))
                    for j, joint in enumerate(JOINTS):
                        key = joint.split("_")[0]
                        for source, suffix in (("q", "angle_rad"), ("qd", "speed_rad_s"), ("target", "target_rad"),
                                               ("tau", "applied_or_estimated_Nm"), ("requested", "requested_Nm")):
                            row[f"{key}_{suffix}"] = state[source][i][j]
                    if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                        raise RuntimeError("Nonfinite policy/state/reward in comparison.")
                    if writer is None:
                        writer = csv.DictWriter(trace, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    totals["reward"] += r
                    for key, source in (("force", "force"), ("foot_h", "foot_h"), ("vx", "vx"), ("contact", "contact")):
                        totals[key] += state[source][i]
                    totals["speed_error"] += abs(state["vx"][i] - state["cmd"][i])
                    totals["max_foot_h"] = max(totals["max_foot_h"], state["foot_h"][i])
                    totals["torque_sq"] += sum(t*t for t in state["tau"][i])
                    totals["samples"] += 1
                    totals["terminated"] += int(terminated)
                    totals["truncated"] += int(truncated)
                    if terminated or truncated:
                        ep_writer.writerow(dict(env_id=i, episode=episode_ids[i], **{"return": returns[i]},
                                                steps=lengths[i], terminated=int(terminated), truncated=int(truncated), complete=1))
                        completed_returns.append(returns[i])
                        episode_ids[i] += 1
                        returns[i], lengths[i] = 0.0, 0
                reset_policy_state(policy, runner, dones)
                if not args.headless and not args.fast:
                    time.sleep(max(0.0, dt - (time.monotonic() - wall)))
            for i in range(args.num_envs):
                if lengths[i]:
                    ep_writer.writerow(dict(env_id=i, episode=episode_ids[i], **{"return": returns[i]},
                                            steps=lengths[i], terminated=0, truncated=0, complete=0))
    finally:
        base._get_dones = get_dones
    n = totals["samples"]
    return dict(model=args.worker, seconds_per_env=float(base.sim.current_time)-clock_start,
                num_envs=args.num_envs, reward_per_env_second=totals["reward"]/(n*dt),
                completed_episodes=len(completed_returns),
                mean_completed_episode_return=sum(completed_returns)/len(completed_returns) if completed_returns else None,
                terminations=totals["terminated"], timeouts=totals["truncated"],
                mean_forward_speed_m_s=totals["vx"]/n, mean_abs_speed_error_m_s=totals["speed_error"]/n,
                mean_foot_height_m=totals["foot_h"]/n, max_sampled_foot_height_m=totals["max_foot_h"],
                contact_fraction=totals["contact"]/n, mean_sampled_foot_force_N=totals["force"]/n,
                joint_torque_rms_command_or_estimate_Nm=math.sqrt(totals["torque_sq"]/(n*len(JOINTS))))


def run_worker(args):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=args.headless, device=args.device).app
    env = None
    status = {"status": "started", "model": args.worker}
    try:
        import gymnasium as gym
        import torch
        import SingleLegRobot.tasks  # noqa: F401
        from isaaclab.actuators import DCMotor, ImplicitActuator
        from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
        from isaaclab.utils.io import dump_yaml
        import isaaclab_rl.rsl_rl as rsl_utils
        from rsl_rl.runners import OnPolicyRunner

        cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if args.env_config:
            saved = read_config(args.env_config)
            restore_saved_environment(cfg, saved, args.worker)
        leg = cfg.robot_cfg.actuators["leg_motors"]
        if args.worker == "trained_dc" and not issubclass(leg.class_type, DCMotor):
            raise ValueError("DC playback requires its saved DC motor environment configuration.")
        if args.worker != "trained_dc" and not issubclass(leg.class_type, ImplicitActuator):
            raise ValueError("Baseline checkpoint configuration must use an ImplicitActuator for leg_motors.")
        if args.asset_path:
            cfg.robot_cfg.spawn.asset_path = str(args.asset_path)
        asset = Path(cfg.robot_cfg.spawn.asset_path)
        if not asset.is_file():
            raise FileNotFoundError(f"Training URDF not found: {asset}. Relocate the SAME asset with --asset-path.")
        if args.worker != "trained_dc":
            spec = MotorSpec(**json.loads(args.motor_spec.read_text()))
            cfg = prepare_evaluation(cfg, args.worker, spec, args.match_torque_cap)
        # trained_dc retains the saved motor AND task settings/randomizations.
        cfg.scene.num_envs, cfg.seed, cfg.sim.device = args.num_envs, args.seed, args.device
        cfg.log_dir = str(args.out)
        if args.agent_config:
            agent = read_config(args.agent_config)
        else:
            agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
            if hasattr(rsl_utils, "handle_deprecated_rsl_rl_cfg"):
                import importlib.metadata
                agent_cfg = rsl_utils.handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
            agent = agent_cfg.to_dict()
        if agent.get("class_name", "OnPolicyRunner") != "OnPolicyRunner":
            raise ValueError("This comparison supports PPO OnPolicyRunner checkpoints, not distillation.")
        agent["seed"], agent["device"] = args.seed, args.device
        dump_yaml(str(args.out / "env.yaml"), cfg)
        dump_yaml(str(args.out / "agent.yaml"), agent)
        env = gym.make(args.task, cfg=cfg)
        wrapped = rsl_utils.RslRlVecEnvWrapper(env, clip_actions=agent.get("clip_actions"))
        base = env.unwrapped
        motor = base.robot.actuators["leg_motors"]
        expected = DCMotor if args.worker in ("dc", "trained_dc") else ImplicitActuator
        if not isinstance(motor, expected) or set(motor.joint_names) != set(JOINTS):
            raise RuntimeError("Unexpected runtime leg actuator or joint set.")
        ids = [base.robot.find_joints(j)[0][0] for j in JOINTS]
        if args.worker in ("dc", "trained_dc"):
            for values in (base.robot.root_physx_view.get_dof_stiffnesses(), base.robot.root_physx_view.get_dof_dampings()):
                if not torch.allclose(values[:, ids], torch.zeros_like(values[:, ids]), atol=1e-6):
                    raise RuntimeError("Residual implicit PD gains on DC-driven joints.")
        settings = dict(model=args.worker, task=args.task, rig=base.rig,
                        env_class_file=inspect.getfile(type(base)), env_code_sha256=file_hash(inspect.getfile(type(base))),
                        checkpoint_sha256=file_hash(args.checkpoint), asset_path=str(asset), asset_sha256=file_hash(asset),
                        saved_env_used=bool(args.env_config), saved_agent_used=bool(args.agent_config),
                        seed=args.seed, match_torque_cap=args.match_torque_cap, joint_order=motor.joint_names,
                        kp=motor.stiffness.tolist(), kd=motor.damping.tolist(), effort_limit=motor.effort_limit.tolist(),
                        velocity_limit=motor.velocity_limit.tolist(), physics_dt=float(base.physics_dt),
                        policy_dt=float(base.step_dt), masses_kg=base.robot.root_physx_view.get_masses().tolist(),
                        notes=("Saved DC motor and task/randomization settings retained. " if args.worker == "trained_dc" else
                               "Nominal payload, fixed midpoint commands, noise/pushes and motor/material/inertia randomization disabled. ")
                              + "Implicit torque is an estimate; DC torque is a model command. Telemetry is sampled at policy rate before reset.")
        (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
        runner = OnPolicyRunner(wrapped, agent, log_dir=None, device=args.device)
        replay_checkpoint = args.out / args.checkpoint.name
        shutil.copy2(args.checkpoint, replay_checkpoint)
        if hasattr(rsl_utils, "handle_deprecated_rsl_rl_checkpoint"):
            import importlib.metadata
            replay_checkpoint = rsl_utils.handle_deprecated_rsl_rl_checkpoint(
                str(replay_checkpoint), importlib.metadata.version("rsl-rl-lib"))
        kwargs = {"load_optimizer": False} if "load_optimizer" in inspect.signature(runner.load).parameters else {}
        try:
            runner.load(str(replay_checkpoint), **kwargs)
        except (RuntimeError, ValueError, KeyError) as exc:
            raise RuntimeError("Checkpoint/policy mismatch. Use its original agent.yaml, observation/action definitions "
                               "and compatible RSL-RL version. No fallback to random actions was performed.") from exc
        summary = evaluate(wrapped, runner, app, args, args.out)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        status["status"] = "complete"
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        # Print and persist before simulator shutdown, which may exit the process.
        status["traceback"] = traceback.format_exc()
        print(status["traceback"], file=sys.stderr, flush=True)
        raise
    finally:
        (args.out / "run_status.json").write_text(json.dumps(status, indent=2))
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


def main():
    args = parser().parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.num_envs < 1:
        raise ValueError("seconds must be positive and finite; num-envs must be positive.")
    if args.worker:
        if args.checkpoint is None:
            raise ValueError("Worker requires --checkpoint.")
        run_worker(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
