"""Separate DC-motor experiment for Eric's SingleLegRobot (Isaac Lab 2.3.x).

This file does not edit the installed project or register over its Gym task.
It imports that task, copies its configuration, and replaces only leg_motors.
Run --help or --describe on a Mac; probe/train require Eric's Isaac environment.
See IMPLEMENTATION_GUIDE.txt beside this file for commands and assumptions.

Reference project: ericleek03/SingleLegRobot commit
4d19a684027fb790d9e3c270fc40904dae0b709c (2026-11-10).
API: https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.actuators.html
Motor: https://www.steadywin.cn/pd.jsp?id=14 (read 2026-11-16).
24 V is confirmed by the user. The default profile uses the Chinese page's
24 V table as an initial approximation; driver/winding match is not verified.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

JOINTS = ("hip_joint", "knee_joint")


@dataclass(frozen=True)
class MotorSpec:
    """All torque/speed values are at the geared output/joint, not the rotor."""
    label: str
    voltage_v: float
    effort_limit_nm: float
    saturation_effort_nm: float
    no_load_rpm: float
    source: str

    def __post_init__(self):
        for name in ("voltage_v", "effort_limit_nm", "saturation_effort_nm", "no_load_rpm"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive, finite number; got {value!r}.")
        if self.effort_limit_nm > self.saturation_effort_nm:
            raise ValueError("effort_limit_nm must not exceed saturation_effort_nm for this experiment.")
        if not self.label or not self.source:
            raise ValueError("Include a motor label and the source/measurement basis.")

    @property
    def no_load_rad_s(self):
        return self.no_load_rpm * 2.0 * math.pi / 60.0


# Opt-in reference experiment, not a calibrated motor identification.
# Manufacturer 'maximum speed' is used as a no-load-speed proxy.
# Its nominal operating point is NOT exactly reproduced by a line through the
# published stall/max-speed endpoints. Do not describe this as a fitted curve.
REFERENCE_48V = MotorSpec(
    label="GIM8108-6 / GDS810 / 48 V reference approximation",
    voltage_v=48.0,
    effort_limit_nm=5.46,
    saturation_effort_nm=18.25,
    no_load_rpm=363.0,
    source="https://www.steadywin.cn/en/pd.jsp?id=14; maximum speed used as no-load proxy",
)


# The Chinese product page has a newer, separate 24 V / 48 V table.
# Use its actual 24 V column, not a voltage-scaled copy of the English table.
# Peak torque is only an envelope-intercept proxy; the selected command cap is
# rated torque. This simple line does NOT reproduce every datasheet point.
REFERENCE_24V = MotorSpec(
    label="GIM8108-6 / 24 V datasheet approximation / driver match unverified",
    voltage_v=24.0,
    effort_limit_nm=6.73,
    saturation_effort_nm=15.53,
    no_load_rpm=323.0,
    source=("https://www.steadywin.cn/pd.jsp?id=14; 24 V column of 8108-6.jpg, "
            "read 2026-11-16. Rated torque used as fixed cap; peak torque as "
            "envelope-intercept proxy; maximum output speed as no-load proxy. "
            "Voltage confirmed by user; driver/winding match and curve unvalidated."),
)


def select_motor_spec(args):
    """Default to confirmed 24 V; retain explicit custom/48 V comparisons."""
    if args.motor_spec is not None:
        return MotorSpec(**json.loads(args.motor_spec.read_text()))
    return REFERENCE_48V if args.reference_48v else REFERENCE_24V


def fresh_training_config(agent_cfg, *, seed, device, iterations):
    """Copy the PPO config and explicitly disable resuming previous training."""
    cfg = copy.deepcopy(agent_cfg)
    cfg.seed = seed
    cfg.device = device
    cfg.max_iterations = iterations
    cfg.experiment_name = "single_leg_dc_motor_fresh"
    cfg.resume = False
    # These selectors are not used by this launcher; clear them for saved provenance.
    if hasattr(cfg, "load_run"):
        cfg.load_run = ""
    if hasattr(cfg, "load_checkpoint"):
        cfg.load_checkpoint = ""
    return cfg


def torque_bounds(speed_rad_s, spec):
    """Scalar diagnostic matching v2.3.2 DCMotor._clip_effort, including overspeed.

    Isaac's DCMotor, not this helper, drives the robot. This is for log checks.
    """
    corner = spec.no_load_rad_s * (1 + spec.effort_limit_nm / spec.saturation_effort_nm)
    w = min(max(speed_rad_s, -corner), corner)
    lo = max(spec.saturation_effort_nm * (-1 - w / spec.no_load_rad_s), -spec.effort_limit_nm)
    hi = min(spec.saturation_effort_nm * (1 - w / spec.no_load_rad_s), spec.effort_limit_nm)
    return lo, hi


def configure_dc_motor(env_cfg, spec, *, kp=42.0, kd=3.5, randomize_gains=False):
    """Return an independent env config; call BEFORE gym.make / Articulation.

    Import this function into a COPY of train.py or play.py to use the same
    motor model there. Requires an already launched Isaac app before importing
    the project's env config. This function intentionally targets the 2.x API.
    """
    from isaaclab.actuators import DCMotorCfg

    if "actuator_effort_limit" in inspect.signature(DCMotorCfg).parameters:
        raise RuntimeError("This experiment targets the project's Isaac Lab 2.3.x API. "
                           "Isaac Lab 3.x needs a separate task/API port; use Eric's working environment.")
    for name, value in (("kp", kp), ("kd", kd)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    cfg = copy.deepcopy(env_cfg)
    old = cfg.robot_cfg.actuators["leg_motors"]
    # Keep inertia and authored friction choices; do not invent rotor inertia.
    preserved = {name: copy.deepcopy(getattr(old, name))
                 for name in ("armature", "friction", "dynamic_friction", "viscous_friction")
                 if hasattr(old, name)}
    cfg.robot_cfg.actuators["leg_motors"] = DCMotorCfg(
        joint_names_expr=list(JOINTS),
        stiffness=kp,
        damping=kd,
        effort_limit=spec.effort_limit_nm,
        saturation_effort=spec.saturation_effort_nm,
        velocity_limit=spec.no_load_rad_s,
        # Let the explicit model clip torque. Avoid a second solver cap or
        # kinematic speed clamp silently standing in for motor behavior.
        effort_limit_sim=1.0e9,
        velocity_limit_sim=1.0e9,
        **preserved,
    )
    # Leave slider/boom_level implicit: they represent the rig, not leg motors.
    # Isaac clears PhysX PD gains for explicit joints during initialization.
    # Do not zero the DCMotorCfg gains: they are now the software PD gains.
    if not randomize_gains and getattr(cfg, "events", None) is not None:
        if hasattr(cfg.events, "motor_gains"):
            cfg.events.motor_gains = None
    return cfg


def check_runtime(robot, spec, kp, kd):
    """Fail clearly if another actuator or a residual implicit drive is active."""
    import torch
    from isaaclab.actuators import DCMotor
    motor = robot.actuators["leg_motors"]
    if not isinstance(motor, DCMotor) or motor.is_implicit_model:
        raise RuntimeError("leg_motors is not the expected explicit DCMotor.")
    if set(motor.joint_names) != set(JOINTS):
        raise RuntimeError(f"Unexpected motor joint set: {motor.joint_names}")
    ids = [robot.find_joints(j)[0][0] for j in JOINTS]
    for value, expected, name in ((motor.stiffness, kp, "Kp"), (motor.damping, kd, "Kd"),
                                  (motor.effort_limit, spec.effort_limit_nm, "effort limit"),
                                  (motor.velocity_limit, spec.no_load_rad_s, "no-load speed")):
        if not torch.allclose(value, torch.full_like(value, expected)):
            raise RuntimeError(f"Runtime {name} differs from requested value.")
    for name, value in (("stiffness", robot.root_physx_view.get_dof_stiffnesses()),
                        ("damping", robot.root_physx_view.get_dof_dampings())):
        if not torch.allclose(value[:, ids], torch.zeros_like(value[:, ids]), atol=1e-6):
            raise RuntimeError(f"Residual PhysX {name} on the explicit leg joints.")
    return ids, motor


def run_probe(env, app, args, spec, out):
    """Hold / step / return on the existing rig, without a policy or auto-reset.

    This is an as-configured-rig diagnostic, not an automatically settled
    unloaded fixture. Contact, motion and collapse must be inspected afterwards.
    Preserves the boom leveler; bypasses virtual support, pushes and gait clock.
    """
    import torch
    base = env.unwrapped
    robot = base.robot
    ids, motor = check_runtime(robot, spec, args.kp, args.kd)
    dt = float(base.sim.get_physics_dt())
    if not math.isclose(dt, float(base.physics_dt), rel_tol=1e-6):
        raise RuntimeError("Simulator dt and environment physics_dt disagree.")
    nominal = robot.data.default_joint_pos[:, ids].clone()
    tested = JOINTS.index(args.joint)
    target = nominal[0, tested].item() + args.step_rad
    limits = robot.data.joint_pos_limits[0, ids[tested]]
    if not float(limits[0]) <= target <= float(limits[1]):
        raise ValueError(f"Step target {target} outside joint limits {limits.tolist()}")
    sensor = base.scene.sensors["contact_sensor"]
    foot = sensor.find_bodies(base.cfg.foot_body)[0][0]
    pitch = robot.find_joints("pz_pitch")[0] if "pz_pitch" in robot.joint_names else []
    level = robot.find_joints("pz_level")[0] if "pz_level" in robot.joint_names else []
    order = [motor.joint_names.index(j) for j in JOINTS]
    clock_start = float(base.sim.current_time)
    elapsed, sample = 0.0, 0
    with (out / "trace.csv").open("w", newline="") as fp, torch.inference_mode():
        writer = None
        for phase, duration in (("hold", 2.0), ("step", 1.0), ("return", 1.0)):
            command = nominal.clone()
            if phase == "step":
                command[0, tested] += args.step_rad
            for _ in range(round(duration / dt)):
                if not app.is_running() or not base.sim.is_playing():
                    raise RuntimeError("Simulation stopped or paused before probe completed.")
                before = float(base.sim.current_time)
                if not math.isclose(before - clock_start, elapsed, abs_tol=1e-5):
                    raise RuntimeError("Unexpected simulator time advance between logged steps.")
                q_pre = robot.data.joint_pos[0, ids].clone()
                v_pre = robot.data.joint_vel[0, ids].clone()
                robot.set_joint_position_target(command, joint_ids=ids)
                robot.set_joint_velocity_target(torch.zeros_like(command), joint_ids=ids)
                robot.set_joint_effort_target(torch.zeros_like(command), joint_ids=ids)
                if pitch and level:
                    robot.set_joint_position_target(-robot.data.joint_pos[:, pitch], joint_ids=level)
                base.scene.write_data_to_sim()  # DCMotor computes and clips here.
                requested = motor.computed_effort[0, order].clone()
                applied = motor.applied_effort[0, order].clone()
                base.sim.step(render=False)  # Exactly one physics step, separate from display.
                after = float(base.sim.current_time)
                actual_dt = after - before
                if not math.isclose(actual_dt, dt, rel_tol=1e-4, abs_tol=1e-6):
                    raise RuntimeError(f"Timing mismatch: requested {dt:g}s, simulator advanced {actual_dt:g}s.")
                base.scene.update(actual_dt)
                elapsed = after - clock_start
                sample += 1
                force = sensor.data.net_forces_w[0, foot]
                row = dict(sample=sample, time_start_s=before-clock_start, time_s=elapsed,
                           dt_actual_s=actual_dt, phase=phase, foot_fz_N=float(force[2]),
                           contact=int(force.norm().item() > base.cfg.contact_threshold))
                for i, joint in enumerate(JOINTS):
                    key = joint.split("_")[0]
                    lo, hi = torque_bounds(float(v_pre[i]), spec)
                    expected = min(max(float(requested[i]), lo), hi)
                    if not math.isclose(float(applied[i]), expected, rel_tol=1e-4, abs_tol=1e-4):
                        raise RuntimeError("Runtime clipping disagrees with the selected motor envelope.")
                    row.update({f"{key}_target_rad": float(command[0, i]),
                                f"{key}_q_before_rad": float(q_pre[i]),
                                f"{key}_qd_before_rad_s": float(v_pre[i]),
                                f"{key}_angle_rad": float(robot.data.joint_pos[0, ids[i]]),
                                f"{key}_speed_rad_s": float(robot.data.joint_vel[0, ids[i]]),
                                f"{key}_requested_Nm": float(requested[i]),
                                f"{key}_applied_command_Nm": float(applied[i]),
                                f"{key}_lower_Nm": lo, f"{key}_upper_Nm": hi,
                                f"{key}_clipped": int(abs(float(requested[i]-applied[i])) > 1e-4)})
                for i, name in enumerate(robot.joint_names):
                    if name.startswith("pz_"):
                        row[f"rig_{name}_position"] = float(robot.data.joint_pos[0, i])
                        row[f"rig_{name}_velocity"] = float(robot.data.joint_vel[0, i])
                if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                    raise RuntimeError("Nonfinite state or effort in probe.")
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if not args.headless and sample % base.cfg.sim.render_interval == 0:
                    base.sim.render()
                    if not math.isclose(float(base.sim.current_time), after, abs_tol=1e-6):
                        raise RuntimeError("Rendering advanced physics. Repeat the probe with --headless.")
    return {"samples": sample, "simulated_duration_s": elapsed, "physics_dt_s": dt}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--reference-24v", action="store_true", help="Use the 24 V datasheet approximation (default); driver match remains unverified.")
    source.add_argument("--reference-48v", action="store_true", help="Opt into the documented 48 V approximation; NOT the user's confirmed hardware.")
    source.add_argument("--motor-spec", type=Path, help="JSON MotorSpec with joint-side torque and speed values.")
    p.add_argument("--describe", action="store_true", help="Print parameters/envelope without importing Isaac (works on Mac).")
    p.add_argument("--mode", choices=("probe", "train"), default="probe")
    p.add_argument("--task", default="Template-Singlelegrobot-Direct-v0")
    p.add_argument("--kp", type=float, default=42.0)
    p.add_argument("--kd", type=float, default=3.5)
    p.add_argument("--joint", choices=JOINTS, default="hip_joint")
    p.add_argument("--step-rad", type=float, default=0.10)
    p.add_argument("--physics-dt", type=float, default=None, help="Optional smaller dt; keeps original policy period by adjusting decimation.")
    p.add_argument("--num-envs", type=int, default=None, help="Defaults to 1 for probe or 64 for training.")
    p.add_argument("--max-iterations", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "dc_motor_results")
    return p


def main():
    args = parser().parse_args()
    spec = select_motor_spec(args)
    for name in ("kp", "kd"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not math.isfinite(args.step_rad) or args.max_iterations < 1:
        raise ValueError("Provide a finite step and positive max-iterations.")
    n = args.num_envs if args.num_envs is not None else (1 if args.mode == "probe" else 64)
    if n < 1 or (args.mode == "probe" and n != 1):
        raise ValueError("Probe requires exactly 1 environment; training requires a positive count.")
    print(json.dumps(asdict(spec), indent=2))
    print("Voltage is metadata: DCMotor uses the supplied torque/speed curve, not a voltage input.")
    if args.describe:
        for fraction in (0.0, 0.5, 0.9, 1.0, 1.2):
            speed = fraction * spec.no_load_rad_s
            print(f"{speed:7.3f} rad/s: allowable torque {torque_bounds(speed, spec)} N*m")
        return

    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=args.headless, device=args.device)
    app, env = launcher.app, None
    status = {"status": "started"}
    try:
        import gymnasium as gym
        import torch
        import SingleLegRobot.tasks  # noqa: F401 - registers the installed project.
        from isaaclab_tasks.utils import parse_env_cfg
        from isaaclab.utils.io import dump_yaml

        cfg = parse_env_cfg(args.task, device=args.device, num_envs=n)
        cfg = configure_dc_motor(cfg, spec, kp=args.kp, kd=args.kd)
        cfg.seed = args.seed
        cfg.log_dir = str(out)
        if args.physics_dt is not None:
            if not math.isfinite(args.physics_dt) or args.physics_dt <= 0:
                raise ValueError("physics-dt must be positive and finite.")
            policy_dt = cfg.sim.dt * cfg.decimation
            ratio = policy_dt / args.physics_dt
            if ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=1e-6):
                raise ValueError("physics-dt must divide the existing policy period exactly.")
            cfg.sim.dt, cfg.decimation = args.physics_dt, round(ratio)
            cfg.sim.render_interval = cfg.decimation
        if args.mode == "probe":
            # Keep carriage_mass event because this project's constructor edits
            # it. A fixed payload range makes that load reproducible.
            cfg.payload_range = (1.0, 1.0)
            cfg.events.armature = None
            cfg.events.foot_friction = None
            cfg.support_mode = "none"
            cfg.push_vel = 0.0
        dump_yaml(str(out / "env.yaml"), cfg)
        env = gym.make(args.task, cfg=cfg)
        env.reset(seed=args.seed)
        base = env.unwrapped
        ids, motor = check_runtime(base.robot, spec, args.kp, args.kd)
        versions = {}
        for package in ("isaaclab", "isaacsim", "rsl-rl-lib", "torch"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not available from package metadata"
        asset = Path(cfg.robot_cfg.spawn.asset_path)
        settings = dict(motor=asdict(spec), kp=args.kp, kd=args.kd, mode=args.mode,
                        training_start="fresh_random_initialization" if args.mode == "train" else None,
                        loaded_checkpoint=None,
                        joint=args.joint, step_rad=args.step_rad, seed=args.seed, versions=versions,
                        env_class_file=inspect.getfile(type(base)), task=args.task,
                        physics_dt_s=float(base.sim.get_physics_dt()), decimation=cfg.decimation,
                        asset_path=str(asset), asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest() if asset.is_file() else None,
                        masses_kg=base.robot.root_physx_view.get_masses().tolist(),
                        body_order=base.robot.body_names, motor_joint_order=motor.joint_names,
                        runtime_kp=motor.stiffness.tolist(), runtime_kd=motor.damping.tolist(),
                        runtime_armature=base.robot.data.joint_armature[:, ids].tolist(),
                        preserved_rig_actuators=[k for k in cfg.robot_cfg.actuators if k != "leg_motors"],
                        notes="Both hip and knee use the selected gains. Training retains task physics randomizations except motor_gains. Probe disables armature/material randomization and virtual support.")
        (out / "settings.json").write_text(json.dumps(settings, indent=2))
        if args.mode == "probe":
            status.update(run_probe(env, app, args, spec, out))
        else:
            from isaaclab_tasks.utils import load_cfg_from_registry
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
            from rsl_rl.runners import OnPolicyRunner
            agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
            # Match the installed project's RSL-RL compatibility handling.
            import isaaclab_rl.rsl_rl as rsl_utils
            if hasattr(rsl_utils, "handle_deprecated_rsl_rl_cfg"):
                agent_cfg = rsl_utils.handle_deprecated_rsl_rl_cfg(
                    agent_cfg, importlib.metadata.version("rsl-rl-lib"))
            agent_cfg = fresh_training_config(agent_cfg, seed=args.seed, device=args.device,
                                              iterations=args.max_iterations)
            print("Starting NEW PPO training from random weights; no checkpoint will be loaded.")
            dump_yaml(str(out / "agent.yaml"), agent_cfg)
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=str(out), device=args.device)
            runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
        status["status"] = "complete"
        print(f"Results: {out.resolve()}")
    except KeyboardInterrupt:
        status.update(status="interrupted", error="Training/probe interrupted by user.")
        raise
    except Exception as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (out / "run_status.json").write_text(json.dumps(status, indent=2))
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
