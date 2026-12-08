"""Single-leg PD step test (one robot).

Example:
    python scripts/pd_step_test_single.py --joint hip_joint --friction 0
    python scripts/pd_step_test_single.py --joint knee_joint --stiffness 42 --damping 1.25
Writes pd_step_<joint>_kp<..>_kd<..>.csv
"""
import argparse
import csv
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Single-leg PD step test.")
parser.add_argument("--joint", type=str, default="hip_joint", choices=["hip_joint", "knee_joint"],
                    help="Joint that gets the step.")
parser.add_argument("--step", type=float, default=0.2, help="Step size in radians.")
parser.add_argument("--hold", type=float, default=0.5, help="Seconds to hold still before the step.")
parser.add_argument("--record", type=float, default=1.5, help="Seconds to record after the step.")
parser.add_argument("--stiffness", type=float, default=None, help="Override Kp (default: single_leg.py).")
parser.add_argument("--damping", type=float, default=None, help="Override Kd (default: single_leg.py).")
parser.add_argument("--armature", type=float, default=None, help="Override armature (default: single_leg.py).")
parser.add_argument("--friction", type=float, default=None,
                    help="Override joint friction coefficient (default: URDF value).")
parser.add_argument("--mode", type=str, default="hang", choices=["hang", "ground"],
                    help="hang = boom locked, no floor; ground = floor present.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from SingleLegRobot.robots.single_leg import SINGLE_LEG_CONFIG


def design_scene():
    """Lights, optional floor, and one leg."""
    # dome light = lights everything and gives the background a colour (needed when there's no floor)
    cfg_dome = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    cfg_dome.func("/World/domeLight", cfg_dome)
    cfg_light = sim_utils.DistantLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/lightDistant", cfg_light, translation=(1, 0, 10))

    if args_cli.mode == "ground":
        cfg_ground = sim_utils.GroundPlaneCfg()
        cfg_ground.func("/World/defaultGroundPlane", cfg_ground)

    robot_cfg = SINGLE_LEG_CONFIG.replace(prim_path="/World/Robot")

    motors = robot_cfg.actuators["leg_motors"]
    if args_cli.stiffness is not None:
        motors.stiffness = args_cli.stiffness
    if args_cli.damping is not None:
        motors.damping = args_cli.damping
    if args_cli.armature is not None:
        motors.armature = args_cli.armature
    if args_cli.friction is not None:
        motors.friction = args_cli.friction

    if args_cli.mode == "hang":
        # NEGATIVE pz_pitch raises the boom on this rig; pz_level = -pz_pitch keeps the leg upright
        robot_cfg.init_state.joint_pos["pz_pitch"] = 0.0
        robot_cfg.init_state.joint_pos["pz_level"] = 0.0
        robot_cfg.actuators["slider"].stiffness = 1.0e4   # lock the boom
        robot_cfg.actuators["slider"].damping = 100.0

    return Articulation(robot_cfg)


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 200, device=args_cli.device))
    sim.set_camera_view([2.0, 0.0, 2.5], [-0.5, 0.0, 0.5])

    robot = design_scene()
    sim.reset()
    # start exactly in the default pose (otherwise it starts in the URDF zero pose)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.reset()

    act = robot.actuators["leg_motors"]
    kp = act.stiffness[0, 0].item()
    kd = act.damping[0, 0].item()
    v = robot.root_physx_view
    print("joints:  ", robot.joint_names)
    print("friction (static, dynamic, viscous):\n", v.get_dof_friction_properties()[0])
    print(f"Kp={kp:g}  Kd={kd:g}  start torque={kp * args_cli.step:.1f} N*m")

    dt = sim.get_physics_dt()
    j = robot.find_joints(args_cli.joint)[0][0]
    target = robot.data.default_joint_pos.clone()
    n_hold = int(args_cli.hold / dt)
    n_rec = int(args_cli.record / dt)

    rows = []
    for k in range(n_hold + n_rec):
        if k == n_hold:
            target[:, j] += args_cli.step

        robot.set_joint_position_target(target)  # 1. goal for the PD controller
        robot.write_data_to_sim()                # 2. actuator computes torque -> physics
        sim.step()                               # 3. advance 5 ms
        robot.update(dt)                         # 4. read new state

        rows.append([
            k * dt - args_cli.hold,
            target[0, j].item(),
            robot.data.joint_pos[0, j].item(),
            robot.data.joint_vel[0, j].item(),
            robot.data.computed_torque[0, j].item(),
            robot.data.applied_torque[0, j].item(),
        ])

    out = f"pd_step_{args_cli.joint}_kp{kp:g}_kd{kd:g}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "target", "q", "qd", "tau_cmd", "tau_applied"])
        writer.writerows(rows)
    print(f"[INFO] wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
    # simulation_app.close()
    import os
    os._exit(0)   # Isaac Sim shutdown can hang; the CSV is already saved