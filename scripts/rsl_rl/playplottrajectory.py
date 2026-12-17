# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--snapshots", action="store_true", default=False, help=
                    "Enable snapshots and camera recording for the task.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video or args_cli.snapshots:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""
import csv
import os
import time

import gymnasium as gym
import torch
import numpy as np
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import SingleLegRobot.tasks  # noqa: F401
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

from PIL import Image

def front_camera_cfg() -> CameraCfg:
    """Return a camera configuration for the front camera."""
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/front_camera",
        update_period=0.0,
        height=240,
        width=320,
        data_types=["rgb", "depth", "normals"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.995,
            clipping_range=(0.1, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, -1.5, 0.5),
            rot=(0.7071, 0.0, 0.0, 0.7071),
            convention = "world",
        ),
    )





@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # env_cfg.obs_noise_scale = 0.0          # no sensor noise, offsets or contact flips
    # env_cfg.push_vel = 0.0                 # no kicks
    # env_cfg.action_delay_range = (0, 0)
    # for term in ("motor_gains", "armature", "boom_friction"):
    #     setattr(env_cfg.events, term, None)
    # m = env_cfg.robot_cfg.actuators["leg_motors"]
    # m.stall_scale_range = m.speed_scale_range = (1.0, 1.0)
    # m.coulomb_range = m.viscous_range = (0.0, 0.0)
    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir


    # add camera to the scene before the environment is created (otherwise the camera will not be available)
    if args_cli.snapshots:
        env_cfg.scene.front_camera = front_camera_cfg()
    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)



    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # convert pre-5.0 published checkpoints to the layout expected by rsl-rl >= 5.0 (no-op otherwise)
    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if version.parse(installed_version) >= version.parse("4.0.0"):
        # use the new export functions for rsl-rl >= 4.0.0
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
    else:
        # extract the neural network for rsl-rl < 4.0.0
        if version.parse(installed_version) >= version.parse("2.3.0"):
            policy_nn = runner.alg.policy
        else:
            policy_nn = runner.alg.actor_critic

        # extract the normalizer
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None

        # export to JIT and ONNX
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0

    base = env.unwrapped
    t, angles, speeds = [], [], []
    step = 0
    # ---- record foot + joints at one gait frequency ----
    FREQ = 2.5
    SPEED = -0.9          # [m/s] commanded speed for the recording (inside fwd_speed_range); set like FREQ so the
                          # speed curriculum can't make playback slow
    u = env.unwrapped
    hip = u.robot.find_bodies("hip_link")[0][0]
    rows = []
    u.curr_level = 1.0    # any reset during the recording also samples from the full speed range
    print(f"[INFO] recording at {FREQ} Hz and {SPEED} m/s")
    if args_cli.snapshots:
        snap_dir = os.path.join("logs", "results",
                                os.path.basename(log_dir), "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
                
        print(f"[INFO] saving snapshots to {os.path.abspath(snap_dir)}")
    for k in range(400):                                   # 400 x 0.02 s = 8 s
        with torch.inference_mode():
            u.gait_freq[:] = FREQ
            u.fwd_cmd[:] = SPEED
            if args_cli.snapshots:
                # keep the camera 1 m to the side of the hip, looking at mid-leg
                hip_pos = u.robot.data.body_link_pos_w[:, hip]
                fwd = u.forward_dir()                                   # direction of travel (N, 3)
                up = torch.zeros_like(fwd); up[:, 2] = 1.0
                side = torch.nn.functional.normalize(torch.cross(fwd, up, dim=-1), dim=-1)
                u.scene["front_camera"].set_world_poses_from_view(hip_pos + 1.0 * side + 0.1 * up,
                                                                  hip_pos - 0.2 * up)
            obs, _, _, _ = env.step(policy(obs))
            sole, sole_vel = u.sole_state()
            rel = sole - u.robot.data.body_link_pos_w[:, hip]
            q = u.robot.data.joint_pos[0, u.dof_idx]
            qd = u.robot.data.joint_vel[0, u.dof_idx]
            tau = u.robot.data.applied_torque[0, u.dof_idx]
            rms = u._tau_sq_avg[0].sqrt()
            rows.append([k * u.step_dt,
                         ((rel * u.forward_dir()).sum(-1) * torch.sign(u.fwd_cmd))[0].item(),   # foot AHEAD of hip in the direction of travel [m]
                         sole[0, 2].item(),                           # foot height [m]
                         float(u.foot_contact()[0]),                  # 1 = on the ground
                         q[0].item(), q[1].item(),                    # hip, knee angle [rad]
                         qd[0].item(), qd[1].item(),                  # hip, knee speed [rad/s]
                         tau[0].item(), tau[1].item(),
                         rms[0].item(), rms[1].item(),
                         u.phase[0].item(),                           # gait clock 0..1 (stance first)
                         u.fwd_cmd[0].item(),                         # commanded speed [m/s]
                         u.slider_vx()[0].item(),                     # actual body speed [m/s] (same sign)
                         (sole_vel[0, :2].norm() * u.foot_contact()[0].float()).item()])   # foot sliding while down [m/s]                
            if args_cli.snapshots and 300  <=k <320:
                snap_path = os.path.join(snap_dir, f"step_{k:04d}.png")
                rgb = u.scene["front_camera"].data.output["rgb"][0, ..., :3].cpu().numpy()
                Image.fromarray(rgb).save(snap_path)
                
                
        # ---- save CSV + plot into logs/results/<run>/trajectories/ ----
    run = os.path.basename(log_dir)                       # the training run this policy came from
    out_dir = os.path.join("logs", "results", run, "trajectories")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"foot_{FREQ}Hz_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    np.savetxt(out_csv, rows, delimiter=",", comments="",
               header="t,foot_x,foot_z,contact,hip_angle,knee_angle,hip_speed,knee_speed,hip_torque,knee_torque,hip_torque_rms,knee_torque_rms,phase,speed_cmd,body_speed,foot_slip")
    print(f"saved {out_csv}")

                                       # PNG with the same name, next to the CSV
   
    
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            #append data
            angles.append(base.robot.data.joint_pos[0, base.dof_idx].tolist())
            speeds.append(base.robot.data.joint_vel[0, base.dof_idx].tolist())
            t.append(step * dt)
            step += 1
            if step >= 250: break
            # reset recurrent states for episodes that have terminated
            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            else:
                policy_nn.reset(dones)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)
    with open(os.path.join(log_dir, "joints.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "hip_angle", "knee_angle", "hip_speed", "knee_speed"])
        for ti, q, qd in zip(t, angles, speeds):
            w.writerow([ti, *q, *qd])
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()