# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from SingleLegRobot.robots.single_leg import SINGLE_LEG_CONFIG

# Stage 3 = full domain randomization. Every value changed from the stage 1-2 (mild) file says "stage 3, was ...".


@configclass
class EventCfg:
    """Robustness: every robot gets slightly different physics, so the policy can't overfit one exact world."""

    armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hip_joint", "knee_joint"]),
                "armature_distribution_params": (0.6, 1.5), "operation": "scale"},      # stage 3, was (0.9, 1.1)
    )
    # carriage (mount_link) mass: the env fills in the range from rig_load_kg / mount_mass / payload_range
    carriage_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["mount_link"]),
                "mass_distribution_params": (0.3, 0.3), "operation": "abs"},
    )
    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["foot_link"]),
                "static_friction_range": (0.4, 1.2),        # stage 3, was (0.8, 1.0)
                "dynamic_friction_range": (0.35, 1.0),      # stage 3, was (0.7, 0.9)
                "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True},
    )
    motor_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hip_joint", "knee_joint"]),
                "stiffness_distribution_params": (0.8, 1.2),    # stage 3, was (0.85, 1.15)
                "damping_distribution_params": (0.8, 1.2),      # stage 3, was (0.9, 1.1)
                "operation": "scale"},
    )
    boom_friction = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pz_yaw", "pz_pitch"]),
                "damping_distribution_params": (0.0, 1.0), "operation": "abs"},    # stage 3, was (0.0, 0.5)
    )


@configclass
class RewardCfg:
    """Reward weights and shapes, per second unless noted. Override as env.rewards.<name>=<value>."""

    # ---- task terms (positive) ----
    rew_height = 1.0                   # exp(-dz^2/sigma^2), only sagging below stand_z costs (rising into flight is fine)
    height_sigma = 0.04                # [m]  never 0 (0/0 = NaN); switch a term off with its rew_ weight instead
    rew_gait = 3.0                     # foot down / up when the clock says stance / swing
    rew_clearance = 2.0                # airborne foot follows a smooth arc up to the commanded swing height
    clearance_sigma = 0.03             # [m]
    rew_track_vel = 3.0                # exp(-(vx - cmd)^2/sigma^2): accuracy once the speed is close
    vel_sigma = 0.15                   # [m/s]
    rew_progress = 0.0                 # off: min(speed / command, 1)
    rew_foot_place = 0.0               # off: foot lands ahead of the hip, sweeps behind it in stance, swings forward
    foot_place_sigma = 0.04            # [m]
    # ---- penalties (negative) ----
    rew_energy = 0.0                   # off until stage 4 (-0.002): per J of battery energy
    rew_impact = 0.0                   # off: per (x static load) of foot force above impact_threshold_bw
    impact_threshold_bw = 5.0          # [x the leg's static load]; only used by rew_impact
    rew_foot_slip = -2.0               # per m/s of sole sliding while in contact
    rew_action_rate = -0.02            # smooth commands
    rew_collapse = -5.0                # once, when it collapses
    rew_torque_rms = -0.3              # per (N·m of 1 s running RMS over torque_rms_limit)^2: motor heating
    rew_touchdown = 0.0                # off until stage 4 (-1.0): per landing, x (downward foot speed before contact)^2
    rew_timing = 0.0                   # off: per landing / liftoff, x (how far off the clock it is, in cycles)^2


@configclass
class SinglelegrobotEnvCfg(DirectRLEnvCfg):
    # ---- env ----
    decimation = 4                     # 200 Hz physics, 50 Hz policy
    episode_length_s = 10.0
    action_space = 2                   # hip, knee
    observation_space = 15             # see _get_observations
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=decimation,
                                       physx=PhysxCfg(enable_external_forces_every_iteration=True))
    robot_cfg: ArticulationCfg = SINGLE_LEG_CONFIG.replace(prim_path="/World/envs/env_.*/Robot")
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0,   # stage 3, was 2048
                                                     replicate_physics=True)           # (use --num_envs 2048 if GPU is short)
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0, history_length=3, track_air_time=True
    )
    events: EventCfg = EventCfg()
    rewards: RewardCfg = RewardCfg()

    # ---- leg geometry (from the URDF; used by the env and the step-test scripts) ----
    action_scale = 0.7                 # [rad] joint target = standing pose + action_scale * action (action in +-1)
    foot_body = "foot_link"
    sole_offset = (0.0060, -0.0810, 0.3686)   # foot sphere centre in foot_link's frame [m]
    foot_radius = 0.025                # [m]
    contact_threshold = 1.0            # [N] foot force above this = on the ground

    # ---- the real rig: MEASURE these ----
    rig_load_kg = 2.0                  # [kg] static load on the foot: bathroom scale under the foot, standing pose,
                                       #      counterweight on, boom free to tilt. Overrides mount_mass when set.
    mount_mass = 0.3                   # [kg] only used while rig_load_kg is None
    payload_range = (0.85, 1.15)       # total load randomised to 85..115 %   (stage 3, was (0.9, 1.1))
    stand_z = -0.1902                  # [m] body drop from the pivot height to the standing pose (knee 1.10, hip
                                       #     -0.623 in robots/single_leg.py). Recompute if that pose changes
    start_height = 0.4318              # [m] boom pivot height (17 in)

    # ---- the gait (sampled every episode) ----
    gait_freq_range = (2.8, 3.5)       # [Hz] hops per second
    swing_height_range = (0.03, 0.07)  # [m] peak foot height in swing   (stage 3, was (0.05, 0.05))
    duty_factor = 0.4                  # share of each cycle on the ground (< 0.5 = hopping with a flight phase)
    fwd_speed_range = (-1.2, -0.6)     # [m/s] commanded speed around the circle (negative = the leg's forward)

    # ---- speed curriculum: commands start at speed_curriculum_start and widen to fwd_speed_range ----
    speed_curriculum = True            # False = always the full range (use for play)
    speed_curriculum_start = (-0.3, -0.05)    # [m/s] level 0 commands
    speed_curriculum_level = 1.0       # stage 3, was 0.0: resuming from a run that already reached level 1.
                                       # Set back to 0.0 if you ever train from scratch with this file.
    eval_speeds: list | None = None    # testing: env i gets eval_speeds[i % len] instead of random

    # ---- motor (GIM8108-6): continuous rating while swinging, burst allowed in stance ----
    torque_rms_limit = 5.46            # [N·m] continuous (thermal) rating, for the torque_rms penalty
    torque_cap_swing = 5.46            # [N·m] motor torque cap while the clock says swing
    torque_cap_stance = 15.0           # [N·m] cap while the clock says stance (landing + push-off). Must equal
                                       #       the DCMotorCfg effort_limit in robots/single_leg.py

    # ---- sim-to-real ----
    action_delay_range = (0, 2)        # [policy steps of 20 ms] 0-40 ms   (stage 3, was (0, 1))
    obs_noise_scale = 1.0              # sensor noise: 1 = the std values in OBS_NOISE_STD (env)   (stage 3, was 0.5)
    bias_joint_pos = 0.02              # [rad] fixed per episode, like an encoder zero error
    bias_body_z = 0.01                 # [m]
    contact_flip_prob = 0.02           # share of steps the contact reading is wrong   (stage 3, was 0.0)

    # ----- Disturbances (not read by the env yet: add the push code from the guide, then turn on) ----
    push_vel = 0.3
    push_interval_s = (3.0, 6.0)
