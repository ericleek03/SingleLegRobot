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



@configclass
class EventCfg:
    """Robustness: every robot gets slightly different physics, so the policy can't overfit one exact world."""

    armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hip_joint", "knee_joint"]),
                "armature_distribution_params": (0.5, 1.7), "operation": "scale"},
    )
    # carriage (mount_link) mass: the env fills in the numbers from rig_load_kg / mount_mass / body_mass (see the
    # "load at the leg" section of the env cfg), so command-line overrides of those work.
    carriage_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["mount_link"]),
                "mass_distribution_params": (4.2, 4.2), "operation": "abs"},
    )
    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["foot_link"]),
                "static_friction_range": (0.6, 1.2), "dynamic_friction_range": (0.5, 1.0),
                "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True},
    )
    motor_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hip_joint", "knee_joint"]),
                "stiffness_distribution_params": (0.9, 1.1), "damping_distribution_params": (0.9, 1.1),
                "operation": "scale"},
    )


@configclass
class RewardCfg:
    """Reward weights and shapes (per second unless noted; rew_height is the fixed reference).
    Override from the command line as env.rewards.<name>=<value>."""

    # ---- task terms (positive) ----
    rew_height = 2.0                   # exp(-dz^2 / height_sigma^2): carry the load
    height_mode = "floor"              # "floor": only sagging below stand_z costs (hopping) | "level": keep level (trot)
    height_sigma = 0.04                # [m] 2 cm off still scores 78 %
    rew_gait = 4.0                     # foot down/up when the clock says stance/swing
    rew_clearance = 4.0                # foot follows a smooth swing arc up to the commanded height
    clearance_sigma = 0.03             # [m] (was 0.05: so wide that a foot that never lifted earned 60-88 %)
    clearance_airborne_only = True     # pay clearance only while the foot is off the ground, never for standing
    rew_track_vel = 3.0                # planar: exp(-(vx - cmd)^2 / vel_sigma^2). 0 on the vertical slider.
    vel_sigma = 0.15                   # [m/s] narrow on purpose: fine accuracy once the speed is close
    rew_foot_place = 4.0               # foot follows a walking-like fore-aft path relative to the hip: lands ahead,
                                       # sweeps back behind the hip during stance, swings forward again (see env)
    foot_place_sigma = 0.04            # [m] how closely the foot must follow that path
    rew_progress = 2.0                 # min(speed / command, 1): pays for ANY speed toward the command, so moving
                                       # beats standing even when track_vel is still ~0 (error > 0.45 m/s pays 0)
    # ---- penalties (negative) ----
    rew_energy = -0.002                # per J of battery energy (not per second). Stage 2: -0.02
    rew_impact = -0.05                 # per (load weight) of foot force above impact_threshold_bw. Stage 2: -0.1
    impact_threshold_bw = 5.0          # [x the leg's static load] force above this is penalised. Hopping at duty 0.4
                                       # peaks near 4x load, so 5x only catches real spikes. (Was 2.5 x the 12 kg dog,
                                       # which is the same force in the dog-load test: 2.5 x 12 = 5 x 6 kg.)
    rew_foot_slip = -5.0               # per m/s of sole sliding while in contact. Stage 2: -20
    rew_action_rate = -0.02            # smooth commands. Stage 2: -0.02
    rew_collapse = -5.0                # once, when it collapses
    # ---- motor torque (limit and windows are in the env cfg) ----
    rew_torque_rms = -0.5              # per (N·m over the rating)^2 per second, running RMS
    rew_torque_peak = -0.05            # per (N·m over the rating)^2 per second, instantaneous, outside impacts
    rew_touchdown = -2.0               # per landing, x (downward foot speed just before contact)^2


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
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=512, env_spacing=4.0, replicate_physics=True)
    # 4 m apart so each boom's circle (radius 1.5 m) stays in its own patch
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0, history_length=3, track_air_time=True
    )
    events: EventCfg = EventCfg()
    rewards: RewardCfg = RewardCfg()

    # ---- control / robot ----
    dof_names = ["(?!pz_).*"]          # leg joints only, never the slider
    action_scale = 0.7                 # [rad] joint target = standing pose + action_scale * action (action in +-1)
                                       #       0.7 -> foot can lift ~8 cm (0.4 only reached 4.5 cm)
    foot_body = "foot_link"
    sole_offset = (0.0060, -0.0810, 0.3686)   # foot sphere centre in foot_link's frame [m]
    foot_radius = 0.025                # [m]
    contact_threshold = 1.0            # [N] foot force above this = on the ground

    # ---- load at the leg (static weight on the foot when standing). First match wins: ----
    #   1. rig_load_kg  a number: MEASURED on the real rig - stand the leg on a bathroom scale in its standing pose,
    #                   counterweight on, boom free to tilt; the reading is the load. Best for sim-to-real.
    #   2. mount_mass   a number: the hardware at the end of the boom besides the leg [kg]; the URDF's boom and
    #                   counterweight lighten it. 0.3 = the URDF's mount_link -> about 1.7 kg on the foot.
    #   3. both None:   dog-load test - the leg carries load_share x body_mass (6 kg), as a dog's leg would.
    #                   Needs more torque than the GIM8108-6 can give continuously; use it only as a study.
    rig_load_kg = None                 # [kg] measured scale reading
    mount_mass = 0.3                   # [kg]
    body_mass = 12.0                   # [kg] planned dog mass (dog-load test only)
    load_share = 0.5                   # trot: 2 legs in stance -> each carries ~half the dog (dog-load test only)
    payload_range = (0.9, 1.1)         # total load at the leg randomised to 90..110 % (any of the three modes)
    stand_z = -0.1661                  # [m] body drop from the pivot height (0.4318) to standing (hip 0.2657 m up);
                                       #     check with zero_agent, the leg sags a little
    collapse_drop = 0.10               # [m] carriage more than this below stand_z = collapsed
    start_height = 0.4318              # [m] boom pivot height (17 in) = leg mount height at the start
    travel_direction = 1               # keep 1 while fwd_speed_range is negative: the env now applies this on the
                                       # boom too, so -1 with negative speeds would cancel out (original direction)
    # ---- "other legs" support (must match the REAL rig you build) ----
    support_mode = "none"              # real boom: nothing holds the leg between pushes (counterweight is in the URDF)
                                       # "active": virtual other legs in swing (supported trot) | "passive": constant
    passive_fraction = 0.5             # passive only: share of the carriage weight carried all the time
    support_stiffness = 500.0          # [N/m]   active: spring about stand_z during swing (soft: body may bob ~1 cm)
    support_damping = 60.0             # [N s/m]
    support_damping_x = 100.0          # [N s/m] active + planar: keeps the body at the commanded speed during swing

    # ---- commands (sampled every episode) ----
    gait_freq_range = (2.8, 3.5)       # [Hz] hops per second (2 Hz -> 0.3 s flights, 3 Hz -> 0.2 s)
    swing_height_range = (0.03, 0.07)  # [m]  peak foot height in swing
    duty_factor = 0.4                  # share of each cycle on the ground: < 0.5 = hopping with a flight phase.
                                       # With support_mode="none" keep 0.4-0.45: less ground time = more force
                                       # per stance (weight / duty). Lower it (e.g. 0.35) only with "active".
    fwd_speed_range = (-1.2, -0.6)     # [m/s] commanded forward speed (planar rig). Flip the sign if the leg looks
                                       #       "backwards-kneed" compared with how it sits on the dog
    # automatic speed curriculum: commands start slow and widen toward fwd_speed_range as the leg learns.
    # The range is a blend: level 0 = speed_curriculum_start, level 1 = fwd_speed_range. Every
    # speed_curriculum_interval_s of sim time, the level goes up by speed_curriculum_step if the episodes that ended
    # since the last check had a mean speed error below speed_curriculum_err and few collapses. Logged as Curriculum/*.
    speed_curriculum = True            # False = always sample from fwd_speed_range (eval_policy.py turns it off)
    speed_curriculum_start = (-0.3, -0.05)    # [m/s] first commands (same sign as fwd_speed_range)
    speed_curriculum_level = 0.0       # starting level; 1.0 to resume an already-trained policy at the full range
    speed_curriculum_step = 0.1        # level added per promotion: 10 promotions to reach fwd_speed_range
    speed_curriculum_err = 0.15        # [m/s] promote when the mean speed error is below this ...
    speed_curriculum_max_collapse = 0.1   # ... and under 10 % of finished episodes collapsed
    speed_curriculum_interval_s = 10.0    # [s of sim time] between checks (500 policy steps, ~21 PPO iterations)
    eval_speeds: list | None = None    # None = random speeds (training). A list = fixed test speeds: env i gets
                                       # eval_speeds[i % len] (set by scripts/rsl_rl/eval_policy.py)

    # ---- motor limits (GIM8108-6, 24 V: 5.46 N·m continuous, 15 N·m peak) ----
    torque_rms_limit = 5.46            # [N·m] continuous rating, used by both torque terms (weights in RewardCfg)
    torque_rms_window_s = 1.0          # [s] running-RMS window (stand-in for motor heating)
    impact_window_s = 0.04             # [s] after each touchdown where torque spikes are allowed
    # ---- sim-to-real: sensor noise and control delay (set both to 0 to train in a perfect world) ----
    action_delay_range = (0, 1)        # [policy steps of 20 ms] each episode applies actions this many steps late
                                       # (sampled per env per episode): 0-20 ms. Raise once the real loop is measured
    obs_noise_scale = 1.0              # 0 = no noise; 1.0 = the per-signal standard deviations below
    noise_joint_pos = 0.01             # [rad]
    noise_joint_vel = 0.3              # [rad/s]
    noise_body_z = 0.005               # [m]
    noise_body_vz = 0.05               # [m/s]
    noise_body_vx = 0.05               # [m/s]

    # ---- start of each episode ----
    init_joint_noise = 0.05            # [rad] random offset on hip and knee at reset (0 = always the same pose)
    random_start_phase = True          # start each episode at a random point of the step cycle, not always stance
    random_start_yaw = True            # start each episode at a random angle around the boom's circle

    # ---- disturbances ----
    push_vel = 0.0                     # [m/s] random kick to the carriage's vertical speed; 0 = off (try 0.3 later)
    push_interval_s = (3.0, 6.0)       # [s] time between kicks


    # ---- motor energy model (GIM8108-6) ----
    joule_coeff = 0.5                  # [W/Nm^2] copper heat = joule_coeff * torque^2 (R/Kt^2 = 0.73/1.22^2).
                                       # Kt 1.22 N·m/A is OUTPUT-side (datasheet: 7.56 rpm/V x 48 V = 363 rpm
                                       # after the 6:1 gearbox), so it applies directly to joint torque.
    regen = False                      # True only if the drivers return braking energy to the battery