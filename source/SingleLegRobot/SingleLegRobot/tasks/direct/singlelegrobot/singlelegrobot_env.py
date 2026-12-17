# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One leg of a dog hopping forward around a radial boom (pz_yaw: swing around the post, pz_pitch: tilt,
pz_level: parallelogram linkage that keeps the leg upright).

The leg carries its load in stance and pushes the body round the circle at the commanded speed, swings on time with
the foot lifted, lands softly, and stays within the motor's limits. See the cfg for everything you can change."""

from __future__ import annotations

import math
import torch
import xml.etree.ElementTree as ET
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply

from .singlelegrobot_env_cfg import SinglelegrobotEnvCfg

# ---- fixed design choices (formerly config settings; change them here if you ever need to) ----
DOF_NAMES = ["(?!pz_).*"]          # the policy controls the leg joints, never the rig joints (pz_...)
COLLAPSE_DROP = 0.10               # [m] body more than this below stand_z = collapsed (episode ends)
TORQUE_RMS_WINDOW_S = 1.0          # [s] running-RMS window for the heating penalty
TORQUE_CAP_LEAD = 0.05             # [share of a cycle] switch to the stance torque cap this early (feet landing a
                                   # little before the clock's stance; 0.05 at 3 Hz = 17 ms)
CURRICULUM_STEP = 0.1              # speed curriculum: level added per promotion (10 steps to the full range)
CURRICULUM_ERR = 0.15              # [m/s] promote when the mean speed error since the last check is below this ...
CURRICULUM_MAX_COLLAPSE = 0.1      # ... and fewer than 10 % of those episodes collapsed
CURRICULUM_INTERVAL_S = 10.0       # [s of sim time] between checks (500 policy steps, ~21 PPO iterations)
OBS_NOISE_STD = ([0.01] * 2        # [rad]   joint angles      (one entry per observation, same order as below)
                 + [0.3] * 2       # [rad/s] joint speeds
                 + [0.0] * 6       # last actions, clock, commands: known exactly
                 + [0.0, 0.005, 0.05, 0.0, 0.05])   # contact, body height [m], vertical speed, command, speed [m/s]
INIT_JOINT_NOISE = 0.05            # [rad] random hip/knee offset at each reset (plus random clock phase and yaw)
JOULE_COEFF = 0.5                  # [W/(N·m)^2] copper heat = JOULE_COEFF * torque^2 (R/Kt^2 = 0.73/1.22^2, output side)
MIN_CARRIAGE = 0.05                # [kg] smallest carriage mass PhysX gets

TIP_BODIES = ["mount_link", "base_link", "hip_link", "knee_link", "foot_link"]   # what rides at the leg mount
LEG_BODIES = TIP_BODIES[1:]                                                       # the leg itself


def read_rig(urdf_path: str) -> dict:
    """Boom radius, leg mass and the static load the boom + counterweight add at the leg, from the URDF."""
    root = ET.parse(urdf_path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    if "pz_yaw" not in joints:
        raise ValueError(f"{urdf_path} is not the boom rig (no pz_yaw joint); this env only supports the boom")
    masses = {link.get("name"): float(link.find("inertial/mass").get("value"))
              for link in root.findall("link") if link.find("inertial/mass") is not None}
    radius = abs(float(joints["pz_level"].find("origin").get("xyz").split()[1]))
    boom = next(link for link in root.findall("link") if link.get("name") == "boom_link").find("inertial")
    com_y = float(boom.find("origin").get("xyz").split()[1])
    return {"radius": radius, "extra_mass": masses["boom_link"] * (-com_y) / radius,
            "leg_mass": sum(masses[b] for b in LEG_BODIES)}


class SinglelegrobotEnv(DirectRLEnv):
    cfg: SinglelegrobotEnvCfg

    def __init__(self, cfg: SinglelegrobotEnvCfg, render_mode: str | None = None, **kwargs):
        # carriage (mount_link) mass so the leg carries the chosen load. Set before the event manager is built.
        self.rig = read_rig(cfg.robot_cfg.spawn.asset_path)
        base = self.rig["leg_mass"] + self.rig["extra_mass"]   # load with a massless carriage (boom/counterweight in)
        if cfg.rig_load_kg is not None:                         # measured on the real rig
            self.load_source, target = f"measured {cfg.rig_load_kg} kg", cfg.rig_load_kg
        else:                                                   # mount hardware + the URDF's counterweight
            self.load_source, target = f"mount hardware {cfg.mount_mass} kg", base + cfg.mount_mass
        lo, hi = cfg.payload_range
        if target * hi - base < MIN_CARRIAGE:
            raise ValueError(f"load {target:.2f} kg is below what the URDF leg + boom already put on the foot "
                             f"({base:.2f} kg). Check the scale reading, or the counterweight in the URDF.")
        cfg.events.carriage_mass.params["mass_distribution_params"] = (max(lo * target - base, MIN_CARRIAGE),
                                                                       max(hi * target - base, MIN_CARRIAGE))
        if "pz_yaw" not in open(cfg.robot_cfg.spawn.asset_path).read():   # no boom joints in this URDF
            cfg.events.boom_friction = None
        super().__init__(cfg, render_mode, **kwargs)

        # ---- indices ----
        self.dof_idx, dof_names = self.robot.find_joints(DOF_NAMES)
        self.pitch_idx = self.robot.find_joints("pz_pitch")[0][0]
        self.level_idx = self.robot.find_joints("pz_level")[0][0]
        self.yaw_idx = self.robot.find_joints("pz_yaw")[0][0]
        self.foot_id = self._contact.find_bodies(self.cfg.foot_body)[0][0]
        self.foot_body_idx = self.robot.find_bodies(self.cfg.foot_body)[0][0]
        self.hip_body_idx = self.robot.find_bodies("hip_link")[0][0]        # its frame sits on the hip axis
        self.mount_body_idx = self.robot.find_bodies("mount_link")[0][0]
        tip_ids = self.robot.find_bodies(TIP_BODIES)[0]
        motor = self.robot.actuators.get("leg_motors")
        self._motor = motor if hasattr(motor, "motor_effort") else None

        # stance/swing torque cap: the leg motors' model clips to its effort limit every physics step, so switching
        # that per-env buffer switches the cap. Isaac Lab 2.x calls it effort_limit, 3.x actuator_effort_limit.
        self._leg_act = self.robot.actuators["leg_motors"]
        self._cap_attr = next((a for a in ("actuator_effort_limit", "effort_limit")
                               if isinstance(getattr(self._leg_act, a, None), torch.Tensor)), None)
        lim = getattr(self._leg_act, self._cap_attr) if self._cap_attr else None
        if lim is None or lim.shape[0] != self.num_envs:
            raise RuntimeError("leg_motors has no per-env effort limit tensor: the stance/swing torque cap can't be "
                               "applied (needs an explicit actuator such as DCMotorCfg)")
        if abs(float(lim.max()) - self.cfg.torque_cap_stance) > 1e-3:
            print(f"[WARN] leg_motors {self._cap_attr} ({float(lim.max())}) != torque_cap_stance "
                  f"({self.cfg.torque_cap_stance}); set them equal in robots/single_leg.py")

        # static load at the leg (after the mass randomisation at startup)
        masses = self.robot.root_physx_view.get_masses().to(self.device)        # (num_envs, num_bodies)
        self.moving_weight = (masses[:, tip_ids].sum(dim=1) + self.rig["extra_mass"]) * 9.81

        n, j = self.num_envs, len(self.dof_idx)
        z = lambda *shape: torch.zeros(*shape, device=self.device)               # noqa: E731
        self.sole_offset = torch.tensor(self.cfg.sole_offset, device=self.device).repeat(n, 1)
        self._obs_noise_std = torch.tensor(OBS_NOISE_STD, device=self.device)
        self._obs_bias = torch.zeros(n, 15, device = self.device)
        # actions (the delay buffer holds the last few; each env applies the one from `_delay` steps ago)
        self.actions, self.prev_actions, self._applied_actions = z(n, j), z(n, j), z(n, j)
        self._action_hist = z(n, int(self.cfg.action_delay_range[1]) + 1, j)
        self._delay = torch.zeros(n, dtype=torch.long, device=self.device)
        # gait clock + commands
        self.phase, self.gait_freq, self.swing_h, self.fwd_cmd = z(n), z(n), z(n), z(n)
        self.prev_stance = torch.ones(n, dtype=torch.bool, device=self.device)
        self._was_contact = torch.ones(n, dtype=torch.bool, device=self.device)
        self._prev_sole_vz = z(n)                    # foot vertical speed one step earlier (touchdown speed)
        # energy / torque, filled every physics step in _apply_action
        self._step_energy, self._energy_sum = z(n), z(n)
        self._tau_sq_sum = z(n, j)                   # integral of torque^2 (episode RMS)
        self._tau_sq_avg = z(n, j)                   # 1 s running mean of torque^2 (heating penalty)
        self._rms_run_peak = z(n, j)                 # highest running RMS this episode
        # per-episode metrics for TensorBoard / Optuna (all zeroed at reset)
        self._metric_names = ["_height_err_sum", "_gait_match_sum", "_swing_peak", "_clear_short_sum", "_swings",
                              "_impact_peak", "_vel_err_sum", "_distance_sum", "_over_time", "_burst_time",
                              "_high_time", "_td_speed_sum", "_touchdowns", "_td_x_sum", "_lo_x_sum", "_liftoffs",
                              "_td_late_sum", "_lo_late_sum",
                              "_stance_steps", "_stance_hits", "_swing_steps", "_swing_hits"]
        for name in self._metric_names:
            setattr(self, name, z(n))
        self._episode_sums: dict[str, torch.Tensor] = {}
        self._debug_steps = 0
        # speed curriculum: level 0..1 between speed_curriculum_start and fwd_speed_range
        self.curr_level = float(self.cfg.speed_curriculum_level) if self.cfg.speed_curriculum else 1.0
        self._curr_steps, self._curr_err_sum, self._curr_eps, self._curr_collapsed = 0, 0.0, 0, 0

        print(f"[INFO] Leg joints controlled by the policy: {dof_names}")
        print(f"[INFO] Load at the leg: {self.moving_weight.mean().item() / 9.81:.2f} kg ({self.load_source}; "
              f"boom radius {self.rig['radius']} m, boom + counterweight add {self.rig['extra_mass']:.2f} kg)")
        print(f"[INFO] Torque cap: {self.cfg.torque_cap_swing} N·m in swing, {self.cfg.torque_cap_stance} N·m in stance")
        print(f"[INFO] Speed command {self.cfg.fwd_speed_range} m/s"
              + (f" (curriculum from {self.cfg.speed_curriculum_start}, level {self.curr_level:.1f})"
                 if self.cfg.speed_curriculum else ""))

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self._contact = ContactSensor(self.cfg.contact_sensor)
        # "multiply": the foot's (randomised) friction decides, since the ground's is 1.0
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
                friction_combine_mode="multiply", restitution_combine_mode="min")),
        )
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contact_sensor"] = self._contact
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ---------------------------------------------------------------- readings
    def mount_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Leg mount (end of the boom) position relative to the post, and its velocity."""
        d = self.robot.data
        pos = d.body_link_pos_w[:, self.mount_body_idx] - self.scene.env_origins
        return pos, d.body_link_lin_vel_w[:, self.mount_body_idx]

    def forward_dir(self) -> torch.Tensor:
        """Unit vector along the circle (tangent) at the leg: +x at the start. Travel is fwd_cmd x this."""
        r = self.mount_state()[0][:, :2]
        r = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.stack((-r[:, 1], r[:, 0], torch.zeros_like(r[:, 0])), dim=-1)     # z x r

    def slider_z(self) -> torch.Tensor:
        """Body (leg mount) height relative to the pivot height [m]."""
        return self.mount_state()[0][:, 2] - self.cfg.start_height

    def slider_vz(self) -> torch.Tensor:
        return self.mount_state()[1][:, 2]

    def slider_vx(self) -> torch.Tensor:
        """Body speed along forward_dir [m/s] (same sign convention as fwd_cmd)."""
        return (self.mount_state()[1] * self.forward_dir()).sum(dim=-1)

    def foot_force(self) -> torch.Tensor:
        return self._contact.data.net_forces_w[:, self.foot_id].norm(dim=-1)

    def foot_contact(self) -> torch.Tensor:
        return self.foot_force() > self.cfg.contact_threshold

    def stance_phase(self) -> torch.Tensor:
        return self.phase < self.cfg.duty_factor

    def cap_high_window(self) -> torch.Tensor:
        """True where the peak torque is allowed: clock stance, starting TORQUE_CAP_LEAD of the cycle early."""
        return (self.phase < self.cfg.duty_factor) | (self.phase >= 1.0 - TORQUE_CAP_LEAD)

    def sole_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World position and velocity of the point where the foot ball touches the ground."""
        d = self.robot.data
        q = d.body_link_quat_w[:, self.foot_body_idx]
        r = quat_apply(q, self.sole_offset)                              # link origin -> ball centre
        r[:, 2] -= self.cfg.foot_radius                                  # ball centre -> bottom of the ball
        pos = d.body_link_pos_w[:, self.foot_body_idx] + r
        vel = d.body_link_lin_vel_w[:, self.foot_body_idx] + torch.cross(
            d.body_link_ang_vel_w[:, self.foot_body_idx], r, dim=-1)
        return pos, vel

    def motor_torque(self) -> torch.Tensor:
        """Torque the hip and knee motors produce, before gearbox friction (= net torque without your motor file)."""
        tau = self.robot.data.applied_torque.clone()
        if self._motor is not None:
            tau[:, self._motor.joint_indices] = self._motor.motor_effort
        return tau[:, self.dof_idx] 

    def motor_power(self) -> torch.Tensor:
        """Battery power drawn by the two leg motors [W]: mechanical power + copper heat (no regeneration)."""
        tau = self.motor_torque()
        qd = self.robot.data.joint_vel[:, self.dof_idx]
        return torch.clamp(tau * qd + JOULE_COEFF * tau**2, min=0.0).sum(dim=1)

    # ---------------------------------------------------------------- actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions = self.actions.clone()
        self.actions = actions.clamp(-1.0, 1.0)
        # newest action in slot 0; each env applies the one from `delay` policy steps ago
        self._action_hist = torch.roll(self._action_hist, shifts=1, dims=1)
        self._action_hist[:, 0] = self.actions
        self._applied_actions = self._action_hist[torch.arange(self.num_envs, device=self.device), self._delay]
        # torque cap: peak allowed in stance (plus a short lead), continuous rating in swing
        cap = torch.where(self.cap_high_window(), self.cfg.torque_cap_stance, self.cfg.torque_cap_swing)
        getattr(self._leg_act, self._cap_attr)[:] = cap.unsqueeze(1)

    def _apply_action(self) -> None:
        targets = self.robot.data.default_joint_pos[:, self.dof_idx] + self.cfg.action_scale * self._applied_actions
        self.robot.set_joint_position_target(targets, joint_ids=self.dof_idx)
        # parallelogram linkage: keep the leg upright while the boom tilts
        pitch = self.robot.data.joint_pos[:, self.pitch_idx]
        self.robot.set_joint_position_target(-pitch.unsqueeze(-1), joint_ids=[self.level_idx])
        # every physics step (200 Hz): energy and torque^2 for the metrics and the heating penalty
        tau = self.motor_torque()
        self._step_energy += self.motor_power() * self.physics_dt
        self._tau_sq_sum += tau**2 * self.physics_dt
        a = min(self.physics_dt / TORQUE_RMS_WINDOW_S, 1.0)
        self._tau_sq_avg = (1 - a) * self._tau_sq_avg + a * tau**2
        self._rms_run_peak = torch.maximum(self._rms_run_peak, self._tau_sq_avg.clamp(min=0.0).sqrt())

    # ---------------------------------------------------------------- observations (15)
    def _get_observations(self) -> dict:
        d = self.robot.data
        obs = torch.cat(
            (
                d.joint_pos[:, self.dof_idx] - d.default_joint_pos[:, self.dof_idx],   # 2 leg angles vs standing
                d.joint_vel[:, self.dof_idx],                                          # 2 leg speeds
                self.actions,                                                          # 2 last command
                torch.sin(2 * math.pi * self.phase).unsqueeze(-1),                     # 2 where in the step cycle
                torch.cos(2 * math.pi * self.phase).unsqueeze(-1),
                self.gait_freq.unsqueeze(-1),                                          # 1 command: steps per second
                self.swing_h.unsqueeze(-1),                                            # 1 command: foot height
                self.foot_contact().float().unsqueeze(-1),                             # 1 foot on the ground
                (self.slider_z() - self.cfg.stand_z).unsqueeze(-1),                    # 1 body height vs standing
                self.slider_vz().unsqueeze(-1),                                        # 1 body vertical speed
                self.fwd_cmd.unsqueeze(-1),                                            # 1 command: forward speed
                self.slider_vx().unsqueeze(-1),                                        # 1 forward speed
            ),
            dim=-1,
        )
        if self.cfg.contact_flip_prob > 0.0:          # occasionally wrong contact reading
                flip = torch.rand(self.num_envs, device=self.device) < self.cfg.contact_flip_prob
                obs[:, 10] = torch.where(flip, 1.0 - obs[:, 10], obs[:, 10])
        obs = obs + (torch.randn_like(obs) * self._obs_noise_std + self._obs_bias) * self.cfg.obs_noise_scale
        return {"policy": obs}

    # ---------------------------------------------------------------- rewards
    def _get_rewards(self) -> torch.Tensor:
        r, dt = self.cfg.rewards, self.step_dt
        z, contact, stance = self.slider_z(), self.foot_contact(), self.stance_phase()
        swing = ~stance
        sole_pos, sole_vel = self.sole_state()
        foot_h = sole_pos[:, 2]                                           # ground is at z = 0
        force_bw = self.foot_force() / self.moving_weight                 # in multiples of the leg's static load
        step_energy = self._step_energy.clone()
        self._step_energy.zero_()
        vx = self.slider_vx()
        tau = self.motor_torque()
        tau_over = (tau.abs() - self.cfg.torque_rms_limit).clamp(min=0.0)                  # instantaneous, for metrics
        rms_over = (self._tau_sq_avg.clamp(min=0.0).sqrt() - self.cfg.torque_rms_limit).clamp(min=0.0)
        high_cap = self.cap_high_window()

        # height: only sagging below the standing height costs (rising into a flight is fine)
        dz = torch.clamp(z - self.cfg.stand_z, max=0.0)
        # swing arc: sin^2 from 0 up to the commanded height and back, flat at both ends (soft landing)
        s = ((self.phase - self.cfg.duty_factor) / (1.0 - self.cfg.duty_factor)).clamp(0.0, 1.0)  # swing progress
        h_ref = self.swing_h * torch.sin(math.pi * s) ** 2 * swing.float()
        gait_match = (contact == stance).float()
        slip = torch.norm(sole_vel[:, :2], dim=-1) * contact.float()
        # touchdowns: when the foot lands, and how fast it was coming down just before contact
        landed = contact & ~self._was_contact
        lifted = ~contact & self._was_contact
        td_speed = (-self._prev_sole_vz).clamp(min=0.0) * landed.float()
        # foot placement: fore-aft foot path from the hip along the direction of travel (+ = ahead). A planted foot
        # with the body at the commanded speed v slides back by L = v x stance time, so (Raibert's symmetric stance):
        #   stance: land L/2 ahead, move back linearly, lift off L/2 behind
        #   swing:  bring the foot from L/2 behind back to L/2 ahead (smooth cosine)
        travel = self.forward_dir() * torch.sign(self.fwd_cmd).unsqueeze(-1)
        foot_x = ((sole_pos - self.robot.data.body_link_pos_w[:, self.hip_body_idx]) * travel).sum(dim=-1)
        sweep = self.fwd_cmd.abs() * self.cfg.duty_factor / self.gait_freq.clamp(min=0.1)
        s_st = (self.phase / self.cfg.duty_factor).clamp(0.0, 1.0)                           # stance progress
        x_ref = torch.where(stance, sweep * (0.5 - s_st), sweep * (-0.5 + 0.5 * (1.0 - torch.cos(math.pi * s))))
        # timing: how far off the clock each landing / liftoff is, in cycles (+ = late), wrapped to -0.5..0.5
        td_err = torch.remainder(self.phase + 0.5, 1.0) - 0.5                       # vs clock stance start (0)
        lo_err = torch.remainder(self.phase - self.cfg.duty_factor + 0.5, 1.0) - 0.5  # vs clock stance end
        timing = landed.float() * td_err**2 + lifted.float() * lo_err**2
        # progress: share of the commanded speed reached, 0..1 (wrong way or standing = 0)
        progress = torch.clamp(vx * torch.sign(self.fwd_cmd) / self.fwd_cmd.abs().clamp(min=0.05), 0.0, 1.0)

        rewards = {
            "height": torch.exp(-torch.square(dz) / r.height_sigma**2) * r.rew_height * dt,
            "gait": gait_match * r.rew_gait * dt,
            "clearance": (swing & ~contact).float() * torch.exp(-torch.square(foot_h - h_ref) / r.clearance_sigma**2)
            * r.rew_clearance * dt,
            "track_vel": torch.exp(-torch.square(vx - self.fwd_cmd) / r.vel_sigma**2) * r.rew_track_vel * dt,
            "progress": progress * r.rew_progress * dt,
            "foot_place": torch.exp(-torch.square(foot_x - x_ref) / r.foot_place_sigma**2) * r.rew_foot_place * dt,
            "energy": step_energy * r.rew_energy,
            "impact": torch.clamp(force_bw - r.impact_threshold_bw, min=0.0) * r.rew_impact * dt,
            "foot_slip": slip * r.rew_foot_slip * dt,
            "action_rate": torch.sum(torch.square(self.actions - self.prev_actions), dim=1) * r.rew_action_rate * dt,
            "collapse": self.reset_terminated.float() * r.rew_collapse,
            "torque_rms": (rms_over**2).sum(dim=1) * r.rew_torque_rms * dt,
            "touchdown": torch.square(td_speed) * r.rew_touchdown,                   # once per landing, so no dt
            "timing": timing * r.rew_timing,                                          # per landing / liftoff, no dt
        }
        for k, v in rewards.items():
            if k not in self._episode_sums:
                self._episode_sums[k] = torch.zeros(self.num_envs, device=self.device)
            self._episode_sums[k] += v
            if not torch.isfinite(v).all():
                bad = (~torch.isfinite(v)).nonzero().flatten()[:3]
                print(f"[NaN] reward '{k}' in envs {bad.tolist()} | tau_sq_avg {self._tau_sq_avg[bad].tolist()} "
                      f"| joint_pos {self.robot.data.joint_pos[bad][:, self.dof_idx].tolist()} | z {z[bad].tolist()}")

        # ---- metrics ----
        self._height_err_sum += torch.abs(dz)
        self._gait_match_sum += gait_match
        self._stance_steps += stance.float()
        self._stance_hits += (stance & contact).float()
        self._swing_steps += swing.float()
        self._swing_hits += (swing & ~contact).float()
        swing_start = swing & self.prev_stance
        swing_end = stance & ~self.prev_stance
        self._clear_short_sum += torch.clamp(self.swing_h - self._swing_peak, min=0.0) * swing_end.float()
        self._swings += swing_end.float()
        self._swing_peak = torch.where(swing_start, foot_h, torch.maximum(self._swing_peak, foot_h))
        self._impact_peak = torch.maximum(self._impact_peak, force_bw)
        self._energy_sum += step_energy
        self._vel_err_sum += torch.abs(vx - self.fwd_cmd)
        self._distance_sum += torch.abs(vx) * dt
        # time above the rating where it is NOT allowed (outside the stance window): exactly 0 when the cap works
        over = tau_over.amax(dim=1) > 1e-3
        self._over_time += (over & ~high_cap).float() * dt
        self._burst_time += (over & high_cap).float() * dt
        self._high_time += high_cap.float() * dt
        self._td_speed_sum += td_speed
        self._touchdowns += landed.float()
        self._td_x_sum += foot_x * landed.float()
        self._lo_x_sum += foot_x * lifted.float()
        self._liftoffs += lifted.float()
        self._td_late_sum += td_err / self.gait_freq.clamp(min=0.1) * landed.float()   # [s]
        self._lo_late_sum += lo_err / self.gait_freq.clamp(min=0.1) * lifted.float()
        self.prev_stance = stance.clone()
        self._was_contact = contact.clone()
        self._prev_sole_vz = sole_vel[:, 2].clone()

        # ---- advance the gait clock and the curriculum ----
        self.phase = (self.phase + self.step_dt * self.gait_freq) % 1.0
        self._debug_steps += 1
        if self.cfg.speed_curriculum and self.curr_level < 1.0:
            self._curr_steps += 1
            if self._curr_steps * self.step_dt >= CURRICULUM_INTERVAL_S:
                self._update_speed_curriculum()
        if self._debug_steps % 250 == 0:
            print(f"[STATUS] on the clock {gait_match.mean().item() * 100:.0f}% | "
                  f"body height err {torch.abs(z - self.cfg.stand_z).mean().item() * 100:.1f} cm | "
                  f"power {(step_energy / dt).mean().item():.0f} W | peak force {force_bw.max().item():.1f} x load | "
                  f"speed {vx.mean().item():.2f} m/s (cmd {self.fwd_cmd.mean().item():.2f})")
        return torch.sum(torch.stack(list(rewards.values())), dim=0)

    # ---------------------------------------------------------------- speed curriculum
    def speed_range(self) -> tuple[float, float]:
        """Commanded speed range now: a blend of speed_curriculum_start (level 0) and fwd_speed_range (level 1)."""
        (s_lo, s_hi), (t_lo, t_hi) = self.cfg.speed_curriculum_start, self.cfg.fwd_speed_range
        a = self.curr_level
        return s_lo + a * (t_lo - s_lo), s_hi + a * (t_hi - s_hi)

    def _update_speed_curriculum(self):
        """Raise the level if the episodes that finished since the last check tracked speed well."""
        if self._curr_eps > 0:
            err = self._curr_err_sum / self._curr_eps
            collapse = self._curr_collapsed / self._curr_eps
            if err < CURRICULUM_ERR and collapse < CURRICULUM_MAX_COLLAPSE:
                self.curr_level = min(1.0, round(self.curr_level + CURRICULUM_STEP, 6))
                lo, hi = self.speed_range()
                print(f"[CURRICULUM] speed error {err:.3f} m/s, collapsed {collapse * 100:.0f} % -> level "
                      f"{self.curr_level:.1f}, commands {hi:.2f} to {lo:.2f} m/s")
        self._curr_steps, self._curr_err_sum, self._curr_eps, self._curr_collapsed = 0, 0.0, 0, 0

    # ---------------------------------------------------------------- episode end
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        collapsed = self.slider_z() < self.cfg.stand_z - COLLAPSE_DROP
        return collapsed, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        # ---- log the finished episodes ----
        steps = self.episode_length_buf[env_ids].float().clamp(min=1.0)
        ep_time = steps * self.step_dt
        per_touchdown = self._touchdowns[env_ids].sum().clamp(min=1.0)
        extras = {f"Episode_Reward/{k}": torch.mean(v[env_ids]) / self.max_episode_length_s
                  for k, v in self._episode_sums.items()}
        extras["Episode/body_height_error_cm"] = 100.0 * torch.mean(self._height_err_sum[env_ids] / steps)
        extras["Episode/contact_match"] = torch.mean(self._gait_match_sum[env_ids] / steps)
        # balanced accuracy: average of "down when the clock says stance" and "up when it says swing"
        # (standing still scores 0.5, whatever the duty factor)
        stance_acc = self._stance_hits[env_ids] / self._stance_steps[env_ids].clamp(min=1.0)
        swing_acc = self._swing_hits[env_ids] / self._swing_steps[env_ids].clamp(min=1.0)
        extras["Episode/balanced_acc"] = torch.mean(0.5 * (stance_acc + swing_acc))
        extras["Episode/clearance_error_cm"] = (100.0 * self._clear_short_sum[env_ids].sum()
                                                / self._swings[env_ids].sum().clamp(min=1.0))
        # worst joint: whole-episode RMS (average heating), and the peak of the 1 s running RMS (what the penalty sees)
        extras["Episode/torque_rms_max_Nm"] = torch.sqrt(self._tau_sq_sum[env_ids].sum(dim=0) / ep_time.sum()).max()
        extras["Episode/torque_rms_run_peak_Nm"] = self._rms_run_peak[env_ids].amax(dim=1).mean()
        extras["Episode/torque_over_frac"] = torch.mean(self._over_time[env_ids] / ep_time)   # want 0 (cap check)
        extras["Episode/torque_burst_frac_stance"] = torch.mean(self._burst_time[env_ids]
                                                                / self._high_time[env_ids].clamp(min=1e-6))
        extras["Episode/impact_peak_bw"] = torch.mean(self._impact_peak[env_ids])
        extras["Episode/mean_power_W"] = self._energy_sum[env_ids].sum() / ep_time.sum()
        extras["Episode/vel_error_ms"] = torch.mean(self._vel_err_sum[env_ids] / steps)
        extras["Episode/mean_speed_ms"] = torch.mean(self._distance_sum[env_ids] / ep_time)
        # cost of transport = battery energy / (moving weight x distance)
        lift_dist = (self.moving_weight[env_ids] * self._distance_sum[env_ids]).sum().clamp(min=1e-3)
        extras["Episode/cost_of_transport"] = self._energy_sum[env_ids].sum() / lift_dist
        extras["Episode/touchdown_speed_ms"] = self._td_speed_sum[env_ids].sum() / per_touchdown
        # walking-like motion: lands AHEAD of the hip (+), lifts off BEHIND it (+ here means behind)
        extras["Episode/foot_land_ahead_cm"] = 100 * self._td_x_sum[env_ids].sum() / per_touchdown
        extras["Episode/foot_liftoff_behind_cm"] = -100 * (self._lo_x_sum[env_ids].sum()
                                                           / self._liftoffs[env_ids].sum().clamp(min=1.0))
        # clock timing: + = the foot lands / lifts off after the clock says it should (want ~0)
        extras["Episode/touchdown_late_ms"] = 1000 * self._td_late_sum[env_ids].sum() / per_touchdown
        extras["Episode/liftoff_late_ms"] = 1000 * (self._lo_late_sum[env_ids].sum()
                                                    / self._liftoffs[env_ids].sum().clamp(min=1.0))
        extras["Episode_Termination/collapsed"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        # curriculum bookkeeping: only episodes that actually ran (the very first reset has length 0)
        ran = self.episode_length_buf[env_ids] > 0
        if self.cfg.speed_curriculum and ran.any():
            self._curr_err_sum += (self._vel_err_sum[env_ids] / steps)[ran].sum().item()
            self._curr_eps += int(ran.sum())
            self._curr_collapsed += int((self.reset_terminated[env_ids] & ran).sum())
        lo, hi = self.speed_range()
        extras["Curriculum/speed_level"] = self.curr_level
        extras["Curriculum/speed_cmd_slow_ms"] = hi
        extras["Curriculum/speed_cmd_fast_ms"] = lo
        extras["DR/action_delay_steps"] = self._delay[env_ids].float().mean()
        motor = self.robot.actuators["leg_motors"]
        for i, name in enumerate(motor.joint_names):              # gains this episode actually used
            extras[f"DR/kp_{name}"] = motor.stiffness[env_ids, i].mean()
            extras[f"DR/kd_{name}"] = motor.damping[env_ids, i].mean()
        if self._motor is not None:                               # only once your GIM8108 file is in
            extras["DR/motor_stall_scale"] = self._motor.stall_scale[env_ids].mean()
            extras["DR/motor_speed_scale"] = self._motor.speed_scale[env_ids].mean()
            extras["DR/gearbox_coulomb_Nm"] = self._motor.coulomb[env_ids].mean()
        self.extras["log"] = extras
        for buf in (*self._episode_sums.values(), *(getattr(self, m) for m in self._metric_names),
                    self._energy_sum, self._tau_sq_sum, self._step_energy, self._rms_run_peak):
            buf[env_ids] = 0.0

        super()._reset_idx(env_ids)

        # ---- new commands; the clock starts at a random point of the cycle ----
        k = len(env_ids)
        self.gait_freq[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.gait_freq_range)
        self.swing_h[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.swing_height_range)
        self.fwd_cmd[env_ids] = torch.empty(k, device=self.device).uniform_(*self.speed_range())
        if self.cfg.eval_speeds:            # testing: every trial sees the same evenly spread speeds
            speeds = torch.tensor(self.cfg.eval_speeds, device=self.device)
            ids = torch.as_tensor(env_ids, device=self.device)
            self.fwd_cmd[env_ids] = speeds[ids % len(speeds)]
        self.phase[env_ids] = torch.rand(k, device=self.device)
        self.prev_stance[env_ids] = self.phase[env_ids] < self.cfg.duty_factor
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self._tau_sq_avg[env_ids] = 0.0
        self._was_contact[env_ids] = True
        self._prev_sole_vz[env_ids] = 0.0
        self._action_hist[env_ids] = 0.0
        self._applied_actions[env_ids] = 0.0
        lo, hi = self.cfg.action_delay_range
        self._delay[env_ids] = torch.randint(int(lo), int(hi) + 1, (k,), device=self.device)
        bias = torch.zeros(k, 15, device=self.device)
        bias[:, 0:2].uniform_(-self.cfg.bias_joint_pos, self.cfg.bias_joint_pos)   # hip, knee angle
        bias[:, 11].uniform_(-self.cfg.bias_body_z, self.cfg.bias_body_z)          # body height
        self._obs_bias[env_ids] = bias
        # ---- robot back to the start: standing pose (+ small noise) at a random angle around the circle ----
        root = self.robot.data.default_root_state[env_ids]
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        noise = torch.empty(k, len(self.dof_idx), device=self.device).uniform_(-INIT_JOINT_NOISE, INIT_JOINT_NOISE)
        limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.dof_idx]
        joint_pos[:, self.dof_idx] = torch.clamp(joint_pos[:, self.dof_idx] + noise, limits[..., 0], limits[..., 1])
        joint_pos[:, self.yaw_idx] = torch.empty(k, device=self.device).uniform_(-math.pi, math.pi)
        self.robot.write_joint_state_to_sim(joint_pos, self.robot.data.default_joint_vel[env_ids], None, env_ids)