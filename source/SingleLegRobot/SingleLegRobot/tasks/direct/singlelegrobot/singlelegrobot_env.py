# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One leg of a trotting dog. Works on three rigs, detected from the URDF:
    boom      radial boom: pz_yaw (swing around the post) + pz_pitch (tilt) + pz_level (parallelogram linkage)
    rails     straight rails: pz_x (horizontal) + pz_z (vertical)
    vertical  vertical slider: pz_z only (no forward motion)
Carry its share of the body in stance and push it forward at the commanded speed, swing on time with the foot
lifted, touch down softly, stay within the motor's limits, use little energy. See the cfg."""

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


TIP_BODIES = ["mount_link", "base_link", "hip_link", "knee_link", "foot_link"]   # what rides at the leg mount
LEG_BODIES = TIP_BODIES[1:]                                                       # the leg itself
MIN_CARRIAGE = 0.05                # [kg] smallest carriage mass PhysX gets (a measured load can be below the URDF's)


def read_rig(urdf_path: str) -> dict:
    """Which rig the URDF describes, and (boom) how much static load the boom adds at the leg."""
    root = ET.parse(urdf_path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    masses = {link.get("name"): float(link.find("inertial/mass").get("value"))
              for link in root.findall("link") if link.find("inertial/mass") is not None}
    leg_mass = sum(masses[b] for b in LEG_BODIES)          # read from the URDF, so it can't go stale
    if "pz_yaw" in joints:
        radius = abs(float(joints["pz_level"].find("origin").get("xyz").split()[1]))
        boom = next(link for link in root.findall("link") if link.get("name") == "boom_link").find("inertial")
        mass = float(boom.find("mass").get("value"))
        com_y = float(boom.find("origin").get("xyz").split()[1])
        return {"type": "boom", "radius": radius, "extra_mass": mass * (-com_y) / radius, "leg_mass": leg_mass}
    if "pz_x" in joints:
        return {"type": "rails", "radius": 0.0, "extra_mass": 0.0, "leg_mass": leg_mass}
    return {"type": "vertical", "radius": 0.0, "extra_mass": 0.0, "leg_mass": leg_mass}


class SinglelegrobotEnv(DirectRLEnv):
    cfg: SinglelegrobotEnvCfg

    def __init__(self, cfg: SinglelegrobotEnvCfg, render_mode: str | None = None, **kwargs):
        # carriage (mount_link) mass so the leg carries the chosen load. Set before the event manager is built.
        self.rig = read_rig(cfg.robot_cfg.spawn.asset_path)
        lo, hi = cfg.payload_range
        base = self.rig["leg_mass"] + self.rig["extra_mass"]   # load with a massless carriage (boom/counterweight in)
        if cfg.rig_load_kg is not None:       # 1. measured on the real rig
            self.load_mode, target = "measured", cfg.rig_load_kg
        elif cfg.mount_mass is not None:      # 2. real mount hardware, counterweight from the URDF
            self.load_mode, target = "mount", base + cfg.mount_mass
        else:                                 # 3. dog-load test
            self.load_mode, target = "dog", cfg.body_mass * cfg.load_share
        # the TOTAL load is randomised by payload_range; the carriage makes up the difference
        if target * hi - base < MIN_CARRIAGE:
            raise ValueError(f"load {target:.2f} kg is below what the URDF leg + boom already put on the foot "
                             f"({base:.2f} kg). Check the scale reading, or the counterweight in the URDF.")
        rng = (max(lo * target - base, MIN_CARRIAGE), max(hi * target - base, MIN_CARRIAGE))
        cfg.events.carriage_mass.params["mass_distribution_params"] = rng
        super().__init__(cfg, render_mode, **kwargs)

        # ---- indices ----
        self.dof_idx, dof_names = self.robot.find_joints(self.cfg.dof_names)
        if self.rig["type"] == "boom":
            self.pitch_idx = self.robot.find_joints("pz_pitch")[0][0]
            self.level_idx = self.robot.find_joints("pz_level")[0][0]
            self.push_dof, self.push_gain = self.pitch_idx, -1.0 / self.rig["radius"]   # +pitch lowers the tip
        else:
            self.push_dof, self.push_gain = self.robot.find_joints("pz_z")[0][0], 1.0
        self.foot_id = self._contact.find_bodies(self.cfg.foot_body)[0][0]
        self.foot_body_idx = self.robot.find_bodies(self.cfg.foot_body)[0][0]
        self.hip_body_idx = self.robot.find_bodies("hip_link")[0][0]        # its frame sits on the hip axis
        self.mount_body_idx = self.robot.find_bodies("mount_link")[0][0]
        tip_ids = self.robot.find_bodies(TIP_BODIES)[0]

        # static load at the leg (after the mass randomisation at startup) and the dog's weight
        masses = self.robot.root_physx_view.get_masses().to(self.device)        # (num_envs, num_bodies)
        self.moving_weight = (masses[:, tip_ids].sum(dim=1) + self.rig["extra_mass"]) * 9.81

        n = self.num_envs
        self.sole_offset = torch.tensor(self.cfg.sole_offset, device=self.device).repeat(n, 1)
        self.actions = torch.zeros(n, len(self.dof_idx), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        # gait clock + commands
        self.phase = torch.zeros(n, device=self.device)                 # 0..1 per step cycle, stance first
        self.gait_freq = torch.zeros(n, device=self.device)
        self.swing_h = torch.zeros(n, device=self.device)
        self.fwd_cmd = torch.zeros(n, device=self.device)
        self.prev_stance = torch.ones(n, dtype=torch.bool, device=self.device)
        self.push_timer = torch.zeros(n, device=self.device)
        # energy / torque bookkeeping (filled every physics step in _apply_action)
        self._step_energy = torch.zeros(n, device=self.device)
        self._energy_sum = torch.zeros(n, device=self.device)
        self._tau_sq_sum = torch.zeros(n, len(self.dof_idx), device=self.device)
        # metrics for TensorBoard / Optuna
        self._height_err_sum = torch.zeros(n, device=self.device)
        self._gait_match_sum = torch.zeros(n, device=self.device)
        self._swing_peak = torch.zeros(n, device=self.device)
        self._clear_short_sum = torch.zeros(n, device=self.device)
        self._swings = torch.zeros(n, device=self.device)
        self._impact_peak = torch.zeros(n, device=self.device)
        self._vel_err_sum = torch.zeros(n, device=self.device)
        self._distance_sum = torch.zeros(n, device=self.device)
        self._episode_sums: dict[str, torch.Tensor] = {}
        self._debug_steps = 0
        # speed curriculum: level 0..1 between speed_curriculum_start and fwd_speed_range
        self.curr_level = float(self.cfg.speed_curriculum_level) if self.cfg.speed_curriculum else 1.0
        self._curr_steps = 0                       # policy steps since the last check
        self._curr_err_sum = 0.0                   # summed mean speed error of episodes finished since then
        self._curr_eps = 0                         # how many episodes finished since then
        self._curr_collapsed = 0
        self._tau_sq_avg = torch.zeros(n, len(self.dof_idx), device=self.device)   # running torque^2 (RMS penalty)
        # touchdowns: torque spikes are allowed only in a short window after each landing
        self._was_contact = torch.ones(n, dtype=torch.bool, device=self.device)
        self._since_td = torch.ones(n, device=self.device)                # seconds since the last touchdown
        self._prev_sole_vz = torch.zeros(n, device=self.device)           # foot vertical speed one step earlier
        self._over_time = torch.zeros(n, device=self.device)              # time above the rating outside impacts
        self._td_speed_sum = torch.zeros(n, device=self.device)
        self._touchdowns = torch.zeros(n, device=self.device)
        # where the foot lands and lifts off, relative to the hip along the direction of travel (+ = ahead)
        self._td_x_sum = torch.zeros(n, device=self.device)
        self._lo_x_sum = torch.zeros(n, device=self.device)
        self._liftoffs = torch.zeros(n, device=self.device)
        # balanced accuracy of contact vs clock (Optuna score): hits and counts in stance and in swing separately
        self._stance_steps = torch.zeros(n, device=self.device)
        self._stance_hits = torch.zeros(n, device=self.device)
        self._swing_steps = torch.zeros(n, device=self.device)
        self._swing_hits = torch.zeros(n, device=self.device)
        # highest value the 1 s running RMS reached this episode (the quantity the torque_rms penalty sees)
        self._rms_run_peak = torch.zeros(n, len(self.dof_idx), device=self.device)
        # sim-to-real (both off by default): actions applied action_delay_steps policy steps late, per env
        self._max_delay = int(self.cfg.action_delay_range[1])
        self._action_hist = torch.zeros(n, self._max_delay + 1, len(self.dof_idx), device=self.device)
        self._delay = torch.zeros(n, dtype=torch.long, device=self.device)
        self._applied_actions = torch.zeros(n, len(self.dof_idx), device=self.device)
        # observation noise std per entry (same order as _get_observations), scaled by cfg.obs_noise_scale
        c = self.cfg
        self._obs_noise_std = torch.tensor(
            [c.noise_joint_pos] * 2 + [c.noise_joint_vel] * 2 + [0.0] * 6
            + [0.0, c.noise_body_z, c.noise_body_vz, 0.0, c.noise_body_vx], device=self.device)

        print(f"[INFO] Leg joints controlled by the policy: {dof_names}")
        print(f"[INFO] Links: {self.robot.body_names}")
        target = {"measured": f"measured on the rig: {self.cfg.rig_load_kg} kg",
                  "mount": f"real rig, mount hardware {self.cfg.mount_mass} kg + URDF counterweight",
                  "dog": f"DOG-LOAD TEST: {self.cfg.load_share} x {self.cfg.body_mass} kg dog"}[self.load_mode]
        print(f"[INFO] Load at the leg mount: {self.moving_weight.mean().item() / 9.81:.2f} kg ({target})")
        print(f"[INFO] Rig: {self.rig['type']}" + (f" (radius {self.rig['radius']} m, boom adds "
              f"{self.rig['extra_mass']:.2f} kg)" if self.rig["type"] == "boom" else "")
              + f" | support: {self.cfg.support_mode} | speed command {self.cfg.fwd_speed_range} m/s"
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
    # The leg mount's position/velocity in the world works the same on every rig.
    def mount_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.robot.data
        pos = d.body_link_pos_w[:, self.mount_body_idx] - self.scene.env_origins
        return pos, d.body_link_lin_vel_w[:, self.mount_body_idx]

    def forward_dir(self) -> torch.Tensor:
        """Unit vector of 'forward' at the leg: +x on rails, along the circle (tangent) on the boom."""
        if self.rig["type"] == "boom":
            r = self.mount_state()[0][:, :2]
            r = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            fwd = torch.stack((-r[:, 1], r[:, 0], torch.zeros_like(r[:, 0])), dim=-1)     # z x r: +x at the start
        else:
            fwd = torch.zeros(self.num_envs, 3, device=self.device)
            fwd[:, 0] = 1.0
        return fwd * self.cfg.travel_direction          # now applies on the boom too

    def slider_z(self) -> torch.Tensor:
        """Body (leg mount) height relative to its start height [m]."""
        return self.mount_state()[0][:, 2] - self.cfg.start_height

    def slider_vz(self) -> torch.Tensor:
        return self.mount_state()[1][:, 2]

    def slider_vx(self) -> torch.Tensor:
        """Forward speed of the body [m/s] (0 on the vertical slider)."""
        if self.rig["type"] == "vertical":
            return torch.zeros(self.num_envs, device=self.device)
        return (self.mount_state()[1] * self.forward_dir()).sum(dim=-1)

    def foot_force(self) -> torch.Tensor:
        return self._contact.data.net_forces_w[:, self.foot_id].norm(dim=-1)

    def foot_contact(self) -> torch.Tensor:
        return self.foot_force() > self.cfg.contact_threshold

    def stance_phase(self) -> torch.Tensor:
        return self.phase < self.cfg.duty_factor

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

    def motor_power(self) -> torch.Tensor:
        """Battery power drawn by the two leg motors [W]: mechanical power + copper heat."""
        tau = self.robot.data.applied_torque[:, self.dof_idx]
        qd = self.robot.data.joint_vel[:, self.dof_idx]
        p = tau * qd + self.cfg.joule_coeff * tau**2
        if not self.cfg.regen:
            p = torch.clamp(p, min=0.0)
        return p.sum(dim=1)

    # ---------------------------------------------------------------- actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions = self.actions.clone()
        self.actions = actions.clamp(-1.0, 1.0)
        # newest action in slot 0; each env applies the one from `delay` policy steps ago (delay 0 = no change)
        self._action_hist = torch.roll(self._action_hist, shifts=1, dims=1)
        self._action_hist[:, 0] = self.actions
        self._applied_actions = self._action_hist[torch.arange(self.num_envs, device=self.device), self._delay]
        if self.cfg.push_vel > 0.0:
            self._push_carriage()

    def _apply_action(self) -> None:
        targets = self.robot.data.default_joint_pos[:, self.dof_idx] + self.cfg.action_scale * self._applied_actions
        self.robot.set_joint_position_target(targets, joint_ids=self.dof_idx)
        if self.rig["type"] == "boom":      # parallelogram linkage: keep the leg upright while the boom tilts
            pitch = self.robot.data.joint_pos[:, self.pitch_idx]
            self.robot.set_joint_position_target(-pitch.unsqueeze(-1), joint_ids=[self.level_idx])
        self._apply_support()
        # every physics step (200 Hz): energy and torque^2 for the metrics
        tau = self.robot.data.applied_torque[:, self.dof_idx]
        self._step_energy += self.motor_power() * self.physics_dt
        self._tau_sq_sum += tau**2 * self.physics_dt
        a = min(self.physics_dt / self.cfg.torque_rms_window_s, 1.0)
        self._tau_sq_avg = (1 - a) * self._tau_sq_avg + a * tau**2
        self._rms_run_peak = torch.maximum(self._rms_run_peak, self._tau_sq_avg.clamp(min=0.0).sqrt())

    def _apply_support(self):
        """Virtual 'other legs': an upward force on the carriage."""
        mode = self.cfg.support_mode
        if mode == "none":
            return
        if mode == "active":            # hold the body while THIS leg is in its swing phase (the clock, not the sensor)
            swing = (~self.stance_phase()).float()
            f = (self.moving_weight + self.cfg.support_stiffness * (self.cfg.stand_z - self.slider_z())
                 - self.cfg.support_damping * self.slider_vz())
            f = torch.clamp(f, min=0.0) * swing
        elif mode == "passive":         # counterweight / constant-force spring
            f = self.cfg.passive_fraction * self.moving_weight
        else:
            raise ValueError(f"support_mode must be 'active', 'passive' or 'none', not {mode!r}")
        forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
        forces[:, 0, 2] = f
        if self.rig["type"] != "vertical" and mode == "active":
            # the other legs also keep the body moving at the commanded speed while THIS leg swings
            swing = (~self.stance_phase()).float()
            f_fwd = self.cfg.support_damping_x * (self.fwd_cmd - self.slider_vx()) * swing
            forces[:, 0, :] += f_fwd.unsqueeze(-1) * self.forward_dir()
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            forces=forces, body_ids=[self.mount_body_idx], is_global=True)

    def _push_carriage(self):
        """Random vertical kicks to the carriage (like a bump or a dropped payload)."""
        self.push_timer -= self.step_dt
        ids = (self.push_timer <= 0.0).nonzero(as_tuple=False).flatten()
        if len(ids) == 0:
            return
        pos = self.robot.data.joint_pos[ids].clone()
        vel = self.robot.data.joint_vel[ids].clone()
        kick = torch.empty(len(ids), device=self.device).uniform_(-self.cfg.push_vel, self.cfg.push_vel)
        vel[:, self.push_dof] += self.push_gain * kick
        self.robot.write_joint_state_to_sim(pos, vel, env_ids=ids)
        lo, hi = self.cfg.push_interval_s
        self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(lo, hi)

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
                self.slider_vx().unsqueeze(-1),                                        # 1 forward speed (0 on slider)
            ),
            dim=-1,
        )
        if self.cfg.obs_noise_scale > 0.0:
            obs = obs + torch.randn_like(obs) * self._obs_noise_std * self.cfg.obs_noise_scale
        return {"policy": obs}

    # ---------------------------------------------------------------- rewards
    def _get_rewards(self) -> torch.Tensor:
        z, contact, stance = self.slider_z(), self.foot_contact(), self.stance_phase()
        swing = ~stance
        sole_pos, sole_vel = self.sole_state()
        foot_h = sole_pos[:, 2]                                           # ground is at z = 0
        force_bw = self.foot_force() / self.moving_weight       # in multiples of the leg's own static load
        step_energy = self._step_energy.clone()
        self._step_energy.zero_()

        # swing reference: a smooth arc from 0 up to the commanded height and back to 0 at touchdown.
        # sin^2 is flat at both ends, so the foot is asked to arrive with ~zero downward speed (soft landing)
        s = ((self.phase - self.cfg.duty_factor) / (1.0 - self.cfg.duty_factor)).clamp(0.0, 1.0)
        h_ref = self.swing_h * torch.sin(math.pi * s) ** 2 * swing.float()
        gait_match = (contact == stance).float()
        slip = torch.norm(sole_vel[:, :2], dim=-1) * contact.float()
        vx = self.slider_vx()
        over = (self._tau_sq_avg.clamp(min=0.0).sqrt() - self.cfg.torque_rms_limit).clamp(min=0.0)   # RMS above rating
        dt = self.step_dt

        # touchdowns: when the foot lands, and how fast it was coming down just before contact
        landed = contact & ~self._was_contact
        td_speed = (-self._prev_sole_vz).clamp(min=0.0) * landed.float()
        self._since_td = torch.where(landed, torch.zeros_like(self._since_td), self._since_td + dt)
        in_impact = self._since_td < self.cfg.impact_window_s
        # torque above the continuous rating is only allowed right after a touchdown (impact spikes)
        tau = self.robot.data.applied_torque[:, self.dof_idx]
        tau_over = (tau.abs() - self.cfg.torque_rms_limit).clamp(min=0.0)
        peak_cost = (tau_over**2).sum(dim=1) * (~in_impact).float()
        dz = z - self.cfg.stand_z
        if self.cfg.rewards.height_mode == "floor":      # hopping: rising into a flight is fine, only sagging below costs
            dz = torch.clamp(dz, max=0.0)
        # clearance only in swing, and (by default) only while the foot is actually off the ground
        clear_mask = (swing & ~contact).float() if self.cfg.rewards.clearance_airborne_only else swing.float()
        # foot placement: a walking-like fore-aft path for the foot, measured from the hip along the direction of
        # travel (+ = ahead). With a planted foot and the body moving at the commanded speed v, the foot slides back
        # under the hip by L = v x stance time. So the reference is Raibert's symmetric stance:
        #   stance: land L/2 ahead, move back linearly, lift off L/2 behind
        #   swing:  bring the foot from L/2 behind back to L/2 ahead (smooth cosine, slow at both ends)
        travel = self.forward_dir() * torch.sign(self.fwd_cmd).unsqueeze(-1)        # unit vector of actual travel
        foot_x = ((sole_pos - self.robot.data.body_link_pos_w[:, self.hip_body_idx]) * travel).sum(dim=-1)
        sweep = self.fwd_cmd.abs() * self.cfg.duty_factor / self.gait_freq.clamp(min=0.1)   # L [m]
        s_st = (self.phase / self.cfg.duty_factor).clamp(0.0, 1.0)                   # progress through stance 0..1
        x_ref = torch.where(stance, sweep * (0.5 - s_st), sweep * (-0.5 + 0.5 * (1.0 - torch.cos(math.pi * s))))
        foot_place = torch.exp(-torch.square(foot_x - x_ref) / self.cfg.rewards.foot_place_sigma**2)
        # progress: share of the commanded speed reached, 0..1 (moving the wrong way or standing = 0)
        progress = torch.clamp(vx * torch.sign(self.fwd_cmd) / self.fwd_cmd.abs().clamp(min=0.05), 0.0, 1.0)
        rewards = {
            "height": torch.exp(-torch.square(dz) / self.cfg.rewards.height_sigma**2) * self.cfg.rewards.rew_height * dt,
            "gait": gait_match * self.cfg.rewards.rew_gait * dt,
            "clearance": clear_mask * torch.exp(-torch.square(foot_h - h_ref) / self.cfg.rewards.clearance_sigma**2)
            * self.cfg.rewards.rew_clearance * dt,
            "energy": step_energy * self.cfg.rewards.rew_energy,
            "impact": torch.clamp(force_bw - self.cfg.rewards.impact_threshold_bw, min=0.0) * self.cfg.rewards.rew_impact * dt,
            "foot_slip": slip * self.cfg.rewards.rew_foot_slip * dt,
            "action_rate": torch.sum(torch.square(self.actions - self.prev_actions), dim=1)
            * self.cfg.rewards.rew_action_rate * dt,
            "collapse": self.reset_terminated.float() * self.cfg.rewards.rew_collapse,
            "track_vel": torch.exp(-torch.square(vx - self.fwd_cmd) / self.cfg.rewards.vel_sigma**2) * self.cfg.rewards.rew_track_vel * dt,
            "progress": progress * self.cfg.rewards.rew_progress * dt,
            "foot_place": foot_place * self.cfg.rewards.rew_foot_place * dt,
            "torque_rms": (over**2).sum(dim=1) * self.cfg.rewards.rew_torque_rms * dt,
            "torque_peak": peak_cost * self.cfg.rewards.rew_torque_peak * dt,        # above the rating outside impacts
            "touchdown": torch.square(td_speed) * self.cfg.rewards.rew_touchdown,    # once per landing, so no dt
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
        self._over_time += ((tau_over.amax(dim=1) > 0) & ~in_impact).float() * dt
        self._td_speed_sum += td_speed
        self._touchdowns += landed.float()
        lifted = ~contact & self._was_contact
        self._td_x_sum += foot_x * landed.float()
        self._lo_x_sum += foot_x * lifted.float()
        self._liftoffs += lifted.float()
        self.prev_stance = stance.clone()
        self._was_contact = contact.clone()
        self._prev_sole_vz = sole_vel[:, 2].clone()

        # ---- advance the gait clock for the next step ----
        self.phase = (self.phase + self.step_dt * self.gait_freq) % 1.0

        self._debug_steps += 1
        if self.cfg.speed_curriculum and self.curr_level < 1.0:
            self._curr_steps += 1
            if self._curr_steps * self.step_dt >= self.cfg.speed_curriculum_interval_s:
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
            if err < self.cfg.speed_curriculum_err and collapse < self.cfg.speed_curriculum_max_collapse:
                self.curr_level = min(1.0, round(self.curr_level + self.cfg.speed_curriculum_step, 6))
                lo, hi = self.speed_range()
                print(f"[CURRICULUM] speed error {err:.3f} m/s, collapsed {collapse * 100:.0f} % -> level "
                      f"{self.curr_level:.1f}, commands {hi:.2f} to {lo:.2f} m/s")
        self._curr_steps, self._curr_err_sum, self._curr_eps, self._curr_collapsed = 0, 0.0, 0, 0

    # ---------------------------------------------------------------- episode end
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        collapsed = self.slider_z() < self.cfg.stand_z - self.cfg.collapse_drop
        return collapsed, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        # ---- log the finished episodes ----
        steps = self.episode_length_buf[env_ids].float().clamp(min=1.0)
        ep_time = steps * self.step_dt
        extras = {f"Episode_Reward/{k}": torch.mean(v[env_ids]) / self.max_episode_length_s
                  for k, v in self._episode_sums.items()}
        extras["Episode/body_height_error_cm"] = 100.0 * torch.mean(self._height_err_sum[env_ids] / steps)
        extras["Episode/contact_match"] = torch.mean(self._gait_match_sum[env_ids] / steps)
        # balanced accuracy: average of "down when the clock says stance" and "up when it says swing", so standing
        # still scores 0.5 instead of the duty factor + luck that plain contact_match can give
        stance_acc = self._stance_hits[env_ids] / self._stance_steps[env_ids].clamp(min=1.0)
        swing_acc = self._swing_hits[env_ids] / self._swing_steps[env_ids].clamp(min=1.0)
        extras["Episode/balanced_acc"] = torch.mean(0.5 * (stance_acc + swing_acc))
        extras["Episode/clearance_error_cm"] = (100.0 * self._clear_short_sum[env_ids].sum()
                                                / self._swings[env_ids].sum().clamp(min=1.0))
        # two torque measures, both worst joint:
        #   torque_rms_max_Nm     RMS over whole episodes (pooled) - the average heating load
        #   torque_rms_run_peak_Nm highest value of the 1 s running RMS - what the torque_rms penalty acts on
        extras["Episode/torque_rms_max_Nm"] = torch.sqrt(self._tau_sq_sum[env_ids].sum(dim=0) / ep_time.sum()).max()
        extras["Episode/torque_rms_run_peak_Nm"] = self._rms_run_peak[env_ids].amax(dim=1).mean()
        extras["Episode/impact_peak_bw"] = torch.mean(self._impact_peak[env_ids])
        extras["Episode/mean_power_W"] = self._energy_sum[env_ids].sum() / ep_time.sum()
        if self.rig["type"] != "vertical":
            extras["Episode/vel_error_ms"] = torch.mean(self._vel_err_sum[env_ids] / steps)
            extras["Episode/mean_speed_ms"] = torch.mean(self._distance_sum[env_ids] / ep_time)
            # cost of transport = battery energy / (moving weight x distance): the standard efficiency number
            lift_dist = (self.moving_weight[env_ids] * self._distance_sum[env_ids]).sum().clamp(min=1e-3)
            extras["Episode/cost_of_transport"] = self._energy_sum[env_ids].sum() / lift_dist
        extras["Episode/torque_over_frac"] = torch.mean(self._over_time[env_ids] / ep_time)   # want ~0
        extras["Episode/touchdown_speed_ms"] = (self._td_speed_sum[env_ids].sum()
                                                / self._touchdowns[env_ids].sum().clamp(min=1.0))
        # walking-like motion check: lands AHEAD of the hip (+), lifts off BEHIND it (+ here means behind)
        extras["Episode/foot_land_ahead_cm"] = 100 * (self._td_x_sum[env_ids].sum()
                                                      / self._touchdowns[env_ids].sum().clamp(min=1.0))
        extras["Episode/foot_liftoff_behind_cm"] = -100 * (self._lo_x_sum[env_ids].sum()
                                                           / self._liftoffs[env_ids].sum().clamp(min=1.0))
        extras["Episode_Termination/collapsed"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        # speed curriculum bookkeeping: only episodes that actually ran (the very first reset has length 0)
        ran = self.episode_length_buf[env_ids] > 0
        if self.cfg.speed_curriculum and ran.any():
            self._curr_err_sum += (self._vel_err_sum[env_ids] / steps)[ran].sum().item()
            self._curr_eps += int(ran.sum())
            self._curr_collapsed += int((self.reset_terminated[env_ids] & ran).sum())
        lo, hi = self.speed_range()
        extras["Curriculum/speed_level"] = self.curr_level
        extras["Curriculum/speed_cmd_slow_ms"] = hi
        extras["Curriculum/speed_cmd_fast_ms"] = lo
        self.extras["log"] = extras
        for buf in (*self._episode_sums.values(), self._height_err_sum, self._gait_match_sum, self._swing_peak,
                    self._clear_short_sum, self._swings, self._impact_peak, self._energy_sum, self._vel_err_sum,
                    self._distance_sum, self._tau_sq_sum, self._step_energy, self._over_time,
                    self._td_speed_sum, self._touchdowns, self._td_x_sum, self._lo_x_sum, self._liftoffs,
                    self._stance_steps, self._stance_hits,
                    self._swing_steps, self._swing_hits, self._rms_run_peak):
            buf[env_ids] = 0.0

        super()._reset_idx(env_ids)

        # ---- new commands, clock restarts in stance ----
        k = len(env_ids)
        self.gait_freq[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.gait_freq_range)
        self.swing_h[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.swing_height_range)
        self.fwd_cmd[env_ids] = torch.empty(k, device=self.device).uniform_(*self.speed_range())
        if self.cfg.eval_speeds:            # testing: every trial sees the same evenly spread speeds
            speeds = torch.tensor(self.cfg.eval_speeds, device=self.device)
            ids = torch.as_tensor(env_ids, device=self.device)
            self.fwd_cmd[env_ids] = speeds[ids % len(speeds)]
        if self.cfg.random_start_phase:
            self.phase[env_ids] = torch.rand(k, device=self.device)
        else:
            self.phase[env_ids] = 0.0
        self.prev_stance[env_ids] = self.phase[env_ids] < self.cfg.duty_factor
        self.push_timer[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.push_interval_s)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self._tau_sq_avg[env_ids] = 0.0
        self._since_td[env_ids] = 1.0
        self._was_contact[env_ids] = True
        self._prev_sole_vz[env_ids] = 0.0
        self._action_hist[env_ids] = 0.0
        self._applied_actions[env_ids] = 0.0
        lo, hi = self.cfg.action_delay_range
        self._delay[env_ids] = torch.randint(int(lo), int(hi) + 1, (k,), device=self.device)

        # ---- robot back to the start (standing pose, carriage at its start height) ----
        root = self.robot.data.default_root_state[env_ids]
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        if self.cfg.init_joint_noise > 0.0:     # small random offset on hip and knee, kept inside the joint limits
            noise = torch.empty(k, len(self.dof_idx), device=self.device).uniform_(
                -self.cfg.init_joint_noise, self.cfg.init_joint_noise)
            limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.dof_idx]
            joint_pos[:, self.dof_idx] = torch.clamp(joint_pos[:, self.dof_idx] + noise, limits[..., 0], limits[..., 1])
        if self.cfg.random_start_yaw and self.rig["type"] == "boom":   # anywhere on the circle, not one spot
            yaw_idx = self.robot.find_joints("pz_yaw")[0][0]
            joint_pos[:, yaw_idx] = torch.empty(k, device=self.device).uniform_(-math.pi, math.pi)
        self.robot.write_joint_state_to_sim(joint_pos, self.robot.data.default_joint_vel[env_ids], None, env_ids)