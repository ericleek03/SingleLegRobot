from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

class GIM8108Actuator(DCMotor):
    cfg: GIM8108Cfg
    def __init__(self, cfg:DCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
       
        shape = self.computed_effort.shape
        dev = self.computed_effort.device
        self.stall_scale = torch.ones(shape, device = dev)
        self.speed_scale = torch.ones(shape, device = dev)
        self.coulomb = torch.zeros(shape, device = dev)
        self.viscous = torch.zeros(shape, device = dev)
        self.motor_effort = torch.zeros(shape, device = dev)
    
        self.reset(None)
    def compute(
            self, control_action: ArticulationActions, joint_pos : torch.Tensor, joint_vel: torch.Tensor) -> ArticulationActions:
        control_action = super().compute(control_action, joint_pos, joint_vel)
        self.motor_effort[:] = self.applied_effort
        friction = (self.coulomb * torch.tanh(joint_vel / self.cfg.friction_vel_eps) + self.viscous * joint_vel)
        self.applied_effort = self.motor_effort - friction
        control_action.joint_efforts = self.applied_effort
        return control_action
    
    def reset(self, env_ids: Sequence[int] | None):
        super().reset(env_ids)
        if not hasattr(self, "stall_scale"):
            return
        if env_ids is None:
            ids = slice(None)
        else: ids = env_ids
        n = self.stall_scale[ids].shape
        def draw(rng):
            lo, hi = rng
            return torch.empty(n, device = self.stall_scale.device).uniform_(lo,hi)

        self.stall_scale[ids] = draw(self.cfg.stall_scale_range)
        self.speed_scale[ids] = draw(self.cfg.speed_scale_range)
        self.coulomb[ids] = draw(self.cfg.coulomb_range)
        self.viscous[ids] = draw(self.cfg.viscous_range)
    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        stall = self._saturation_effort * self.stall_scale
        no_load = self.velocity_limit * self.speed_scale
        v_lim = no_load *(1.0 + self.effort_limit/stall)
        vel = torch.clip(self._joint_vel, min=-v_lim, max=v_lim)
        max_effort = torch.clip(stall * (1.0 - vel/ no_load), min=self._zeros_effort, max =self.effort_limit)
        min_effort = torch.clip(stall * (-1.0 - vel/ no_load), min=-self.effort_limit, max=self._zeros_effort)
        return torch.clip(effort, min=min_effort, max=max_effort)
@configclass
class GIM8108Cfg(DCMotorCfg):
    class_type: type = GIM8108Actuator
    stall_scale_range: tuple[float, float] = (0.85, 1.05)
    speed_scale_range: tuple[float, float] = (0.85, 1.02)
    coulomb_range: tuple[float, float] = (0.0, 0.3)
    viscous_range: tuple[float, float] = (0.0, 0.02)
    friction_vel_eps: float = 0.05 # [rad/s] smooths the fraction sign flip around