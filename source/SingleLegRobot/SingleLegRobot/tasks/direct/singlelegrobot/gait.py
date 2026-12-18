import math 
import torch

def advance(phase, freq,dt):
    #move the clock forward one step
    return (phase + dt *freq) % 1.0

def in_stance(phase, duty):
    # true when th clock says the foot hits the ground
    return phase < duty

def swing_progress(phase, duty):
    # 0 during liftoff, 1 at landing, 0 during stance
    return ((phase - duty) / (1.0 - duty)).clamp(0.0,1.0)

def stance_progress(phase: torch.Tensor, duty:float) -> torch.Tensor:
    # 0 at landing, 1 at liftoff
    return (phase / duty).clamp(0.0,1.0)

def swing_height_ref(phase, duty, swing_h):
    # target foot height 
    s = swing_progress(phase, duty)
    return swing_h * torch.sin(math.pi * s) **2 * (~in_stance(phase, duty)).float()

def foot_x_ref(phase: torch.Tensor, duty: float, freq: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """Target at foot position from the hip [m], + = ahead in the direction of travel."""
    sweep = speed.abs() * duty / freq.clamp(min=0.1)
    s_st = stance_progress(phase, duty)
    s_sw = swing_progress(phase, duty)
    return torch.where(in_stance(phase, duty),
                       sweep * (0.5 - s_st),
                       sweep * (-0.5 + 0.5 * (1.0 - torch.cos(math.pi * s_sw))))


def timing_errors(phase, duty):
    # how far off the clock is from landing and liftoff
    td = torch.remainder(phase + 0.5, 1.0) - 0.5
    lo = torch.remainder(phase - duty + 0.5, 1.0) - 0.5
    return td, lo

def torque_cap_window(phase: torch.Tensor, duty: float, lead: float) -> torch.Tensor:
    return in_stance(phase, duty) | (phase >= 1.0 - lead)