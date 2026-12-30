# SingleLegRobot

Reinforcement-learning hopping gait for one leg of the CPLRG quadruped (Cal Poly), trained in Isaac Lab and meant to run on a real test rig.

This is a master's thesis project. The policy is a small MLP trained with PPO (the `rsl_rl` library). Domain randomization is used so the policy keeps working when it moves from simulation to the real leg.

## The robot

- **Leg:** 2 actuated joints, hip and knee, each a GIM8108-6 motor (15 N·m peak, 5.46 N·m continuous, 350 rpm).
- **Rig:** the leg hangs from the end of a boom that pivots on a post so it hops in a circle. The boom joints (`pz_yaw`, `pz_pitch`) are passive; `pz_level` keeps the leg upright.
- **Gait:** a clock-driven hop at 2.8–3.5 Hz, foot on the ground 40 % of each cycle, commanded forward speed 0.6–1.2 m/s.
- **Policy:** 15 observations in, 2 joint targets out, at 50 Hz (physics runs at 200 Hz).

## Install

1. Install Isaac Lab by following the guide in the Isaac Lab documentation. A conda or uv environment is easiest.
2. Clone this repo **outside** the IsaacLab folder:
   ```bash
   git clone https://github.com/ericleek03/SingleLegRobot.git
   cd SingleLegRobot
   ```
3. Install this project into the same Python environment as Isaac Lab:
   ```bash
   python -m pip install -e source/SingleLegRobot
   ```
4. Check that the task is registered:
   ```bash
   python scripts/list_envs.py
   ```
   You should see `Template-Singlelegrobot-Direct-v0`.

If Isaac Lab is not installed in a venv or conda env, use `path/to/isaaclab.sh -p` in place of `python` in every command.

## Train

```bash
python scripts/rsl_rl/train.py --task Template-Singlelegrobot-Direct-v0 --headless
```

Useful options:

| Option | What it does |
| --- | --- |
| `--num_envs 1024` | Robots simulated in parallel (default 512) |
| `--max_iterations 2000` | PPO iterations (default 1200) |
| `--seed 42` | Random seed |
| `--video` | Record short clips while training |
| `--resume --load_run <folder>` | Continue a previous run |

Runs are saved to `logs/rsl_rl/single_leg_direct/<date_time>/`, with a checkpoint (`model_<iter>.pt`) every 50 iterations. Watch progress with:

```bash
tensorboard --logdir logs/rsl_rl/single_leg_direct
```

## Play a trained policy

```bash
python scripts/rsl_rl/play.py --task Template-Singlelegrobot-Direct-v0 --num_envs 16
```

This loads the newest checkpoint of the newest run. To pick one, add `--load_run <folder> --checkpoint model_1199.pt`. Play also exports the policy to `exported/policy.pt` and `policy.onnx` inside the run folder, for use on the real robot.

## File layout

```
source/SingleLegRobot/SingleLegRobot/
├── robots/
│   ├── single_leg.py              # robot + motor model (ArticulationCfg, DCMotorCfg)
│   └── data/                      # URDF and STL meshes of the leg on the boom rig
└── tasks/direct/singlelegrobot/
    ├── __init__.py                # registers the task id with gym
    ├── singlelegrobot_env_cfg.py  # every setting: gait, rewards, randomization, rig
    ├── singlelegrobot_env.py      # the environment: observations, rewards, resets
    └── agents/rsl_rl_ppo_cfg.py   # PPO network and training settings
scripts/
├── rsl_rl/train.py, play.py       # train and play
├── tb_plots.py                    # plots from TensorBoard logs
├── list_envs.py                   # list registered tasks
├── zero_agent.py, random_agent.py # sanity checks without a policy
└── pd_step_test.py, run_pd_sweep.py, plot_step_tests.py   # motor PD step tests
```

Start with `singlelegrobot_env_cfg.py`: every number you are likely to tune lives there, each with a comment saying what it does.

## Domain randomization

Each simulated robot gets slightly different physics, sensors, and timing, so the policy cannot overfit one perfect world. If it hops across all of these variations, it has a better chance on the real rig.

All of it is set in `singlelegrobot_env_cfg.py`. "Startup" values are drawn once per robot; "reset" values are redrawn at the start of every episode.

| What varies | Range | When | Why |
| --- | --- | --- | --- |
| Joint armature (hip, knee) | ×0.5 to ×1.7 | reset | Motor and gearbox inertia is not known exactly |
| Motor stiffness / damping gains | ×0.85–1.15 / ×0.9–1.1 | reset | Real drives do not track gains perfectly |
| Boom joint friction | 0–0.5 damping | reset | Bearing friction in the rig |
| Load carried by the leg | 90–110 % of nominal | startup | Rig mass is only roughly measured |
| Foot friction | static 0.6–1.2, dynamic 0.5–1.0 | startup | Different floors and foot wear |
| Action delay | 0–1 policy steps (0–20 ms) | reset | Communication and motor-driver latency |
| Sensor noise | joint angle 0.01 rad, joint speed 0.3 rad/s, height 5 mm, speeds 0.05 m/s | every step | Encoder and estimator noise |
| Sensor bias | joint angle ±0.02 rad, body height ±0.01 m | reset | Calibration offsets |
| Contact reading flipped | 2 % chance | every step | A noisy foot-contact sensor |

The randomization terms are in `EventCfg`; delay, noise, bias, and contact flips are applied inside the env. To switch them off for a clean test, set `obs_noise_scale = 0`, `action_delay_range = (0, 0)` and `contact_flip_prob = 0`.

Before deploying, measure the real rig and set `rig_load_kg` (weight on the foot in the standing pose). Until then, the load is estimated from `mount_mass`.
