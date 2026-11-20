"""Offline tests of playback plumbing. No Isaac simulation is performed."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import compare_checkpoint as c
from single_leg_dc_motor import REFERENCE_24V


class ComparisonTests(unittest.TestCase):
    def test_config_discovery_and_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "old run"
            (root / "params").mkdir(parents=True)
            checkpoint = root / "model_100.pt"
            checkpoint.write_bytes(b"test checkpoint")
            (root / "params" / "env.yaml").write_text("seed: 42\n")
            self.assertEqual(c.discover_config(checkpoint, "env.yaml"), root / "params" / "env.yaml")
            self.assertEqual(c.local_path(f'"{checkpoint}"'), checkpoint.resolve())
            self.assertIsNone(c.discover_config(checkpoint, "agent.yaml"))

    def test_isaac_yaml_types_and_reject_arbitrary_objects(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "env.yaml"
            path.write_text("ranges: !!python/tuple [1, 2]\nids: !!python/object/apply:builtins.slice [null, null, null]\n")
            result = c.read_config(path)
            self.assertEqual(result, dict(ranges=(1, 2), ids=slice(None)))
            path.write_text("bad: !!python/object/apply:builtins.eval ['1+1']\n")
            with self.assertRaises(yaml.constructor.ConstructorError):
                c.read_config(path)

    def test_both_models_keep_saved_gains_and_same_conditions(self):
        ns = types.SimpleNamespace
        cfg = ns(robot_cfg=ns(actuators={"leg_motors": ns(stiffness={"hip_joint": 15., "knee_joint": 50.},
                    damping={"hip_joint": .5, "knee_joint": 1.}, effort_limit_sim=18.25, effort_limit=None)}),
                 events=ns(motor_gains="event", armature="event", foot_friction="event", carriage_mass="required"),
                 payload_range=(.8, 1.2), push_vel=.2, gait_freq_range=(2., 4.),
                 swing_height_range=(.03, .07), fwd_speed_range=(.1, .3), observation_noise_model="noise")
        before = copy.deepcopy(cfg)
        def fake_dc(source, spec):
            dest = copy.deepcopy(source)
            dest.robot_cfg.actuators["leg_motors"] = ns(stiffness=42, damping=3.5)
            return dest
        with patch.object(c, "configure_dc_motor", fake_dc):
            dc = c.prepare_evaluation(cfg, "dc", REFERENCE_24V)
        implicit = c.prepare_evaluation(cfg, "implicit", REFERENCE_24V)
        for attr in ("stiffness", "damping"):
            self.assertEqual(getattr(dc.robot_cfg.actuators["leg_motors"], attr),
                             getattr(implicit.robot_cfg.actuators["leg_motors"], attr))
        self.assertEqual(cfg, before)
        self.assertEqual(dc.gait_freq_range, implicit.gait_freq_range)
        self.assertEqual(dc.events.carriage_mass, "required")
        self.assertIsNone(dc.events.motor_gains)
        self.assertEqual(implicit.robot_cfg.actuators["leg_motors"].effort_limit_sim, 18.25)
        matched = c.prepare_evaluation(cfg, "implicit", REFERENCE_24V, match_cap=True)
        self.assertEqual(matched.robot_cfg.actuators["leg_motors"].effort_limit_sim, 6.73)

    def test_worker_command_is_checkpoint_playback(self):
        args = c.parser().parse_args(["--checkpoint", "/tmp/old run/model_50.pt", "--headless"])
        command = c.worker_command(args, "dc", Path("/tmp/results"))
        self.assertEqual(command[command.index("--worker") + 1], "dc")
        self.assertEqual(command[command.index("--checkpoint") + 1], str(c.local_path("/tmp/old run/model_50.pt")))
        self.assertIn("--headless", command)
        self.assertNotIn("--mode", command)

    def test_missing_training_configs_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_0.pt"
            path.write_bytes(b"checkpoint")
            args = c.parser().parse_args(["--checkpoint", str(path), "--out", temp])
            with self.assertRaisesRegex(FileNotFoundError, "saved environment"):
                c.compare(args)

    def test_parent_prompts_and_never_modifies_source_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "original model.pt"
            checkpoint.write_bytes(b"checkpoint bytes")
            for name in ("env.yaml", "agent.yaml"):
                (root / name).write_text("{}\n")
            stub = root / "worker_stub.py"
            stub.write_text('''import json, sys
from pathlib import Path
out, model = Path(sys.argv[1]), sys.argv[2]
(out/'summary.json').write_text(json.dumps({'model':model,'completed_episodes':1}))
keys = ('checkpoint_sha256','asset_sha256','env_code_sha256','joint_order','kp','kd','masses_kg','seed','physics_dt','policy_dt','rig')
(out/'settings.json').write_text(json.dumps(dict.fromkeys(keys, 'same')))
print('Stub replay only')
''')
            args = c.parser().parse_args(["--out", str(root / "results")])
            order = []
            def command(args, model, out):
                import sys
                order.append(model)
                self.assertNotEqual(args.checkpoint, checkpoint)
                return [sys.executable, str(stub), str(out), model]
            with patch("builtins.input", return_value=str(checkpoint)), patch.object(c, "worker_command", command):
                c.compare(args)
            self.assertEqual(order, ["implicit", "dc"])
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint bytes")
            batch = next((root / "results").iterdir())
            status = json.loads((batch / "comparison_status.json").read_text())
            self.assertEqual(status["status"], "complete")
            self.assertTrue(status["original_checkpoint_unchanged"])
            with (batch / "comparison.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_telemetry_preserves_terminal_state_and_marks_partial_episodes(self):
        import torch
        ns = types.SimpleNamespace
        base = ns(device="cpu", step_dt=.02, count=0, q=0.)
        base.robot = ns(find_joints=lambda j: ([0 if j == "hip_joint" else 1], [j]))
        base.sim = ns(current_time=0., is_playing=lambda: True)
        base._get_dones = lambda: (torch.tensor([base.count == 2]), torch.tensor([False]))
        def step(actions):
            base.count += 1
            base.q = float(base.count)
            base.sim.current_time += .02
            terminated, truncated = base._get_dones()
            base.q = 999.  # Emulate reset/data being changed after terminal sampling.
            return torch.zeros(1, 15), torch.tensor([1.]), terminated | truncated, {}
        wrapped = ns(unwrapped=base, reset=lambda: None, get_observations=lambda: torch.zeros(1, 15), step=step)
        resets = []
        class Policy:
            def __call__(self, obs):
                return torch.zeros(1, 2)
            def reset(self, dones):
                resets.append(dones.clone())
        runner = ns(get_inference_policy=lambda device: Policy())
        def snapshot(base, ids):
            result = {k: torch.tensor([[base.q, base.q]]) for k in ("q", "qd", "target", "tau", "requested")}
            result.update({k: torch.tensor([0.1]) for k in ("mount_z", "vz", "vx", "foot_h", "force", "cmd")})
            result.update(contact=torch.tensor([True]), stance=torch.tensor([True]))
            return result
        with tempfile.TemporaryDirectory() as temp, patch.object(c, "capture_state", snapshot):
            args = c.parser().parse_args(["--seconds", ".06", "--headless", "--worker", "dc"])
            summary = c.evaluate(wrapped, runner, ns(is_running=lambda: True), args, Path(temp))
            with (Path(temp) / "trace.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(r["hip_angle_rad"]) for r in rows], [1., 2., 3.])
            self.assertEqual(summary["completed_episodes"], 1)
            self.assertEqual(summary["mean_completed_episode_return"], 2.)
            self.assertEqual(summary["terminations"], 1)
            with (Path(temp) / "episodes.csv").open() as f:
                episodes = list(csv.DictReader(f))
            self.assertEqual([e["complete"] for e in episodes], ["1", "0"])
            self.assertEqual(len(resets), 4)


if __name__ == "__main__":
    unittest.main()
