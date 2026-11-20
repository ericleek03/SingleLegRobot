"""Offline checks; no Isaac/GPU playback is performed."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import compare_checkpoint as c
import play_trained_dc as p


class PlaybackTests(unittest.TestCase):
    def test_automatic_selection_uses_iteration_number_not_modification_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "new run"
            run.mkdir()
            for name in ("model_99.pt", "model_1199.pt", "model_900.pt", "model_best.pt"):
                (run / name).write_bytes(b"policy")
            os.utime(run / "model_99.pt", (2000000000, 2000000000))
            (run / "run_status.json").write_text('{"status": "complete"}')
            self.assertEqual(p.final_checkpoint(root), run / "model_1199.pt")
            (run / "run_status.json").write_text('{"status": "interrupted"}')
            with self.assertRaisesRegex(ValueError, "did not complete"):
                p.final_checkpoint(root)
            (root / "older run").mkdir()
            (root / "older run" / "model_9999.pt").write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "Multiple training runs"):
                p.final_checkpoint(root)

    def test_automatic_selection_rejects_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "No numbered checkpoint"):
                p.final_checkpoint(Path(tmp))

    def test_shell_chains_only_successful_training_into_gui_playback(self):
        # Exercise the actual Bash launcher using a fake interpreter; no Isaac.
        with tempfile.TemporaryDirectory(prefix="auto play ") as tmp:
            root = Path(tmp)
            source = Path(__file__).resolve().parent
            for name in ("run_24v_hopping.sh", "single_leg_dc_motor.py", "motor_24v.json"):
                shutil.copy2(source / name, root / name)
            stub = root / "fake_python"
            stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
if Path(sys.argv[1]).name == 'single_leg_dc_motor.py':
    sys.exit(int(os.environ.get('TRAIN_EXIT', '0')))
sys.exit(int(os.environ.get('PLAY_EXIT', '0')))
''')
            stub.chmod(0o755)
            log = root / "calls.jsonl"
            env = {**os.environ, "PYTHON": str(stub), "CALL_LOG": str(log),
                   "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                   "MAX_ITERATIONS": "1200", "SEED": "43", "PLAY_SECONDS": "75"}
            for options, train_exit, play_exit, expected_calls, expected_exit in (
                ([], "0", "0", 2, 0), (["--headless"], "0", "0", 2, 0),
                (["--no-play"], "0", "0", 1, 0), ([], "7", "0", 1, 7),
                ([], "0", "9", 2, 9), (["--describe"], "0", "0", 1, 0),
            ):
                log.write_text("")
                result = subprocess.run(["bash", str(root / "run_24v_hopping.sh"), *options],
                                        cwd="/tmp", env={**env, "TRAIN_EXIT": train_exit, "PLAY_EXIT": play_exit},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected_exit, result.stderr)
                calls = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(len(calls), expected_calls)
                self.assertIn("--headless", calls[0])
                self.assertEqual(calls[0][calls[0].index("--max-iterations") + 1], "1200")
                if len(calls) == 2:
                    training_out = Path(calls[0][calls[0].index("--out") + 1])
                    self.assertEqual(calls[1][calls[1].index("--training-dir") + 1], str(training_out))
                    self.assertNotIn("--headless", calls[1])
                    self.assertEqual(calls[1][calls[1].index("--seed") + 1], "43")
                    self.assertEqual(calls[1][calls[1].index("--seconds") + 1], "75")
                if play_exit == "9":
                    self.assertIn("Training succeeded, but playback failed", result.stderr)

    def test_restore_dc_schema_uses_saved_intercept(self):
        class FakeCfg:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        module = types.ModuleType("isaaclab.actuators")
        module.DCMotorCfg = FakeCfg
        cfg = types.SimpleNamespace(robot_cfg=types.SimpleNamespace(actuators={"leg_motors": "implicit"}))
        saved = {"robot_cfg": {"actuators": {"leg_motors": {
            "class_type": "isaaclab.actuators.actuator_pd:DCMotor",
            "joint_names_expr": ["hip_joint", "knee_joint"], "saturation_effort": 12.0,
        }}}}
        with patch.dict("sys.modules", {"isaaclab.actuators": module}):
            c.restore_dc_config_type(cfg, saved)
            self.assertEqual(cfg.robot_cfg.actuators["leg_motors"].saturation_effort, 12.)
            saved["robot_cfg"]["actuators"]["leg_motors"]["class_type"] = "ImplicitActuator"
            with self.assertRaisesRegex(ValueError, "trained with DCMotor"):
                c.restore_dc_config_type(cfg, saved)

    def test_prompted_playback_loads_saved_dc_config_and_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model_1199.pt"
            checkpoint.write_bytes(b"frozen policy")
            (root / "env.yaml").write_text("robot_cfg:\n  actuators:\n    leg_motors:\n      class_type: isaaclab.actuators.actuator_pd:DCMotor\n")
            (root / "agent.yaml").write_text("{}\n")
            args = p.parser().parse_args(["--out", str(root / "results")])
            calls = []
            def stub_command(args, model, out):
                import sys
                calls.append(model)
                self.assertFalse(args.headless)
                self.assertFalse(args.match_torque_cap)
                self.assertFalse(args.use_current_config)
                self.assertNotEqual(args.checkpoint, checkpoint)
                self.assertEqual(args.checkpoint.read_bytes(), b"frozen policy")
                self.assertEqual(args.env_config.read_text(), (root / "env.yaml").read_text())
                return [sys.executable, "-c", "print('Stub playback only')"]
            with patch("builtins.input", return_value=str(checkpoint)), patch.object(p, "worker_command", stub_command):
                p.play(args)
            self.assertEqual(calls, ["trained_dc"])
            out = next((root / "results").iterdir())
            status = json.loads((out / "playback_status.json").read_text())
            self.assertEqual(status["status"], "complete")
            self.assertTrue(status["original_checkpoint_unchanged"])

    def test_playback_rejects_implicit_checkpoint_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"policy")
            (root / "env.yaml").write_text("robot_cfg:\n  actuators:\n    leg_motors:\n      class_type: isaaclab.actuators.actuator_pd:ImplicitActuator\n")
            (root / "agent.yaml").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "NEW DC training"):
                p.play(p.parser().parse_args(["--checkpoint", str(checkpoint)]))


if __name__ == "__main__":
    unittest.main()
