"""Offline configuration/units checks. These do not simulate the robot."""
import copy
import dataclasses
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from single_leg_dc_motor import (MotorSpec, REFERENCE_24V, REFERENCE_48V,
                                configure_dc_motor, torque_bounds, parser, select_motor_spec,
                                fresh_training_config)


class FakeDCMotorCfg:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class ConfigTests(unittest.TestCase):
    def test_fresh_training_overrides_resume_without_changing_source(self):
        source = types.SimpleNamespace(resume=True, load_run="previous_run", load_checkpoint="model_999.pt",
                                       seed=1, device="cpu", max_iterations=50, experiment_name="old",
                                       algorithm={"learning_rate": .001})
        before = copy.deepcopy(source)
        cfg = fresh_training_config(source, seed=42, device="cuda:0", iterations=1200)
        self.assertFalse(cfg.resume)
        self.assertEqual((cfg.load_run, cfg.load_checkpoint), ("", ""))
        self.assertEqual((cfg.seed, cfg.device, cfg.max_iterations), (42, "cuda:0", 1200))
        self.assertEqual(cfg.algorithm, source.algorithm)
        self.assertEqual(source, before)

    def test_default_and_transferred_profile_are_24v(self):
        self.assertEqual(select_motor_spec(parser().parse_args([])), REFERENCE_24V)
        self.assertEqual(select_motor_spec(parser().parse_args(["--reference-24v"])), REFERENCE_24V)
        self.assertEqual(select_motor_spec(parser().parse_args(["--reference-48v"])), REFERENCE_48V)
        profile = Path(__file__).resolve().with_name("motor_24v.json")
        self.assertEqual(select_motor_spec(parser().parse_args(["--motor-spec", str(profile)])), REFERENCE_24V)

    def test_24v_datasheet_profile_units_and_limits(self):
        s = REFERENCE_24V
        self.assertEqual(s.voltage_v, 24)
        self.assertAlmostEqual(s.no_load_rad_s, 33.8244809037)
        self.assertEqual(torque_bounds(0, s), (-6.73, 6.73))
        self.assertEqual(torque_bounds(s.no_load_rad_s, s), (-6.73, 0))
        # This approximation does not reproduce rated torque at rated speed.
        self.assertAlmostEqual(torque_bounds(267*2*math.pi/60, s)[1], 2.69250773994)

    def test_joint_units_and_boundaries(self):
        s = REFERENCE_48V
        self.assertAlmostEqual(s.no_load_rad_s, 38.0132711084)
        self.assertEqual(torque_bounds(0, s), (-5.46, 5.46))
        self.assertEqual(torque_bounds(s.no_load_rad_s, s), (-5.46, 0))
        self.assertEqual(torque_bounds(-s.no_load_rad_s, s), (0, 5.46))
        self.assertAlmostEqual(torque_bounds(.9*s.no_load_rad_s, s)[1], 1.825)

    def test_all_four_quadrants_and_overspeed(self):
        for s in (REFERENCE_24V, REFERENCE_48V):
            for x in (-10, -2, -1, -.8, 0, .8, 1, 2, 10):
                lo, hi = torque_bounds(x*s.no_load_rad_s, s)
                neglo, neghi = torque_bounds(-x*s.no_load_rad_s, s)
                self.assertLessEqual(lo, hi + 1e-12)
                self.assertAlmostEqual(lo, -neghi)
                self.assertAlmostEqual(hi, -neglo)
                self.assertLessEqual(max(abs(lo), abs(hi)), s.effort_limit_nm+1e-10)
            self.assertLess(torque_bounds(1.2*s.no_load_rad_s, s)[1], 0)

    def test_unknown_or_invalid_specs_fail(self):
        for key in ("voltage_v", "effort_limit_nm", "saturation_effort_nm", "no_load_rpm"):
            for value in (None, 0, -1, float("nan"), float("inf"), True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    dataclasses.replace(REFERENCE_48V, **{key: value})
        with self.assertRaises(ValueError):
            dataclasses.replace(REFERENCE_48V, effort_limit_nm=30)

    def test_copy_preserves_boom_and_source(self):
        ns = types.SimpleNamespace
        original = ns(robot_cfg=ns(actuators={
            "leg_motors": ns(armature=.006, friction=None, dynamic_friction=None, viscous_friction=None),
            "slider": ns(stiffness=0, damping=.05),
            "boom_level": ns(stiffness=5000, damping=60),
        }), events=ns(motor_gains="randomizer"))
        before = copy.deepcopy(original)
        module = types.ModuleType("isaaclab.actuators")
        module.DCMotorCfg = FakeDCMotorCfg
        with patch.dict(sys.modules, {"isaaclab.actuators": module}):
            changed = configure_dc_motor(original, REFERENCE_24V)
        self.assertEqual(original, before)
        self.assertEqual(changed.robot_cfg.actuators["boom_level"], original.robot_cfg.actuators["boom_level"])
        self.assertEqual(changed.robot_cfg.actuators["slider"], original.robot_cfg.actuators["slider"])
        drive = changed.robot_cfg.actuators["leg_motors"]
        self.assertEqual(drive.joint_names_expr, ["hip_joint", "knee_joint"])
        self.assertEqual(drive.armature, .006)
        self.assertEqual(drive.stiffness, 42)
        self.assertEqual(drive.damping, 3.5)
        self.assertEqual(drive.effort_limit, 6.73)
        self.assertEqual(drive.saturation_effort, 15.53)
        self.assertEqual(drive.velocity_limit, REFERENCE_24V.no_load_rad_s)
        self.assertIsNone(changed.events.motor_gains)
        changed.robot_cfg.actuators["boom_level"].stiffness = 1
        self.assertEqual(original.robot_cfg.actuators["boom_level"].stiffness, 5000)


if __name__ == "__main__":
    unittest.main()
