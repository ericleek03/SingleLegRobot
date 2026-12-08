"""Run pd_step_test_single.py once per (Kp, damping ratio) case, one after another.

Kd is computed from the damping ratio you want, using the joint's inertia (motor armature included):
    Kd = 2 * zeta * sqrt(Kp * J)

Example (about 12 runs, ~30-60 s each):
    python scripts/run_pd_sweep.py --joint hip_joint
    python scripts/run_pd_sweep.py --joint knee_joint --kp 15 20 30 --zeta 0.6 0.8 1.0
Then:
    python scripts/analyze_pd_sweep.py --joint hip_joint
"""
import argparse
import math
import os
import subprocess
import sys
import time

# joint inertia about each axis, link + reflected motor armature (from pd_gain_design.py)
J = {"hip_joint": 0.0197, "knee_joint": 0.0091}

parser = argparse.ArgumentParser(description="Run a Kp/Kd sweep of single-leg PD step tests.")
parser.add_argument("--joint", default="hip_joint", choices=list(J))
parser.add_argument("--kp", type=float, nargs="+", default=[15, 20, 30, 42], help="Stiffness values.")
parser.add_argument("--zeta", type=float, nargs="+", default=[0.5, 0.7, 1.0],
                    help="Damping ratios; Kd is computed from these.")
parser.add_argument("--friction", type=float, default=0.0,
                    help="Joint friction for every run (0 = pure PD controller).")
parser.add_argument("--step", type=float, default=0.2, help="Step size in radians.")
parser.add_argument("--outdir", default="pd_tests", help="Folder for all CSVs.")
parser.add_argument("--script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "pd_simulation.py"))
parser.add_argument("--headless", action="store_true", help="Pass --headless to each run.")
parser.add_argument("--timeout", type=float, default=300, help="Seconds before a stuck run is killed.")
args = parser.parse_args()

cases = []
for kp in args.kp:
    for z in args.zeta:
        kd = round(2 * z * math.sqrt(kp * J[args.joint]), 3)
        cases.append((kp, z, kd))

print(f"{len(cases)} runs for {args.joint}, friction={args.friction}, results -> {args.outdir}/")
for kp, z, kd in cases:
    print(f"  Kp={kp:g}  zeta={z:g}  ->  Kd={kd:g}")

failed = []
for n, (kp, z, kd) in enumerate(cases, 1):
    cmd = [sys.executable, args.script,
           "--joint", args.joint, "--stiffness", str(kp), "--damping", str(kd),
           "--friction", str(args.friction), "--step", str(args.step)]
    if args.headless:
        cmd.append("--headless")
    print(f"\n[{n}/{len(cases)}] Kp={kp:g} Kd={kd:g} (zeta={z:g})", flush=True)
    t0 = time.time()
    try:
        result = subprocess.run(cmd, timeout=args.timeout)
        ok = result.returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
        print("  timed out - killed")
    print(f"  {'done' if ok else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
    if not ok:
        failed.append((kp, kd))

print(f"\nfinished: {len(cases) - len(failed)}/{len(cases)} succeeded")
if failed:
    print("failed cases (rerun these by hand):", failed)