"""Watch a newly trained DC policy using the actuator settings saved with it."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

from compare_checkpoint import (discover_config, file_hash, local_path, read_config,
                                worker_command, verified_playback_summary)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=local_path, help="New DC-trained model_*.pt; prompts if omitted.")
    source.add_argument("--training-dir", type=local_path,
                        help="Automatically choose the final checkpoint from this launch's training directory.")
    p.add_argument("--env-config", type=local_path)
    p.add_argument("--agent-config", type=local_path)
    p.add_argument("--asset-path", type=local_path)
    p.add_argument("--task", default="Template-Singlelegrobot-Direct-v0")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--headless", action="store_true", help="Optional: evaluate without watching.")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--out", type=local_path, default=Path(__file__).resolve().parent)
    return p


def final_checkpoint(training_dir):
    """Select numerically within one completed run, never from older trials."""
    candidates = []
    for path in training_dir.glob("*/model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No numbered checkpoint saved in {training_dir}. Training cannot be replayed.")
    parents = {path.parent for _, path in candidates}
    if len(parents) != 1:
        raise ValueError("Multiple training runs found. Supply --checkpoint explicitly to avoid playing the wrong trial.")
    run = next(iter(parents))
    status_path = run / "run_status.json"
    if not status_path.is_file() or json.loads(status_path.read_text()).get("status") != "complete":
        raise ValueError("Training did not complete successfully; automatic playback was not started.")
    return max(candidates, key=lambda item: item[0])[1]


def play(args):
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.num_envs < 1:
        raise ValueError("seconds and num-envs must be positive.")
    if args.training_dir is not None:
        args.checkpoint = final_checkpoint(args.training_dir)
        print(f"Automatically selected final saved checkpoint: {args.checkpoint}", flush=True)
    if args.checkpoint is None:
        args.checkpoint = local_path(input("Paste the path to the NEW DC-trained model_*.pt, then Enter:\n> "))
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    args.env_config = args.env_config or discover_config(args.checkpoint, "env.yaml")
    args.agent_config = args.agent_config or discover_config(args.checkpoint, "agent.yaml")
    if args.env_config is None or args.agent_config is None:
        raise FileNotFoundError("Keep env.yaml and agent.yaml beside the new checkpoint, or supply their paths. "
                                "Playback must restore the motor model used for training.")
    saved = read_config(args.env_config)
    name = str(saved["robot_cfg"]["actuators"]["leg_motors"].get("class_type", ""))
    if name.rsplit(":", 1)[-1].rsplit(".", 1)[-1] != "DCMotor":
        raise ValueError("Select a checkpoint from the NEW DC training run, not the old implicit run.")
    # Shared worker flags: the trained_dc branch ignores today's motor JSON and
    # restores the complete saved actuator configuration instead.
    args.motor_spec = Path(__file__).resolve().with_name("motor_24v.json")
    args.match_torque_cap = False
    args.use_current_config = False
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="trained_dc_playback_", dir=args.out))
    original = args.checkpoint
    original_hash = file_hash(original)
    inputs = out / "inputs"
    inputs.mkdir()
    for attr, filename in (("checkpoint", original.name), ("env_config", "env.yaml"), ("agent_config", "agent.yaml")):
        shutil.copy2(getattr(args, attr), inputs / filename)
        setattr(args, attr, inputs / filename)
    command = worker_command(args, "trained_dc", out)
    status = dict(status="started", checkpoint_source=str(original), checkpoint_sha256=original_hash)
    print(f"Loading saved DC policy for playback only. Results: {out}", flush=True)
    try:
        with (out / "console.log").open("w") as log:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = proc.wait()
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
            finally:
                proc.stdout.close()
        if code:
            raise RuntimeError(f"Playback failed (exit {code}). See {out / 'console.log'}")
        verified_playback_summary(out)
        status["status"] = "complete"
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["original_checkpoint_unchanged"] = file_hash(original) == original_hash
        (out / "playback_status.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    play(parser().parse_args())
