"""Backward-pass comparison: the frozen configuration, where only the rasterizer backward differs.

The corrected arm ("fixed") is the main table (out/revision/main). This queue trains the other two arms,
the released backward and the first-submission backward, on the same eight scenes and seeds.
Resumable. Results: out/revision/ab/<scene>_<backward>_s<seed>, scored with `eval_ab.py ab`.
  python scripts/revision/queue_backward_ab.py [seeds]        default 0,1,2
"""
import os
import subprocess
import sys
from pathlib import Path

from queue_main import SCENES
from queue_select import config

ROOT = Path(__file__).resolve().parents[2]
TAG = "pos"  # the frozen configuration (2026-12-19)


def main():
    """Seed by seed, scene by scene, both arms of a scene back to back."""
    seeds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"]
    for seed in seeds:
        for scene in SCENES:
            for backward in ("released", "submitted"):
                out = ROOT / "out" / "revision" / "ab" / f"{scene}_{backward}_s{seed}"
                if (out / "run.json").exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                env = {**os.environ, "PYTHONPATH": str(ROOT / "external" / "raster_variants" / backward)}
                cmd = [sys.executable, "scripts/train_dnerf.py", "-s", f"data/data/{scene}", "-m", str(out),
                       "--eval", "--learn-skinning", "--seed", seed,
                       *(x for kv in config(TAG).items() for x in kv)]
                with open(out / "log.txt", "w") as log:
                    code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                print(out.name, "exit", code, flush=True)


if __name__ == "__main__":
    main()
