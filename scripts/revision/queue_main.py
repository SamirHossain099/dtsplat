"""Main table: the frozen configuration on all eight D-NeRF scenes, trained on the train split and
scored on the test split, three runs each. Run only after the configuration is fixed.
Resumable. Seed 0 of every scene comes first, so a complete table exists before the repeats.
  python scripts/revision/queue_main.py <tag> [seeds]       e.g. queue_main.py pos+zdamp 0,1,2
"""
import os
import subprocess
import sys
from pathlib import Path

from queue_select import config

ROOT = Path(__file__).resolve().parents[2]
SCENES = ("bouncingballs", "hellwarrior", "hook", "jumpingjacks", "mutant", "standup", "trex", "lego")


def main():
    """Train scene by scene for each seed in turn; skip runs that already have run.json."""
    tag = sys.argv[1]
    seeds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "1", "2"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "external" / "raster_variants" / "fixed")}
    for seed in seeds:
        for scene in SCENES:
            out = ROOT / "out" / "revision" / "main" / f"{scene}_{tag}_s{seed}"
            if (out / "run.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "scripts/train_dnerf.py", "-s", f"data/data/{scene}", "-m", str(out),
                   "--eval", "--learn-skinning", "--seed", seed, *(x for kv in config(tag).items() for x in kv)]
            with open(out / "log.txt", "w") as log:
                code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            print(out.name, "exit", code, flush=True)


if __name__ == "__main__":
    main()
