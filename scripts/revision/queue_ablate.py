"""Leave-one-out ablation from the frozen configuration, corrected backward.

Each arm changes one thing; the reference arm is the main table (out/revision/main). Trained on the train
split, scored on the test split with `eval_ab.py ablate`. The arms were declared before running.
Resumable. One pass over every arm and scene per seed, so a complete table exists after the first seed.
  python scripts/revision/queue_ablate.py [seeds]        default 0,1,2
"""
import os
import subprocess
import sys
from pathlib import Path

from queue_select import config

ROOT = Path(__file__).resolve().parents[2]
TAG = "pos"  # the frozen configuration (2026-12-19)
SCENES = ("jumpingjacks", "hook", "trex")
ARMS = {  # arm: (options replaced, learned skinning)
    "nomask": ({"--w-mask": "0"}, True),
    "nohinge": ({"--w-edge-hinge": "0"}, True),
    "noarap": ({"--w-arap": "0"}, True),
    "fixedskin": ({}, False),
    "noisein": ({"--node-init": "noise"}, True),
    "arap2": ({"--w-arap": "2"}, True),
}


def main():
    """Seed by seed, arm by arm, scene by scene; skip runs that already have run.json."""
    seeds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "external" / "raster_variants" / "fixed")}
    for seed in seeds:
        for arm, (change, learn) in ARMS.items():
            for scene in SCENES:
                out = ROOT / "out" / "revision" / "ablate" / f"{scene}_{arm}_s{seed}"
                if (out / "run.json").exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                opts = {**config(TAG), **change}
                cmd = [sys.executable, "scripts/train_dnerf.py", "-s", f"data/data/{scene}", "-m", str(out),
                       "--eval", "--seed", seed, *(["--learn-skinning"] if learn else []),
                       *(x for kv in opts.items() for x in kv)]
                with open(out / "log.txt", "w") as log:
                    code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                print(out.name, "exit", code, flush=True)


if __name__ == "__main__":
    main()
