"""Choose one configuration on the D-NeRF validation views (data/val has no test images).

The selection rule is fixed before any run. Resumable.
  python scripts/revision/queue_select.py [scene:tag:seed ...]      default: stage 1
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES = ("trex", "jumpingjacks", "hook", "lego")
BASE = {"--num-nodes": "512", "--w-arap": "0.05", "--w-edge-hinge": "0.1", "--w-mask": "0.3",
        "--lr-deform": "3e-4", "--node-init": "noise", "--z-damp": "0.0", "--sigma_until": "30000"}
CHANGES = {"base": {}, "pos": {"--node-init": "pos"}, "opaque": {"--sigma_until": "18000"},
           "zdamp": {"--z-damp": "0.9"}, "arap100": {"--w-arap": "100"}}


def config(tag):
    """'pos+opaque' combines two changes."""
    c = dict(BASE)
    for part in tag.split("+"):
        c.update(CHANGES[part])
    return c


def main():
    """No arguments: stage 1. Otherwise jobs as scene:tag:seed, run in the order given."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "external" / "raster_variants" / "fixed")}
    jobs = [a.split(":") for a in sys.argv[1:]] or [(s, t, "0") for s in SCENES for t in CHANGES]
    for scene, tag, seed in jobs:
        out = ROOT / "out" / "revision" / "select" / f"{scene}_{tag}_s{seed}"
        if (out / "run.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "scripts/train_dnerf.py", "-s", f"data/val/{scene}", "-m", str(out),
               "--eval", "--learn-skinning", "--seed", seed, *(x for kv in config(tag).items() for x in kv)]
        with open(out / "log.txt", "w") as log:
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(out.name, "exit", code, flush=True)


if __name__ == "__main__":
    main()
