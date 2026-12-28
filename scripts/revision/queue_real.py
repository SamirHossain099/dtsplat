"""Real capture: HyperNeRF vrig-3dprinter at 536 x 960 (rgb/2x), the frozen
configuration unchanged, three runs. Declared before running. Resumable.
  python scripts/revision/queue_real.py [seeds]        default 0,1,2
Data: scripts/hypernerf_convert.py data/hypernerf/vrig-3dprinter --scale 2 --out data/hypernerf/vrig-3dprinter-2x
Score: eval_ab.py real data/hypernerf
"""
import os
import subprocess
import sys
from pathlib import Path

from queue_select import config

ROOT = Path(__file__).resolve().parents[2]
SCENE = "vrig-3dprinter-2x"


def main():
    seeds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "external" / "raster_variants" / "fixed")}
    for seed in seeds:
        out = ROOT / "out" / "revision" / "real" / f"{SCENE}_pos_s{seed}"
        if (out / "run.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "scripts/train_dnerf.py", "-s", f"data/hypernerf/{SCENE}", "-m", str(out),
               "--eval", "--learn-skinning", "--seed", seed, *(x for kv in config("pos").items() for x in kv)]
        with open(out / "log.txt", "w") as log:
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(out.name, "exit", code, flush=True)


if __name__ == "__main__":
    main()
