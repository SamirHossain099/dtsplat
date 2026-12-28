"""SC-GS baseline trained here under our protocol (same data, resolution and scoring).

Code: external/sc-gs (github.com/yihua7/SC-GS, commit 3a9d2ad), own environment external/sc-gs-venv, built with
scripts/revision/build_scgs.ps1. The command is the authors' D-NeRF command from their readme with the image
downsampling (`--resolution 2`) removed, so it trains at 800 x 800 on a black background like our runs. All
other settings are the authors' defaults (80,000 iterations after 10,000 node iterations, 512 nodes).
SC-GS fixes its own seed to 0; repeated runs differ only through GPU nondeterminism, hence `r<n>`, not a seed.
Scored at the last iteration with `eval_scgs.py`. Resumable.
  python scripts/revision/queue_scgs.py [runs]      default 0        (e.g. 0,1,2)
  python scripts/revision/queue_scgs.py check       jumpingjacks at the authors' 400 x 400 setting, to compare
                                                    their reported number with what this installation gives
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCGS = ROOT / "external" / "sc-gs"
PY = ROOT / "external" / "sc-gs-venv" / "Scripts" / "python.exe"
SCENES = ("jumpingjacks", "hook", "trex", "bouncingballs", "hellwarrior", "mutant", "standup", "lego")
FLAGS = ["--deform_type", "node", "--node_num", "512", "--hyper_dim", "8", "--is_blender", "--eval",
         "--gt_alpha_mask_as_scene_mask", "--local_frame", "--W", "800", "--H", "800"]


def train(scene: str, name: str, extra: list) -> None:
    """One SC-GS training run into out/revision/scgs/<name>_node; skipped if it already finished."""
    out = ROOT / "out" / "revision" / "scgs" / f"{name}_node"  # train_gui.py appends the deform type otherwise
    if (out / "run.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), "train_gui.py", "--source_path", str(ROOT / "data" / "data" / scene),
           "--model_path", str(out), *FLAGS, *extra]
    t0 = time.time()
    with open(out / "log.txt", "w") as log:
        code = subprocess.run(cmd, cwd=SCGS, env={**os.environ, "PYTHONUTF8": "1"}, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    if code == 0:
        (out / "run.json").write_text(json.dumps(
            {"scene": scene, "hours": (time.time() - t0) / 3600, "command": cmd[1:]}, indent=1))
    print(out.name, "exit", code, flush=True)


def main():
    """Run by run, scene by scene."""
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    if arg == "check":
        train("jumpingjacks", "jumpingjacks_check400", ["--resolution", "2"])
        return
    for run in arg.split(","):
        for scene in SCENES:
            train(scene, f"{scene}_r{run}", [])


if __name__ == "__main__":
    main()
