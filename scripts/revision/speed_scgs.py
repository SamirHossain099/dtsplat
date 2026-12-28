"""Rendering speed of the SC-GS baseline models at 800 x 800 on the test cameras, measured like speed.py:
  full     node deformation plus rasterization, per frame
  raster   rasterization only, the deformation computed beforehand
Milliseconds per frame, mean over the 20 test views and 5 passes after a warm-up pass. Needs the GPU to itself.
  external/sc-gs-venv/Scripts/python scripts/revision/speed_scgs.py      -> out/revision/speed_scgs.json
"""
import json
import time

import torch
from eval_scgs import ROOT, load, render

PASSES = 5


@torch.no_grad()
def timed(gs, deform, cams, pipe):
    bg = torch.zeros(3, device="cuda")

    def step(cam):
        return deform.step(gs.get_xyz.detach(), deform.deform.expand_time(cam.fid), feature=gs.feature,
                           motion_mask=gs.motion_mask)

    def draw(cam, d):
        render(cam, gs, pipe, bg, d["d_xyz"], d["d_rotation"], d["d_scaling"], d_opacity=d["d_opacity"],
               d_color=d["d_color"], d_rot_as_res=deform.d_rot_as_res)

    fixed = [step(c) for c in cams]
    out = {}
    for mode in ("full", "raster"):
        for p in range(PASSES + 1):
            if p == 1:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            for cam, d in zip(cams, fixed):
                draw(cam, step(cam) if mode == "full" else d)
        torch.cuda.synchronize()
        out[mode + "_ms"] = (time.perf_counter() - t0) * 1000 / (PASSES * len(cams))
    return out


def main():
    out = ROOT / "out" / "revision" / "speed_scgs.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for run in sorted((ROOT / "out" / "revision" / "scgs").glob("*_r*_node")):
        if run.name in res or not (run / "run.json").exists():
            continue
        gs, deform, cams, pipe = load(run, json.loads((run / "run.json").read_text()))
        r = {"gaussians": int(gs.get_xyz.shape[0]), **timed(gs, deform, cams, pipe)}
        res[run.name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{run.name:28s} {r['gaussians']:8d} gaussians | full {r['full_ms']:.2f} ms raster {r['raster_ms']:.2f}",
              flush=True)
        del gs, deform, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
