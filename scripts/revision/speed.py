"""Rendering speed of the main-table models at 800 x 800, on the test cameras.

For each model, as trained ("soft") and with opaque triangles (sigma 1e-4, opacity 1):
  full     deformation of the vertices plus rasterization, per frame
  raster   rasterization only, the deformed vertices computed beforehand
Milliseconds per frame, mean over the 20 test views and 5 passes after a warm-up pass. Needs the GPU to
itself. Output: out/revision/speed_<group>.json
  PYTHONPATH=external/raster_variants/fixed .venv/Scripts/python scripts/revision/speed.py [group]
"""
import json
import sys
import time

import torch
from eval_fixed import ROOT, load_final

from dts.tsplus_bridge import render_deformed

PASSES = 5


@torch.no_grad()
def timed(tri, d, cams, pipe):
    bg = torch.zeros(3, device="cuda")
    times = [torch.tensor(c.time, device="cuda") for c in cams]
    fixed = [d(tri.get_vertices, t) for t in times]
    out = {}
    for mode in ("full", "raster"):
        for p in range(PASSES + 1):
            if p == 1:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            for cam, t, dv in zip(cams, times, fixed):
                render_deformed(cam, tri, pipe, bg,
                                vertices_override=d(tri.get_vertices, t) if mode == "full" else dv)
        torch.cuda.synchronize()
        out[mode + "_ms"] = (time.perf_counter() - t0) * 1000 / (PASSES * len(cams))
    return out


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = ROOT / "out" / "revision" / f"speed_{group}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for run in sorted((ROOT / "out" / "revision" / group).glob("*/run.json")):
        name = run.parent.name
        if name in res:
            continue
        tri, d, cams, pipe = load_final(name.split("_")[0], str(run.parent))
        r = {"triangles": int(tri.get_triangle_indices.shape[0]), "soft": timed(tri, d, cams, pipe)}
        tri.set_sigma(1e-4)
        cls, saved = type(tri), type(tri).get_vertex_weight
        ones = torch.ones_like(tri.get_vertex_weight)
        cls.get_vertex_weight = property(lambda self: ones)
        r["opaque"] = timed(tri, d, cams, pipe)
        cls.get_vertex_weight = saved
        res[name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name:28s} {r['triangles']:8d} triangles | soft full {r['soft']['full_ms']:.2f} ms raster "
              f"{r['soft']['raster_ms']:.2f} | opaque full {r['opaque']['full_ms']:.2f} raster "
              f"{r['opaque']['raster_ms']:.2f}", flush=True)
        del tri, d, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
