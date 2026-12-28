"""Evaluate runs at their last iteration, soft and opaque, on a black background.

  eval_ab.py               out/revision/ab, test views
  eval_ab.py select val    out/revision/select, validation views
  eval_ab.py real data/hypernerf    out/revision/real, scene directories under data/hypernerf
                                    (the 400 x 400 column has no meaning for non-square images)
"""
import json
import sys
from pathlib import Path

import torch
from eval_fixed import ROOT, connectivity, load_final, measure


def main():
    import lpips
    lp_a = lpips.LPIPS(net="alex").cuda()
    group = sys.argv[1] if len(sys.argv) > 1 else "ab"
    data = {"val": "data/val"}.get(sys.argv[2], sys.argv[2]) if len(sys.argv) > 2 else "data/data"
    out = ROOT / "out" / "revision" / f"eval_{group}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for run in sorted((ROOT / "out" / "revision" / group).glob("*/run.json")):
        name = run.parent.name
        if name in res:
            continue
        tri, d, cams, pipe = load_final(name.split("_")[0], str(run.parent), data)
        r = {"sigma": float(tri.get_sigma), "mesh": connectivity(tri), "run": json.loads(run.read_text()),
             "soft": measure(tri, d, cams, pipe, lp_a)}
        tri.set_sigma(1e-4)
        cls, saved = type(tri), type(tri).get_vertex_weight
        ones = torch.ones_like(tri.get_vertex_weight)
        cls.get_vertex_weight = property(lambda self: ones)
        r["opaque"] = measure(tri, d, cams, pipe, lp_a)
        cls.get_vertex_weight = saved
        res[name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name:40s} soft {r['soft']['psnr800']:.2f} opaque {r['opaque']['psnr800']:.2f} "
              f"lpips {r['soft']['lpA800']:.4f}", flush=True)
        del tri, d, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
