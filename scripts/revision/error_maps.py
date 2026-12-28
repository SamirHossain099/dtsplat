"""Where the image error of a scene sits (used for bouncingballs).

For every run of a scene in out/revision/main, on the test views, soft rendering:
  - PSNR per view and its time;
  - the squared error split into three pixel sets:
      surface  rendered alpha > 0.5 and ground-truth alpha > 0.5 (the model covers the object: appearance)
      missed   ground-truth alpha > 0.5, rendered alpha <= 0.5   (object not covered: geometry)
      extra    rendered alpha > 0.5, ground-truth alpha <= 0.5   (rendered where there is nothing)
      (the rest is background on both and contributes almost nothing)
  - a figure per run: ground truth | rendering | error (x4) for the chosen views.

  PYTHONPATH=external/raster_variants/fixed .venv/Scripts/python scripts/revision/error_maps.py bouncingballs [views]
Output: out/revision/error_<scene>.json and out/revision/figures/error_<run>.png
"""
import json
import sys

import numpy as np
import torch
from eval_fixed import ROOT, load_final
from PIL import Image

from dts.losses import psnr
from dts.tsplus_bridge import attach_times, render_deformed


@torch.no_grad()
def one(scene, run, views):
    tri, d, cams, pipe = load_final(scene, str(run))
    attach_times(cams, f"data/data/{scene}", "test", load_alpha=True)
    bg = torch.zeros(3, device="cuda")
    rows, strips = [], []
    tot = {"surface": 0.0, "missed": 0.0, "extra": 0.0, "background": 0.0}
    area = dict(tot)
    for i, cam in enumerate(cams):
        o = render_deformed(cam, tri, pipe, bg, vertices_override=d(tri.get_vertices, torch.tensor(cam.time, device="cuda")))
        img, gt = o["render"].clamp(0, 1), cam.original_image.cuda().clamp(0, 1)
        pa, ga = o["rend_alpha"][0] > 0.5, cam.gt_alpha.cuda().reshape(pa_shape := o["rend_alpha"][0].shape) > 0.5
        se = ((img - gt) ** 2).mean(0)
        sets = {"surface": pa & ga, "missed": ga & ~pa, "extra": pa & ~ga, "background": ~pa & ~ga}
        row = {"view": i, "time": float(cam.time), "psnr": psnr(img, gt)}
        for k, m in sets.items():
            row[f"se_{k}"] = float(se[m].sum())
            row[f"px_{k}"] = int(m.sum())
            tot[k] += row[f"se_{k}"]
            area[k] += row[f"px_{k}"]
        # PSNR this view would have if the error on covered surface were zero, and the reverse
        n = se.numel()
        row["psnr_surface_only"] = float(-10 * torch.log10(torch.tensor(row["se_surface"] / n + 1e-12)))
        row["psnr_coverage_only"] = float(-10 * torch.log10(torch.tensor((row["se_missed"] + row["se_extra"]) / n + 1e-12)))
        rows.append(row)
        if i in views:
            err = (img - gt).abs().mean(0, keepdim=True).mul(4).clamp(0, 1).repeat(3, 1, 1)
            strips.append(torch.cat([gt, img, err], dim=2))
    fig = ROOT / "out" / "revision" / "figures"
    fig.mkdir(exist_ok=True)
    grid = torch.cat(strips, dim=1).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((grid * 255).astype(np.uint8)).save(fig / f"error_{run.name}.png")
    s = sum(tot.values())
    return {"views": rows, "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
            "share_of_squared_error": {k: v / s for k, v in tot.items()},
            "share_of_pixels": {k: v / sum(area.values()) for k, v in area.items()},
            "rmse_on_set": {k: float(np.sqrt(tot[k] / max(area[k], 1))) for k in tot}}


def main():
    scene = sys.argv[1]
    views = [int(v) for v in sys.argv[2:]] or [0, 5, 10, 15]
    res = {}
    for run in sorted((ROOT / "out" / "revision" / "main").glob(f"{scene}_*/run.json")):
        r = one(scene, run.parent, views)
        res[run.parent.name] = r
        print(run.parent.name, f"psnr {r['mean_psnr']:.2f}",
              "error share", {k: round(v, 3) for k, v in r["share_of_squared_error"].items()},
              "pixel share", {k: round(v, 4) for k, v in r["share_of_pixels"].items()},
              "rmse", {k: round(v, 4) for k, v in r["rmse_on_set"].items()}, flush=True)
        print("   per view:", " ".join(f"{x['time']:.2f}:{x['psnr']:.1f}" for x in r["views"]), flush=True)
        torch.cuda.empty_cache()
    (ROOT / "out" / "revision" / f"error_{scene}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
