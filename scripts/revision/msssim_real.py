"""MS-SSIM of the real-capture runs, the measure the HyperNeRF-dataset papers report.

Same renders and views as `eval_ab.py real data/hypernerf` (last iteration, held-out frames, black background,
soft and opaque). MS-SSIM is `pytorch_msssim.ms_ssim(data_range=1)`, the call 4DGS and SC-GS use; the module is
loaded from the SC-GS environment's copy (it needs only torch), so nothing is installed in the main environment.
Also writes one comparison strip per run (ground truth | soft | opaque for three held-out frames).
  PYTHONPATH=external/raster_variants/fixed python scripts/revision/msssim_real.py
  -> out/revision/msssim_real.json, out/revision/figures/real_<run>.png
"""
import importlib.util
import json

import torch
from eval_fixed import ROOT, load_final
from dts.losses import psnr
from dts.tsplus_bridge import render_deformed

SRC = ROOT / "external" / "sc-gs-venv" / "Lib" / "site-packages" / "pytorch_msssim" / "ssim.py"


def ms_ssim_fn():
    spec = importlib.util.spec_from_file_location("pytorch_msssim_ssim", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ms_ssim


@torch.no_grad()
def render_all(tri, d, cams, pipe):
    bg = torch.zeros(3, device="cuda")
    for cam in cams:
        dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
        yield render_deformed(cam, tri, pipe, bg, vertices_override=dv)["render"].clamp(0, 1), \
            cam.original_image.cuda().clamp(0, 1)


@torch.no_grad()
def main():
    from torchvision.utils import save_image
    ms_ssim = ms_ssim_fn()
    out = ROOT / "out" / "revision" / "msssim_real.json"
    figs = ROOT / "out" / "revision" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    res = {}
    for run in sorted((ROOT / "out" / "revision" / "real").glob("*/run.json")):
        name = run.parent.name
        tri, d, cams, pipe = load_final(name.split("_")[0], str(run.parent), "data/hypernerf")
        show = [0, len(cams) // 2, len(cams) - 1]
        r, strip = {"views": len(cams)}, {}
        for mode in ("soft", "opaque"):
            if mode == "opaque":
                tri.set_sigma(1e-4)
                cls, saved = type(tri), type(tri).get_vertex_weight
                ones = torch.ones_like(tri.get_vertex_weight)
                cls.get_vertex_weight = property(lambda self: ones)
            ms, ps = [], []
            for i, (img, gt) in enumerate(render_all(tri, d, cams, pipe)):
                ms.append(float(ms_ssim(img[None], gt[None], data_range=1.0, size_average=True)))
                ps.append(psnr(img, gt))
                if i in show:
                    strip.setdefault(i, [gt.cpu()]).append(img.cpu())
            r[mode] = {"ms_ssim": sum(ms) / len(ms), "psnr": sum(ps) / len(ps)}
            if mode == "opaque":
                cls.get_vertex_weight = saved
        save_image(torch.cat([torch.cat(strip[i], dim=2) for i in show], dim=1), figs / f"real_{name}.png")
        res[name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name:32s} soft ms-ssim {r['soft']['ms_ssim']:.4f} psnr {r['soft']['psnr']:.2f} | "
              f"opaque ms-ssim {r['opaque']['ms_ssim']:.4f} psnr {r['opaque']['psnr']:.2f}", flush=True)
        del tri, d, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
