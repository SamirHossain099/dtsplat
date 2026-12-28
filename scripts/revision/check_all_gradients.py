"""Every gradient training uses, against the float64 reference: not only positions through colour.

Outputs: colour (random background) and coverage (mask loss). Parameters: vertex positions,
opacity weights, spherical harmonics. Scenes: shared-vertex patches, off-axis camera, 160 x 96.
"saturated" sets opacity weights to 0.995 to 1, as at the end of training (alpha cap 0.99 active).
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dts.tsplus_bridge import setup_tsplus_paths  # noqa: E402

setup_tsplus_paths()
import diff_triangle_rasterization as dtr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from reference import render, sh_colors  # noqa: E402
from utils.graphics_utils import getProjectionMatrix, getWorld2View2  # noqa: E402

W, H, DEG = 160, 96, 3
fx, fy = math.radians(55.0), 2 * math.atan(math.tan(math.radians(27.5)) * H / W)
a, b = 0.4, -0.3
R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]) \
    @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
TR = np.array([0.2, -0.1, 3.0])
wv = torch.tensor(getWorld2View2(R, TR)).T.float().cuda()
fp = wv @ getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fx, fovY=fy).T.cuda()
campos = wv.inverse()[3, :3]


def scene(seed, saturated):
    """Two overlapping shared-vertex patches of 8 triangles each."""
    g = torch.Generator().manual_seed(seed)
    vs, fs = [], []
    for k in range(2):
        u = torch.stack(torch.meshgrid(torch.linspace(-.7, .7, 3), torch.linspace(-.5, .5, 3), indexing="ij"), -1)
        p = torch.cat([u.reshape(-1, 2) + 0.12 * torch.randn(9, 2, generator=g),
                       0.5 * k + 0.1 * torch.randn(9, 1, generator=g)], 1)
        for i in range(2):
            for j in range(2):
                q = 9 * k + 3 * i + j
                fs += [[q, q + 1, q + 4], [q, q + 4, q + 3]]
        vs.append(p)
    v = torch.cat(vs)
    # no exact ties: the gradient of a min over equal values is not unique
    w = 0.995 + 0.005 * torch.rand(len(v), generator=g) if saturated else 0.4 + 0.5 * torch.rand(len(v), generator=g)
    sh = 0.25 * torch.randn(len(v), 16, 3, generator=g)
    return v.cuda(), torch.tensor(fs).cuda(), w.cuda(), sh.cuda(), torch.rand(3, generator=g).cuda()


def stats(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    n = x.norm() * y.norm()
    return float(x.norm() / y.norm()) if y.norm() > 0 else float("nan"), float(x @ y / n) if n > 0 else float("nan")


def main():
    print(dtr.__file__)
    rows = []
    for saturated in (False, True):
        for sigma in (1.0, 0.333, 0.1, 0.01):
            agg = {}
            for seed in range(8):
                v, f, w, sh, bg = scene(seed, saturated)
                g = torch.Generator().manual_seed(50 + seed)
                probe = F.interpolate(torch.randn(1, 4, 8, 12, generator=g), size=(H, W), mode="bicubic")[0].cuda()
                rast = dtr.TriangleRasterizer(raster_settings=dtr.TriangleRasterizationSettings(
                    image_height=H, image_width=W, tanfovx=math.tan(fx / 2), tanfovy=math.tan(fy / 2), bg=bg,
                    scale_modifier=1.0, viewmatrix=wv, projmatrix=fp, sh_degree=DEG, campos=campos,
                    prefiltered=False, debug=False))
                cp = [x.clone().requires_grad_(True) for x in (v, w, sh)]
                img, _, _, allmap, _ = rast(vertices=cp[0], triangles_indices=f.int(), vertex_weights=cp[1], sigma=sigma,
                                            shs=cp[2], colors_precomp=None, scaling=torch.zeros(len(f), device="cuda"))
                for cap in ((True, False) if saturated else (True,)):
                    rp = [x.double().requires_grad_(True) for x in (v, w, sh)]
                    ri, ra = render(rp[0], f, rp[1], sh_colors(rp[0], rp[2], DEG, campos.double()), fp.double(), W, H,
                                    sigma, bg=bg.double(), with_alpha=True, clamp_grad=cap)
                    agg.setdefault("fwd", []).append(max(float((img.double() - ri).abs().max()),
                                                         float((allmap[1].double() - ra).abs().max())))
                    for name, lc, lr in (("colour", (img * probe[:3]).sum(), (ri * probe[:3].double()).sum()),
                                         ("mask", (allmap[1] * probe[3]).sum(), (ra * probe[3].double()).sum())):
                        gc = torch.autograd.grad(lc, cp, retain_graph=True, allow_unused=True)
                        gr = torch.autograd.grad(lr, rp, retain_graph=True, allow_unused=True)
                        for pn, x, y in zip(("position", "opacity", "sh"), gc, gr):
                            if y is None or (name == "mask" and pn == "sh"):
                                continue
                            agg.setdefault((name, pn, cap), []).append(stats(x, y))
            print(f"saturated={saturated} sigma={sigma} forward max diff {np.median(agg.pop('fwd')):.1e}")
            for (name, pn, cap), y in agg.items():
                r, c = np.nanmedian(np.array(y), 0)
                cmin = float(np.nanmin(np.array(y)[:, 1]))
                rows.append({"saturated": saturated, "sigma": sigma, "output": name, "parameter": pn,
                             "reference_cap_gradient": cap, "ratio": float(r), "cos": float(c), "cos_min": cmin})
                flag = "" if abs(r - 1) < 0.02 and c > 0.999 else "  <-- MISMATCH"
                print(f"   {name:6s} {pn:8s} cap_grad={str(cap):5s} ratio {r:.4f} cos {c:.4f} min {cmin:.4f}{flag}")
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
