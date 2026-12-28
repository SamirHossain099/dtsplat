"""Compare the installed CUDA backward with the float64 autograd reference.

Loss is a fixed random linear functional of the image, so the gradient is a pure
vector-Jacobian product. Norm ratio and cosine are over the vertex gradient.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dts.tsplus_bridge import setup_tsplus_paths  # noqa: E402

setup_tsplus_paths()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer  # noqa: E402
from reference import render as ref_render  # noqa: E402
from utils.graphics_utils import getProjectionMatrix, getWorld2View2  # noqa: E402

N = 128
fov = math.radians(45.0)
wv = torch.tensor(getWorld2View2(np.eye(3), np.zeros(3), np.zeros(3), 1.0)).T.cuda()
fp = wv @ getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov, fovY=fov).T.cuda()
rast = TriangleRasterizer(raster_settings=TriangleRasterizationSettings(
    image_height=N, image_width=N, tanfovx=math.tan(fov / 2), tanfovy=math.tan(fov / 2),
    bg=torch.zeros(3, device="cuda"), scale_modifier=1.0, viewmatrix=wv, projmatrix=fp,
    sh_degree=0, campos=wv.inverse()[3, :3], prefiltered=False, debug=False))


def cuda_render(v, faces, w, c, sigma, path="sh"):
    """path "sh" is what training uses; "precomp" passes precomputed vertex colours."""
    shs = None
    if path == "sh":
        shs = torch.zeros(len(v), 16, 3, device="cuda")
        shs[:, 0] = (c - 0.5) / 0.28209479177387814
    return rast(vertices=v, triangles_indices=faces.int(), vertex_weights=w, sigma=sigma,
                shs=shs, colors_precomp=c if path == "precomp" else None,
                scaling=torch.zeros(len(faces), device="cuda"))[0]


def scene(n, seed, flat):
    g = torch.Generator().manual_seed(seed)
    c = torch.cat([torch.rand(n, 2, generator=g) * 1.4 - 0.7, 2.6 + torch.rand(n, 1, generator=g)], 1)
    ang = torch.rand(n, 1, generator=g) * 6.28 + torch.tensor([[0.0, 2.1, 4.2]])
    r = 0.2 + 0.25 * torch.rand(n, 3, generator=g)
    v = c[:, None] + torch.stack([r * ang.cos(), r * ang.sin(), 0.2 * torch.rand(n, 3, generator=g)], -1)
    col = torch.rand(n, 3, 3, generator=g)
    if flat:
        col = col[:, :1].expand(-1, 3, -1).clone()
    return (v.reshape(-1, 3).cuda(), torch.arange(3 * n).reshape(n, 3).cuda(),
            (0.5 + 0.45 * torch.rand(3 * n, generator=g)).cuda(), col.reshape(-1, 3).cuda())


def stats(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return {"ratio": float(a.norm() / b.norm()), "cos": float(a @ b / (a.norm() * b.norm()))}


def finite_difference(x, f, h):
    g = torch.zeros_like(x)
    for i in range(x.numel()):
        d = torch.zeros_like(x)
        d.view(-1)[i] = h
        g.view(-1)[i] = (f(x + d) - f(x - d)) / (2 * h)
    return g


def main():
    import diff_triangle_rasterization
    print(diff_triangle_rasterization.__file__)
    rows = []
    for path in ("sh", "precomp"):
        for sigma in (1.0, 0.6, 0.333, 0.1, 0.01, 1e-3, 1e-4):
            agg = {}
            for seed in range(16):
                v, f, w, c = scene(6, seed, False)
                g = torch.Generator().manual_seed(100 + seed)
                W = F.interpolate(torch.randn(1, 3, 12, 12, generator=g), size=(N, N), mode="bicubic")[0].cuda()
                vc = v.clone().requires_grad_(True)
                img = cuda_render(vc, f, w, c, sigma, path)
                gc, = torch.autograd.grad((img * W).sum(), vc)

                def loss(x, **kw):
                    im = ref_render(x, f, w.double(), c.double(), fp.double(), N, N, sigma, **kw)
                    return (im * W.double()).sum(), im

                x = v.double().requires_grad_(True)
                total, im = loss(x)
                full, = torch.autograd.grad(total, x)
                win, = torch.autograd.grad(loss(x, detach_interior=True, detach_norm=True)[0], x)
                nonorm, = torch.autograd.grad(loss(x, detach_norm=True)[0], x)
                r = {"fwd_max": float((img.detach().double() - im).abs().max()), **stats(gc, full),
                     "interior_share": float((nonorm - win).norm() / full.norm()),
                     "normalization_share": float((full - nonorm).norm() / full.norm())}
                if path == "sh" and seed < 4:
                    with torch.no_grad():
                        fd = finite_difference(v.double(), lambda y: loss(y)[0], 1e-6)
                    r.update({"fd_" + k: y for k, y in stats(full, fd).items()})
                for k, y in r.items():
                    agg.setdefault(k, []).append(y)
            row = {"path": path, "sigma": sigma, **{k: float(np.median(y)) for k, y in agg.items()},
                   "cos_min": float(np.min(agg["cos"]))}
            rows.append(row)
            print(path, sigma, {k: round(y, 5) for k, y in row.items() if k not in ("path", "sigma")}, flush=True)
    Path("out/revision").mkdir(exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
