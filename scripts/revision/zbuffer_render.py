"""Draw a vertex-coloured triangle mesh with an ordinary z-buffer (pytorch3d), no splatting code.

Per pixel the nearest triangle is shown, nothing is blended, and the vertex colours are interpolated
with perspective correction: what a standard mesh renderer does with a mesh file that stores one
colour per vertex. Used by export_asset.py; runs in the SC-GS environment, which has pytorch3d.

  external/sc-gs-venv/Scripts/python scripts/revision/zbuffer_render.py in.npz out.npz

in.npz:  faces (F,3) int; verts (N,V,3) world positions per view; view (N,4,4) and proj (N,4,4) in
         the row-vector convention of 3DGS (p_clip = [x y z 1] @ proj); size (H,W);
         one or more colour sets "col_<name>" of shape (V,3) or (N,V,3), values in [0,1];
         optional triangle subsets "mask_<name>" (F,) bool (default: one subset "all").
out.npz: "<mask>_<colour>" (N,3,H,W) float16 on a black background, "covered_<mask>" (N,) share of
         pixels hit, "naive_max_diff" (largest difference between the binned and the exhaustive
         rasterization, view 0, first subset and colour; -1 if not requested with --naive).
"""
import sys

import numpy as np
import torch
from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
from pytorch3d.structures import Meshes


def to_ndc(verts, view, proj):
    """World positions -> pytorch3d NDC (+x left, +y up, z = depth along the view axis)."""
    hom = torch.cat([verts, torch.ones_like(verts[:, :1])], dim=1)
    clip = hom @ proj
    ndc = clip[:, :2] / clip[:, 3:4]
    depth = (hom @ view)[:, 2]
    return torch.stack([-ndc[:, 0], -ndc[:, 1], depth], dim=1), depth


def raster(p3d, faces, size, naive=False):
    mesh = Meshes(verts=[p3d], faces=[faces])
    kw = dict(bin_size=0) if naive else dict(bin_size=50, max_faces_per_bin=min(faces.shape[0], 250000))
    pix, _, bary, _ = rasterize_meshes(mesh, image_size=size, blur_radius=0.0, faces_per_pixel=1,
                                       perspective_correct=True, cull_backfaces=False, **kw)
    return pix[0, ..., 0], bary[0, ..., 0, :]


def shade(pix, bary, faces, colour):
    hit = pix >= 0
    img = torch.zeros(*pix.shape, 3, device=pix.device)
    tri = faces[pix[hit]]
    img[hit] = (colour[tri] * bary[hit][..., None]).sum(1)
    return img.permute(2, 0, 1).clamp(0, 1)


@torch.no_grad()
def main(src, dst):
    d = np.load(src)
    dev = "cuda"
    faces_all = torch.from_numpy(d["faces"].astype(np.int64)).to(dev)
    size = tuple(int(x) for x in d["size"])
    names = [k[4:] for k in d.files if k.startswith("col_")]
    masks = {k[5:]: torch.from_numpy(d[k]).to(dev) for k in d.files if k.startswith("mask_")}
    masks = masks or {"all": torch.ones(faces_all.shape[0], dtype=torch.bool, device=dev)}
    n = d["verts"].shape[0]
    out = {f"{m}_{k}": np.zeros((n, 3, *size), np.float16) for m in masks for k in names}
    covered = {m: np.zeros(n, np.float32) for m in masks}
    naive_diff = -1.0
    for i in range(n):
        verts = torch.from_numpy(d["verts"][i]).float().to(dev)
        view = torch.from_numpy(d["view"][i]).float().to(dev)
        proj = torch.from_numpy(d["proj"][i]).float().to(dev)
        p3d, depth = to_ndc(verts, view, proj)
        used = depth[faces_all.unique()]
        assert float(used.min()) > 1e-3, f"view {i}: a used vertex is behind the camera ({float(used.min()):.4f})"
        for j, (m, keep) in enumerate(masks.items()):
            faces = faces_all[keep]
            pix, bary = raster(p3d, faces, size)
            covered[m][i] = float((pix >= 0).float().mean())
            for k in names:
                c = d["col_" + k]
                c = torch.from_numpy(c[i] if c.ndim == 3 else c).float().to(dev)
                img = shade(pix, bary, faces, c)
                out[f"{m}_{k}"][i] = img.cpu().numpy().astype(np.float16)
                if i == 0 and j == 0 and "--naive" in sys.argv and k == names[0]:
                    pix2, bary2 = raster(p3d, faces, size, naive=True)
                    naive_diff = float((shade(pix2, bary2, faces, c) - img).abs().max())
    np.savez(dst, naive_max_diff=np.float32(naive_diff), **{f"covered_{m}": v for m, v in covered.items()}, **out)
    print(f"z-buffer: {n} views, subsets " + ", ".join(f"{m} {int(k.sum())}" for m, k in masks.items())
          + f", naive diff {naive_diff}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], args[1])
