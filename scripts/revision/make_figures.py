"""Figures of the revised manuscript, from the trained models of the revision (no training).

  fig1_renderings     ground truth | as trained | opaque | exported (z-buffer, one colour per vertex)
  fig2_backward       ground truth | released backward | corrected backward, same configuration and seed
  fig3_export         z-buffer, all saved triangles | z-buffer, visible triangles | opaque, splatting rasterizer
  fig4_real           real capture: ground truth | as trained | opaque
  fig5_bouncingballs  ground truth | as trained | absolute error x 4, at the worst test view of seed 0

  PYTHONPATH=external/raster_variants/fixed .venv/Scripts/python scripts/revision/make_figures.py [fig1 fig2 ...]
Output: out/revision/figures/*.png, or the figure folder of the manuscript when it is present. The z-buffer panels run zbuffer_render.py in the SC-GS environment.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from eval_fixed import ROOT, load_final
from export_asset import P3D_PYTHON, load, ts_render

from dts.tsplus_bridge import render_deformed
from utils.sh_utils import C0

MANUSCRIPT = ROOT / "paper" / "revision1"   # exists only next to the manuscript sources
OUT = MANUSCRIPT / "figures" if MANUSCRIPT.exists() else ROOT / "out" / "revision" / "figures"
REV = ROOT / "out" / "revision"


def hwc(img):
    return img.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()


class Opaque:
    """Inside the block the model is drawn with sigma 1e-4 and every opacity weight at one."""

    def __init__(self, tri):
        self.tri, self.cls = tri, type(tri)

    def __enter__(self):
        self.sigma, self.saved = float(self.tri.get_sigma), self.cls.get_vertex_weight
        ones = torch.ones_like(self.tri.get_vertex_weight)
        self.tri.set_sigma(1e-4)
        self.cls.get_vertex_weight = property(lambda s: ones)

    def __exit__(self, *a):
        self.cls.get_vertex_weight = self.saved
        self.tri.set_sigma(self.sigma)


@torch.no_grad()
def renderings(scene, run, view, zbuffer=True):
    """All renderings of one model at one test view, as HxWx3 arrays."""
    tri, d, test, train, pipe = load(scene, run)
    bg = torch.zeros(3, device="cuda")
    cam = test[view]
    dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
    res = {"gt": hwc(cam.original_image.cuda()),
           "soft": hwc(render_deformed(cam, tri, pipe, bg, vertices_override=dv)["render"])}
    with Opaque(tri):
        res["opaque"] = hwc(ts_render(cam, tri, pipe, dv))
        if zbuffer:
            faces = tri.get_triangle_indices.long()
            visible = torch.zeros(faces.shape[0], dtype=torch.bool, device="cuda")
            for c in train:
                o = render_deformed(c, tri, pipe, bg,
                                    vertices_override=d(tri.get_vertices, torch.tensor(c.time, device="cuda")))
                visible |= o["max_blending"] > 0
            dc = (C0 * tri.get_features[:, 0, :] + 0.5).clamp(0, 1)
            with tempfile.TemporaryDirectory(dir=REV) as tmp:
                src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
                np.savez(src, faces=faces.cpu().numpy().astype(np.int32), verts=dv.cpu().numpy()[None],
                         col_dc=dc.cpu().numpy(), view=cam.world_view_transform.cpu().numpy()[None],
                         proj=cam.full_proj_transform.cpu().numpy()[None],
                         size=np.array([cam.image_height, cam.image_width]),
                         mask_all=np.ones(faces.shape[0], bool), mask_visible=visible.cpu().numpy())
                done = subprocess.run([str(P3D_PYTHON), str(ROOT / "scripts" / "revision" / "zbuffer_render.py"),
                                       str(src), str(dst)], capture_output=True, text=True)
                if done.returncode != 0:
                    raise RuntimeError(done.stderr[-3000:])
                with np.load(dst) as z:
                    for m in ("all", "visible"):
                        res[f"zb_{m}"] = np.clip(z[f"{m}_dc"][0].astype(np.float32), 0, 1).transpose(1, 2, 0)
    del tri, d, test, train
    torch.cuda.empty_cache()
    return res


def crop_box(gt, margin=0.08):
    """Square box around the non-black part of the ground truth."""
    ys, xs = np.where(gt.max(2) > 0.02)
    h, w = gt.shape[:2]
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * (1 + 2 * margin)
    half = min(half, h / 2, w / 2)
    y0 = int(round(min(max(cy - half, 0), h - 2 * half)))
    x0 = int(round(min(max(cx - half, 0), w - 2 * half)))
    return y0, int(y0 + 2 * half), x0, int(x0 + 2 * half)


def grid(rows, titles, name, panel=2.2, aspect=1.0):
    """rows: list of lists of images. Column titles carry the part letters."""
    n, m = len(rows), len(rows[0])
    s = panel * m / 6.5            # the figure is printed 6.5 in wide: titles come out at 9 pt
    band = 0.26 * s
    height = panel * aspect * n + band
    fig, axes = plt.subplots(n, m, figsize=(panel * m, height), squeeze=False)
    for i in range(n):
        for j in range(m):
            axes[i, j].imshow(rows[i][j], interpolation="lanczos")
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(f"({'abcdefgh'[j]}) {titles[j]}", fontsize=9 * s, pad=3 * s)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.9 * band / height, bottom=0.005,
                        wspace=0.02, hspace=0.02)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=400)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png", flush=True)


def fig1():
    rows = []
    for scene, view in (("hellwarrior", 10), ("jumpingjacks", 10), ("trex", 10)):
        r = renderings(scene, REV / "main" / f"{scene}_pos_s0", view)
        y0, y1, x0, x1 = crop_box(r["gt"])
        rows.append([r[k][y0:y1, x0:x1] for k in ("gt", "soft", "opaque", "zb_visible")])
    grid(rows, ["Ground truth", "As trained", "Opaque", "Exported"], "fig1_renderings")


def fig2():
    rows = []
    for scene, view in (("jumpingjacks", 10), ("hook", 10)):
        a = renderings(scene, REV / "ab" / f"{scene}_released_s0", view, zbuffer=False)
        b = renderings(scene, REV / "main" / f"{scene}_pos_s0", view, zbuffer=False)
        y0, y1, x0, x1 = crop_box(b["gt"])
        rows.append([x[y0:y1, x0:x1] for x in (b["gt"], a["soft"], b["soft"])])
    grid(rows, ["Ground truth", "Released backward pass", "All five corrections"], "fig2_backward", panel=2.4)


def fig3():
    r = renderings("jumpingjacks", REV / "main" / "jumpingjacks_pos_s0", 10)
    y0, y1, x0, x1 = crop_box(r["gt"], margin=0.2)
    grid([[r[k][y0:y1, x0:x1] for k in ("zb_all", "zb_visible", "opaque")]],
         ["All saved triangles", "Visible triangles", "Opaque, splatting rasterizer"], "fig3_export", panel=2.4)


@torch.no_grad()
def fig4():
    run = REV / "real" / "vrig-3dprinter-2x_pos_s0"
    tri, d, cams, pipe = load_final("vrig-3dprinter-2x", str(run), "data/hypernerf")
    bg = torch.zeros(3, device="cuda")
    cam = cams[len(cams) // 2]
    dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
    row = [hwc(cam.original_image.cuda()), hwc(render_deformed(cam, tri, pipe, bg, vertices_override=dv)["render"])]
    with Opaque(tri):
        row.append(hwc(render_deformed(cam, tri, pipe, bg, vertices_override=dv)["render"]))
    grid([row], ["Ground truth", "As trained", "Opaque"], "fig4_real", panel=1.8, aspect=960 / 536)


def fig5():
    err = json.loads((REV / "error_bouncingballs.json").read_text())
    run = "bouncingballs_pos_s0"
    per_view = err[run]["views"] if "views" in err[run] else err[run]["per_view"]
    view = int(np.argmin([v["psnr"] for v in per_view]))
    r = renderings("bouncingballs", REV / "main" / run, view, zbuffer=False)
    e = np.clip(4 * np.abs(r["soft"] - r["gt"]).mean(2, keepdims=True), 0, 1).repeat(3, 2)
    print("bouncingballs view", view, per_view[view])
    grid([[r["gt"], r["soft"], e]], ["Ground truth", "As trained", "Error x 4"], "fig5_bouncingballs", panel=2.4)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5"]
    for f in todo:
        globals()[f]()
