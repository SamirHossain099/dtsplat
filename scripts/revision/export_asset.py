"""Appearance of the exported mesh, for the main-table models, test views.

The same opaque triangles at each test time, all scored like the main table:
  ts_sh   Triangle Splatting+ rasterizer, view-dependent SH colour      (the "opaque" rendering of the main table)
  ts_dc   Triangle Splatting+ rasterizer, one RGB colour per vertex     (SH degree-0 term only)
  zb_<subset>_sh / zb_<subset>_dc
          ordinary z-buffer (pytorch3d): nearest triangle per pixel, no blending, vertex colours
          interpolated with perspective correction. "dc" is a mesh file with one colour per vertex.
Triangle subsets, decided on the TRAINING views only (each at its own time, drawn opaque):
  all      every triangle of the model
  drawn    triangles the splatting rasterizer rasterizes in at least one training view. The rasterizer
           skips triangles whose inscribed circle is under one pixel, so slivers are never drawn and
           never removed by training; a z-buffer draws them.
  visible  triangles that contribute to at least one pixel of at least one training view
"agree_<subset>" is the PSNR between zb_<subset>_sh and ts_sh: how far the two rasterizers differ on
equal colours.

Run from the repo root with the fixed rasterizer on PYTHONPATH:
  PYTHONPATH=external/raster_variants/fixed .venv/Scripts/python scripts/revision/export_asset.py [group] [runs]
The z-buffer step runs zbuffer_render.py in the SC-GS environment (the only one with pytorch3d).
Output: out/revision/export_<group>.json
"""
import json
import math
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from eval_fixed import FINAL, ROOT

from arguments import ModelParams, OptimizationParams, PipelineParams
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer
from dts.deform import ControlNodeDeformer
from dts.losses import psnr, ssim
from dts.tsplus_bridge import attach_times, render_deformed
from scene import Scene, TriangleModel
from utils.sh_utils import C0, eval_sh

P3D_PYTHON = ROOT / "external" / "sc-gs-venv" / "Scripts" / "python.exe"
SUBSETS = ("all", "drawn", "visible")


def load(scene, run):
    """eval_fixed.load_final, returning the training cameras as well."""
    parser = ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", f"data/data/{scene}", "-m", str(run), "--eval"])
    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    tri = TriangleModel(dataset.sh_degree)
    sc = Scene(dataset, tri, opt.set_weight, opt.set_sigma, load_iteration=FINAL, shuffle=False)
    ck = torch.load(Path(run) / "deformer.pt", weights_only=False)
    d = ControlNodeDeformer(tri.get_vertices.detach(), num_nodes=ck["num_nodes"],
                            knn=ck["state"]["skin_idx"].shape[1],
                            learn_skinning="skin_logits" in ck["state"],
                            activation=ck.get("activation", "relu"),
                            node_init=ck.get("node_init", "noise")).cuda()
    d.load_state_dict(ck["state"])
    test, train = sc.getTestCameras(), sc.getTrainCameras()
    attach_times(test, dataset.source_path, "test")
    attach_times(train, dataset.source_path, "train")
    return tri, d, test, train, pipe


def ts_render(cam, tri, pipe, verts, colours=None):
    """TS+ forward on a black background; colours=None uses the model's SH, else (V,3) per-vertex RGB."""
    idx = tri.get_triangle_indices
    settings = TriangleRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5),
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.0,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=tri.active_sh_degree, campos=cam.camera_center, prefiltered=False, debug=pipe.debug)
    out = TriangleRasterizer(raster_settings=settings)(
        vertices=verts, triangles_indices=idx, vertex_weights=tri.get_vertex_weight.squeeze(),
        sigma=tri.get_sigma, shs=tri.get_features if colours is None else None, colors_precomp=colours,
        scaling=torch.zeros_like(idx[:, 0], dtype=verts.dtype))
    return out[0].clamp(0, 1)


def score(img, gt, lp_a):
    half = [F.interpolate(x[None], size=(400, 400), mode="area")[0] for x in (img, gt)]
    return {"psnr800": psnr(img, gt), "ssim800": float(ssim(img, gt)),
            "lpA800": float(lp_a(img[None] * 2 - 1, gt[None] * 2 - 1)), "psnr400": psnr(*half)}


def shared_edges(faces):
    e = torch.sort(torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), dim=1).values
    _, inv, cnt = torch.unique(e, dim=0, return_inverse=True, return_counts=True)
    shared = (cnt[inv] > 1).reshape(3, -1)
    return {"triangles": int(faces.shape[0]), "used_vertices": int(faces.unique().numel()),
            "tris_sharing_an_edge": float(shared.any(0).float().mean()),
            "edges_in_two_triangles": float((cnt == 2).float().mean()),
            "edges_in_more": float((cnt > 2).float().mean())}


@torch.no_grad()
def one(name, run, lp_a, tmp):
    tri, d, cams, train, pipe = load(name.split("_")[0], run)
    assert tri.scaling == 1
    tri.set_sigma(1e-4)
    cls, saved = type(tri), type(tri).get_vertex_weight
    ones = torch.ones_like(tri.get_vertex_weight)
    cls.get_vertex_weight = property(lambda self: ones)
    faces = tri.get_triangle_indices.long()
    bg = torch.zeros(3, device="cuda")

    drawn = torch.zeros(faces.shape[0], dtype=torch.bool, device="cuda")
    visible = torch.zeros_like(drawn)
    for cam in train:
        o = render_deformed(cam, tri, pipe, bg,
                            vertices_override=d(tri.get_vertices, torch.tensor(cam.time, device="cuda")))
        drawn |= o["radii"] > 0
        visible |= o["max_blending"] > 0
    masks = {"all": torch.ones_like(drawn), "drawn": drawn, "visible": visible}

    feats = tri.get_features                                         # (V, 16, 3)
    dc = (C0 * feats[:, 0, :] + 0.5).clamp(0, 1)
    acc = {k: {} for k in ("ts_sh", "ts_dc", *(f"zb_{m}_{c}" for m in SUBSETS for c in ("sh", "dc")))}
    verts_all, sh_all, ts_sh_all, gts, check = [], [], [], [], 0.0
    for cam in cams:
        dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
        dirs = F.normalize(dv - cam.camera_center[None], dim=1)
        sh = (eval_sh(tri.active_sh_degree, feats.transpose(1, 2), dirs) + 0.5).clamp_min(0)
        gt = cam.original_image.cuda().clamp(0, 1)
        a = ts_render(cam, tri, pipe, dv)
        check = max(check, float((a - ts_render(cam, tri, pipe, dv, sh)).abs().max()))
        for k, img in (("ts_sh", a), ("ts_dc", ts_render(cam, tri, pipe, dv, dc))):
            for m, v in score(img, gt, lp_a).items():
                acc[k][m] = acc[k].get(m, 0.0) + v / len(cams)
        verts_all.append(dv.cpu().numpy())
        sh_all.append(sh.clamp(0, 1).cpu().numpy().astype(np.float16))
        ts_sh_all.append(a)
        gts.append(gt)
    cls.get_vertex_weight = saved

    src, dst = tmp / "in.npz", tmp / "out.npz"
    np.savez(src, faces=faces.cpu().numpy().astype(np.int32),
             verts=np.stack(verts_all), col_sh=np.stack(sh_all), col_dc=dc.cpu().numpy(),
             view=np.stack([c.world_view_transform.cpu().numpy() for c in cams]),
             proj=np.stack([c.full_proj_transform.cpu().numpy() for c in cams]),
             size=np.array([cams[0].image_height, cams[0].image_width]),
             **{f"mask_{m}": masks[m].cpu().numpy() for m in SUBSETS})
    extra = ["--naive"] if name.startswith("jumpingjacks") and name.endswith("s0") else []
    done = subprocess.run([str(P3D_PYTHON), str(ROOT / "scripts" / "revision" / "zbuffer_render.py"),
                           str(src), str(dst), *extra], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-3000:])
    agree = {m: 0.0 for m in SUBSETS}
    with np.load(dst) as z:
        naive = float(z["naive_max_diff"])
        for m in SUBSETS:
            for c in ("sh", "dc"):
                imgs = z[f"{m}_{c}"]
                for i, gt in enumerate(gts):
                    img = torch.from_numpy(imgs[i].astype(np.float32)).cuda()
                    for key, v in score(img, gt, lp_a).items():
                        acc[f"zb_{m}_{c}"][key] = acc[f"zb_{m}_{c}"].get(key, 0.0) + v / len(gts)
                    if c == "sh":
                        agree[m] += psnr(img, ts_sh_all[i]) / len(gts)
    src.unlink(), dst.unlink()
    return {**acc, "agree": agree, "sh_path_max_diff": check, "naive_max_diff": naive,
            "train_views": len(train), "mesh": {m: shared_edges(faces[masks[m]]) for m in SUBSETS}}


def main():
    import lpips
    lp_a = lpips.LPIPS(net="alex").cuda()
    group = sys.argv[1] if len(sys.argv) > 1 else "main"
    only = sys.argv[2:]
    out = ROOT / "out" / "revision" / f"export_{group}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    with tempfile.TemporaryDirectory(dir=ROOT / "out" / "revision") as tmp:
        for run in sorted((ROOT / "out" / "revision" / group).glob("*/run.json")):
            name = run.parent.name
            if name in res or (only and name not in only):
                continue
            r = one(name, run.parent, lp_a, Path(tmp))
            res[name] = r
            out.write_text(json.dumps(res, indent=1))
            t = r["mesh"]
            print(f"{name:26s} ts_sh {r['ts_sh']['psnr800']:.2f} ts_dc {r['ts_dc']['psnr800']:.2f} | z-buffer dc: "
                  f"all {r['zb_all_dc']['psnr800']:.2f} drawn {r['zb_drawn_dc']['psnr800']:.2f} "
                  f"visible {r['zb_visible_dc']['psnr800']:.2f} | triangles {t['all']['triangles']} "
                  f"{t['drawn']['triangles']} {t['visible']['triangles']} | agree {r['agree']['visible']:.2f} "
                  f"shcheck {r['sh_path_max_diff']:.1e}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
