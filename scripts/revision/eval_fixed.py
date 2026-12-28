"""Benchmark without test-set selection: final iteration, one configuration per table.

No configuration and no checkpoint is chosen by a test score. This evaluates every configuration at the fixed last iteration (20,000), as trained
(soft window) and on opaque triangles (sigma 1e-4, opacity 1), plus mesh connectivity.

Run from the repo root:  .venv/Scripts/python.exe scripts/revision/eval_fixed.py
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dts.tsplus_bridge import attach_times, render_deformed  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from scene import Scene, TriangleModel  # noqa: E402

from dts.deform import ControlNodeDeformer  # noqa: E402
from dts.losses import psnr, ssim  # noqa: E402

SCENES = ["bouncingballs", "hellwarrior", "hook", "jumpingjacks", "lego", "mutant", "standup", "trex"]
VERSION = {"plain": "v1", "zdamp": "v2", "full": "v3"}
JJ = {"plain": "v17", "zdamp": "v21", "full": "v29"}
FINAL = 20000


def load_final(scene: str, run: str, data: str = "data/data"):
    """data="data/val" gives the validation views (see make_val_data.py)."""
    parser = ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", f"{data}/{scene}", "-m", run, "--eval"])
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
    cams = sc.getTestCameras()
    attach_times(cams, dataset.source_path, "test")
    return tri, d, cams, pipe


def connectivity(tri) -> dict:
    f = tri.get_triangle_indices.long()
    e = torch.sort(torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), dim=1).values
    _, inv, cnt = torch.unique(e, dim=0, return_inverse=True, return_counts=True)
    shared = (cnt[inv] > 1).reshape(3, -1)
    used, val = torch.unique(f, return_counts=True)
    valence = torch.zeros(int(f.max()) + 1, dtype=torch.long, device=f.device)
    valence[used] = val
    return {"triangles": f.shape[0], "used_vertices": used.numel(),
            "verts_per_tri": used.numel() / f.shape[0],
            "edges_boundary": float((cnt == 1).float().mean()),
            "edges_manifold": float((cnt == 2).float().mean()),
            "edges_nonmanifold": float((cnt > 2).float().mean()),
            "tris_no_shared_edge": float((~shared.any(0)).float().mean()),
            "tris_no_shared_vertex": float((valence[f] == 1).all(1).float().mean())}


@torch.no_grad()
def measure(tri, d, cams, pipe, lp_a) -> dict:
    bg = torch.zeros(3, device="cuda")
    acc = {}
    for i, cam in enumerate(cams):
        dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
        img = render_deformed(cam, tri, pipe, bg, vertices_override=dv)["render"].clamp(0, 1)
        gt = cam.original_image.cuda().clamp(0, 1)
        half = [F.interpolate(x[None], size=(400, 400), mode="area")[0] for x in (img, gt)]
        row = {"psnr800": psnr(img, gt), "ssim800": float(ssim(img, gt)),
               "lpA800": float(lp_a(img[None] * 2 - 1, gt[None] * 2 - 1)), "psnr400": psnr(*half)}
        for k, v in row.items():
            acc[k] = acc.get(k, 0.0) + v / len(cams)
        if i < 10:
            acc["psnr800_first10"] = acc.get("psnr800_first10", 0.0) + row["psnr800"] / 10
    return acc


def main() -> None:
    import lpips
    lp_a = lpips.LPIPS(net="alex").cuda()
    out = ROOT / "out" / "revision" / "eval_fixed.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for cfg in ("full", "zdamp", "plain"):
        for s in SCENES:
            key = f"{cfg}/{s}"
            if key in res:
                continue
            run = f"out/dts_{s}_{JJ[cfg] if s == 'jumpingjacks' else VERSION[cfg]}"
            tri, d, cams, pipe = load_final(s, run)
            r = {"run": run, "sigma": float(tri.get_sigma), "mesh": connectivity(tri),
                 "min_opacity": float(tri.get_vertex_weight[tri.get_triangle_indices.long()].min()),
                 "soft": measure(tri, d, cams, pipe, lp_a)}
            tri.set_sigma(1e-4)
            w = torch.ones_like(tri.get_vertex_weight)
            type(tri)._opaque = w
            saved = type(tri).get_vertex_weight
            type(tri).get_vertex_weight = property(lambda self: self._opaque)
            r["opaque"] = measure(tri, d, cams, pipe, lp_a)
            type(tri).get_vertex_weight = saved
            res[key] = r
            out.write_text(json.dumps(res, indent=1))
            print(f"{key:22s} sigma={r['sigma']:.3f} soft800={r['soft']['psnr800']:.2f} "
                  f"soft400={r['soft']['psnr400']:.2f} opaque800={r['opaque']['psnr800']:.2f} "
                  f"opaque400={r['opaque']['psnr400']:.2f} V/F={r['mesh']['verts_per_tri']:.2f} "
                  f"isolated={r['mesh']['tris_no_shared_vertex']:.2f}", flush=True)
            del tri, d, cams
            torch.cuda.empty_cache()
    for cfg in VERSION:
        rows = [res[f"{cfg}/{s}"] for s in SCENES]
        for mode in ("soft", "opaque"):
            print(cfg, mode, {k: round(sum(r[mode][k] for r in rows) / 8, 4) for k in rows[0][mode]})


if __name__ == "__main__":
    main()
