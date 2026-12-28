"""Geometric measures of trained models: not PSNR.

For every run of a group, at its last iteration, on the test views:
  coverage    intersection over union of the rendered alpha (> 0.5) with the ground-truth alpha (> 0.5),
              as trained (soft window) and with opaque triangles; "missed" is the share of ground-truth
              foreground pixels the model does not cover (lost limbs), "extra" the share of rendered
              foreground outside the ground truth
  stretch     deformed over rest length of every triangle edge, pooled over the test times: median,
              99th and 99.9th percentile, maximum, share above 1.5 and above 2 (the hinge threshold)
  reach       share of triangles that share a vertex, and an edge, with another triangle: the triangles
              through which an edge-based term couples neighbours

  geometry.py [group ...]     default: main ablate      -> out/revision/geometry_<group>.json
"""
import json
import sys
from pathlib import Path

import torch
from eval_fixed import ROOT, connectivity, load_final

sys.path.insert(0, str(ROOT))
from dts.mesh import TriMesh  # noqa: E402
from dts.tsplus_bridge import attach_times, render_deformed  # noqa: E402


@torch.no_grad()
def coverage(tri, d, cams, pipe):
    bg = torch.zeros(3, device="cuda")
    inter = union = gt_n = pred_n = 0.0
    ious = []
    for cam in cams:
        dv = d(tri.get_vertices, torch.tensor(cam.time, device="cuda"))
        pred = render_deformed(cam, tri, pipe, bg, vertices_override=dv)["rend_alpha"] > 0.5
        gt = cam.gt_alpha.cuda() > 0.5
        i, u = float((pred & gt).sum()), float((pred | gt).sum())
        inter, union, gt_n, pred_n = inter + i, union + u, gt_n + float(gt.sum()), pred_n + float(pred.sum())
        ious.append(i / max(u, 1.0))
    return {"iou": inter / union, "iou_min_view": min(ious),
            "missed": 1 - inter / gt_n, "extra": 1 - inter / pred_n}


@torch.no_grad()
def stretch(tri, d, cams):
    mesh = TriMesh(tri.get_vertices.detach().clone(), tri.get_triangle_indices.long().detach().clone())
    rest = mesh.edge_lengths().clamp(min=1e-8)
    ratios = torch.cat([(mesh.edge_lengths(d(tri.get_vertices, torch.tensor(t, device="cuda"))) / rest).cpu()
                        for t in sorted({float(c.time) for c in cams})]).double()
    q = torch.quantile(ratios[torch.randperm(ratios.numel())[:4_000_000]], torch.tensor([0.5, 0.99, 0.999]).double())
    return {"edges": int(rest.numel()), "median": float(q[0]), "p99": float(q[1]), "p999": float(q[2]),
            "max": float(ratios.max()), "above_1.5": float((ratios > 1.5).double().mean()),
            "above_2": float((ratios > 2.0).double().mean())}


def main():
    for group in sys.argv[1:] or ["main", "ablate"]:
        out = ROOT / "out" / "revision" / f"geometry_{group}.json"
        res = json.loads(out.read_text()) if out.exists() else {}
        for run in sorted((ROOT / "out" / "revision" / group).glob("*/run.json")):
            name = run.parent.name
            if name in res:
                continue
            scene = name.split("_")[0]
            tri, d, cams, pipe = load_final(scene, str(run.parent))
            attach_times(cams, f"data/data/{scene}", "test", load_alpha=True)
            con = connectivity(tri)
            r = {"coverage_soft": coverage(tri, d, cams, pipe), "stretch": stretch(tri, d, cams),
                 "reach": {"shares_vertex": 1 - con["tris_no_shared_vertex"],
                           "shares_edge": 1 - con["tris_no_shared_edge"]}}
            tri.set_sigma(1e-4)
            cls, saved = type(tri), type(tri).get_vertex_weight
            ones = torch.ones_like(tri.get_vertex_weight)
            cls.get_vertex_weight = property(lambda self: ones)
            r["coverage_opaque"] = coverage(tri, d, cams, pipe)
            cls.get_vertex_weight = saved
            res[name] = r
            out.write_text(json.dumps(res, indent=1))
            print(f"{name:34s} iou {r['coverage_soft']['iou']:.4f} missed {r['coverage_soft']['missed']:.4f} "
                  f"stretch p99 {r['stretch']['p99']:.3f} max {r['stretch']['max']:.1f} "
                  f">2: {r['stretch']['above_2']:.2e}", flush=True)
            del tri, d, cams
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
