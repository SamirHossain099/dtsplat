"""Score the SC-GS baseline runs with our metrics: last iteration, test views, black background.

Same measures as eval_ab.py: PSNR, SSIM (dts.losses) and LPIPS (AlexNet) at 800 x 800, PSNR at 400 x 400 after
area downsampling of render and ground truth. Also records what SC-GS itself printed as its best test PSNR
(chosen on the test views during training), for comparison with the published numbers only.
Run with the SC-GS environment:
  external/sc-gs-venv/Scripts/python scripts/revision/eval_scgs.py      -> out/revision/eval_scgs.json
"""
import json
import os
import re
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCGS = ROOT / "external" / "sc-gs"
os.chdir(SCGS)
sys.path.insert(0, str(SCGS))
sys.path.append(str(ROOT))  # after SC-GS, so its `scene`, `utils`, `arguments` win

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import DeformModel, GaussianModel, Scene  # noqa: E402

from dts.losses import psnr, ssim  # noqa: E402

ITER = 80000


def load(run: Path, cfg: dict):
    """Model, deformation and test cameras of one finished run, at the last iteration."""
    parser = ArgumentParser()
    lp, pp = ModelParams(parser), PipelineParams(parser)
    known, _ = parser.parse_known_args(cfg["command"][1:])
    ds, pipe = lp.extract(known), pp.extract(known)
    ds.model_path = str(run)
    deform = DeformModel(K=ds.K, deform_type=ds.deform_type, is_blender=ds.is_blender, skinning=ds.skinning,
                         hyper_dim=ds.hyper_dim, node_num=ds.node_num, pred_opacity=ds.pred_opacity,
                         pred_color=ds.pred_color, use_hash=ds.use_hash, hash_time=ds.hash_time,
                         d_rot_as_res=ds.d_rot_as_res, local_frame=ds.local_frame,
                         progressive_brand_time=ds.progressive_brand_time, max_d_scale=ds.max_d_scale)
    assert deform.load_weights(ds.model_path, iteration=ITER), f"no deform weights at {ITER} in {run}"
    fea = deform.deform.node_num if ds.skinning and deform.name == "node" else ds.hyper_dim
    gs = GaussianModel(ds.sh_degree, fea_dim=fea, with_motion_mask=ds.gs_with_motion_mask)
    scene = Scene(ds, gs, load_iteration=ITER, shuffle=False)
    return gs, deform, scene.getTestCameras(), pipe


@torch.no_grad()
def measure(gs, deform, cams, pipe, lp_a) -> dict:
    """Mean test metrics; mirrors eval_fixed.measure."""
    bg = torch.zeros(3, device="cuda")
    acc = {}
    for cam in cams:
        xyz = gs.get_xyz
        t = deform.deform.expand_time(cam.fid)
        d = deform.step(xyz.detach(), t, feature=gs.feature, motion_mask=gs.motion_mask)
        img = render(cam, gs, pipe, bg, d["d_xyz"], d["d_rotation"], d["d_scaling"], d_opacity=d["d_opacity"],
                     d_color=d["d_color"], d_rot_as_res=deform.d_rot_as_res)["render"].clamp(0, 1)
        gt = cam.original_image.cuda().clamp(0, 1)
        assert img.shape[-2:] == (800, 800) and gt.shape == img.shape, (img.shape, gt.shape)
        half = [F.interpolate(x[None], size=(400, 400), mode="area")[0] for x in (img, gt)]
        row = {"psnr800": psnr(img, gt), "ssim800": float(ssim(img, gt)),
               "lpA800": float(lp_a(img[None] * 2 - 1, gt[None] * 2 - 1)), "psnr400": psnr(*half)}
        for k, v in row.items():
            acc[k] = acc.get(k, 0.0) + v / len(cams)
    return acc


def main() -> None:
    import lpips
    lp_a = lpips.LPIPS(net="alex").cuda()
    out = ROOT / "out" / "revision" / "eval_scgs.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for run in sorted((ROOT / "out" / "revision" / "scgs").glob("*_r*_node")):
        if run.name in res or not (run / "run.json").exists():
            continue
        cfg = json.loads((run / "run.json").read_text())
        gs, deform, cams, pipe = load(run, cfg)
        r = {"scene": cfg["scene"], "hours": cfg["hours"], "gaussians": int(gs.get_xyz.shape[0]),
             "views": len(cams), **measure(gs, deform, cams, pipe, lp_a)}
        best = re.findall(r"Best PSNR=([\d.]+) in Iteration (\d+)", (run / "log.txt").read_text(errors="ignore"))
        if best:
            r["own_best_psnr"], r["own_best_iteration"] = float(best[-1][0]), int(best[-1][1])
        res[run.name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{run.name:28s} psnr800={r['psnr800']:.2f} psnr400={r['psnr400']:.2f} ssim={r['ssim800']:.4f} "
              f"lpips={r['lpA800']:.4f} gaussians={r['gaussians']} own_best={r.get('own_best_psnr')}", flush=True)
        del gs, deform, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
