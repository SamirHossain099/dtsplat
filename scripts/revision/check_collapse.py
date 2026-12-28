"""Does a trained node deformer still depend on time, and are its ReLU units alive?

A dead network outputs a constant, so the model is static and scores the static-average plateau.
Reads only the saved deformer state; no images. Usage: check_collapse.py [glob of deformer files]
"""
import glob
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dts.deform import PositionalEncoding  # noqa: E402


def check(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["state"]
    if "node_feats" not in s:
        return None
    pe = PositionalEncoding(4)
    feats, outs, alive = s["node_feats"].float(), [], None
    lin = sorted(int(k.split(".")[1]) for k in s if k.startswith("net.") and k.endswith("weight"))
    for t in torch.linspace(0, 1, 21):
        h = torch.cat([feats, pe(t.reshape(1, 1).expand(len(feats), 1))], -1)
        act = []
        for i in lin[:-1]:
            h = (h @ s[f"net.{i}.weight"].float().T + s[f"net.{i}.bias"].float()).clamp(min=0)
            act.append((h > 0).any(0))
        outs.append(h @ s[f"net.{lin[-1]}.weight"].float().T + s[f"net.{lin[-1]}.bias"].float())
        alive = act if alive is None else [a | b for a, b in zip(alive, act)]
    o = torch.stack(outs)
    return {"alive_per_layer": [int(a.sum()) for a in alive],
            "time_range": float((o.max(0).values - o.min(0).values).abs().max()),
            "node_range": float((o.max(1).values - o.min(1).values).abs().max())}


if __name__ == "__main__":
    pats = sys.argv[1:] or ["out/*/deformer.pt", "out/revision/ab/*/deformer.pt"]
    res = {}
    for p in sorted(x for q in pats for x in glob.glob(str(ROOT / q))):
        r = check(p)
        name = Path(p).parent.relative_to(ROOT / "out").as_posix()
        if r is None:
            print(f"{name:52s} (not a node model)")
            continue
        res[name] = r
        print(f"{name:52s} alive {r['alive_per_layer']} time {r['time_range']:.4f} nodes {r['node_range']:.4f}"
              + ("   <-- STATIC" if r["time_range"] < 1e-4 else ""))
    (ROOT / "out" / "revision" / "collapse.json").write_text(json.dumps(res, indent=1))
