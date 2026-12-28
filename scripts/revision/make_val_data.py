"""data/val/<scene>: the D-NeRF scene with the validation split in place of the test split.

The test images are not linked, so a run or evaluation on this folder cannot read them.
"""
import _winapi
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for src in sorted((ROOT / "data" / "data").iterdir()):
    dst = ROOT / "data" / "val" / src.name
    dst.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if not (dst / split).exists():
            _winapi.CreateJunction(str(src / split), str(dst / split))
    shutil.copy(src / "points3d.ply", dst)
    shutil.copy(src / "transforms_train.json", dst)
    val = (src / "transforms_val.json").read_text()
    assert all("val/" in f["file_path"] for f in json.loads(val)["frames"]), src
    (dst / "transforms_test.json").write_text(val)
    print(dst.name, len(json.loads(val)["frames"]), "validation views")
