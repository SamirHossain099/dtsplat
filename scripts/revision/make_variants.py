"""Lay out the three rasterizer source trees that the paper compares, side by side.

  released    the upstream backward pass, with the build fixes only
  submitted   defects 1 and 2 corrected (patches/tsplus_submodules_windows.patch)
  fixed       all five defects corrected (make_corrected.py; the same edit as patches/tsplus_backward_five.patch)

Source: the rasterizer submodule of external/triangle-splatting-plus at the audited commit, with
patches/tsplus_submodules_windows.patch applied and patches/tsplus_backward_five.patch not applied.
Output: external/raster_variants/src_<name>. Build them with build_variants.ps1 and select one with
PYTHONPATH=external/raster_variants/<name>. The forward pass is the same in all three.

  python scripts/revision/make_variants.py [output directory]
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "external" / "triangle-splatting-plus" / "submodules" / "diff-triangle2-rasterization"
COMMIT = "42e62aaf03f87835105ed84dd8ed513efd458716"
SKIP = shutil.ignore_patterns(".git", "build", "dist", "*.egg-info", "__pycache__")


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "external" / "raster_variants"
    backward = (SRC / "cuda_rasterizer" / "backward.cu").read_text(encoding="utf-8")
    assert "float dL_db0 = -sum1;" in backward and "dL_dpoints2D" in backward, \
        "the submodule must hold the rasterizer with defects 1 and 2 corrected (see patches/README.md)"
    upstream = subprocess.run(["git", "-C", str(SRC), "show", f"{COMMIT}:cuda_rasterizer/backward.cu"],
                              capture_output=True, check=True).stdout
    for name in ("released", "submitted", "fixed"):
        dst = out / f"src_{name}"
        if dst.exists():
            print(f"{dst} exists, left as it is")
            continue
        shutil.copytree(SRC, dst, ignore=SKIP)
        if name == "released":
            (dst / "cuda_rasterizer" / "backward.cu").write_bytes(upstream)
        if name == "fixed":
            subprocess.run([sys.executable, str(Path(__file__).with_name("make_corrected.py")), str(dst)], check=True)
        print(f"wrote {dst}")


if __name__ == "__main__":
    main()
