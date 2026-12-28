# dtsplat

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23875183.svg)](https://doi.org/10.5281/zenodo.23875183)

Dynamic triangle splatting: reconstruction of deforming scenes with the
shared-vertex triangles of Triangle Splatting+, together with an audit of the
hand-written backward pass of the released Triangle Splatting+ rasterizer
against an independent double-precision reference, and a corrected backward
pass.

Companion code for the manuscript "Dynamic triangle splatting with repaired
position gradients" (Samir Hossain, Texas Tech University).

## Releases

| Release | Backward pass of the rasterizer | Contents |
|---|---|---|
| 0.2.0 | all five defects corrected | independent reference, three-way comparison of backward passes, training and evaluation scripts and result files of the revised manuscript |
| 0.1.0, 0.1.1 | defects 1 and 2 corrected | first version of the manuscript |

The forward pass is the same in every release and identical to upstream, so
rendered images do not depend on the version. The rasterizer of releases 0.1.0
and 0.1.1 is kept here as `patches/rasterizer_defects_1_2.patch`, because it is
one of the three arms that the manuscript compares.

## The audited defects

The released backward pass differs from the derivative of its forward pass in
five places.

| Defect | Effect on the vertex gradient |
|---|---|
| 1. Interior term computed, not used | interior term absent |
| 2. Pixel scale missing | window term smaller by W/2 and H/2 |
| 3. Sign of the interior term | interior term reversed once defect 1 is corrected |
| 4. Window normalization treated as a constant | normalization term absent |
| 5. Unsynchronized accumulation at shared vertices | contributions lost where triangles share a vertex |

`scripts/revision/reference.py` is the independent reference: a transcription
of the forward pass into double-precision PyTorch, differentiated by autograd,
with no hand-written derivative. With all five corrections the CUDA gradient
agrees with it (`results/backward_fixed.json`, `results/allgrad_fixed.json`).

## What is here

- `dts/`: the library. Triangle mesh container with exact edge topology,
  as-rigid-as-possible energy on the triangle graph, control-node deformation
  with learned blend-skinning weights, losses (photometric, edge hinge, mask),
  a reference soft rasterizer for unit testing, a D-NeRF loader, and the bridge
  that renders deformed vertices through the Triangle Splatting+ CUDA rasterizer.
- `patches/`: the corrections of the backward pass and the build fixes, as
  patches against the upstream repositories, one file per repository and
  purpose. See `patches/README.md`. The patched code remains governed by the
  upstream licenses.
- `scripts/train_dnerf.py`: training.
- `scripts/revision/`: the audit (`reference.py`, `check_backward.py`,
  `check_all_gradients.py`), the rasterizer variants (`make_variants.py`,
  `make_corrected.py`, `build_variants.ps1`), the run queues (`queue_*.py`),
  and the evaluation (`eval_ab.py`, `export_asset.py`, `geometry.py`,
  `speed.py`, `msssim_real.py`, `error_maps.py`, `eval_scgs.py`,
  `speed_scgs.py`, `make_figures.py`).
- `scripts/`: further tools. Gradient probes by finite differences
  (`probe_grads.py`, `probe_fd.py`, `probe_single_triangle.py`), the HyperNeRF
  converter, a shape-matching demonstration (`physics_demo.py`), a CPU toy
  experiment (`train_toy.py`), and the evaluation scripts of release 0.1
  (`eval_metrics.py`, `bench_efficiency.py`, `render_figures.py`,
  `diag_dnerf.py`).
- `results/`: the result files from which the tables of the manuscript are
  computed.
- `tests/`: unit tests for the library (CPU only, no dataset needed).

## Setup

Tested on Windows 11 with Python 3.12, CUDA 12.8, and an RTX 5080 (16 GB).
The library is standard PyTorch; the build scripts (`*.ps1`) and
`make_val_data.py` are written for Windows.

```
python -m venv .venv
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python -m pytest tests
```

Clone Triangle Splatting+ with its submodules into
`external/triangle-splatting-plus` at the commits listed below, apply the
patches as described in `patches/README.md`, and build its rasterizer and
triangulation modules following its README. The D-NeRF scenes come from the
D-NeRF release and are expected under `data/data/<scene>`. The HyperNeRF scene
comes from the HyperNeRF release and is converted with
`scripts/hypernerf_convert.py`.

## Audited upstream code

The audit and the patches refer to this exact upstream state, cloned on
2026-07-05:

| Repository | Commit | Date |
|---|---|---|
| trianglesplatting2/triangle-splatting2 | `fcde03dd0c3953ce1d47b210485a5e8a9e14b016` | 2025-10-09 |
| trianglesplatting2/diff-triangle2-rasterization (submodule) | `42e62aaf03f87835105ed84dd8ed513efd458716` | 2025-10-08 |
| simple-knn (submodule, gitlab.inria.fr/bkerbl/simple-knn) | `86710c2d4b46680c02301765dd79e465819c8f19` | |

SHA-256 of the unmodified `cuda_rasterizer/backward.cu` at the rasterizer
commit, the file in which the defects were found:

```
8ceaf7c0199dd76b914b6269428cde76598e93e6371228a7c1f4008a948860aa
```

Check a clone against it, before applying the patches:

```
git -C external/triangle-splatting-plus/submodules/diff-triangle2-rasterization show 42e62aa:cuda_rasterizer/backward.cu | sha256sum
```

As of 2026-11-02 neither Triangle Splatting+ repository had a later commit. The
digest is recorded here rather than a copy of the file because the upstream
rasterizer is partly governed by the Inria Gaussian-Splatting license.

The baseline and the z-buffer renderer use:

| Repository | Commit |
|---|---|
| yihua7/SC-GS | `3a9d2ad4e4fc058b0763d446ae9e6b1be120b872` |
| ashawkey/diff-gaussian-rasterization (SC-GS submodule) | `d986da0d4cf2dfeb43b9a379b6e9fa0a7f3f7eea` |
| facebookresearch/pytorch3d (tag V0.7.8) | `75ebeeaea0908c5527e7b1e305fbc7681382db47` |

## Reproducing the paper

All commands run from the repository root. Outputs go to `out/revision/`; the
copies in `results/` are the files written by these commands.

The audit. With the rasterizer submodule patched up to
`rasterizer_defects_1_2.patch` (see `patches/README.md`), lay out and build the
three versions of the backward pass, then compare each with the reference:

```
python scripts/revision/make_variants.py
powershell scripts/revision/build_variants.ps1 released submitted fixed
PYTHONPATH=external/raster_variants/fixed python scripts/revision/check_backward.py out/revision/backward_fixed.json
PYTHONPATH=external/raster_variants/fixed python scripts/revision/check_all_gradients.py out/revision/allgrad_fixed.json
```

`released` is the upstream backward pass, `submitted` has defects 1 and 2
corrected, `fixed` has all five corrected.

One configuration is used for every scene and every table:

```
python scripts/train_dnerf.py -s data/data/<scene> -m <output> --eval --learn-skinning --seed <0|1|2> --num-nodes 512 --w-arap 0.05 --w-edge-hinge 0.1 --w-mask 0.3 --lr-deform 3e-4 --node-init pos --z-damp 0.0 --sigma_until 30000
```

with `PYTHONPATH=external/raster_variants/fixed`. It trains for 20,000
iterations, and the model of the last iteration is the result. The queues below
issue this command and are resumable.

| Step | Command | Result file |
|---|---|---|
| Validation data (no test images) | `make_val_data.py` | |
| Choice of the configuration on validation views | `queue_select.py`, `eval_ab.py select val` | `eval_select.json` |
| Main table, eight scenes, three runs | `queue_main.py pos`, `eval_ab.py main` | `eval_main.json` |
| Three backward passes | `queue_backward_ab.py`, `eval_ab.py ab`, `check_collapse.py` | `eval_ab.json`, `collapse.json` |
| Leave-one-out study | `queue_ablate.py`, `eval_ab.py ablate`, `geometry.py` | `eval_ablate.json`, `geometry_ablate.json` |
| Exported triangles in a z-buffer renderer | `export_asset.py` | `export_main.json` |
| Connectivity and geometry | `geometry.py main` | `geometry_main.json` |
| Speed | `speed.py` | `speed_main.json` |
| Real capture (HyperNeRF 3D printer) | `queue_real.py`, `eval_ab.py real data/hypernerf`, `msssim_real.py` | `eval_real.json`, `msssim_real.json` |
| Error maps of bouncingballs | `error_maps.py bouncingballs` | `error_bouncingballs.json` |
| SC-GS baseline under the same protocol | `build_scgs.ps1`, `queue_scgs.py 0,1,2`, `eval_scgs.py`, `speed_scgs.py`, `sample_gpu_mem.ps1` | `eval_scgs.json`, `speed_scgs.json`, `scgs_gpu_mem.csv` |
| Figures | `make_figures.py` | |

Every script name in the table is under `scripts/revision/`. `export_asset.py`,
`make_figures.py`, `msssim_real.py` and the SC-GS scripts rely on a second Python
environment, `external/sc-gs-venv`, which holds PyTorch3D and the SC-GS
dependencies (`build_scgs.ps1`).

The per-scene checkpoints attached to release v0.1.0 belong to the first
version of the manuscript. The models behind `results/` are not attached; the
queues above retrain them (about 1.3 hours per run on the card named above).

## License

MIT for the code in this repository. The patches apply to third-party code
governed by its own licenses (Triangle Splatting+, the Inria 3D Gaussian
Splatting rasterizer license, SC-GS, PyTorch3D); applying them does not
relicense that code.
