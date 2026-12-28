# Patches against upstream code

One file per repository and purpose. All are plain `git apply` patches against
the commits listed in the top-level README.

## Triangle Splatting+

| Patch | Apply in | Content |
|---|---|---|
| `tsplus_build.patch` | `external/triangle-splatting-plus` | build and loader fixes: MSVC compile flags, a missing header, an unused pytorch3d import removed, image arrays as uint8, a non-interactive flag for the depth-prior download |
| `simple_knn_build.patch` | `submodules/simple-knn` | header guard for torch 2.9 and later |
| `rasterizer_build.patch` | `submodules/diff-triangle2-rasterization` | build fixes only (MSVC and CUDA 12.8 portability); the backward pass is the upstream one |
| `rasterizer_defects_1_2.patch` | same, after `rasterizer_build.patch` | backward pass: the interior term is converted into the vertex gradient (defect 1) and the pixel scale is restored on the window term (defect 2) |
| `rasterizer_defects_3_4_5.patch` | same, after `rasterizer_defects_1_2.patch` | backward pass: sign of the interior term (defect 3), derivative of the window normalization (defect 4), atomic accumulation at shared vertices (defect 5); the interior term is also returned when colours are precomputed |

```
cd external/triangle-splatting-plus
git apply ../../patches/tsplus_build.patch
git -C submodules/simple-knn apply ../../../../patches/simple_knn_build.patch
git -C submodules/diff-triangle2-rasterization apply ../../../../patches/rasterizer_build.patch
git -C submodules/diff-triangle2-rasterization apply ../../../../patches/rasterizer_defects_1_2.patch
```

At this point `scripts/revision/make_variants.py` lays out the three versions
that the manuscript compares under `external/raster_variants/`:

| Version | Patches | Backward pass |
|---|---|---|
| `released` | `rasterizer_build.patch` | upstream |
| `submitted` | plus `rasterizer_defects_1_2.patch` | defects 1 and 2 corrected (releases 0.1.0 and 0.1.1) |
| `fixed` | plus `rasterizer_defects_3_4_5.patch` | all five corrected (every result of the revised manuscript) |

To use the fully corrected rasterizer in place, without the variants, apply the
last patch as well:

```
git -C submodules/diff-triangle2-rasterization apply ../../../../patches/rasterizer_defects_3_4_5.patch
```

None of the patches changes the forward pass, so images rendered by the three
versions are identical. `scripts/revision/make_corrected.py` performs the edit
of `rasterizer_defects_3_4_5.patch` on a source tree.

## Baseline and z-buffer renderer

| Patch | Apply in | Content |
|---|---|---|
| `scgs_build.patch` | `external/sc-gs` | image arrays as uint8 |
| `scgs_rasterizer_build.patch` | `external/sc-gs/submodules/diff-gaussian-rasterization` | header guard for torch 2.9 and later |
| `pytorch3d_build.patch` | `external/pytorch3d` | two macros turned into typedefs for CUDA 12.8 |

These are build fixes only. `scripts/revision/build_scgs.ps1` builds the three
packages into `external/sc-gs-venv`.

## Licenses

The upstream code these patches modify is governed by its own licenses (the
Triangle Splatting+ license, the Inria/MPII 3D Gaussian Splatting rasterizer
license for the rasterization submodules, the SC-GS license, and the PyTorch3D
license). The patches are provided for research reproducibility and do not
relicense any upstream code.
