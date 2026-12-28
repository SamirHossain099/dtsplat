"""Derive the backward pass with all five corrections from the one with defects 1 and 2 corrected.

Argument: rasterizer source tree to edit in place (the upstream rasterizer with
patches/tsplus_submodules_windows.patch applied). patches/tsplus_backward_five.patch is the same edit as a diff.
"""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "cuda_rasterizer"


def sub(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


b = (src / "backward.cu").read_text(encoding="utf-8").replace("\r\n", "\n")
b = sub(b, "float dL_db0 = -sum1;", "float dL_db0 = sum1;")
b = sub(b, "float dL_db1 = -sum2;", "float dL_db1 = sum2;")
b = sub(b, "float dL_db2 = -sum0;", "float dL_db2 = sum0;")
b = sub(b, "float dL_dphi_x = dL_dC * (sigma / phi_x) * Cx;", """float dL_dphi_x = dL_dC * (sigma / phi_x) * Cx;
			// The window is (phi_x / r)^sigma with r the signed incenter distance, which
			// depends on the vertices: accumulate dL/dr, converted in preprocessCUDA.
			atomicAdd(&(dL_dmean2D[global_id].y), -dL_dphi_x * phi_x * phi_center_min.x);""")
b = sub(b, "	 float3 dL_ddepht = {0.0f, 0.0f, dL_dmean2D[idx].x};", """	 // |r| is the inradius 2*Area/Perimeter of the projected triangle, and r = -|r|.
	 {
		float2 A = p_image[cumsum_for_triangle], B = p_image[cumsum_for_triangle + 1], G = p_image[cumsum_for_triangle + 2];
		float cr = (B.x - A.x) * (G.y - A.y) - (B.y - A.y) * (G.x - A.x);
		float s = cr >= 0.0f ? 1.0f : -1.0f;
		float a = sqrtf((B.x - G.x) * (B.x - G.x) + (B.y - G.y) * (B.y - G.y));
		float b = sqrtf((A.x - G.x) * (A.x - G.x) + (A.y - G.y) * (A.y - G.y));
		float c = sqrtf((A.x - B.x) * (A.x - B.x) + (A.y - B.y) * (A.y - B.y));
		float P = a + b + c;
		float rho = fabsf(cr) / P;
		float g = -dL_dmean2D[idx].y / P;
		loss_points_x[0] += g * (s * (B.y - G.y) - rho * ((A.x - B.x) / c + (A.x - G.x) / b));
		loss_points_y[0] += g * (s * (G.x - B.x) - rho * ((A.y - B.y) / c + (A.y - G.y) / b));
		loss_points_x[1] += g * (s * (G.y - A.y) - rho * ((B.x - A.x) / c + (B.x - G.x) / a));
		loss_points_y[1] += g * (s * (A.x - G.x) - rho * ((B.y - A.y) / c + (B.y - G.y) / a));
		loss_points_x[2] += g * (s * (A.y - B.y) - rho * ((G.x - A.x) / b + (G.x - B.x) / a));
		loss_points_y[2] += g * (s * (B.x - A.x) - rho * ((G.y - A.y) / b + (G.y - B.y) / a));
	 }

	 float3 dL_ddepht = {0.0f, 0.0f, dL_dmean2D[idx].x};""")
b = sub(b, "	computeColorFromSH(idx, D, M, vertex, *campos,", "	if (shs != nullptr) computeColorFromSH(idx, D, M, vertex, *campos,")
# Triangles run in parallel and share vertices, so a plain += loses contributions (released code).
for ax in "xyz":
    b, n = re.subn(rf"^(\t+)dL_dvertices3D\[vertex_index\]\.{ax} \+= (.*);$",
                   rf"\1atomicAdd(&(dL_dvertices3D[vertex_index].{ax}), \2);", b, flags=re.M)
    assert n == 1, (ax, n)
(src / "backward.cu").write_text(b, encoding="utf-8", newline="\n")

r = (src / "rasterizer_impl.cu").read_text(encoding="utf-8").replace("\r\n", "\n")
i = r.index("	if (colors_precomp == nullptr) {\n		// Compute vertex color gradients in parallel")
head, tail = r[:i], r[i:]
tail = tail.replace("	if (colors_precomp == nullptr) {\n", "	{	// precomputed colors still need the interior position term\n", 1)
tail = tail.replace("			shs,\n", "			colors_precomp == nullptr ? shs : nullptr,\n", 1)
(src / "rasterizer_impl.cu").write_text(head + tail, encoding="utf-8", newline="\n")
